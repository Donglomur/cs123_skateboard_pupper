"""Standalone export preserves historical training metadata without physics."""

import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch
from test_board_aware_export import _Actor as _BoardActor
from test_board_aware_export import _env as _board_env

from mjlab.scripts import export_pupper_policy as exporter
from mjlab.tasks.pupper.export import (
  MOUNT_REFERENCE_OBS_COMPONENTS,
  convert_pupper_policy,
  json_forward,
  to_robot_order,
)
from mjlab.tasks.pupper_gait.export import GAIT_OBS_COMPONENTS
from mjlab.tasks.pupper_skate.board_aware_rl import BoardAwareMountOnPolicyRunner
from mjlab.tasks.pupper_skate.mdp.mount import (
  MountTrainingContract,
  mount_training_contract_metadata,
)
from mjlab.tasks.pupper_skate.mdp.mount_reference import load_mount_reference
from mjlab.tasks.registry import load_env_cfg

_TASKS = (
  "Mjlab-SkateSplit-MountSettle-Pupper-v3",
  "Mjlab-SkateSplit-MountOneFoot-Pupper-v3",
  "Mjlab-SkateSplit-Mount-Pupper-v3",
  "Mjlab-SkateSplit-MountReference-Pupper-v3",
)


class _Actor(torch.nn.Module):
  def __init__(self) -> None:
    super().__init__()
    self.mlp = torch.nn.Sequential(torch.nn.Linear(960, 12))
    self.obs_normalizer = torch.nn.Identity()
    with torch.no_grad():
      head = self.mlp[0]
      assert isinstance(head, torch.nn.Linear) and head.bias is not None
      head.weight.zero_()
      head.bias.zero_()


@dataclass
class _AgentCfg:
  # Deliberately differs from the loaded checkpoint. Standalone export must not
  # infer training history from the configuration used to construct its runner.
  mount_training_contract: MountTrainingContract
  clip_actions: float | None = None


class _Runner:
  def __init__(self, actor: torch.nn.Module, saved_infos: dict[str, Any]) -> None:
    self.actor = actor
    self.saved_infos = saved_infos
    self.loaded = False
    self.load_options: dict[str, Any] = {}
    self.metadata_calls = 0

  def load(self, path: str, **kwargs: Any) -> dict[str, Any]:
    assert Path(path).is_file()
    self.loaded = True
    self.load_options = kwargs
    # The metadata API, rather than arbitrary returned checkpoint fields, is
    # authoritative. Phase provenance remains the standalone exporter's concern.
    return {"unrelated_checkpoint_info": {"private_path": "/not/exported"}}

  def get_inference_policy(self, *, device: str) -> torch.nn.Module:
    assert self.loaded and device == "cpu"
    return self.actor

  def mount_training_contract_infos(self) -> dict[str, Any]:
    assert self.loaded
    self.metadata_calls += 1
    return self.saved_infos


def _saved_infos(task_id: str) -> dict[str, Any]:
  return {
    "mount_training_contract": mount_training_contract_metadata(task_id, -40.0),
    "mount_training_contract_provenance": {
      "schema_version": 1,
      "assignment": "configured_training_objective_not_retroactive",
      "source_checkpoint_sha256": "a" * 64,
      "source_checkpoint_contract": mount_training_contract_metadata(task_id, -25.0),
      "actor_updates_since_load": 12,
      "critic_warmup_updates_since_load": 0,
    },
    "unrelated_runner_state": {"private_path": "/must/not/leak"},
  }


@pytest.mark.parametrize("task_id", _TASKS)
@pytest.mark.parametrize("has_saved_metadata", [False, True])
def test_public_export_uses_loaded_metadata_for_every_mount_stage(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  task_id: str,
  has_saved_metadata: bool,
) -> None:
  actor = _Actor()
  saved = _saved_infos(task_id) if has_saved_metadata else {}
  runner = _Runner(actor, saved)
  observation = torch.linspace(-0.3, 0.4, 960).reshape(1, -1)
  # An explicit unrelated provider lets the real family detector return None;
  # board-aware validation remains unpatched for the standalone dispatch tests.
  env = SimpleNamespace(
    reset=lambda: ({"actor": observation}, {}),
    close=lambda: None,
    observation_manager=SimpleNamespace(
      get_term_cfg=lambda *_: SimpleNamespace(func=lambda *_: None, params={})
    ),
    action_manager=SimpleNamespace(active_terms=[]),
  )
  env_cfg = SimpleNamespace(scene=SimpleNamespace(num_envs=0))
  agent_cfg = _AgentCfg(mount_training_contract_metadata(task_id, -99.0))
  reference = "MountReference" in task_id
  policy = convert_pupper_policy(
    actor,
    action_scale=0.75,
    kp=5.5,
    kd=0.25,
    default_joint_pos=[0.0] * 12,
    joint_lower_limits=[-3.0] * 12,
    joint_upper_limits=[3.0] * 12,
    observation_history=20,
    single_obs_dim=48,
    obs_components=(
      MOUNT_REFERENCE_OBS_COMPONENTS if reference else GAIT_OBS_COMPONENTS
    ),
  )
  if reference:
    policy["contract_version"] = 3
    policy["mount_reference"] = load_mount_reference()
  original_policy = deepcopy(policy)

  def make_runner(*args: Any, **kwargs: Any) -> _Runner:
    assert args[1]["mount_training_contract"]["failure_reward_weight"] == -99.0
    assert kwargs["device"] == "cpu"
    return runner

  monkeypatch.setattr(exporter, "configure_torch_backends", lambda **_: None)
  monkeypatch.setattr(exporter, "load_env_cfg", lambda *_a, **_k: env_cfg)
  monkeypatch.setattr(exporter, "load_rl_cfg", lambda _: agent_cfg)
  monkeypatch.setattr(exporter, "ManagerBasedRlEnv", lambda **_: env)
  monkeypatch.setattr(exporter, "RslRlVecEnvWrapper", lambda *_a, **_k: env)
  monkeypatch.setattr(exporter, "load_runner_cls", lambda _: make_runner)
  monkeypatch.setattr(exporter, "gait_frame_kind", lambda _: None)
  monkeypatch.setattr(exporter, "command_clip_from_env", lambda _: None)
  monkeypatch.setattr(exporter, "heading_hold_metadata", lambda _: None)
  monkeypatch.setattr(
    exporter, "export_pupper_policy_from_env", lambda *_a, **_k: policy
  )
  checkpoint = tmp_path / "checkpoint.pt"
  checkpoint.touch()
  output = tmp_path / "policy.json"
  result = exporter.run_export(
    task_id,
    exporter.ExportConfig(
      checkpoint_file=str(checkpoint), output=str(output), device="cpu"
    ),
  )
  assert result == output
  assert runner.metadata_calls == 1
  assert runner.load_options == {
    "load_cfg": {"actor": True},
    "strict": True,
    "map_location": "cpu",
  }
  exported = json.loads(output.read_text())
  for key, value in original_policy.items():
    assert exported[key] == value
  for key in ("mount_training_contract", "mount_training_contract_provenance"):
    if has_saved_metadata:
      assert exported[key] == saved[key]
      assert policy[key] is not saved[key]
    else:
      assert key not in exported
  assert "unrelated_runner_state" not in exported
  assert "unrelated_checkpoint_info" not in exported
  if reference:
    assert exported["mount_training"]["method"] == "zero_residual_initialization"
    assert exported["mount_training"]["ppo_updates"] == 0
  else:
    assert "mount_training" not in exported


class _BoardRunner(_Runner):
  # Actor-only export into the final task must preserve the earlier weights'
  # partial curriculum stage. Exercise the production stamping implementation.
  _board_policy_stage = "one_foot_fixed"

  def board_aware_training_infos(self) -> dict[str, Any]:
    return {
      "board_aware_training_state": {
        "policy_stage": self._board_policy_stage,
        "actor_updates_completed": 17,
      }
    }

  def stamp_board_aware_policy(self, policy: dict[str, Any]) -> None:
    BoardAwareMountOnPolicyRunner.stamp_board_aware_policy(
      cast(BoardAwareMountOnPolicyRunner, self), policy
    )


def test_public_board_export_keeps_native_order_and_saved_policy_stage(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
  task = "Mjlab-SkateSplit-MountBoard-Pupper-v3"
  torch.manual_seed(177)
  actor = _BoardActor()
  env, _ = _board_env("floor_free")
  env_cfg = load_env_cfg(task, play=True)
  env.cfg = env_cfg
  observation = torch.randn(2, 268) * 0.2
  observation += torch.arange(4).repeat_interleave(67) * 0.6
  env.reset = lambda: ({"actor": observation}, {})
  env.close = lambda: None
  runner = _BoardRunner(actor, {})
  agent_cfg = _AgentCfg(mount_training_contract_metadata(task, -10.0))

  def unexpected_legacy_call(*_args: Any, **_kwargs: Any) -> None:
    pytest.fail("Board-aware standalone export entered a legacy export path")

  monkeypatch.setattr(exporter, "configure_torch_backends", lambda **_: None)
  monkeypatch.setattr(exporter, "load_env_cfg", lambda *_a, **_k: env_cfg)
  monkeypatch.setattr(exporter, "load_rl_cfg", lambda _: agent_cfg)
  monkeypatch.setattr(exporter, "ManagerBasedRlEnv", lambda **_: env)
  monkeypatch.setattr(exporter, "RslRlVecEnvWrapper", lambda *_a, **_k: env)
  monkeypatch.setattr(exporter, "load_runner_cls", lambda _: lambda *_a, **_k: runner)
  for name in (
    "gait_frame_kind",
    "export_pupper_policy_from_env",
    "heading_hold_metadata",
    "to_robot_order",
  ):
    monkeypatch.setattr(exporter, name, unexpected_legacy_call)
  checkpoint, output = tmp_path / "partial.pt", tmp_path / "board_policy.json"
  checkpoint.touch()
  assert (
    exporter.run_export(
      task,
      exporter.ExportConfig(
        checkpoint_file=str(checkpoint), output=str(output), device="cpu"
      ),
    )
    == output
  )
  policy = json.loads(output.read_text())
  with torch.no_grad():
    expected = actor(observation).numpy()
  np.testing.assert_allclose(
    json_forward(policy, observation.numpy()), expected, atol=2e-6
  )
  assert (
    np.max(np.abs(json_forward(policy, to_robot_order(observation, 4, 67)) - expected))
    > 0.01
  )
  assert policy["contract_version"] == 4
  assert policy["obs_spec"]["frame_order"] == "oldest_first"
  assert policy["mount_skill"]["stage"] == "one_foot_fixed"
  assert policy["mount_skill"]["entry"] == "curriculum_partial_start"
  assert policy["mount_skill"]["full_floor_start"] is False
  assert policy["mount_skill"]["fixed_board"] is True
  assert policy["board_aware_training_state"]["policy_stage"] == "one_foot_fixed"
  assert runner.load_options["load_cfg"] == {"actor": True}
  for forbidden in (
    "gait_reference",
    "mount_reference",
    "heading_hold",
    "command_clip",
    "mount_training_contract",
  ):
    assert forbidden not in policy


@pytest.mark.parametrize(
  "runner",
  [object(), SimpleNamespace(mount_training_contract_infos=None)],
)
def test_runners_without_metadata_api_leave_policy_unchanged(runner: object) -> None:
  policy = {"contract_version": 2, "layers": [{"weights": [[1.0]]}]}
  before = deepcopy(policy)
  exporter._stamp_mount_training_contract(policy, runner)
  assert policy == before


def test_metadata_does_not_alias_runner_or_policy_nested_values() -> None:
  saved = _saved_infos(_TASKS[-1])
  runner = SimpleNamespace(mount_training_contract_infos=lambda: saved)
  policy: dict[str, Any] = {}
  exporter._stamp_mount_training_contract(policy, runner)
  saved["mount_training_contract"]["failure_reward_weight"] = -80.0
  saved["mount_training_contract_provenance"]["actor_updates_since_load"] = 13
  assert policy["mount_training_contract"]["failure_reward_weight"] == -40.0
  assert policy["mount_training_contract_provenance"]["actor_updates_since_load"] == 12
  policy["mount_training_contract_provenance"]["source_checkpoint_contract"][
    "failure_reward_weight"
  ] = -10.0
  assert (
    saved["mount_training_contract_provenance"]["source_checkpoint_contract"][
      "failure_reward_weight"
    ]
    == -25.0
  )


def test_contract_without_provenance_does_not_fabricate_source_history() -> None:
  contract = mount_training_contract_metadata(_TASKS[0], -40.0)
  runner = SimpleNamespace(
    mount_training_contract_infos=lambda: {"mount_training_contract": contract}
  )
  policy: dict[str, Any] = {}
  exporter._stamp_mount_training_contract(policy, runner)
  assert policy == {"mount_training_contract": contract}


def test_runner_validation_failure_propagates_without_stamping() -> None:
  def invalid_metadata() -> dict[str, Any]:
    raise ValueError("Invalid mount training contract")

  policy = {"contract_version": 2}
  runner = SimpleNamespace(mount_training_contract_infos=invalid_metadata)
  with pytest.raises(ValueError, match="Invalid mount training contract"):
    exporter._stamp_mount_training_contract(policy, runner)
  assert policy == {"contract_version": 2}


def test_runner_metadata_api_requires_a_dictionary() -> None:
  runner = SimpleNamespace(mount_training_contract_infos=lambda: None)
  with pytest.raises(TypeError, match="must return a dictionary"):
    exporter._stamp_mount_training_contract({}, runner)
