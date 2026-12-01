"""Pure native-boundary wiring; all model/checkpoint constructors are replaced."""

import hashlib
from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch
from test_board_ground_native_proof import _case
from test_board_mount_readiness_objective import _bare_runner
from test_mount_training_constraints import _tool

from mjlab.tasks.pupper_skate import (
  board_aware_objective,
  board_aware_rl,
  board_ground_landing,
)
from mjlab.tasks.pupper_skate.board_reset_profile import reset_profile
from mjlab.tasks.pupper_skate.board_reset_provenance import (
  PROFILE_ANCESTRY,
  PROFILE_KEY,
  ResetProfileProvenance,
)
from mjlab.tasks.pupper_skate.rl import MountOnPolicyRunner

cli = _tool("train_board_mount")


def native_fixture(role):
  total = 2000 if role == "parent" else 2500
  since = 34 if role == "parent" else 500
  case = _case(
    {
      "board_aware_objective": board_aware_objective,
      "board_ground_landing": board_ground_landing,
    },
    total=total,
    since=since,
  )
  readiness = case["readiness_state"]
  profile = None
  if role == "parent":
    readiness = {
      "schema_version": 1,
      "configured_objective": board_aware_objective.readiness_objective(2),
      "last_ppo_objective": board_aware_objective.readiness_objective(2),
      "source_last_ppo_objective": board_aware_objective.readiness_objective(2),
      "source_checkpoint_sha256": "a" * 64,
      "actor_updates_since_load": since,
    }
  else:
    profile = {
      "schema_version": 1,
      "configured_profile": reset_profile(),
      "last_ppo_profile": reset_profile(),
      "source_last_ppo_profile": None,
      "source_checkpoint_sha256": "a" * 64,
      "actor_updates_since_load": since,
      "profile_ppo_updates": {"legacy_reset": 2000, "near_goal_80_10_10_v1": 500},
      "profile_ancestry": deepcopy(PROFILE_ANCESTRY),
    }
  infos = {
    "board_aware_mount_contract": {"synthetic_test_contract": True},
    "board_aware_training_state": case["training_state"],
    "board_mount_readiness": readiness,
    "env_state": {"common_step_counter": total * 32},
  }
  if profile is not None:
    infos[PROFILE_KEY] = profile
  return {
    "infos": infos,
    "optimizer_state_dict": case["optimizer_state"],
    "iter": 1993 if role == "parent" else 2492,
    "actor_state_dict": {"sentinel": [1.0, 2.0]},
    "critic_state_dict": {"normalizer": [3.0, 4.0]},
  }


@pytest.mark.parametrize("role", ["parent", "candidate"])
def test_frozen_probe_full_load_preserves_loaded_metadata_and_original_environment(
  tmp_path, monkeypatch, role
):
  checkpoint = native_fixture(role)
  before = deepcopy(checkpoint)
  path = tmp_path / "plain-sentinel.pt"
  path.write_bytes(b"synthetic metadata only; never deserialize")
  sha = hashlib.sha256(path.read_bytes()).hexdigest()
  runner = _bare_runner(board_aware_objective.readiness_objective(2))
  runner._board_readiness = board_aware_objective.ReadinessObjectiveProvenance(
    board_aware_objective.readiness_objective(2), checkpoint_sha256=sha
  )
  runner._board_frozen_probe = True
  runner._board_reset_profile = ResetProfileProvenance(
    reset_profile(), checkpoint_sha256=sha, readonly_probe=True
  )
  env_cfg = runner.env.unwrapped.cfg = object()
  loads = []
  monkeypatch.setattr(torch, "load", lambda *args, **kwargs: deepcopy(checkpoint))

  def inherited_load(self, path, load_cfg, strict, map_location):
    loads.append(load_cfg)
    self.env.unwrapped.common_step_counter = checkpoint["infos"]["env_state"][
      "common_step_counter"
    ]
    self.current_learning_iteration = checkpoint["iter"]
    self.alg.loaded_native_state = deepcopy(checkpoint)
    return deepcopy(checkpoint["infos"])

  monkeypatch.setattr(MountOnPolicyRunner, "load", inherited_load)
  runner.load(str(path))
  assert loads == [None] and not runner._board_partial_load
  assert runner.env.unwrapped.cfg is env_cfg
  assert runner.alg.loaded_native_state == before == checkpoint
  learned = runner.board_aware_training_infos()
  assert (
    learned["board_mount_readiness"]["configured_objective"]
    == checkpoint["infos"]["board_mount_readiness"]["configured_objective"]
  )
  assert learned["board_aware_training_state"]["actor_updates_since_load"] == 0
  if role == "parent":
    assert PROFILE_KEY not in learned
  else:
    assert learned[PROFILE_KEY]["profile_ppo_updates"]["near_goal_80_10_10_v1"] == 500
    assert learned[PROFILE_KEY]["source_last_ppo_profile"] == reset_profile()
  runner.env.unwrapped.common_step_counter += 750
  assert runner.board_aware_training_infos() == learned
  for action in (
    lambda: runner.learn(1),
    lambda: runner.save(str(tmp_path / "forbidden.pt")),
    lambda: runner.record_supervised_initialization({}, 1),
  ):
    with pytest.raises(RuntimeError, match="Frozen"):
      action()
  with pytest.raises(ValueError, match="complete native"):
    runner.load(str(path), {"actor": True})
  assert loads == [None]


@pytest.mark.parametrize("probe", [False, True])
def test_live_profile_and_objective_are_validated_before_any_model(probe, monkeypatch):
  from mjlab.rl.runner import MjlabOnPolicyRunner
  from mjlab.tasks.pupper_skate.mdp.mount_ground_landing import (
    configure_ground_landing_objective,
  )
  from mjlab.tasks.pupper_skate.mdp.mount_readiness import configure_readiness_objective
  from mjlab.tasks.registry import load_env_cfg

  task = cli.STAGES["floor_free"]
  cfg, contract = cli.configure_training_constraints(load_env_cfg(task), task)
  cfg, recipe = (
    configure_readiness_objective(cfg, pose_lambda=2, gamma=0.99)
    if probe
    else configure_ground_landing_objective(cfg, gamma=0.99)
  )
  cfg.events["reset_mount"].params["reset_profile"] = reset_profile()
  agent = asdict(board_aware_rl.board_aware_mount_runner_cfg("floor_free"))
  agent.update(
    mount_training_contract=contract,
    board_mount_readiness_objective=recipe,
    board_mount_reset_profile=reset_profile(),
    board_mount_frozen_probe=probe,
    readiness_checkpoint_sha256=PROFILE_ANCESTRY["checkpoint_sha256"],
  )

  class NoModel(RuntimeError):
    pass

  def stop(*args, **kwargs):
    raise NoModel

  monkeypatch.setattr(MjlabOnPolicyRunner, "__init__", stop)
  monkeypatch.setattr(board_aware_rl, "board_aware_checkpoint_contract", lambda raw: {})
  env = SimpleNamespace(unwrapped=SimpleNamespace(cfg=cfg))
  with pytest.raises(NoModel):
    board_aware_rl.BoardAwareMountOnPolicyRunner(env, agent)
  cfg.events["reset_mount"].params.pop("reset_profile")
  with pytest.raises(ValueError):
    board_aware_rl.BoardAwareMountOnPolicyRunner(env, agent)


def test_profile_cli_is_explicit_and_does_not_change_generic_defaults(tmp_path):
  path = tmp_path / "sentinel.pt"
  path.write_bytes(b"plain sentinel")
  sha = hashlib.sha256(path.read_bytes()).hexdigest()
  base = [
    "--stage=floor_free",
    "--output-dir",
    str(tmp_path / "out"),
    "--checkpoint",
    str(path),
  ]
  assert cli.parse_args(base).reset_profile is None
  flags = base + [
    "--checkpoint-sha256",
    sha,
    "--readiness-objective",
    "--readiness-pose-lambda=2",
    "--ground-landing-objective",
    "--reset-profile=near_goal_80_10_10_v1",
    "--allow-reset-profile-migration",
  ]
  assert cli.parse_args(flags).reset_profile == "near_goal_80_10_10_v1"
  for extra in (
    ["--easier-start-fraction=.2"],
    ["--stage=settle_fixed"],
    ["--action-std=.1"],
  ):
    with pytest.raises(SystemExit):
      cli.parse_args(flags + extra)
  with pytest.raises(SystemExit):
    cli.parse_args(base + ["--allow-reset-profile-migration"])


def test_standalone_export_retains_profile_without_configuring_evaluation(
  tmp_path, monkeypatch
):
  checkpoint = native_fixture("candidate")
  path = tmp_path / "export-sentinel.pt"
  path.write_bytes(b"synthetic metadata; torch.load is replaced")
  runner = _bare_runner()
  untouched_cfg = runner.env.unwrapped.cfg = object()
  calls = []
  monkeypatch.setattr(torch, "load", lambda *args, **kwargs: deepcopy(checkpoint))
  monkeypatch.setattr(
    MountOnPolicyRunner,
    "load",
    lambda self, path, cfg, *args: calls.append(cfg) or deepcopy(checkpoint["infos"]),
  )
  runner.load(str(path), {"actor": True})
  policy = {"contract_version": 4, "mount_skill": {}}
  runner.stamp_board_aware_policy(policy)
  assert calls == [{"actor": True}]
  assert runner.env.unwrapped.cfg is untouched_cfg
  assert runner._board_reset_profile.configured is None
  assert policy[PROFILE_KEY]["configured_profile"] == reset_profile()
  assert policy[PROFILE_KEY]["actor_updates_since_load"] == 0
  assert policy[PROFILE_KEY]["profile_ppo_updates"]["near_goal_80_10_10_v1"] == 500
  assert policy[PROFILE_KEY]["source_last_ppo_profile"] == reset_profile()


def test_native_sidecar_carries_exact_profile_and_legacy_shape_stays_unchanged():
  from mjlab.tasks.pupper_skate.board_ground_native_proof import native_state_proof

  checkpoint = native_fixture("candidate")
  info = checkpoint["infos"]
  kwargs = dict(
    training_state=info["board_aware_training_state"],
    readiness_state=info["board_mount_readiness"],
    optimizer_state=checkpoint["optimizer_state_dict"],
    common_step_counter=80000,
    native_iteration=2492,
    checkpoint_sha256="b" * 64,
  )
  assert "reset_profile_state" not in native_state_proof(**kwargs)
  proof = native_state_proof(**kwargs, reset_profile_state=info[PROFILE_KEY])
  assert proof["reset_profile_state"] == info[PROFILE_KEY]
  corrupted = deepcopy(info[PROFILE_KEY])
  corrupted["profile_ppo_updates"]["near_goal_80_10_10_v1"] = 499
  with pytest.raises(ValueError):
    native_state_proof(**kwargs, reset_profile_state=corrupted)
