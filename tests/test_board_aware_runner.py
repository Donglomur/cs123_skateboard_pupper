"""Board-aware native runner contracts without physics or optimizer steps."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch
from packaging.version import parse
from rsl_rl.models import MLPModel
from rsl_rl.modules import EmpiricalNormalization
from tensordict import TensorDict

from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import (
  DEFAULT_POSE,
  JOINT_NAMES,
  SKATE_SPLIT_POSE,
)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.pupper.rl import PupperOnPolicyRunner
from mjlab.tasks.pupper_skate import board_aware_rl as board_rl
from mjlab.tasks.pupper_skate.mdp import mount
from mjlab.tasks.pupper_skate.mdp.mount_board_aware import (
  BoardAwareMountAction,
  BoardAwareMountActionCfg,
  mount_board_aware_actor_obs,
)
from mjlab.tasks.pupper_skate.mdp.mount_curriculum import BOARD_MOUNT_STAGES
from mjlab.tasks.pupper_skate.pupper_skate_mount_board_env_cfg import (
  pupper_skate_mount_board_env_cfg,
)
from mjlab.tasks.pupper_skate.rl import MountOnPolicyRunner

STAGES = tuple(stage.name for stage in BOARD_MOUNT_STAGES)


class _NoPhysicsEnv:
  def __init__(self, stage: str):
    self.num_envs = 3
    self.device = "cpu"
    self.step_dt = 0.02
    self.max_episode_length = 750
    self.common_step_counter = 19
    self.episode_length_buf = torch.tensor([0, 5, 11])
    self.cfg = pupper_skate_mount_board_env_cfg(stage=stage)
    self.reset_calls = 0
    self.step_calls = 0
    self.compute_calls = 0
    action = BoardAwareMountAction.__new__(BoardAwareMountAction)
    action.cfg = cast(BoardAwareMountActionCfg, self.cfg.actions["joint_pos"])
    action._target_names = list(JOINT_NAMES)
    action._target_ids = torch.arange(12)
    action._action_dim = 12
    action._scale = 0.75
    action._offset = torch.tensor(DEFAULT_POSE).expand(self.num_envs, -1).clone()
    self.action = action
    self.action_manager = SimpleNamespace(
      active_terms=["joint_pos"], total_action_dim=12, get_term=lambda _: action
    )
    self.obs_buf = {
      "actor": torch.linspace(-1, 1, self.num_envs * 268).reshape(self.num_envs, 268),
      "critic": torch.linspace(-2, 2, self.num_envs * 113).reshape(self.num_envs, 113),
    }
    observation = deepcopy(self.cfg.observations["actor"].terms["policy"])
    observation.history_length = 4
    observation.flatten_history_dim = True
    self.observation_manager = SimpleNamespace(
      compute=self.compute,
      get_term_cfg=lambda *_: observation,
      active_terms={"actor": ["policy"]},
      group_obs_concatenate={"actor": True},
      group_obs_dim={"actor": (268,)},
    )
    self.scene = {
      "robot": SimpleNamespace(
        joint_names=list(JOINT_NAMES),
        indexing=SimpleNamespace(ctrl_ids=torch.arange(12)),
        data=SimpleNamespace(
          default_joint_pos=action._offset.clone(),
          joint_pos_limits=torch.tensor([-2.0, 2.0])
          .expand(self.num_envs, 12, 2)
          .clone(),
        ),
      ),
      "board": SimpleNamespace(is_fixed_base=stage != "floor_free"),
    }
    # Export reads the plant configuration, not a simulated trajectory.
    gain, bias = np.zeros((12, 10)), np.zeros((12, 10))
    gain[:, 0], bias[:, 2] = 5.5, -0.25
    self.sim = SimpleNamespace(
      mj_model=SimpleNamespace(actuator_gainprm=gain, actuator_biasprm=bias)
    )

  @property
  def unwrapped(self) -> _NoPhysicsEnv:
    return self

  def compute(self):
    self.compute_calls += 1
    return self.obs_buf

  def reset(self):
    self.reset_calls += 1
    return self.obs_buf, {}

  def step(self, _actions):
    self.step_calls += 1
    raise AssertionError("Runner contract checks must not step physics")


def _runner(
  stage: str = "settle_fixed",
  *,
  seed: int = 7,
  configured: bool = False,
  **overrides: Any,
) -> board_rl.BoardAwareMountOnPolicyRunner:
  raw = _NoPhysicsEnv(stage)
  cfg = board_rl.board_aware_mount_runner_cfg(stage)
  cfg.actor.hidden_dims = (32, 24)
  cfg.critic.hidden_dims = (24, 16)
  cfg.num_steps_per_env = 2
  cfg.logger, cfg.upload_model = "tensorboard", False
  if configured:
    goal = raw.cfg.terminations.pop("mount_success")
    raw.cfg.terminations["mount_joint_limit_violation"] = TerminationTermCfg(
      func=mount.mount_joint_limit_violation
    )
    raw.cfg.terminations["mount_success"] = goal
    task = {
      "settle_fixed": "Mjlab-SkateSplit-MountBoardSettle-Pupper-v3",
      "one_foot_fixed": "Mjlab-SkateSplit-MountBoardOneFoot-Pupper-v3",
      "floor_fixed": "Mjlab-SkateSplit-MountBoardFixed-Pupper-v3",
      "floor_free": "Mjlab-SkateSplit-MountBoard-Pupper-v3",
    }[stage]
    cfg.mount_training_contract = mount.mount_training_contract_metadata(task, -10.0)
  config = asdict(cfg)
  config.update(overrides)
  wrapped = RslRlVecEnvWrapper(cast(ManagerBasedRlEnv, raw))
  with torch.random.fork_rng():
    torch.manual_seed(seed)
    runner = board_rl.BoardAwareMountOnPolicyRunner(wrapped, config, device="cpu")
  assert raw.reset_calls == 1 and raw.step_calls == 0
  return runner


def _raw(runner: board_rl.BoardAwareMountOnPolicyRunner) -> _NoPhysicsEnv:
  return cast(_NoPhysicsEnv, runner.env.unwrapped)


def _state(module: torch.nn.Module) -> dict[str, torch.Tensor]:
  return {name: value.detach().clone() for name, value in module.state_dict().items()}


def _equal(actual: Any, expected: Any) -> None:
  if isinstance(actual, torch.Tensor):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
  elif isinstance(actual, dict):
    assert actual.keys() == expected.keys()
    for key in actual:
      _equal(actual[key], expected[key])
  elif isinstance(actual, (tuple, list)):
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected, strict=True):
      _equal(a, b)
  else:
    assert actual == expected


def _save(runner, path: Path, monkeypatch, infos=None):
  # Keep native actor/critic/optimizer/checkpoint serialization; the export
  # method is exercised separately with a controlled cached-observation fixture.
  with monkeypatch.context() as context:
    context.setattr(runner, "_try_export", lambda: None)
    runner.save(str(path), infos)
  return torch.load(path, map_location="cpu", weights_only=False)


def _observations() -> TensorDict:
  generator = torch.Generator().manual_seed(81)
  return TensorDict({"actor": torch.randn(17, 268, generator=generator) * 6 + 2})


def _nonconstant_actor(actor: MLPModel) -> None:
  head = actor.mlp[-1]
  assert isinstance(head, torch.nn.Linear) and head.bias is not None
  normalizer = actor.obs_normalizer
  assert isinstance(normalizer, (EmpiricalNormalization, torch.nn.Identity))
  with torch.no_grad():
    head.weight.copy_(
      torch.linspace(-0.07, 0.11, head.weight.numel()).reshape_as(head.weight)
    )
    head.bias.copy_(torch.linspace(-0.2, 0.3, 12))
    if isinstance(normalizer, EmpiricalNormalization):
      normalizer.get_buffer("_mean").fill_(0.17)
      normalizer.get_buffer("_std").fill_(1.37)
      normalizer.get_buffer("_var").fill_(1.37**2)
      normalizer.get_buffer("count").fill_(29)


def _sha(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("stage", STAGES)
def test_factory_keeps_the_registered_board_aware_training_recipe(stage: str):
  cfg = board_rl.board_aware_mount_runner_cfg(stage)
  assert isinstance(cfg, board_rl.BoardAwareMountRunnerCfg)
  for model in (cfg.actor, cfg.critic):
    assert model.hidden_dims == (512, 256, 128)
    assert model.activation == "elu"
  assert cfg.actor.obs_normalization is False
  assert cfg.critic.obs_normalization is True
  assert cfg.actor.distribution_cfg is not None
  assert cfg.actor.distribution_cfg["init_std"] == 0.1
  assert cfg.num_steps_per_env == 32
  assert cfg.algorithm.gamma == 0.99 and cfg.algorithm.lam == 0.95
  assert cfg.algorithm.learning_rate == 3e-4
  assert cfg.algorithm.entropy_coef == 0.005
  assert cfg.algorithm.num_learning_epochs == 5
  assert cfg.algorithm.num_mini_batches == 4
  assert cfg.initialize_zero_residual is False


@pytest.mark.parametrize("stage", STAGES)
def test_fresh_mean_is_split_target_on_arbitrary_board_histories(stage: str):
  runner = _runner(stage)
  actor = runner.alg.actor
  head = actor.mlp[-1]
  assert isinstance(head, torch.nn.Linear) and head.bias is not None
  assert isinstance(actor.obs_normalizer, torch.nn.Identity)
  assert isinstance(runner.alg.critic.obs_normalizer, EmpiricalNormalization)
  expected = (torch.tensor(SKATE_SPLIT_POSE) - torch.tensor(DEFAULT_POSE)) / 0.75
  assert torch.count_nonzero(head.weight) == 0
  torch.testing.assert_close(head.bias, expected, rtol=0, atol=0)
  observations = _observations()
  assert actor.obs_normalizer(observations["actor"]) is observations["actor"]
  with torch.no_grad():
    output = actor(observations)
  torch.testing.assert_close(output, expected.expand(17, -1), rtol=0, atol=0)
  assert torch.count_nonzero(output) > 0
  assert _raw(runner).observation_manager.get_term_cfg("actor", "policy").func is (
    mount_board_aware_actor_obs
  )


def test_split_initialization_preserves_hidden_normalizer_variance_and_critic(
  monkeypatch,
):
  original_init = MountOnPolicyRunner.__init__
  before: dict[str, Any] = {}

  def capture_initial_state(self, *args, **kwargs):
    original_init(self, *args, **kwargs)
    before["actor"] = _state(self.alg.actor)
    before["critic"] = _state(self.alg.critic)
    before["parameters"] = {
      name: id(p) for name, p in self.alg.actor.named_parameters()
    }
    before["optimizer_parameters"] = [
      id(p) for group in self.alg.optimizer.param_groups for p in group["params"]
    ]

  monkeypatch.setattr(MountOnPolicyRunner, "__init__", capture_initial_state)
  runner = _runner()
  head = runner.alg.actor.mlp[-1]
  head_names = {
    name
    for name, p in runner.alg.actor.named_parameters()
    if any(p is candidate for candidate in head.parameters())
  }
  after = _state(runner.alg.actor)
  for name, value in before["actor"].items():
    if name not in head_names:
      _equal(after[name], value)
  assert any(not torch.equal(after[name], before["actor"][name]) for name in head_names)
  _equal(_state(runner.alg.critic), before["critic"])
  assert {name: id(p) for name, p in runner.alg.actor.named_parameters()} == before[
    "parameters"
  ]
  assert [
    id(p) for group in runner.alg.optimizer.param_groups for p in group["params"]
  ] == (before["optimizer_parameters"])


@pytest.mark.parametrize(
  "source_stage,target_stage", zip(STAGES, STAGES[1:] + STAGES[:1], strict=True)
)
def test_native_checkpoint_carries_learned_mean_between_curriculum_stages(
  source_stage: str, target_stage: str, tmp_path: Path, monkeypatch
):
  source = _runner(source_stage)
  _nonconstant_actor(source.alg.actor)
  source._board_actor_updates = 7
  source.current_learning_iteration = 37
  _raw(source).common_step_counter = 9001
  path = tmp_path / "learned.pt"
  checkpoint = _save(source, path, monkeypatch)
  observations = _observations()
  with torch.no_grad():
    expected = source.alg.actor(observations)
  target = _runner(target_stage, seed=19)
  target.load(str(path), map_location="cpu")
  _equal(_state(target.alg.actor), checkpoint["actor_state_dict"])
  _equal(_state(target.alg.critic), checkpoint["critic_state_dict"])
  _equal(target.alg.optimizer.state_dict(), checkpoint["optimizer_state_dict"])
  with torch.no_grad():
    torch.testing.assert_close(target.alg.actor(observations), expected, rtol=0, atol=0)
  assert target.current_learning_iteration == 37
  assert _raw(target).common_step_counter == 9001 and _raw(target).step_calls == 0
  loaded_head = target.alg.actor.mlp[-1]
  assert isinstance(loaded_head, torch.nn.Linear)
  assert torch.count_nonzero(loaded_head.weight) > 0
  transferred = _save(target, tmp_path / "transferred.pt", monkeypatch)
  state = transferred["infos"]["board_aware_training_state"]
  assert state["curriculum_stage"] == target_stage
  assert state["source_checkpoint_stage"] == source_stage
  assert state["source_checkpoint_sha256"] == _sha(path)
  assert state["actor_updates_completed"] == 7
  assert state["actor_updates_since_load"] == 0
  assert state["policy_stage"] == source_stage
  assert state["status"] == "ppo_candidate_unaudited"
  assert state["hardware_qualified"] is False
  _equal(
    transferred["infos"]["board_aware_mount_contract"],
    checkpoint["infos"]["board_aware_mount_contract"],
  )


def test_archive_retains_byte_identical_native_checkpoints_and_reload(
  tmp_path, monkeypatch
):
  archive = tmp_path / "archive"
  runner = _runner(checkpoint_archive_dir=str(archive))
  first = tmp_path / "model_0.pt"
  second = tmp_path / "model_4.pt"
  _save(runner, first, monkeypatch)
  first_hash = _sha(first)
  _nonconstant_actor(runner.alg.actor)
  runner.current_learning_iteration = 4
  _raw(runner).common_step_counter = 567
  checkpoint = _save(runner, second, monkeypatch)
  assert {path.name for path in archive.iterdir()} == {first.name, second.name}
  assert _sha(archive / first.name) == first_hash
  assert _sha(archive / second.name) == _sha(second)
  # Native reload checks archived bytes are a full checkpoint, not actor-only export.
  restored = _runner("floor_free")
  restored.load(str(archive / second.name), map_location="cpu")
  _equal(_state(restored.alg.actor), checkpoint["actor_state_dict"])
  _equal(_state(restored.alg.critic), checkpoint["critic_state_dict"])
  _equal(restored.alg.optimizer.state_dict(), checkpoint["optimizer_state_dict"])
  assert restored.current_learning_iteration == 4
  assert _raw(restored).common_step_counter == 567


@pytest.mark.parametrize(
  "legacy_infos",
  (
    {},
    {"imitation_diagnostic": True},
    {"mount_reference_contract": {"contract_version": 3}},
  ),
)
def test_missing_or_legacy_binding_is_rejected_before_any_native_state_mutation(
  legacy_infos, tmp_path, monkeypatch
):
  source = _runner()
  _nonconstant_actor(source.alg.actor)
  source.current_learning_iteration = 999
  path = tmp_path / "legacy.pt"
  checkpoint = _save(source, path, monkeypatch)
  # Keep valid same-shape tensors: absence of semantic binding must itself reject.
  checkpoint["infos"] = {**legacy_infos, "env_state": {"common_step_counter": 999}}
  torch.save(checkpoint, path)
  target = _runner(seed=31)
  actor = _state(target.alg.actor)
  critic = _state(target.alg.critic)
  optimizer = deepcopy(target.alg.optimizer.state_dict())
  iteration, counter = (
    target.current_learning_iteration,
    _raw(target).common_step_counter,
  )
  with pytest.raises(ValueError):
    target.load(str(path), map_location="cpu")
  _equal(_state(target.alg.actor), actor)
  _equal(_state(target.alg.critic), critic)
  _equal(target.alg.optimizer.state_dict(), optimizer)
  assert target.current_learning_iteration == iteration
  assert _raw(target).common_step_counter == counter and _raw(target).step_calls == 0


def test_board_aware_learning_keeps_full_episode_age(monkeypatch):
  runner = _runner()
  calls = []

  def parent_learn(self, count, init_at_random_ep_len=False):
    calls.append((self, count, init_at_random_ep_len))

  monkeypatch.setattr(PupperOnPolicyRunner, "learn", parent_learn)
  runner.learn(3, init_at_random_ep_len=True)
  assert calls == [(runner, 3, False)]
  assert _raw(runner).episode_length_buf.tolist() == [0, 5, 11]
  assert _raw(runner).step_calls == 0


def test_actor_only_load_is_inference_only_and_cannot_enter_training(
  tmp_path, monkeypatch
):
  source = _runner()
  _nonconstant_actor(source.alg.actor)
  path = tmp_path / "full.pt"
  _save(source, path, monkeypatch)
  target = _runner()
  target.load(
    str(path),
    load_cfg={"actor": True, "critic": False, "optimizer": False, "iteration": False},
    map_location="cpu",
  )
  _equal(_state(target.alg.actor), _state(source.alg.actor))
  calls = []
  monkeypatch.setattr(PupperOnPolicyRunner, "learn", lambda *_: calls.append(True))
  with pytest.raises(RuntimeError):
    target.learn(1)
  assert not calls and _raw(target).step_calls == 0


@pytest.mark.parametrize(
  "section,path,value",
  [
    ("board_aware_mount_contract", ("schema_version",), True),
    ("board_aware_mount_contract", ("contract_version",), 4.0),
    ("board_aware_mount_contract", ("mount_skill_schema_version",), 2),
    ("board_aware_mount_contract", ("task_family",), "legacy_mount"),
    ("board_aware_mount_contract", ("action_provider",), "other.Action"),
    ("board_aware_mount_contract", ("observation_provider",), "other.observation"),
    (
      "board_aware_mount_contract",
      ("observation_action_metadata", "frame_order"),
      "newest_first",
    ),
    (
      "board_aware_mount_contract",
      ("observation_action_metadata", "action_scale"),
      0.8,
    ),
    ("board_aware_mount_contract", ("default_joint_pos", 0), 0.99),
    ("board_aware_mount_contract", ("joint_pos_limits", 0, 0), -1.99),
    ("board_aware_mount_contract", ("unexpected",), None),
    ("board_aware_training_state", ("schema_version",), 1.0),
    ("board_aware_training_state", ("curriculum_stage",), "unknown"),
    ("board_aware_training_state", ("actor_updates_completed",), True),
    ("board_aware_training_state", ("actor_updates_completed",), -1),
    ("board_aware_training_state", ("scheduler_learning_rate",), float("nan")),
    ("board_aware_training_state", ("scheduler_learning_rate",), 0),
    ("board_aware_training_state", ("scheduler_learning_rate",), True),
    ("board_aware_training_state", ("status",), "qualified"),
    ("board_aware_training_state", ("hardware_qualified",), True),
    ("board_aware_training_state", ("policy_stage",), "unknown"),
    ("board_aware_training_state", ("actor_updates_since_load",), True),
    ("board_aware_training_state", ("actor_updates_since_load",), -1),
    ("board_aware_training_state", ("actor_updates_since_load",), 1),
    ("board_aware_training_state", ("source_checkpoint_stage",), "unknown"),
    ("board_aware_training_state", ("source_checkpoint_sha256",), "not-a-sha"),
    ("board_aware_training_state", ("unexpected",), None),
  ],
)
def test_corrupt_binding_or_native_progress_rejects_before_load(
  section, path, value, tmp_path, monkeypatch
):
  source = _runner()
  checkpoint_path = tmp_path / "corrupt.pt"
  checkpoint = _save(source, checkpoint_path, monkeypatch)
  parent = checkpoint["infos"][section]
  for key in path[:-1]:
    parent = parent[key]
  parent[path[-1]] = value
  torch.save(checkpoint, checkpoint_path)
  target = _runner(seed=37)
  actor, critic = _state(target.alg.actor), _state(target.alg.critic)
  optimizer = deepcopy(target.alg.optimizer.state_dict())
  state = target.board_aware_training_infos()
  with pytest.raises(ValueError):
    target.load(str(checkpoint_path), map_location="cpu")
  _equal(_state(target.alg.actor), actor)
  _equal(_state(target.alg.critic), critic)
  _equal(target.alg.optimizer.state_dict(), optimizer)
  assert target.board_aware_training_infos() == state
  assert _raw(target).common_step_counter == 19 and _raw(target).step_calls == 0


def test_update_counts_only_successful_returns_and_restores_wrapped_method(monkeypatch):
  runner = _runner()
  runner.current_learning_iteration = 800
  runner._board_actor_updates = 4
  calls = []

  def update():
    calls.append(True)
    if len(calls) == 2:
      raise RuntimeError("synthetic update interruption")
    return {"value": 0.0}

  def parent_learn(self, count, init_at_random_ep_len=False):
    assert not init_at_random_ep_len
    for _ in range(count):
      self.alg.update()

  monkeypatch.setattr(runner.alg, "update", update)
  monkeypatch.setattr(PupperOnPolicyRunner, "learn", parent_learn)
  with pytest.raises(RuntimeError, match="update interruption"):
    runner.learn(3, init_at_random_ep_len=True)
  assert runner._board_actor_updates == 5
  assert runner._board_updates_since_load == 1
  assert runner.current_learning_iteration == 800
  assert runner.alg.update is update and _raw(runner).step_calls == 0


@pytest.mark.parametrize("override", (None, 0.0009))
def test_adaptive_lr_resume_restores_scheduler_and_optimizer_before_next_update(
  override, tmp_path, monkeypatch
):
  source = _runner()
  source.alg.learning_rate = 0.00015
  source.alg.optimizer.param_groups[0]["lr"] = 0.00015
  source._board_actor_updates = 7
  source.current_learning_iteration = 6
  path = tmp_path / "adaptive.pt"
  _save(source, path, monkeypatch)
  target = _runner(learning_rate_override=override)
  target.load(str(path), map_location="cpu")
  rate = 0.00015 if override is None else override
  assert target.alg.learning_rate == pytest.approx(rate)
  assert target.alg.optimizer.param_groups[0]["lr"] == pytest.approx(rate)
  alg = target.alg
  observations = target.env.get_observations()
  with torch.no_grad():
    actions = alg.actor(observations, stochastic_output=True)
    log_prob = alg.actor.get_output_log_prob(actions)
    mean, std = (
      value.detach().clone() for value in alg.actor.output_distribution_params
    )
    values = alg.critic(observations)
  batch = SimpleNamespace(
    observations=observations,
    actions=actions,
    masks=None,
    hidden_states=(None, None),
    old_actions_log_prob=log_prob[:, None],
    old_distribution_params=(mean + std, std),
    values=values,
    returns=values + 0.1,
    advantages=torch.ones(3, 1),
  )
  alg.num_learning_epochs = alg.num_mini_batches = 1
  alg.schedule, alg.desired_kl = "adaptive", 0.01
  monkeypatch.setattr(alg.storage, "mini_batch_generator", lambda *_: iter([batch]))
  applied_rates = []
  monkeypatch.setattr(
    alg.optimizer, "step", lambda: applied_rates.append(alg.learning_rate)
  )

  def parent_learn(self, count, init_at_random_ep_len=False):
    assert count == 1 and not init_at_random_ep_len
    self.alg.update()

  monkeypatch.setattr(PupperOnPolicyRunner, "learn", parent_learn)
  actor, critic = _state(alg.actor), _state(alg.critic)
  target.learn(1, init_at_random_ep_len=True)
  assert applied_rates == pytest.approx([rate / 1.5])
  assert alg.learning_rate == pytest.approx(rate / 1.5)
  assert alg.optimizer.param_groups[0]["lr"] == pytest.approx(rate / 1.5)
  assert target._board_actor_updates == 8 and target.current_learning_iteration == 6
  _equal(_state(alg.actor), actor)
  _equal(_state(alg.critic), critic)
  assert _raw(target).step_calls == 0


@pytest.mark.parametrize("allow_tf32", (False, True))
@pytest.mark.parametrize("bad_parity", (False, True))
def test_periodic_export_uses_only_cached_history_and_restores_modes_backends(
  allow_tf32, bad_parity, tmp_path, monkeypatch
):
  runner = _runner()
  _nonconstant_actor(runner.alg.actor)
  runner._board_actor_updates = 2
  raw = _raw(runner)
  runner.alg.actor.train()
  runner.alg.actor.mlp[0].eval()
  runner.alg.critic.eval()
  modes = [
    (module, module.training)
    for model in (runner.alg.actor, runner.alg.critic)
    for module in model.modules()
  ]
  actor, critic = _state(runner.alg.actor), _state(runner.alg.critic)
  cached = raw.obs_buf["actor"].clone()
  computes = raw.compute_calls

  def forbidden_compute(*_args, **_kwargs):
    raise AssertionError("Export must not recompute actor history")

  monkeypatch.setattr(raw.observation_manager, "compute", forbidden_compute)
  modern = parse(torch.__version__.split("+")[0]) >= parse("2.9.0")
  precision_key = "fp32_precision" if modern else "allow_tf32"
  precision = ("tf32" if allow_tf32 else "ieee") if modern else allow_tf32
  monkeypatch.setattr(torch.backends.cuda.matmul, precision_key, precision)
  monkeypatch.setattr(torch.backends.cudnn, precision_key, precision)
  monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)
  monkeypatch.setattr(torch.backends.cudnn, "deterministic", True)
  original_forward = board_rl.json_forward
  observed = []

  def checked_forward(policy, observations):
    np.testing.assert_array_equal(observations, cached.numpy())
    observed.append(observations.copy())
    actual = original_forward(policy, observations)
    return actual + 0.1 if bad_parity else actual

  monkeypatch.setattr(board_rl, "json_forward", checked_forward)
  out = tmp_path / "export"
  if bad_parity:
    with pytest.raises(RuntimeError, match="parity"):
      runner._export_deploy_json(out)
    assert not (out / "policy.json").exists()
  else:
    runner._export_deploy_json(out)
    policy = json.loads((out / "policy.json").read_text())
    assert policy["contract_version"] == 4
    assert policy["board_aware_training_state"]["actor_updates_completed"] == 2
    assert not (out / "policy.json.tmp").exists()
  assert len(observed) == 1 and raw.compute_calls == computes
  _equal(raw.obs_buf["actor"], cached)
  _equal(_state(runner.alg.actor), actor)
  _equal(_state(runner.alg.critic), critic)
  assert all(module.training is training for module, training in modes)
  assert getattr(torch.backends.cuda.matmul, precision_key) == precision
  assert getattr(torch.backends.cudnn, precision_key) == precision
  assert not torch.backends.cudnn.benchmark and torch.backends.cudnn.deterministic


def test_archive_copy_failure_leaves_no_partial_destination_or_temporary(
  tmp_path, monkeypatch
):
  archive = tmp_path / "archive"
  runner = _runner(checkpoint_archive_dir=str(archive))
  first = tmp_path / "model_0.pt"
  _save(runner, first, monkeypatch)
  first_hash = _sha(archive / first.name)

  def partial_copy(_source, destination):
    Path(destination).write_bytes(b"partial")
    raise OSError("synthetic archive copy failure")

  monkeypatch.setattr(board_rl.shutil, "copyfile", partial_copy)
  with pytest.raises(OSError, match="archive copy failure"):
    _save(runner, tmp_path / "model_1.pt", monkeypatch)
  assert {path.name for path in archive.iterdir()} == {first.name}
  assert _sha(archive / first.name) == first_hash


@pytest.mark.parametrize("source_stage", STAGES[:-1])
def test_cross_stage_export_keeps_weight_provenance_until_returned_update(
  source_stage, tmp_path, monkeypatch
):
  source = _runner(source_stage)
  source._board_actor_updates = 3
  _nonconstant_actor(source.alg.actor)
  path = tmp_path / "source.pt"
  _save(source, path, monkeypatch)
  target = _runner("floor_free")
  target.load(str(path), map_location="cpu")
  before = tmp_path / "before_update"
  target._export_deploy_json(before)
  policy = json.loads((before / "policy.json").read_text())
  assert policy["mount_skill"]["stage"] == source_stage
  assert policy["mount_skill"]["fixed_board"] is True
  assert policy["mount_skill"]["full_floor_start"] is (source_stage == "floor_fixed")
  assert policy["board_aware_training_state"]["curriculum_stage"] == "floor_free"
  assert policy["board_aware_training_state"]["policy_stage"] == source_stage

  def parent_learn(self, _count, init_at_random_ep_len=False):
    assert not init_at_random_ep_len
    self.alg.update()

  monkeypatch.setattr(PupperOnPolicyRunner, "learn", parent_learn)
  monkeypatch.setattr(target.alg, "update", lambda: {"value": 0.0})
  target.learn(1)
  after = tmp_path / "after_update"
  target._export_deploy_json(after)
  policy = json.loads((after / "policy.json").read_text())
  assert policy["mount_skill"]["stage"] == "floor_free"
  assert policy["mount_skill"]["fixed_board"] is False
  assert policy["mount_skill"]["full_floor_start"] is True
  assert policy["mount_skill"]["entry"] == "manually_aligned_floor_stand"
  assert policy["board_aware_training_state"]["actor_updates_completed"] == 4
  assert policy["board_aware_training_state"]["actor_updates_since_load"] == 1
  assert policy["mount_skill"]["hardware_qualified"] is False


def test_training_contract_provenance_counts_returned_board_updates_after_load(
  tmp_path, monkeypatch
):
  source = _runner("settle_fixed", configured=True)
  source_path = tmp_path / "source.pt"
  original = _save(source, source_path, monkeypatch)
  target = _runner("floor_free", configured=True)
  target.load(str(source_path), map_location="cpu")

  def parent_learn(self, count, init_at_random_ep_len=False):
    assert not init_at_random_ep_len
    for _ in range(count):
      self.alg.update()

  monkeypatch.setattr(PupperOnPolicyRunner, "learn", parent_learn)
  monkeypatch.setattr(target.alg, "update", lambda: {"value": 0.0})
  target.learn(2)
  saved = _save(target, tmp_path / "current.pt", monkeypatch)
  infos = saved["infos"]
  assert (
    infos["mount_training_contract"]["task_id"]
    == "Mjlab-SkateSplit-MountBoard-Pupper-v3"
  )
  provenance = infos["mount_training_contract_provenance"]
  assert provenance["source_checkpoint_sha256"] == _sha(source_path)
  assert (
    provenance["source_checkpoint_contract"]
    == original["infos"]["mount_training_contract"]
  )
  assert provenance["actor_updates_since_load"] == 2
  assert provenance["critic_warmup_updates_since_load"] == 0
  assert infos["board_aware_training_state"]["actor_updates_completed"] == 2
  assert infos["board_aware_training_state"]["actor_updates_since_load"] == 2


def test_live_board_metadata_is_authoritative_and_independent_of_callers(
  tmp_path, monkeypatch
):
  runner = _runner()
  expected = runner.board_aware_training_infos()
  returned = runner.board_aware_training_infos()
  returned["board_aware_mount_contract"]["observation_action_metadata"][
    "action_scale"
  ] = 99
  returned["board_aware_training_state"]["actor_updates_completed"] = 999
  assert runner.board_aware_training_infos() == expected
  caller = {**returned, "note": ["preserve"]}
  before = deepcopy(caller)
  saved = _save(runner, tmp_path / "authoritative.pt", monkeypatch, caller)
  assert caller == before
  for name, value in expected.items():
    assert saved["infos"][name] == value
  assert saved["infos"]["note"] == ["preserve"]


@pytest.mark.parametrize(
  "overrides",
  (
    {"initialize_board_stance": False},
    {"initialize_split_mean": True},
    {"initialize_zero_residual": True},
    {"reference_critic_warmup_iterations": 1},
    {"checkpoint_archive_dir": ""},
  ),
)
def test_rejects_incompatible_initialization_or_archive_options(overrides):
  with pytest.raises(ValueError):
    _runner(**overrides)
