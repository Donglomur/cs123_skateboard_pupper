"""Real runner contracts without physical rollouts or optimizer steps."""

from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules import EmpiricalNormalization, GaussianDistribution
from tensordict import TensorDict

import mjlab.tasks  # noqa: F401 -- register task configurations, not environments
from mjlab.envs.mdp.actions.actions import JointPositionAction
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.runner import MjlabOnPolicyRunner
from mjlab.tasks.pupper.rl import PupperOnPolicyRunner
from mjlab.tasks.pupper_skate import reference_learning
from mjlab.tasks.pupper_skate import rl as mount_rl
from mjlab.tasks.pupper_skate.mdp.mount_reference import (
  MountReferenceAction,
  load_mount_reference,
  mount_reference_actor_obs,
)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

REFERENCE_TASK = "Mjlab-SkateSplit-MountReference-Pupper-v3"
LEGACY_TASK = "Mjlab-SkateSplit-Mount-Pupper-v3"


class _NoPhysicsEnv:
  """Only the environment interface; step returns a prescribed terminal batch."""

  def __init__(self, *, reference: bool, cfg=None):
    self.num_envs = 3
    self.device = "cpu"
    self.cfg = cfg or SimpleNamespace(is_finite_horizon=reference)
    self.max_episode_length = 750
    self.common_step_counter = 19
    self.episode_length_buf = torch.tensor([0, 5, 11])
    self.reset_calls = 0
    self.step_calls = 0
    # The contract needs concrete action-provider identity and reference
    # metadata, but none of its physical processing methods are exercised.
    cls = MountReferenceAction if reference else JointPositionAction
    self.action_term = cls.__new__(cls)
    self.action_manager = SimpleNamespace(
      active_terms=["joint_pos"],
      total_action_dim=12,
      get_term=lambda name: self.action_term,
    )
    self.obs = {
      "actor": torch.linspace(-1, 1, self.num_envs * 960).reshape(self.num_envs, 960),
      "critic": torch.linspace(-2, 2, self.num_envs * 48).reshape(self.num_envs, 48),
    }
    self.observation_manager = SimpleNamespace(
      compute=lambda: self.obs,
      get_term_cfg=lambda *_: SimpleNamespace(func=mount_reference_actor_obs),
    )

  @property
  def unwrapped(self):
    return self

  def reset(self):
    self.reset_calls += 1
    return self.obs, {}

  def step(self, actions):
    self.step_calls += 1
    assert actions.shape == (self.num_envs, 12)
    terminated = torch.tensor([False, True, False])
    truncated = torch.tensor([True, False, False])
    return (
      self.obs,
      torch.tensor([1.0, 2.0, 3.0]),
      terminated,
      truncated,
      {"sentinel": 7},
    )

  def close(self):
    pass


def _runner(*, reference=True, seed=7, std_type="scalar", **overrides):
  raw = _NoPhysicsEnv(reference=reference)
  wrapped = RslRlVecEnvWrapper(cast(Any, raw))
  cfg = mount_rl.MountRunnerCfg(
    initialize_zero_residual=reference,
    logger="tensorboard",
    upload_model=False,
    num_steps_per_env=2,
  )
  cfg.actor.hidden_dims = (32, 24)
  cfg.critic.hidden_dims = (24, 16)
  cfg.actor.obs_normalization = cfg.critic.obs_normalization = True
  cfg.actor.distribution_cfg = {
    "class_name": "GaussianDistribution",
    "std_type": std_type,
    "init_std": 0.23,
  }
  config = asdict(cfg)
  config.update(overrides)
  with torch.random.fork_rng():
    torch.manual_seed(seed)
    runner = mount_rl.MountOnPolicyRunner(wrapped, config, device="cpu")
  assert raw.reset_calls == 1
  assert raw.step_calls == 0
  return runner


def _raw_env(runner: mount_rl.MountOnPolicyRunner) -> _NoPhysicsEnv:
  return cast(_NoPhysicsEnv, runner.env.unwrapped)


def _normalizer(model: MLPModel) -> EmpiricalNormalization:
  return cast(EmpiricalNormalization, model.obs_normalizer)


def _state(module):
  return {name: value.detach().clone() for name, value in module.state_dict().items()}


def _equal(left, right):
  if isinstance(left, torch.Tensor):
    torch.testing.assert_close(left, right, rtol=0, atol=0)
  elif isinstance(left, dict):
    assert left.keys() == right.keys()
    for key in left:
      _equal(left[key], right[key])
  elif isinstance(left, (list, tuple)):
    assert len(left) == len(right)
    for a, b in zip(left, right, strict=True):
      _equal(a, b)
  else:
    assert left == right


def _arbitrary_observations():
  generator = torch.Generator().manual_seed(81)
  return TensorDict({"actor": torch.randn(17, 960, generator=generator) * 6 + 2})


def _set_nonconstant_mean(actor):
  """Synthetic saved weights/statistics; no optimizer or training update."""
  with torch.no_grad():
    head = actor.mlp[-1]
    head.weight.copy_(
      torch.linspace(-0.07, 0.11, head.weight.numel()).reshape_as(head.weight)
    )
    head.bias.copy_(torch.linspace(-0.2, 0.3, 12))
    actor.obs_normalizer._mean.fill_(0.17)
    actor.obs_normalizer._std.fill_(1.37)
    actor.obs_normalizer._var.fill_(1.37**2)
    actor.obs_normalizer.count.fill_(29)


def _save(runner, path, monkeypatch, infos=None):
  # Preserve the real Mount->Mjlab->PPO checkpoint path, omitting deployment
  # exports that require a physical scene and are covered by exporter tests.
  with monkeypatch.context() as context:
    context.setattr(PupperOnPolicyRunner, "save", MjlabOnPolicyRunner.save)
    runner.save(str(path), infos)
  return torch.load(path, map_location="cpu", weights_only=False)


@pytest.mark.parametrize("std_type", ["scalar", "log"])
def test_zero_mean_preserves_every_non_head_tensor_and_parameter(std_type):
  runner = _runner(std_type=std_type)
  actor, critic = runner.alg.actor, runner.alg.critic
  assert isinstance(actor, MLPModel)
  assert isinstance(actor.obs_normalizer, EmpiricalNormalization)
  assert isinstance(actor.distribution, GaussianDistribution)
  _set_nonconstant_mean(actor)
  observations = _arbitrary_observations()
  assert torch.count_nonzero(actor(observations)) > 0
  before, critic_before = _state(actor), _state(critic)
  ids_before = {name: id(param) for name, param in actor.named_parameters()}
  head_keys = {
    name
    for name, param in actor.named_parameters()
    if param is actor.mlp[-1].weight or param is actor.mlp[-1].bias
  }
  optimizer_before = deepcopy(runner.alg.optimizer.state_dict())

  mount_rl.initialize_zero_residual_mean(actor, runner.env.unwrapped)

  for training in (False, True):
    actor.train(training)
    with torch.no_grad():
      output = actor(observations)
    assert torch.equal(output, torch.zeros(17, 12))
  assert {name: id(param) for name, param in actor.named_parameters()} == ids_before
  for name, value in actor.state_dict().items():
    if name in head_keys:
      assert torch.count_nonzero(value) == 0
    else:
      _equal(value, before[name])
  _equal(_state(critic), critic_before)
  _equal(runner.alg.optimizer.state_dict(), optimizer_before)
  assert _raw_env(runner).step_calls == 0


def test_zero_initialization_rejects_legacy_actor_without_mutation():
  runner = _runner(reference=False)
  actor = runner.alg.actor
  before = _state(actor)
  with pytest.raises(ValueError, match="reference"):
    mount_rl.initialize_zero_residual_mean(actor, runner.env.unwrapped)
  _equal(_state(actor), before)


def test_initialization_flags_are_mutually_exclusive_before_runner_construction(
  monkeypatch,
):
  def unexpected_base(*_args, **_kwargs):
    pytest.fail("Ambiguous initialization must fail before constructing an algorithm")

  monkeypatch.setattr(PupperOnPolicyRunner, "__init__", unexpected_base)
  with pytest.raises(ValueError, match="mutually exclusive"):
    mount_rl.MountOnPolicyRunner(
      cast(Any, None),
      {"initialize_split_mean": True, "initialize_zero_residual": True},
    )


def test_reference_constructor_requires_zero_initialization():
  with pytest.raises(ValueError, match="initialize_zero_residual"):
    _runner(reference=True, initialize_zero_residual=False)


def test_contract_uses_concrete_providers_and_packaged_reference():
  raw = _NoPhysicsEnv(reference=True)
  contract = mount_rl.mount_reference_checkpoint_contract(cast(Any, raw))
  reference = load_mount_reference()
  assert contract == {
    "task_id": REFERENCE_TASK,
    "provider": f"{MountReferenceAction.__module__}.{MountReferenceAction.__qualname__}",
    "observation_provider": f"{mount_reference_actor_obs.__module__}.{mount_reference_actor_obs.__qualname__}",
    "contract_version": 3,
    "reference_version": reference["version"],
    "source_trajectory_sha256": reference["source_trajectory_sha256"],
    "target_table_sha256": reference["target_table_sha256"],
  }
  assert (
    mount_rl.mount_reference_checkpoint_contract(
      cast(Any, _NoPhysicsEnv(reference=False))
    )
    is None
  )


@pytest.mark.parametrize(
  ("key", "replacement"),
  [
    ("task_id", LEGACY_TASK),
    ("provider", "mjlab.envs.mdp.actions.actions.JointPositionAction"),
    ("observation_provider", "mjlab.tasks.pupper.mdp.observations.pupper_actor_obs"),
    ("contract_version", 3.0),
    ("reference_version", 2),
    ("source_trajectory_sha256", "0" * 64),
    ("target_table_sha256", "f" * 64),
    ("unexpected_field", "unrecognized semantics"),
  ],
)
def test_bad_binding_is_rejected_before_any_checkpoint_mutation(
  key, replacement, tmp_path, monkeypatch
):
  source = _runner(seed=11)
  _set_nonconstant_mean(source.alg.actor)
  source.current_learning_iteration = 71
  source.env.unwrapped.common_step_counter = 909
  path = tmp_path / "wrong_reference.pt"
  checkpoint = _save(source, path, monkeypatch)
  checkpoint["infos"]["mount_reference_contract"][key] = replacement
  checkpoint["optimizer_state_dict"]["param_groups"][0]["lr"] = 0.123
  torch.save(checkpoint, path)
  target = _runner(seed=19)
  before = {
    "actor": _state(target.alg.actor),
    "critic": _state(target.alg.critic),
    "optimizer": deepcopy(target.alg.optimizer.state_dict()),
    "iteration": target.current_learning_iteration,
    "common_step_counter": target.env.unwrapped.common_step_counter,
  }

  with pytest.raises(ValueError, match="contract"):
    target.load(str(path), map_location="cpu")

  _equal(_state(target.alg.actor), before["actor"])
  _equal(_state(target.alg.critic), before["critic"])
  _equal(target.alg.optimizer.state_dict(), before["optimizer"])
  assert target.current_learning_iteration == before["iteration"]
  assert target.env.unwrapped.common_step_counter == before["common_step_counter"]
  assert _raw_env(target).step_calls == 0


@pytest.mark.parametrize("actor_only", [False, True])
def test_legacy_bc_cannot_load_as_residual_even_for_actor_only(
  actor_only, tmp_path, monkeypatch
):
  legacy = _runner(reference=False)
  _set_nonconstant_mean(legacy.alg.actor)
  path = tmp_path / "legacy_bc.pt"
  checkpoint = _save(legacy, path, monkeypatch, {"imitation_diagnostic": True})
  assert "mount_reference_contract" not in checkpoint["infos"]
  target = _runner()
  before = _state(target.alg.actor)
  with pytest.raises(ValueError, match="legacy full-action"):
    target.load(str(path), load_cfg={"actor": True} if actor_only else None)
  _equal(_state(target.alg.actor), before)


def test_reference_checkpoint_cannot_load_into_legacy_runner(tmp_path, monkeypatch):
  source, target = _runner(), _runner(reference=False)
  path = tmp_path / "reference.pt"
  _save(source, path, monkeypatch)
  before = _state(target.alg.actor)
  with pytest.raises(ValueError, match="legacy task"):
    target.load(str(path))
  _equal(_state(target.alg.actor), before)


@pytest.mark.parametrize("reference", [False, True])
def test_valid_same_family_load_preserves_saved_nonzero_mean_and_all_states(
  reference, tmp_path, monkeypatch
):
  source = _runner(reference=reference, seed=13)
  _set_nonconstant_mean(source.alg.actor)
  source.current_learning_iteration = 37
  source.env.unwrapped.common_step_counter = 301
  source.alg.optimizer.param_groups[0]["lr"] = 0.00037
  observations = _arbitrary_observations()
  with torch.no_grad():
    expected = source.alg.actor(observations).clone()
  assert not torch.equal(expected[0], expected[1])
  path = tmp_path / "reference.pt"
  caller_infos = {"note": "preserve caller metadata"}
  checkpoint = _save(source, path, monkeypatch, caller_infos)
  assert caller_infos == {"note": "preserve caller metadata"}
  assert (
    checkpoint["infos"].get("mount_reference_contract")
    == source._mount_reference_contract
  )
  target = _runner(reference=reference, seed=97)
  if reference:
    assert torch.count_nonzero(target.alg.actor(observations)) == 0
  else:
    assert "mount_reference_contract" not in checkpoint["infos"]

  infos = target.load(str(path), map_location="cpu")

  with torch.no_grad():
    _equal(target.alg.actor(observations), expected)
  _equal(_state(target.alg.actor), _state(source.alg.actor))
  _equal(_state(target.alg.critic), _state(source.alg.critic))
  _equal(target.alg.optimizer.state_dict(), source.alg.optimizer.state_dict())
  assert target.current_learning_iteration == 37
  assert target.env.unwrapped.common_step_counter == 301
  assert infos["note"] == caller_infos["note"]
  assert _raw_env(target).step_calls == 0


@pytest.mark.parametrize("reference", [False, True])
@pytest.mark.parametrize("requested", [False, True])
def test_learn_only_reference_forces_zero_initial_episode_age(
  reference, requested, monkeypatch
):
  runner = _runner(reference=reference)
  called = []

  def observe_call(self, iterations, init_at_random_ep_len=False):
    called.append((self, iterations, init_at_random_ep_len))

  monkeypatch.setattr(PupperOnPolicyRunner, "learn", observe_call)
  before = runner.env.episode_length_buf.clone()
  runner.learn(11, init_at_random_ep_len=requested)
  assert called == [(runner, 11, False if reference else requested)]
  _equal(runner.env.episode_length_buf, before)
  assert _raw_env(runner).step_calls == 0


@pytest.mark.parametrize("task", [REFERENCE_TASK, LEGACY_TASK])
def test_real_wrapper_marks_only_legacy_timeout_for_bootstrapping(task):
  cfg = load_env_cfg(task, play=False)
  reference = task == REFERENCE_TASK
  assert cfg.is_finite_horizon is reference
  raw = _NoPhysicsEnv(reference=reference, cfg=cfg)
  wrapped = RslRlVecEnvWrapper(cast(Any, raw))

  observations, rewards, done, extras = wrapped.step(torch.zeros(3, 12))

  assert isinstance(observations, TensorDict)
  _equal(rewards, torch.tensor([1.0, 2.0, 3.0]))
  _equal(done, torch.tensor([1, 1, 0]))
  assert extras["sentinel"] == 7
  if reference:
    # RSL-RL adds timeout bootstrap values only when this key is present.
    assert "time_outs" not in extras
  else:
    _equal(extras["time_outs"], torch.tensor([True, False, False]))
  assert raw.reset_calls == raw.step_calls == 1


def test_registered_reference_and_legacy_initialization_defaults_are_separate():
  reference = load_rl_cfg(REFERENCE_TASK)
  legacy = load_rl_cfg(LEGACY_TASK)
  assert isinstance(reference, mount_rl.MountRunnerCfg)
  assert isinstance(legacy, mount_rl.MountRunnerCfg)
  assert load_runner_cls(REFERENCE_TASK) is mount_rl.MountOnPolicyRunner
  assert reference.initialize_zero_residual is True
  assert reference.initialize_split_mean is False
  assert legacy.initialize_zero_residual is False
  assert legacy.initialize_split_mean is False


def _warmup_stub(monkeypatch, *, fail_at=None):
  calls = []

  def warmup(
    runner, iterations, *, freeze_normalizers, completed_iterations, on_iteration
  ):
    calls.append((iterations, completed_iterations, freeze_normalizers))
    for completed in range(
      completed_iterations + 1, completed_iterations + iterations + 1
    ):
      report = {
        "status": "running",
        "completed_iterations": completed,
        "normalizers_frozen": False,
      }
      on_iteration(report)
      if completed == fail_at:
        raise reference_learning.ReferenceWarmupError(
          "synthetic warmup failure", report
        )
    for model in (runner.alg.actor, runner.alg.critic):
      if freeze_normalizers:
        model.obs_normalizer.until = 0
    return {
      "status": "completed",
      "completed_iterations": completed_iterations + iterations,
      "normalizers_frozen": freeze_normalizers,
    }

  monkeypatch.setattr(reference_learning, "run_reference_critic_warmup", warmup)
  return calls


def _parent_learning_stub(monkeypatch, *, update=False):
  calls = []

  def learn(runner, iterations, init_at_random_ep_len=False):
    calls.append((iterations, init_at_random_ep_len))
    if update:
      for _ in range(iterations):
        runner.alg.update()

  monkeypatch.setattr(PupperOnPolicyRunner, "learn", learn)
  return calls


def _set_warmup_progress(runner, *, requested=32, completed=7, freeze=True):
  runner._reference_warmup.update(
    requested_iterations=requested,
    completed_iterations=completed,
    complete=completed == requested,
    normalizers_frozen=freeze and completed == requested,
    freeze_normalizers_after_warmup=freeze,
  )


@pytest.mark.parametrize("reference", [False, True])
def test_default_and_legacy_learning_never_call_critic_warmup(reference, monkeypatch):
  runner = _runner(reference=reference)

  def forbidden(*_args, **_kwargs):
    pytest.fail("Default or legacy runner invoked critic warmup")

  monkeypatch.setattr(reference_learning, "run_reference_critic_warmup", forbidden)
  calls = _parent_learning_stub(monkeypatch)
  runner.learn(3, init_at_random_ep_len=True)
  assert calls == [(3, not reference)]
  assert _raw_env(runner).step_calls == 0


def test_completed_warmup_checkpoint_skips_helper_and_restores_both_freezes(
  tmp_path, monkeypatch
):
  source = _runner(reference_critic_warmup_iterations=32)
  source.logger.log_dir = str(tmp_path)
  source.cfg["save_interval"] = 8
  with torch.no_grad():
    for index, model in enumerate((source.alg.actor, source.alg.critic)):
      normalizer = _normalizer(model)
      normalizer.get_buffer("_mean").fill_(0.2 + index)
      normalizer.get_buffer("_std").fill_(1.3 + index)
      normalizer.get_buffer("_var").fill_((1.3 + index) ** 2)
      normalizer.get_buffer("count").fill_(64)
  monkeypatch.setattr(PupperOnPolicyRunner, "save", MjlabOnPolicyRunner.save)
  warmup_calls = _warmup_stub(monkeypatch)
  parent_calls = _parent_learning_stub(monkeypatch)
  source.learn(0)
  assert warmup_calls == [(32, 0, True)]
  boundary = tmp_path / "reference_warmup_complete.pt"
  assert boundary.exists()
  assert (tmp_path / "reference_warmup_8.pt").exists()
  assert not (tmp_path / "reference_warmup_32.pt").exists()
  assert not list(tmp_path.glob("model_*.pt"))
  checkpoint = torch.load(boundary, weights_only=False)
  assert checkpoint["infos"]["reference_training_state"]["phase"] == "critic_calibrated"
  assert checkpoint["infos"]["reference_training_state"]["actor_updates_completed"] == 0
  restored = _runner(reference_critic_warmup_iterations=32)
  assert restored.alg.actor.obs_normalizer.until is None
  assert restored.alg.critic.obs_normalizer.until is None
  restored.load(str(boundary), map_location="cpu")
  for model in (restored.alg.actor, restored.alg.critic):
    assert model.obs_normalizer.until == 0
    _equal(
      _state(model.obs_normalizer),
      _state(
        source.alg.actor.obs_normalizer
        if model is restored.alg.actor
        else source.alg.critic.obs_normalizer
      ),
    )
  restored.alg.train_mode()
  restored.learn(0)
  assert warmup_calls == [(32, 0, True)]
  assert parent_calls == [(0, False), (0, False)]
  assert _raw_env(restored).step_calls == 0


@pytest.mark.parametrize("freeze", [False, True])
def test_partial_warmup_resumes_exact_remaining_count_and_saved_plan(
  freeze, tmp_path, monkeypatch
):
  source = _runner(reference_critic_warmup_iterations=32)
  _set_warmup_progress(source, freeze=freeze)
  path = tmp_path / "partial.pt"
  _save(source, path, monkeypatch)
  target = _runner(
    reference_critic_warmup_iterations=32,
    reference_freeze_normalizers_after_warmup=not freeze,
  )
  target.load(str(path), map_location="cpu")
  calls = _warmup_stub(monkeypatch)
  _parent_learning_stub(monkeypatch)
  target.learn(0)
  assert calls == [(25, 7, freeze)]
  assert target._reference_warmup["completed_iterations"] == 32
  assert target._reference_warmup["complete"] is True
  assert target._reference_warmup["normalizers_frozen"] is freeze
  for model in (target.alg.actor, target.alg.critic):
    assert model.obs_normalizer.until == (0 if freeze else None)


@pytest.mark.parametrize("previous_outcome", ["complete", "failed"])
@pytest.mark.parametrize("old_baseline", [False, True])
def test_same_runner_baseline_load_clears_stale_progress_failure_and_freeze(
  previous_outcome, old_baseline, tmp_path, monkeypatch
):
  baseline = tmp_path / "baseline.pt"
  checkpoint = _save(_runner(), baseline, monkeypatch)
  if old_baseline:
    checkpoint["infos"].pop("reference_critic_warmup")
    checkpoint["infos"].pop("reference_training_state")
    torch.save(checkpoint, baseline)
  runner = _runner(reference_critic_warmup_iterations=2)
  calls = _warmup_stub(monkeypatch, fail_at=1 if previous_outcome == "failed" else None)
  parent_calls = _parent_learning_stub(monkeypatch)
  if previous_outcome == "failed":
    with pytest.raises(reference_learning.ReferenceWarmupError):
      runner.learn(0)
    assert parent_calls == []
    with pytest.raises(RuntimeError, match="reload"):
      runner.learn(0)
    with pytest.raises(RuntimeError, match="checkpointed"):
      runner.save(str(tmp_path / "invalid.pt"))
    assert calls == [(2, 0, True)]
  else:
    runner.learn(0)
    assert runner._reference_warmup["complete"]
  # Exercise nonserialized stale flags on both models even after a failed helper.
  for model in (runner.alg.actor, runner.alg.critic):
    _normalizer(model).until = 0
  runner.load(str(baseline), map_location="cpu")
  assert not runner._reference_warmup_failed
  assert not runner._reference_warmup["complete"]
  assert runner._reference_warmup["completed_iterations"] == 0
  assert runner._reference_warmup["requested_iterations"] == 2
  for model in (runner.alg.actor, runner.alg.critic):
    assert model.obs_normalizer.until is None
  retry_calls = _warmup_stub(monkeypatch)
  runner.learn(0)
  assert retry_calls == [(2, 0, True)]
  assert _raw_env(runner).step_calls == 0


def test_completed_warmup_target_cannot_change_before_load_mutation(
  tmp_path, monkeypatch
):
  source = _runner(reference_critic_warmup_iterations=32)
  _set_warmup_progress(source, completed=32)
  path = tmp_path / "completed.pt"
  _save(source, path, monkeypatch)
  target = _runner(reference_critic_warmup_iterations=16)
  actor_before, critic_before = _state(target.alg.actor), _state(target.alg.critic)
  with pytest.raises(ValueError, match="warmup target"):
    target.load(str(path))
  _equal(_state(target.alg.actor), actor_before)
  _equal(_state(target.alg.critic), critic_before)
  assert target._reference_warmup["completed_iterations"] == 0


def test_partial_warmup_rejects_legacy_actor_freeze_before_mutation(
  tmp_path, monkeypatch
):
  source = _runner(reference_critic_warmup_iterations=32)
  _set_warmup_progress(source)
  path = tmp_path / "partial.pt"
  _save(source, path, monkeypatch)
  target = _runner(freeze_actor_normalizer=True)
  before = _state(target.alg.actor)
  with pytest.raises(ValueError, match="calibrates both normalizers"):
    target.load(str(path))
  _equal(_state(target.alg.actor), before)
  assert target.alg.actor.obs_normalizer.until == 0


def test_actor_only_restore_cannot_enter_learning_or_warmup(tmp_path, monkeypatch):
  source = _runner(reference_critic_warmup_iterations=32)
  path = tmp_path / "source.pt"
  _save(source, path, monkeypatch)
  target = _runner(reference_critic_warmup_iterations=32)
  target.load(str(path), load_cfg={"actor": True})
  warmup_calls = _warmup_stub(monkeypatch)
  parent_calls = _parent_learning_stub(monkeypatch)
  with pytest.raises(RuntimeError, match="full actor/critic/optimizer/iteration"):
    target.learn(1)
  assert warmup_calls == parent_calls == []


@pytest.mark.parametrize(
  ("section", "key", "value"),
  [
    ("reference_critic_warmup", "schema_version", True),
    ("reference_critic_warmup", "requested_iterations", -1),
    ("reference_critic_warmup", "completed_iterations", 33),
    ("reference_critic_warmup", "complete", 1),
    ("reference_critic_warmup", "complete", True),
    ("reference_critic_warmup", "normalizers_frozen", True),
    ("reference_critic_warmup", "freeze_normalizers_after_warmup", "yes"),
    ("reference_training_state", "schema_version", 1.0),
    ("reference_training_state", "phase", "unknown"),
    ("reference_training_state", "actor_updates_completed", True),
    ("reference_training_state", "actor_updates_completed", 1),
    ("reference_training_state", "scheduler_learning_rate", float("nan")),
    ("reference_training_state", "scheduler_learning_rate", 0),
  ],
)
def test_invalid_native_progress_is_rejected_before_model_load(
  section, key, value, tmp_path, monkeypatch
):
  source = _runner(reference_critic_warmup_iterations=32)
  path = tmp_path / "malformed.pt"
  checkpoint = _save(source, path, monkeypatch)
  checkpoint["infos"][section][key] = value
  torch.save(checkpoint, path)
  target = _runner(reference_critic_warmup_iterations=32)
  before = _state(target.alg.actor)
  with pytest.raises(ValueError):
    target.load(str(path))
  _equal(_state(target.alg.actor), before)
  assert target._reference_actor_updates == 0


def test_update_count_counts_returned_calls_not_iteration_labels(monkeypatch):
  runner = _runner()
  runner.current_learning_iteration = 800
  runner._reference_actor_updates = 4
  calls = []

  def update():
    calls.append(True)
    if len(calls) == 2:
      raise RuntimeError("synthetic PPO interruption")
    return {"value": 0.0}

  monkeypatch.setattr(runner.alg, "update", update)
  _parent_learning_stub(monkeypatch, update=True)
  with pytest.raises(RuntimeError, match="PPO interruption"):
    runner.learn(3)
  assert runner._reference_actor_updates == 5
  assert runner.current_learning_iteration == 800
  assert runner.alg.update is update
  assert runner._reference_actor_learning is False
  assert _raw_env(runner).step_calls == 0


@pytest.mark.parametrize("override", [None, 0.0009])
def test_adaptive_lr_continuation_uses_restored_scheduler_or_explicit_override(
  override, tmp_path, monkeypatch
):
  source = _runner()
  source.alg.learning_rate = 0.0003
  source.alg.optimizer.param_groups[0]["lr"] = 0.0003
  source._reference_actor_updates = 7
  source.current_learning_iteration = 6
  path = tmp_path / "adaptive.pt"
  _save(source, path, monkeypatch)
  target = _runner(learning_rate_override=override)
  target.load(str(path), map_location="cpu")
  initial_rate = 0.0003 if override is None else override
  assert target.alg.learning_rate == pytest.approx(initial_rate)
  assert target.alg.optimizer.param_groups[0]["lr"] == pytest.approx(initial_rate)
  # Run the actual PPO adaptive-KL branch on one synthetic batch. Optimizer
  # application is intercepted: no model parameters or physics are updated.
  alg = target.alg
  observations = target.env.get_observations()
  with torch.no_grad():
    actions = alg.actor(observations, stochastic_output=True)
    log_prob = alg.actor.get_output_log_prob(actions)
    mean, std = (part.detach().clone() for part in alg.actor.output_distribution_params)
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
  alg.schedule = "adaptive"
  alg.desired_kl = 0.01
  monkeypatch.setattr(alg.storage, "mini_batch_generator", lambda *_: iter([batch]))
  applied_rates = []
  monkeypatch.setattr(
    alg.optimizer, "step", lambda: applied_rates.append(alg.learning_rate)
  )
  parent_calls = _parent_learning_stub(monkeypatch, update=True)
  actor_before, critic_before = _state(alg.actor), _state(alg.critic)
  target.learn(1, init_at_random_ep_len=True)
  expected_rate = initial_rate / 1.5
  assert parent_calls == [(1, False)]
  assert applied_rates == pytest.approx([expected_rate])
  assert alg.learning_rate == pytest.approx(expected_rate)
  assert alg.optimizer.param_groups[0]["lr"] == pytest.approx(expected_rate)
  assert target._reference_actor_updates == 8
  assert target.current_learning_iteration == 6
  _equal(_state(alg.actor), actor_before)
  _equal(_state(alg.critic), critic_before)
  assert _raw_env(target).step_calls == 0
