"""Opt-in mounting initialization and fine-tuning on the real simulator/runner."""

from dataclasses import asdict

import numpy as np
import pytest
import torch
from rsl_rl.modules import EmpiricalNormalization, GaussianDistribution

import mjlab.tasks  # noqa: F401 -- register the real mounting tasks
from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import (
  DEFAULT_POSE,
  JOINT_NAMES,
  SKATE_SPLIT_POSE,
)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.pupper.export import (
  export_pupper_policy_from_env,
  json_forward,
  to_robot_order,
)
from mjlab.tasks.pupper.rl import PupperOnPolicyRunner
from mjlab.tasks.pupper_gait.export import GAIT_OBS_COMPONENTS, GAIT_SINGLE_OBS_DIM
from mjlab.tasks.pupper_skate.rl import (
  MountOnPolicyRunner,
  MountRunnerCfg,
  set_mount_action_std,
)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASKS = (
  "Mjlab-SkateSplit-MountSettle-Pupper-v3",
  "Mjlab-SkateSplit-MountOneFoot-Pupper-v3",
  "Mjlab-SkateSplit-Mount-Pupper-v3",
)


@pytest.fixture(scope="module")
def mount_env():
  cfg = load_env_cfg(TASKS[0], play=True)
  cfg.scene.num_envs = 2
  cfg.seed = 42
  # Export carries scalar gains. Startup gain randomization is intentionally
  # absent here; the task's real resets, geometry and observations remain.
  cfg.events = {k: v for k, v in cfg.events.items() if v.mode != "startup"}
  cfg.events["reset_mount"].params.update(
    xy_noise=0.0, yaw_noise=0.0, relative_yaw_noise=0.0
  )
  raw = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  wrapped = RslRlVecEnvWrapper(raw)
  yield raw, wrapped
  wrapped.close()


def _runner(
  wrapped,
  initialize: bool,
  *,
  original: bool = False,
  seed: int = 51,
  action_std: float | None = None,
  std_type: str = "scalar",
  freeze_actor_normalizer: bool = False,
  learning_rate_override: float | None = None,
):
  cfg = load_rl_cfg(TASKS[0])
  assert isinstance(cfg, MountRunnerCfg)
  cfg.initialize_split_mean = initialize
  cfg.action_std = action_std
  cfg.freeze_actor_normalizer = freeze_actor_normalizer
  cfg.learning_rate_override = learning_rate_override
  assert cfg.actor.distribution_cfg is not None
  cfg.actor.distribution_cfg["std_type"] = std_type
  cfg.logger = "tensorboard"
  cfg.upload_model = False
  values = asdict(cfg)
  cls = PupperOnPolicyRunner if original else MountOnPolicyRunner
  if original:
    values.pop("initialize_split_mean")
    values.pop("action_std")
    values.pop("freeze_actor_normalizer")
    values.pop("learning_rate_override")
  torch.manual_seed(seed)
  return cls(wrapped, values, log_dir=None, device="cpu")


def _mean(runner, obs):
  runner.alg.eval_mode()
  actor = runner.alg.get_policy()
  with torch.no_grad():
    return actor.mlp(actor.obs_normalizer(obs))


def _last_linear(runner):
  return [
    m for m in runner.alg.get_policy().mlp.modules() if isinstance(m, torch.nn.Linear)
  ][-1]


def _assert_same_state(left, right):
  assert left.keys() == right.keys()
  for name in left:
    torch.testing.assert_close(left[name], right[name], rtol=0.0, atol=0.0)


def _assert_nested_equal(left, right):
  if isinstance(left, torch.Tensor):
    torch.testing.assert_close(left, right, rtol=0.0, atol=0.0)
  elif isinstance(left, dict):
    assert left.keys() == right.keys()
    for key in left:
      _assert_nested_equal(left[key], right[key])
  elif isinstance(left, (list, tuple)):
    assert len(left) == len(right)
    for a, b in zip(left, right, strict=True):
      _assert_nested_equal(a, b)
  else:
    assert left == right


def _distribution_std(runner, observations):
  actor = runner.alg.get_policy()
  distribution = actor.distribution
  assert isinstance(distribution, GaussianDistribution)
  distribution.update(_mean(runner, observations))
  return distribution.std.detach().clone()


def _std_key(std_type: str) -> str:
  parameter = "std_param" if std_type == "scalar" else "log_std_param"
  return f"distribution.{parameter}"


def _perturb_actor(runner):
  """Create a nonconstant saved policy with meaningful normalization state."""
  actor = runner.alg.get_policy()
  head = _last_linear(runner)
  with torch.no_grad():
    head.weight.copy_(
      torch.linspace(-0.01, 0.01, head.weight.numel()).reshape_as(head.weight)
    )
    head.bias.copy_(torch.linspace(-0.1, 0.1, head.bias.numel()))
    actor.obs_normalizer._mean.fill_(0.17)
    actor.obs_normalizer._std.fill_(1.37)


@pytest.mark.parametrize("task", TASKS)
def test_registered_mount_runner_keeps_initialization_opt_in(task):
  cfg = load_rl_cfg(task)
  assert isinstance(cfg, MountRunnerCfg)
  assert not cfg.initialize_split_mean
  assert cfg.action_std is None
  assert not cfg.freeze_actor_normalizer
  assert cfg.learning_rate_override is None
  assert load_runner_cls(task) is MountOnPolicyRunner


def test_disabled_initialization_is_identical_to_original_runner(mount_env):
  _, wrapped = mount_env
  baseline = _runner(wrapped, False, original=True)
  optional = _runner(wrapped, False)
  _assert_same_state(
    baseline.alg.get_policy().state_dict(), optional.alg.get_policy().state_dict()
  )
  _assert_same_state(baseline.alg.critic.state_dict(), optional.alg.critic.state_dict())
  observations = wrapped.get_observations()["actor"]
  torch.testing.assert_close(
    _mean(baseline, observations), _mean(optional, observations), rtol=0.0, atol=0.0
  )
  linears = [
    m for m in optional.alg.get_policy().mlp.modules() if isinstance(m, torch.nn.Linear)
  ]
  assert [linears[0].in_features, *[m.out_features for m in linears]] == [
    48 * 20,
    256,
    128,
    128,
    128,
    12,
  ]


def test_initialized_mean_commands_split_pose_without_changing_home(mount_env):
  raw, wrapped = mount_env
  robot = raw.scene["robot"]
  defaults_before = robot.data.default_joint_pos.clone()
  baseline = _runner(wrapped, False)
  runner = _runner(wrapped, True)
  actor = runner.alg.get_policy()
  head = _last_linear(runner)
  head_name = next(name for name, module in actor.named_modules() if module is head)
  untouched = {
    name: value
    for name, value in actor.state_dict().items()
    if name not in (f"{head_name}.weight", f"{head_name}.bias")
  }
  _assert_same_state(
    untouched,
    {name: baseline.alg.get_policy().state_dict()[name] for name in untouched},
  )
  action = raw.action_manager.get_term("joint_pos")
  mean = _mean(runner, wrapped.get_observations()["actor"])
  action.process_actions(mean)
  expected_by_name = dict(zip(JOINT_NAMES, SKATE_SPLIT_POSE, strict=True))
  expected = torch.tensor([expected_by_name[n] for n in action.target_names])
  torch.testing.assert_close(
    mean * action.scale + action.offset, expected.expand_as(mean)
  )
  torch.testing.assert_close(action._processed_actions, expected.expand_as(mean))
  torch.testing.assert_close(robot.data.default_joint_pos, defaults_before)
  torch.testing.assert_close(defaults_before[0], torch.tensor(DEFAULT_POSE))
  assert not _last_linear(runner).weight.any()


def test_initialization_uses_action_order_scale_and_offset(mount_env, monkeypatch):
  raw, wrapped = mount_env
  action = raw.action_manager.get_term("joint_pos")
  order = torch.arange(action.action_dim - 1, -1, -1)
  names = [action.target_names[i] for i in order.tolist()]
  monkeypatch.setattr(action, "_target_names", names)
  monkeypatch.setattr(action, "_target_ids", action.target_ids[order])
  scale = torch.linspace(0.4, 0.9, action.action_dim).expand(raw.num_envs, -1)
  offset = torch.linspace(-0.15, 0.1, action.action_dim).expand(raw.num_envs, -1)
  monkeypatch.setattr(action, "_scale", scale)
  monkeypatch.setattr(action, "_offset", offset)
  runner = _runner(wrapped, True)
  mean = _mean(runner, wrapped.get_observations()["actor"])
  action.process_actions(mean)
  target_by_name = dict(zip(JOINT_NAMES, SKATE_SPLIT_POSE, strict=True))
  target = torch.tensor([target_by_name[n] for n in names]).expand_as(mean)
  torch.testing.assert_close(action._processed_actions, target)


def test_checkpoint_load_overrides_initial_mean_and_normalizer(mount_env, tmp_path):
  raw, wrapped = mount_env
  source = _runner(wrapped, False, seed=19)
  _perturb_actor(source)
  saved = source.alg.save()
  saved.update(iter=17, infos={"env_state": {"common_step_counter": 73}})
  checkpoint = tmp_path / "mount.pt"
  torch.save(saved, checkpoint)

  restored = _runner(wrapped, True, seed=43)
  assert not _last_linear(restored).weight.any()
  restored.load(str(checkpoint), map_location="cpu")
  assert _last_linear(restored).weight.any()
  _assert_same_state(
    source.alg.get_policy().state_dict(), restored.alg.get_policy().state_dict()
  )
  _assert_same_state(source.alg.critic.state_dict(), restored.alg.critic.state_dict())
  observations = wrapped.get_observations()["actor"]
  torch.testing.assert_close(
    _mean(source, observations), _mean(restored, observations), rtol=0.0, atol=0.0
  )
  assert restored.current_learning_iteration == 17
  assert raw.common_step_counter == 73


@pytest.mark.parametrize("perturb_head", [False, True])
def test_initialized_actor_keeps_live_gait_export_parity(mount_env, perturb_head):
  raw, wrapped = mount_env
  runner = _runner(wrapped, True)
  if perturb_head:
    _perturb_actor(runner)
  observations = wrapped.get_observations()["actor"]
  expected = _mean(runner, observations).numpy()
  policy = export_pupper_policy_from_env(
    runner.alg.get_policy(),
    raw,
    single_obs_dim=GAIT_SINGLE_OBS_DIM,
    obs_components=GAIT_OBS_COMPONENTS,
  )
  assert policy["single_observation_size"] == 48
  assert policy["observation_history"] == 20
  assert policy["in_shape"] == [None, 960]
  np.testing.assert_allclose(policy["default_joint_pos"], DEFAULT_POSE)
  got = json_forward(policy, to_robot_order(observations, 20, 48))
  np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("std_type", ["scalar", "log"])
def test_fresh_std_override_changes_only_gaussian_spread(mount_env, std_type):
  _, wrapped = mount_env
  baseline = _runner(wrapped, False, std_type=std_type)
  override = _runner(wrapped, False, action_std=0.03, std_type=std_type)
  variance_key = _std_key(std_type)
  _assert_same_state(
    {
      k: v
      for k, v in baseline.alg.get_policy().state_dict().items()
      if k != variance_key
    },
    {
      k: v
      for k, v in override.alg.get_policy().state_dict().items()
      if k != variance_key
    },
  )
  _assert_same_state(baseline.alg.critic.state_dict(), override.alg.critic.state_dict())
  _assert_nested_equal(
    baseline.alg.optimizer.state_dict(), override.alg.optimizer.state_dict()
  )
  observations = wrapped.get_observations()["actor"]
  torch.testing.assert_close(
    _mean(baseline, observations), _mean(override, observations), rtol=0.0, atol=0.0
  )
  std = _distribution_std(override, observations)
  torch.testing.assert_close(std, torch.full_like(std, 0.03))


@pytest.mark.parametrize("std", [0.0, -0.1, float("nan"), float("inf")])
def test_invalid_std_is_rejected_without_changing_actor(mount_env, std):
  _, wrapped = mount_env
  actor = _runner(wrapped, False).alg.get_policy()
  before = {name: value.clone() for name, value in actor.state_dict().items()}
  with pytest.raises(ValueError):
    set_mount_action_std(actor, std)
  _assert_same_state(before, actor.state_dict())


@pytest.mark.parametrize("std_type", ["scalar", "log"])
@pytest.mark.parametrize("std", [1e-8, 1e8])
def test_std_outside_distribution_range_is_rejected(mount_env, std_type, std):
  _, wrapped = mount_env
  actor = _runner(wrapped, False, std_type=std_type).alg.get_policy()
  before = {name: value.clone() for name, value in actor.state_dict().items()}
  with pytest.raises(ValueError):
    set_mount_action_std(actor, std)
  _assert_same_state(before, actor.state_dict())


@pytest.mark.parametrize("std_type", ["scalar", "log"])
@pytest.mark.parametrize("override_std", [None, 0.03])
def test_resume_std_override_preserves_models_and_optimizer(
  mount_env, tmp_path, std_type, override_std
):
  raw, wrapped = mount_env
  source = _runner(wrapped, False, seed=23, std_type=std_type)
  # One synthetic optimizer step creates real Adam moments for every model
  # parameter, including std. No simulator rollout or PPO training loop runs.
  source.alg.optimizer.zero_grad()
  parameters = [
    p
    for group in source.alg.optimizer.param_groups
    for p in group["params"]
    if p.requires_grad
  ]
  torch.stack([p.square().mean() for p in parameters]).sum().backward()
  source.alg.optimizer.step()
  source.alg.optimizer.zero_grad()
  assert source.alg.optimizer.state_dict()["state"]
  _perturb_actor(source)
  set_mount_action_std(source.alg.get_policy(), 0.35)
  saved = source.alg.save()
  saved.update(iter=29, infos={"env_state": {"common_step_counter": 181}})
  checkpoint = tmp_path / f"mount_{std_type}.pt"
  torch.save(saved, checkpoint)

  restored = _runner(
    wrapped, False, seed=71, action_std=override_std, std_type=std_type
  )
  restored.load(str(checkpoint), map_location="cpu")
  variance_key = _std_key(std_type)
  _assert_same_state(
    {
      k: v
      for k, v in source.alg.get_policy().state_dict().items()
      if override_std is None or k != variance_key
    },
    {
      k: v
      for k, v in restored.alg.get_policy().state_dict().items()
      if override_std is None or k != variance_key
    },
  )
  _assert_same_state(source.alg.critic.state_dict(), restored.alg.critic.state_dict())
  _assert_nested_equal(
    source.alg.optimizer.state_dict(), restored.alg.optimizer.state_dict()
  )
  observations = wrapped.get_observations()["actor"]
  torch.testing.assert_close(
    _mean(source, observations), _mean(restored, observations), rtol=0.0, atol=0.0
  )
  std = _distribution_std(restored, observations)
  expected = 0.35 if override_std is None else override_std
  torch.testing.assert_close(std, torch.full_like(std, expected))
  assert restored.current_learning_iteration == 29
  assert raw.common_step_counter == 181


def _normalizer_state(model):
  normalizer = model.obs_normalizer
  assert isinstance(normalizer, EmpiricalNormalization)
  assert set(normalizer.state_dict()) == {"_mean", "_var", "_std", "count"}
  return {name: value.clone() for name, value in normalizer.state_dict().items()}


def _synthetic_observations(wrapped, *, offset=0.0, scale=1.0):
  observations = wrapped.get_observations().clone()
  for key, value in observations.items():
    observations[key] = offset + scale * torch.linspace(
      0.4, 4.8, value.numel(), device=value.device, dtype=value.dtype
    ).reshape_as(value)
  return observations


def _record_synthetic_ppo_step(runner, observations, next_observations):
  """Exercise the real PPO normalization path without a rollout or optimizer step."""
  runner.alg.train_mode()
  assert runner.alg.get_policy().obs_normalizer.training
  assert runner.alg.critic.obs_normalizer.training
  with torch.no_grad():
    runner.alg.act(observations)
    runner.alg.process_env_step(
      next_observations,
      torch.zeros(observations.batch_size[0]),
      torch.zeros(observations.batch_size[0], dtype=torch.bool),
      {},
    )


def _assert_normalizer_updated(before, after, batch_size):
  assert after["count"].item() == before["count"].item() + batch_size
  for name in ("_mean", "_var", "_std"):
    assert not torch.equal(before[name], after[name]), name


@pytest.mark.parametrize("freeze", [False, True])
def test_actor_normalizer_freeze_survives_ppo_train_mode(mount_env, freeze):
  _, wrapped = mount_env
  runner = _runner(wrapped, False, freeze_actor_normalizer=freeze)
  actor = runner.alg.get_policy()
  assert actor.obs_normalizer.until == (0 if freeze else None)
  actor_before = _normalizer_state(actor)
  critic_before = _normalizer_state(runner.alg.critic)
  observations = _synthetic_observations(wrapped)
  next_observations = _synthetic_observations(wrapped, offset=7.0, scale=3.0)

  _record_synthetic_ppo_step(runner, observations, next_observations)

  if freeze:
    _assert_same_state(actor_before, _normalizer_state(actor))
  else:
    _assert_normalizer_updated(actor_before, _normalizer_state(actor), wrapped.num_envs)
  _assert_normalizer_updated(
    critic_before, _normalizer_state(runner.alg.critic), wrapped.num_envs
  )


@pytest.mark.parametrize("freeze", [False, True])
def test_resume_freezes_restored_actor_statistics_only(mount_env, tmp_path, freeze):
  _, wrapped = mount_env
  source = _runner(wrapped, False, seed=37)
  _perturb_actor(source)
  observations = _synthetic_observations(wrapped)
  # Populate consistent, nontrivial empirical mean, variance, std and count
  # through PPO's real collection path, as a cloned checkpoint would contain.
  _record_synthetic_ppo_step(source, observations, observations)
  source_actor = source.alg.get_policy()
  source_stats = _normalizer_state(source_actor)
  assert source_stats["count"].item() == wrapped.num_envs
  assert source_stats["_mean"].any()
  assert not torch.equal(source_stats["_var"], torch.ones_like(source_stats["_var"]))
  expected_mean = _mean(source, observations["actor"])
  saved = source.alg.save()
  assert not any("until" in key for key in saved["actor_state_dict"])
  saved.update(iter=31, infos={})
  checkpoint = tmp_path / "mount_normalizer.pt"
  torch.save(saved, checkpoint)

  restored = _runner(wrapped, False, seed=79, freeze_actor_normalizer=freeze)
  actor = restored.alg.get_policy()
  assert isinstance(actor.obs_normalizer, EmpiricalNormalization)
  assert actor.obs_normalizer.until == (0 if freeze else None)
  # `until` is not in the checkpoint. Clear the constructor's limit to prove
  # that load itself reapplies the requested override.
  actor.obs_normalizer.until = None
  restored.load(str(checkpoint), map_location="cpu")
  assert actor.obs_normalizer.until == (0 if freeze else None)
  _assert_same_state(source_actor.state_dict(), actor.state_dict())
  _assert_same_state(source.alg.critic.state_dict(), restored.alg.critic.state_dict())
  _assert_nested_equal(
    source.alg.optimizer.state_dict(), restored.alg.optimizer.state_dict()
  )
  torch.testing.assert_close(
    _mean(restored, observations["actor"]), expected_mean, rtol=0.0, atol=0.0
  )
  critic_before = _normalizer_state(restored.alg.critic)
  next_observations = _synthetic_observations(wrapped, offset=7.0, scale=3.0)

  _record_synthetic_ppo_step(restored, observations, next_observations)

  if freeze:
    _assert_same_state(source_stats, _normalizer_state(actor))
    torch.testing.assert_close(
      _mean(restored, observations["actor"]), expected_mean, rtol=0.0, atol=0.0
    )
  else:
    _assert_normalizer_updated(source_stats, _normalizer_state(actor), wrapped.num_envs)
    assert not torch.equal(_mean(restored, observations["actor"]), expected_mean)
  _assert_normalizer_updated(
    critic_before, _normalizer_state(restored.alg.critic), wrapped.num_envs
  )
  assert not any("until" in key for key in restored.alg.save()["actor_state_dict"])


def _assert_optimizer_equal_except_lr(left, right):
  _assert_nested_equal(left["state"], right["state"])
  _assert_nested_equal(
    [{k: v for k, v in group.items() if k != "lr"} for group in left["param_groups"]],
    [{k: v for k, v in group.items() if k != "lr"} for group in right["param_groups"]],
  )


def test_fresh_learning_rate_override_preserves_models(mount_env):
  _, wrapped = mount_env
  baseline = _runner(wrapped, False)
  override = _runner(wrapped, False, learning_rate_override=1e-6)
  assert override.alg.learning_rate == 1e-6
  assert all(group["lr"] == 1e-6 for group in override.alg.optimizer.param_groups)
  _assert_same_state(
    baseline.alg.get_policy().state_dict(), override.alg.get_policy().state_dict()
  )
  _assert_same_state(baseline.alg.critic.state_dict(), override.alg.critic.state_dict())
  _assert_optimizer_equal_except_lr(
    baseline.alg.optimizer.state_dict(), override.alg.optimizer.state_dict()
  )


@pytest.mark.parametrize("rate", [0.0, -1e-6, float("nan"), float("inf")])
def test_invalid_learning_rate_override_is_rejected(mount_env, rate):
  _, wrapped = mount_env
  with pytest.raises(ValueError, match="learning_rate_override"):
    _runner(wrapped, False, learning_rate_override=rate)


@pytest.mark.parametrize("override_rate", [None, 1e-6])
def test_resume_learning_rate_override_preserves_adam_and_models(
  mount_env, tmp_path, override_rate
):
  _, wrapped = mount_env
  source = _runner(wrapped, False, seed=83)
  checkpoint_rate = 7e-4
  for group in source.alg.optimizer.param_groups:
    group["lr"] = checkpoint_rate
  # Populate actual Adam moments for every actor/critic parameter. This is one
  # synthetic gradient step, with no simulator rollout or training loop.
  source.alg.optimizer.zero_grad()
  parameters = [
    p
    for group in source.alg.optimizer.param_groups
    for p in group["params"]
    if p.requires_grad
  ]
  torch.stack([p.square().mean() for p in parameters]).sum().backward()
  source.alg.optimizer.step()
  source.alg.optimizer.zero_grad()
  optimizer_before = source.alg.optimizer.state_dict()
  assert len(optimizer_before["state"]) == len(parameters)
  for state in optimizer_before["state"].values():
    assert state["step"].item() == 1
    assert state["exp_avg"].any()
    assert state["exp_avg_sq"].any()
  _perturb_actor(source)
  saved = source.alg.save()
  saved.update(iter=43, infos={})
  checkpoint = tmp_path / "mount_learning_rate.pt"
  torch.save(saved, checkpoint)

  restored = _runner(wrapped, False, seed=97, learning_rate_override=override_rate)
  scheduler_rate_before_load = restored.alg.learning_rate
  restored.load(str(checkpoint), map_location="cpu")
  expected_rate = checkpoint_rate if override_rate is None else override_rate
  assert all(
    group["lr"] == expected_rate for group in restored.alg.optimizer.param_groups
  )
  if override_rate is None:
    # Existing load behavior restores optimizer rates; PPO's separate scheduler
    # attribute retains its configured value without an explicit override.
    assert restored.alg.learning_rate == scheduler_rate_before_load
  else:
    assert restored.alg.learning_rate == override_rate
  _assert_same_state(
    source.alg.get_policy().state_dict(), restored.alg.get_policy().state_dict()
  )
  _assert_same_state(source.alg.critic.state_dict(), restored.alg.critic.state_dict())
  _assert_optimizer_equal_except_lr(
    optimizer_before, restored.alg.optimizer.state_dict()
  )
  if override_rate is None:
    _assert_nested_equal(optimizer_before, restored.alg.optimizer.state_dict())
  observations = wrapped.get_observations()["actor"]
  torch.testing.assert_close(
    _mean(source, observations), _mean(restored, observations), rtol=0.0, atol=0.0
  )
  assert restored.current_learning_iteration == 43
