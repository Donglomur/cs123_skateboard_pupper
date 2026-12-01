"""Real action/provider contracts without training or a long physics rollout."""

from __future__ import annotations

from collections.abc import Iterator
from copy import deepcopy

import numpy as np
import pytest
import torch
from conftest import get_test_device

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.pupper.mdp.observations import pupper_actor_obs
from mjlab.tasks.pupper_skate.mdp.mount_reference import (
  MountReferenceAction,
  load_mount_reference,
  mount_reference_action_rate_l2,
  mount_reference_actor_obs,
  mount_reference_critic_state,
  mount_reference_metadata,
  reference_targets,
)
from mjlab.tasks.pupper_skate.pupper_skate_mount_env_cfg import (
  pupper_skate_mount_env_cfg,
)
from mjlab.tasks.pupper_skate.pupper_skate_mount_reference_env_cfg import (
  pupper_skate_mount_reference_env_cfg,
)
from mjlab.tasks.pupper_skate.rl import MountRunnerCfg


@pytest.fixture(scope="module")
def env() -> Iterator[ManagerBasedRlEnv]:
  cfg = pupper_skate_mount_reference_env_cfg()
  cfg.scene.num_envs = 2
  cfg.seed = 10
  cfg.events["reset_mount"].params.update(
    xy_noise=0.0, yaw_noise=0.0, relative_yaw_noise=0.0
  )
  for name in tuple(cfg.events):
    if cfg.events[name].mode == "startup":
      del cfg.events[name]
  instance = ManagerBasedRlEnv(cfg=cfg, device=get_test_device())
  instance.reset()
  try:
    yield instance
  finally:
    instance.close()


def _action(env: ManagerBasedRlEnv) -> MountReferenceAction:
  action = env.action_manager.get_term("joint_pos")
  assert isinstance(action, MountReferenceAction)
  action.reset()
  return action


def test_reference_task_preserves_physics_rewards_and_goal(monkeypatch):
  from mjlab.tasks.pupper_skate import pupper_skate_mount_reference_env_cfg as module

  original = pupper_skate_mount_env_cfg(stage=2)
  legacy = deepcopy(original)
  # Compare against the exact base config; independently-created spec-builder
  # closures have different Python identities despite producing the same XML.
  monkeypatch.setattr(module, "pupper_skate_mount_env_cfg", lambda **_: original)
  reference = pupper_skate_mount_reference_env_cfg()
  assert reference.scene == legacy.scene
  assert reference.sim == legacy.sim
  assert reference.events == legacy.events
  assert (
    reference.rewards["action_rate_l2"].weight
    == legacy.rewards["action_rate_l2"].weight
  )
  assert reference.rewards["action_rate_l2"].func is mount_reference_action_rate_l2
  reference.rewards["action_rate_l2"].func = legacy.rewards["action_rate_l2"].func
  assert reference.rewards == legacy.rewards
  assert reference.terminations == legacy.terminations
  assert reference.episode_length_s == legacy.episode_length_s == 15.0
  assert reference.decimation == legacy.decimation
  assert reference.is_finite_horizon
  assert not legacy.is_finite_horizon
  critic = reference.observations["critic"]
  assert critic.terms.pop("reference_state").func is mount_reference_critic_state
  assert critic == legacy.observations["critic"]
  term = reference.observations["actor"].terms["policy"]
  assert term.func is mount_reference_actor_obs
  assert term.params["mount_reference"] is True
  assert "zero_reference" not in term.params


def test_registered_task_starts_with_zero_residual_and_small_exploration():
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

  task = "Mjlab-SkateSplit-MountReference-Pupper-v3"
  assert load_env_cfg(task).is_finite_horizon
  runner = load_rl_cfg(task)
  assert isinstance(runner, MountRunnerCfg)
  assert runner.initialize_zero_residual
  assert not runner.initialize_split_mean
  assert runner.actor.distribution_cfg is not None
  assert runner.actor.distribution_cfg["init_std"] == 0.03


def test_zero_residual_matches_all_teacher_actions_including_live_offset(env):
  action = _action(env)
  home = env.scene["robot"].data.default_joint_pos
  # The second world checks the existing startup action-offset randomization.
  assert isinstance(action.offset, torch.Tensor)
  original_offset = action.offset.clone()
  action.offset[1] += torch.linspace(-0.01, 0.01, 12, device=env.device)
  zero = torch.zeros_like(home)
  table = load_mount_reference()["joint_targets"]
  try:
    for tick in range(750):
      target = torch.tensor(table[tick], dtype=torch.float32, device=env.device)
      legacy_action = (target - home) / 0.75
      legacy_target = legacy_action * action.scale + action.offset
      action.process_actions(zero)
      torch.testing.assert_close(
        action._processed_actions, legacy_target, rtol=0, atol=0
      )
      assert not action.raw_action.any()
      action.apply_actions()
      assert action.reference_tick.tolist() == [tick + 1, tick + 1]
  finally:
    action.offset.copy_(original_offset)


def test_tick_advances_once_per_control_command_not_observation_or_substep(env):
  action = _action(env)
  zero = torch.zeros((env.num_envs, 12), device=env.device)
  action.process_actions(zero)
  for _ in range(3):
    mount_reference_actor_obs(env, add_noise=False)
    mount_reference_metadata(env)
  assert action.reference_tick.tolist() == [0, 0]
  for _ in range(env.cfg.decimation):
    action.apply_actions()
  assert action.reference_tick.tolist() == [1, 1]
  action.reference_tick[:] = 751
  terminal = reference_targets(torch.tensor([750], device=env.device))
  torch.testing.assert_close(action.reference_target, terminal.expand(2, -1))


def test_home_pause_activation_and_partial_reset_preserve_live_command_history(env):
  action = _action(env)
  action.reference_tick[:] = 200
  action.process_actions(torch.full_like(action.raw_action, 0.1))
  action.apply_actions()
  action.pause_reference(torch.tensor([0], device=env.device))
  action.process_actions(torch.full_like(action.raw_action, 0.3))
  action.apply_actions()
  assert action.reference_tick.tolist() == [201, 202]
  home = env.scene["robot"].data.default_joint_pos
  torch.testing.assert_close(action._processed_actions[0], home[0], rtol=0, atol=0)
  assert not action.total_action[0].any()
  before_target = env.scene["robot"].data.joint_pos_target.clone()
  before_feedback = action.total_action.clone()
  action.activate_reference(torch.tensor([0], device=env.device))
  assert action.reference_tick.tolist() == [0, 202]
  torch.testing.assert_close(action.total_action, before_feedback)
  torch.testing.assert_close(env.scene["robot"].data.joint_pos_target, before_target)
  action.reset(torch.tensor([0], device=env.device))
  assert action.reference_tick.tolist() == [0, 202]
  torch.testing.assert_close(action.total_action[1], before_feedback[1])


def test_clipping_and_actor_feedback_use_total_target_without_overwriting_residual(env):
  action = _action(env)
  residual = torch.ones((2, 12), device=env.device) * 100
  residual[1] *= -1
  env.action_manager.process_action(residual)
  home = env.scene["robot"].data.default_joint_pos
  limits = env.scene["robot"].data.joint_pos_limits
  torch.testing.assert_close(action._processed_actions[0], limits[0, :, 1])
  torch.testing.assert_close(action._processed_actions[1], limits[1, :, 0])
  torch.testing.assert_close(env.action_manager.action, residual)
  torch.testing.assert_close(action.raw_action, residual)
  observation = mount_reference_actor_obs(env, add_noise=False)
  expected_feedback = (action._processed_actions - home) / 0.75
  torch.testing.assert_close(observation[:, 24:36], expected_feedback)
  torch.testing.assert_close(observation[:, 36:48], action.reference_target - home)
  assert observation.shape == (2, 48)


def test_reference_observation_preserves_existing_noise_draws(env):
  action = _action(env)
  action.reference_tick[:] = 400
  action.process_actions(torch.zeros_like(action.raw_action))
  # Compare old assembly with the same total command fed into its legacy slot.
  # The new implementation itself never writes the PPO action-manager buffer.
  env.action_manager.action.copy_(action.total_action)
  torch.manual_seed(123)
  expected = pupper_actor_obs(env, add_noise=True)
  expected_rng = torch.get_rng_state()
  torch.manual_seed(123)
  actual = mount_reference_actor_obs(env, add_noise=True)
  assert torch.equal(torch.get_rng_state(), expected_rng)
  torch.testing.assert_close(actual[:, :36], expected, rtol=0, atol=0)
  assert np.isfinite(actual.detach().cpu().numpy()).all()


def test_critic_observes_reference_total_command_and_finite_horizon_without_noise(env):
  action = _action(env)
  action.reference_tick[:] = torch.tensor([150, 900], device=env.device)
  action.process_actions(torch.full_like(action.raw_action, 0.1))
  rng_before = torch.get_rng_state()
  state = mount_reference_critic_state(env)
  assert torch.equal(torch.get_rng_state(), rng_before)
  assert state.shape == (2, 25)
  home = env.scene["robot"].data.default_joint_pos
  torch.testing.assert_close(state[:, :12], action.reference_target - home)
  torch.testing.assert_close(state[:, 12:24], action.total_action)
  torch.testing.assert_close(state[:, 24], torch.tensor([0.8, 0], device=env.device))


@pytest.mark.parametrize("residual", [0.0, 0.2, 100.0])
def test_action_rate_penalizes_issued_total_command_not_only_residual(env, residual):
  action = _action(env)
  action.reference_tick[:] = 175
  action.process_actions(torch.zeros_like(action.raw_action))
  previous = action.total_action.clone()
  previous_target = action._processed_actions.clone()
  action.reference_tick[:] = 180
  action.process_actions(torch.full_like(action.raw_action, residual))
  expected = (action.total_action - previous).square().sum(dim=-1)
  torch.testing.assert_close(
    mount_reference_action_rate_l2(env), expected, rtol=0, atol=0
  )
  physical_delta = (
    ((action._processed_actions - previous_target) / 0.75).square().sum(dim=-1)
  )
  torch.testing.assert_close(
    mount_reference_action_rate_l2(env), physical_delta, rtol=1e-5, atol=1e-7
  )
  assert (expected > 0).all()
