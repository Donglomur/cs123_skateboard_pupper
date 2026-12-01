"""Tensor and source-configuration checks; no models or physics are executed."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from test_board_mount_readiness_objective import _env
from test_mount_training_constraints import _same, _tool

from mjlab.managers.reward_manager import RewardManager
from mjlab.managers.termination_manager import TerminationManager, TerminationTermCfg
from mjlab.tasks.pupper_skate.board_ground_landing import (
  FOOT_SITE_NAMES,
  FOOT_TARGET_XY_M,
  INCOMPATIBLE_TERM,
  ground_landing_objective,
  validate_ground_landing_objective,
)
from mjlab.tasks.pupper_skate.mdp import mount
from mjlab.tasks.pupper_skate.mdp import mount_ground_landing as landing
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.lab_api.math import quat_apply

cli = _tool("train_board_mount")
TASK = cli.STAGES["floor_free"]


def _configured():
  base, _ = cli.configure_training_constraints(load_env_cfg(TASK), TASK)
  return base, *landing.configure_ground_landing_objective(base, gamma=0.99)


def _state_env(monkeypatch, n=1):
  env, metrics, failures = _env(n)
  env.common_step_counter = 0
  errors = torch.zeros(n, 2, 2)
  monkeypatch.setattr(mount, "mount_metrics", lambda _: metrics)

  def feet(_):
    return {
      "errors_xy": errors.clone(),
      "norm_errors": errors.norm(dim=-1),
      "foot_xy_deck": errors + errors.new_tensor(FOOT_TARGET_XY_M),
      "finite": torch.isfinite(errors).all(dim=(-2, -1)),
    }

  monkeypatch.setattr(landing, "ground_foot_errors", feet)
  return env, metrics, failures, errors


def test_configuration_preserves_everything_except_selected_training_overlay():
  base, configured, recipe = _configured()
  restored = deepcopy(configured)
  restored.terminations.pop(INCOMPATIBLE_TERM)
  restored.terminations["mount_success"] = deepcopy(base.terminations["mount_success"])
  restored.rewards.pop("mount_near_goal_max_pose")
  restored.rewards.pop("mount_near_goal_ground_feet")
  restored.rewards["mount_failure"].func = mount.mount_failure
  _same(restored, base)
  assert configured.rewards["mount_completion"].func is mount.mount_completion
  assert configured.rewards["mount_completion"].weight == 50.0
  assert recipe == ground_landing_objective()
  assert load_env_cfg(TASK).terminations["mount_success"].func is mount.mount_success


@pytest.mark.parametrize(
  "change",
  ["target", "target_type", "weight", "order", "failure", "bonus", "dt", "gamma"],
)
def test_changed_recipe_or_live_configuration_fails_closed(change):
  _, cfg, recipe = _configured()
  gamma = 0.99
  if change == "target":
    recipe["ground_foot_target_xy_m"][0][0] += 1e-9
  elif change == "target_type":
    recipe["ground_foot_target_xy_m"][0][0] = 0
  elif change == "weight":
    cfg.rewards["mount_near_goal_ground_feet"].weight = 1.0
  elif change == "order":
    cfg.terminations["later_failure"] = TerminationTermCfg(func=mount.mount_failure)
  elif change == "failure":
    cfg.rewards["mount_failure"].func = mount.mount_failure
  elif change == "bonus":
    cfg.rewards["mount_completion"].weight = 49
  elif change == "dt":
    cfg.decimation += 1
  elif change == "gamma":
    gamma = 0.98
  with pytest.raises(ValueError):
    landing.validate_ground_landing_configuration(cfg, recipe, gamma=gamma)


def test_exact_recipe_uses_authoritative_fullprecision_targets_and_no_z():
  recipe = ground_landing_objective()
  assert recipe["ground_foot_target_xy_m"] == [
    [0.07595416091611859, -0.23546657859375608],
    [-0.07405522741767787, -0.2241114542525765],
  ]
  assert recipe["ground_foot_order"] == ["FR", "BR"]
  assert recipe["ground_foot_target_source_sha256"] == (
    "d9a7bf6e9509c67048c0dd66c753dc5cb861a28c9db7fe9b1482404740262e7e"
  )
  assert validate_ground_landing_objective(recipe) == recipe


def test_deck_body_frame_and_explicit_site_order_ignore_root_and_height():
  target = torch.tensor(FOOT_TARGET_XY_M, dtype=torch.float64)
  local = torch.cat((target, torch.tensor([[7.0], [-4.0]], dtype=torch.float64)), dim=1)
  q = torch.tensor([2**-0.5, 0.0, 0.0, 2**-0.5], dtype=torch.float64)
  pos = torch.tensor([2.0, -3.0, 5.0], dtype=torch.float64)
  world = quat_apply(q.expand(2, -1), local) + pos
  sites = torch.zeros(1, 4, 3, dtype=torch.float64)
  sites[0, 3], sites[0, 1] = world[0], world[1]

  def find_sites(names, *, preserve_order):
    assert names == FOOT_SITE_NAMES and preserve_order
    return [3, 1], names

  env = SimpleNamespace(
    scene={
      "robot": SimpleNamespace(
        data=SimpleNamespace(site_pos_w=sites), find_sites=find_sites
      ),
      "board": SimpleNamespace(
        find_bodies=lambda name: ([1], [name]),
        data=SimpleNamespace(
          body_link_pos_w=torch.stack((torch.zeros_like(pos), pos))[None],
          body_link_quat_w=torch.stack((torch.tensor([1.0, 0.0, 0.0, 0.0]), q))[None],
          root_link_pos_w=torch.tensor([[90.0, 90.0, 90.0]]),
          root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        ),
      ),
    }
  )
  measured = landing.ground_foot_errors(env)
  torch.testing.assert_close(measured["foot_xy_deck"][0], target, atol=1e-14, rtol=0)
  assert measured["errors_xy"].abs().max() < 1e-14
  assert measured["finite"].item()


def test_first_event_requires_completed_contiguous_foot_dwell_and_current_safety(
  monkeypatch,
):
  env, metrics, failure, errors = _state_env(monkeypatch, 6)
  state = landing.GroundLandingState(env)
  for step in range(75):
    env.common_step_counter += 1
    errors[1].fill_(0.02 if step < 26 else 0.0)  # Only 49 good ticks at event.
    metrics["stable"][2] = step != 40
    metrics["joint_error"][3, 0] = 0.4 if step == 40 else 0.0
    failure["failure"][4] = step == 74
    errors[5].fill_(0.0071)  # Each coordinate <1cm; Euclidean norm >1cm.
    state.update(env)
  assert state.first_event.tolist() == [True, True, False, False, False, True]
  assert state.compatible_first_event.tolist() == [
    True,
    False,
    False,
    False,
    False,
    False,
  ]
  assert state.incompatible_first_event.tolist() == [
    False,
    True,
    False,
    False,
    False,
    True,
  ]
  assert state.foot_time[1] == pytest.approx(0.98, abs=1e-6)
  assert state.stable_time[4] == state.guard_time[4] == state.foot_time[4] == 0
  # Continuing manually cannot turn an already rejected first landing into a pass.
  errors.zero_()
  failure["failure"].zero_()
  for _ in range(60):
    env.common_step_counter += 1
    state.update(env)
  assert state.incompatible_first_event[1]
  assert not state.compatible_first_event[1]


def test_foot_dwell_boundary_is_fifty_good_control_ticks(monkeypatch):
  env, _, _, errors = _state_env(monkeypatch)
  state = landing.GroundLandingState(env)
  for step in range(75):
    env.common_step_counter += 1
    errors.fill_(0.02 if step < 25 else 0)
    state.update(env)
  assert state.foot_time.item() == pytest.approx(1.0, abs=1e-6)
  assert state.compatible_first_event.item()


def test_cache_shared_callback_order_and_partial_reset_do_not_advance_twice(
  monkeypatch,
):
  env, _, _, errors = _state_env(monkeypatch, 2)
  state = landing.GroundLandingState(env)
  env.common_step_counter = 1
  state.update(env)
  errors.fill_(0.1)
  state.update(env)
  assert state.foot_time.tolist() == pytest.approx([0.02, 0.02])
  assert state.norm_errors.count_nonzero() == 0
  state.decided[:] = True
  state.incompatible_first_event[:] = True
  state.reset(torch.tensor([0]))
  state.update(env)
  assert state.foot_time.tolist() == pytest.approx([0.0, 0.02])
  assert state.decided.tolist() == [False, True]
  assert state.incompatible_first_event.tolist() == [False, True]
  env.common_step_counter = 2
  state.update(env)
  assert state.stable_time.tolist() == pytest.approx([0.02, 0.04])
  assert state.foot_time.count_nonzero() == 0
  state.reset()
  assert state.stable_time.count_nonzero() == state.decided.count_nonzero() == 0


def test_dense_shaping_means_two_euclidean_squares_and_is_stable_gated(monkeypatch):
  env, metrics, _, errors = _state_env(monkeypatch, 4)
  errors[0, 0, 0] = 0.02
  metrics["stable"][1] = False
  errors[2, 0, 0] = float("nan")
  errors[3, 1, 0] = float("inf")
  state = landing.GroundLandingState(env).update(env)
  torch.testing.assert_close(
    state.shaping, torch.tensor([torch.exp(torch.tensor(-0.25)), 0, 0, 0])
  )
  assert torch.isfinite(state.shaping).all()


def test_actual_managers_end_first_incompatible_event_without_extra_failure_cost(
  monkeypatch,
):
  _, cfg, _ = _configured()
  env, _, _, errors = _state_env(monkeypatch, 3)
  robot = env.scene["robot"]
  robot.data.joint_pos = torch.zeros(3, 12)
  robot.data.joint_pos_limits = torch.tensor([-0.5, 0.5]).expand(3, 12, 2).clone()
  env.termination_manager = TerminationManager(
    {
      name: cfg.terminations[name]
      for name in ("mount_joint_limit_violation", INCOMPATIBLE_TERM, "mount_success")
    },
    env,
  )
  manager = env.termination_manager
  state = manager.get_term_cfg("mount_success").func
  state.stable_time[:] = 1.5 - env.step_dt
  state.guard_time[:] = state.foot_time[:] = 1.0 - env.step_dt
  errors[1].fill_(0.02)
  robot.data.joint_pos[2, 0] = 1.0
  env.common_step_counter = 1
  assert manager.compute().tolist() == [True, True, True]
  assert manager.get_term("mount_success").tolist() == [True, False, False]
  assert manager.get_term(INCOMPATIBLE_TERM).tolist() == [False, True, False]
  reward = RewardManager(
    {name: cfg.rewards[name] for name in ("mount_completion", "mount_failure")}, env
  )
  torch.testing.assert_close(
    reward.compute(env.step_dt), torch.tensor([50.0, 0.0, -10.0])
  )
  # Reward and success both used the incompatible term's single clock update.
  assert state.stable_time[0] == pytest.approx(1.5)
  before = state.stable_time.clone()
  landing.ground_foot_shaping(env)
  torch.testing.assert_close(state.stable_time, before)
  manager.reset(torch.tensor([1]))
  assert not state.decided[1] and state.stable_time[1] == 0
  # The termination manager keeps prior done buffers until next compute. Its
  # stale incompatibility bit must not count as a physical failure after reset.
  env.common_step_counter += 1
  errors.zero_()
  manager.compute()
  assert state.stable_time[1] == pytest.approx(env.step_dt)
