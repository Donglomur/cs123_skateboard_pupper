"""Margin arithmetic and actual monitor/manager plumbing; no simulated rollout."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch
from skateboard.caster_mount import robust_env
from skateboard.caster_mount.robust_margin import (
  REWARD_NAME,
  REWARD_WEIGHT,
  PhysicsMarginAccumulator,
  anticipatory_cost,
  critical_nominal_mask,
)

from mjlab.managers.reward_manager import RewardManager, RewardTermCfg
from mjlab.tasks.tracking.config.pupper.skate_mount_env_cfg import (
  pupper_skate_mount_tracking_env_cfg,
)


def inputs(n: int = 2) -> dict[str, torch.Tensor]:
  return {
    "q": torch.zeros(n, 12),
    "qd": torch.zeros(n, 12),
    "limits": torch.tensor([-1.0, 1.0]).expand(n, 12, 2),
  }


def test_stationary_interior_cost_and_outward_velocity_are_symmetric():
  p = inputs(4)
  p["q"][:, 0] = torch.tensor([0.995, -0.995, 0.98, -0.98])
  p["qd"][:, 0] = torch.tensor([0.0, 0.0, 0.5, -0.5])
  torch.testing.assert_close(
    anticipatory_cost(**p), torch.tensor([0.25, 0.25, 4.0, 4.0])
  )
  p["qd"] *= -1
  torch.testing.assert_close(
    anticipatory_cost(**p), torch.tensor([0.25, 0.25, 0.0, 0.0])
  )


def test_one_endangered_joint_is_not_diluted_and_nonfinite_cost_is_adverse():
  p = inputs(3)
  p["q"][0, 10] = 0.995
  p["q"][1] = 0.995
  p["q"][2, 8] = float("nan")
  torch.testing.assert_close(anticipatory_cost(**p), torch.tensor([0.25, 0.25, 4.0]))


def test_same_bound_geometry_accepts_shared_or_per_world_limits():
  p = inputs()
  p["q"][0, 3] = 0.985
  p["qd"][0, 3] = 0.2
  expected = anticipatory_cost(**p)
  p["limits"] = p["limits"][0]
  torch.testing.assert_close(anticipatory_cost(**p), expected)
  assert expected[0].item() == pytest.approx(0.49, abs=1e-5)
  with pytest.raises(ValueError, match="shape"):
    anticipatory_cost(p["q"][:, :11], p["qd"][:, :11], p["limits"])


def test_per_control_max_captures_transient_then_clears_next_control():
  capture = PhysicsMarginAccumulator(2, "cpu")
  p = inputs()
  for substep in range(10):
    p["q"][0, 0] = 0.995 if substep == 2 else 0.0
    capture.observe(3, **p)
  torch.testing.assert_close(capture.value(3), torch.tensor([0.25, 0.0]))
  assert capture.samples.tolist() == [10, 10]
  for _ in range(10):
    capture.observe(4, **p)
  assert capture.value(4).tolist() == [0.0, 0.0]
  assert capture.samples.tolist() == [10, 10]


def test_missing_extra_and_wrong_control_substep_reads_fail_loudly():
  capture = PhysicsMarginAccumulator(2, "cpu")
  p = inputs()
  with pytest.raises(RuntimeError, match="all10"):
    capture.value(0)
  capture.observe(0, **p)
  with pytest.raises(RuntimeError, match="missed"):
    capture.observe(1, **p)
  for _ in range(9):
    capture.observe(0, **p)
  with pytest.raises(RuntimeError, match="extra"):
    capture.observe(0, **p)
  with pytest.raises(RuntimeError, match="all10"):
    capture.value(1)
  with pytest.raises(RuntimeError, match="did not advance"):
    capture.observe(-1, **p)


def test_subset_and_full_reset_clear_only_selected_episode_evidence():
  with torch.inference_mode():
    capture = PhysicsMarginAccumulator(2, "cpu")
    p = inputs()
    p["q"][:, 0] = torch.tensor([0.995, -0.995])
    for _ in range(10):
      capture.observe(8, **p)
  # Match an ordinary reset outside rollout inference mode.
  capture.reset(torch.tensor([0]))
  torch.testing.assert_close(capture.value(8), torch.tensor([0.0, 0.25]))
  assert capture.samples.tolist() == [0, 10]
  capture.reset()
  assert capture.control_step is None and capture.substeps == 0
  assert capture.cost.tolist() == [0.0, 0.0]
  p = inputs()
  for _ in range(10):
    capture.observe(9, **p)
  assert capture.value(9).tolist() == [0.0, 0.0]


def monitor_fixture(enabled: bool) -> Any:
  """Tensor/callback fixture; the original step only writes test joint values."""
  p = inputs()
  data = SimpleNamespace(
    joint_pos=p["q"],
    joint_vel=p["qd"],
    joint_pos_biased=torch.full((2, 12), 999.0),
    joint_pos_limits=p["limits"],
    actuator_force=torch.zeros(2, 12),
  )
  callback_count = 0

  def original_step() -> None:
    nonlocal callback_count
    data.joint_pos.zero_()
    if callback_count == 2:
      data.joint_pos[0, 0] = 0.995
    callback_count += 1

  return SimpleNamespace(
    num_envs=2,
    device="cpu",
    common_step_counter=0,
    cfg=SimpleNamespace(
      rewards={REWARD_NAME: object()} if enabled else {}, decimation=10
    ),
    scene={
      "robot": SimpleNamespace(data=data),
      "board": SimpleNamespace(find_bodies=lambda _: ([0], ["deck"])),
    },
    sim=SimpleNamespace(
      step=original_step,
      data=SimpleNamespace(qpos=torch.zeros(2, 32), qvel=torch.zeros(2, 30)),
    ),
  )


def test_real_monitor_reads_post_step_physical_joints_and_reward_dt_once():
  env = monitor_fixture(True)
  monitor = robust_env.TrainingMonitor(env)
  env._caster_robust_monitor = monitor
  manager = RewardManager(
    {
      REWARD_NAME: RewardTermCfg(
        func=robust_env.anticipatory_joint_margin, weight=REWARD_WEIGHT
      )
    },
    env,
  )
  with pytest.raises(RuntimeError, match="all10"):
    manager.compute(1 / 52)
  for _ in range(10):
    env.sim.step()
  # The real environment increments this counter after all ten integrations.
  env.common_step_counter += 1
  torch.testing.assert_close(manager.compute(1 / 52), torch.tensor([-1.25 / 52, 0.0]))
  assert monitor.physics_samples.tolist() == [10, 10]
  assert not monitor.joint_limit.any()  # predictive risk never changes true gate
  monitor.reset(torch.tensor([0]))
  assert monitor.margin is not None
  assert monitor.margin.samples.tolist() == [0, 10]
  for _ in range(10):
    env.sim.step()
  env.common_step_counter += 1
  assert manager.compute(1 / 52).tolist() == [0.0, 0.0]


def test_v1_monitor_does_not_capture_or_enable_predictive_reward():
  env = monitor_fixture(False)
  monitor = robust_env.TrainingMonitor(env)
  env._caster_robust_monitor = monitor
  env.sim.step()
  assert monitor.margin is None
  assert monitor.physics_samples.tolist() == [1, 1]
  with pytest.raises(RuntimeError, match="goal_reverse_v2"):
    robust_env.anticipatory_joint_margin(env)


def test_v2_configuration_is_explicit_and_keeps_physical_termination(
  monkeypatch: pytest.MonkeyPatch,
):
  monkeypatch.setattr(
    "skateboard.caster_mount.robust_entry.configure_robust_entry",
    lambda *args, **kwargs: {"fixture": "source configuration only"},
  )
  old = pupper_skate_mount_tracking_env_cfg()
  new = pupper_skate_mount_tracking_env_cfg()
  old_receipt = robust_env.configure_robust_env(old, Path("unused-fixture"))
  new_receipt = robust_env.configure_robust_env(
    new, Path("unused-fixture"), recipe="goal_reverse_v2"
  )
  assert REWARD_NAME not in old.rewards
  assert "recipe" not in old_receipt
  assert "anticipatory_joint_margin" not in old_receipt
  assert new.rewards[REWARD_NAME].weight == -5
  assert new_receipt["recipe"] == "goal_reverse_v2"
  assert list(old.terminations) == list(new.terminations)
  assert all(
    old.terminations[k].func is new.terminations[k].func for k in old.terminations
  )
  assert old.observations == new.observations
  assert old.actions == new.actions
  # Refuse a silent factor52 reward error.
  cfg = pupper_skate_mount_tracking_env_cfg()
  cfg.scale_rewards_by_dt = False
  with pytest.raises(ValueError, match="dt"):
    robust_env.configure_robust_env(
      cfg, Path("unused-fixture"), recipe="goal_reverse_v2"
    )
  with pytest.raises(ValueError, match="recipe"):
    robust_env.configure_robust_env(cfg, Path("unused-fixture"), recipe="typo")


def test_critical_selection_uses_outward_margin_and_preceding_valid_rows_only():
  q = np.zeros((8, 12))
  qd = np.zeros_like(q)
  q[4, 10] = 0.95
  qd[4, 10] = 0.6  # .014rad predicted margin, static position is well inside
  q[7, 1] = -0.97
  qd[7, 1] = 0.6  # inward velocity does not make an interior row critical
  limits = np.broadcast_to([-1.0, 1.0], (12, 2))
  mask = critical_nominal_mask(q, qd, limits, source_indices=np.arange(8) * 2)
  assert np.flatnonzero(mask).tolist() == [2, 3, 4]
  q[0, 0] = 0.99
  assert np.flatnonzero(critical_nominal_mask(q, qd, limits)).tolist() == [0, 2, 3, 4]
  assert not critical_nominal_mask(np.zeros((1, 12)), np.zeros((1, 12)), limits).any()


@pytest.mark.parametrize("invalid", ["order", "float", "shape", "nonfinite", "bounds"])
def test_critical_selection_rejects_misaligned_or_invalid_source(invalid: str):
  q = np.zeros((3, 12))
  qd = q.copy()
  limits = np.tile([-1.0, 1.0], (12, 1))
  rows = np.arange(3)
  if invalid == "order":
    rows[2] = 1
  elif invalid == "float":
    rows = cast(Any, rows.astype(float))
  elif invalid == "shape":
    qd = qd[:, :11]
  elif invalid == "nonfinite":
    q[1, 2] = np.nan
  else:
    limits[0] = 0
  with pytest.raises(ValueError):
    critical_nominal_mask(q, qd, limits, source_indices=rows)
