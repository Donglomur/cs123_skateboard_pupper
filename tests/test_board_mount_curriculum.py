"""Physical model, reset isolation and objective checks for the new curriculum."""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import mujoco
import numpy as np
import pytest
import torch

from mjlab.asset_zoo.robots.mini_cruiser.skateboard_constants import (
  SkateboardParams,
  get_skateboard_cfg,
  get_skateboard_spec,
)
from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import JOINT_NAMES, get_spec
from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.pupper_skate.mdp import mount_curriculum as curriculum
from mjlab.tasks.pupper_skate.pupper_skate_mount_board_env_cfg import (
  pupper_skate_mount_board_env_cfg,
)
from mjlab.tasks.pupper_skate.pupper_skate_mount_env_cfg import (
  pupper_skate_mount_env_cfg,
)


class _ResetEntity:
  def __init__(self, fixed: bool, num_joints: int = 12):
    self.is_fixed_base = fixed
    self.is_mocap = fixed
    self.pose = torch.full((4, 7), -11.0)
    self.velocity = torch.full((4, 6), -12.0)
    self.data = SimpleNamespace(joint_pos=torch.full((4, num_joints), -13.0))

  def find_joints(self, names, preserve_order):
    assert tuple(names) == JOINT_NAMES and preserve_order
    return list(range(12)), JOINT_NAMES

  def write_root_link_pose_to_sim(self, pose, ids):
    assert not self.is_fixed_base
    self.pose[ids] = pose

  def write_root_link_velocity_to_sim(self, velocity, ids):
    assert not self.is_fixed_base
    self.velocity[ids] = velocity

  def write_mocap_pose_to_sim(self, pose, ids):
    assert self.is_fixed_base and self.is_mocap
    self.pose[ids] = pose

  def write_joint_state_to_sim(self, position, velocity, *, env_ids, joint_ids=None):
    assert torch.count_nonzero(velocity) == 0
    self.data.joint_pos[env_ids] = position


class _ResetScene(dict):
  env_origins = torch.tensor(
    ((0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 2.0, 0.0), (2.0, 2.0, 0.0))
  )


def _reset_env(fixed):
  return SimpleNamespace(
    scene=_ResetScene(robot=_ResetEntity(False), board=_ResetEntity(fixed, 7)),
    device="cpu",
    num_envs=4,
  )


def test_fixed_board_preserves_physical_bodies_joints_and_deck_coordinates():
  free = get_skateboard_spec().compile()
  cfg = get_skateboard_cfg()
  cfg.spec_fn = curriculum.get_fixed_mount_board_spec
  fixed_entity = Entity(cfg)
  fixed = fixed_entity.spec.compile()
  assert fixed_entity.is_fixed_base and fixed_entity.is_mocap
  assert fixed.nmocap == 1 and free.nmocap == 0
  assert fixed.nbody == free.nbody == 9  # No new massless DR target.
  assert fixed.nq == free.nq - 7 and fixed.nv == free.nv - 6
  np.testing.assert_array_equal(fixed.body_mass, free.body_mass)
  np.testing.assert_array_equal(fixed.body_inertia, free.body_inertia)
  np.testing.assert_array_equal(fixed.geom_friction, free.geom_friction)
  np.testing.assert_allclose(fixed.eq_data, free.eq_data, rtol=0, atol=0)
  for i in range(fixed.njnt):
    joint = fixed.joint(i)
    other = free.joint(joint.name)
    np.testing.assert_array_equal(joint.range, other.range)
    np.testing.assert_array_equal(joint.stiffness, other.stiffness)
  free_data, fixed_data = mujoco.MjData(free), mujoco.MjData(fixed)
  mujoco.mj_forward(free, free_data)
  mujoco.mj_forward(fixed, fixed_data)
  for name in ("board", "deck", "wheel_fl", "wheel_rr"):
    np.testing.assert_allclose(fixed_data.body(name).xpos, free_data.body(name).xpos)
  assert fixed_data.body("board").xpos[2] == SkateboardParams().wheel_radius


@pytest.mark.parametrize("name", [s.name for s in curriculum.BOARD_MOUNT_STAGES])
def test_subset_reset_does_not_touch_other_worlds_or_write_fixed_root_velocity(name):
  stage = curriculum.get_board_mount_stage(name)
  raw = _reset_env(stage.fixed_board)
  curriculum.reset_board_mount_layout(
    cast(ManagerBasedRlEnv, raw),
    torch.tensor([1, 3]),
    name,
    xy_noise=0,
    yaw_noise=0,
    relative_yaw_noise=0,
  )
  seed = curriculum.board_mount_seed(stage.reset_stage)
  robot, board = raw.scene["robot"], raw.scene["board"]
  assert (robot.pose[[0, 2]] == -11).all()
  assert (board.pose[[0, 2]] == -11).all()
  assert (robot.data.joint_pos[[0, 2]] == -13).all()
  assert (board.data.joint_pos[[0, 2]] == -13).all()
  torch.testing.assert_close(
    robot.pose[[1, 3], :3], raw.scene.env_origins[[1, 3]] + torch.tensor(seed[0])
  )
  torch.testing.assert_close(
    board.pose[[1, 3], :3],
    raw.scene.env_origins[[1, 3]]
    + torch.tensor((*seed[3], SkateboardParams().wheel_radius)),
  )
  if stage.fixed_board:
    assert (board.velocity == -12).all()
  else:
    assert (board.velocity[[1, 3]] == 0).all()


def test_mixture_changes_starts_without_changing_free_board_constraint():
  torch.manual_seed(10)
  raw = _reset_env(False)
  curriculum.reset_board_mount_layout(
    cast(ManagerBasedRlEnv, raw),
    None,
    "floor_free",
    easier_start_fraction=1.0,
    xy_noise=0,
    yaw_noise=0,
    relative_yaw_noise=0,
  )
  allowed = [torch.tensor(curriculum.board_mount_seed(i)[2]) for i in (0, 1)]
  for q in raw.scene["robot"].data.joint_pos:
    assert any(torch.equal(q, target) for target in allowed)
  assert not raw.scene["board"].is_fixed_base


def test_reported_mixture_and_noise_are_the_actual_reset_distribution():
  distribution = curriculum.board_mount_start_distribution(
    "floor_free", easier_start_fraction=0.2
  )
  components = distribution["components"]
  assert [c["probability"] for c in components] == [0.1, 0.1, 0.8]
  assert sum(c["probability"] for c in components) == 1
  assert [c["xy_noise"] for c in components] == [0.003, 0.003, 0.01]
  assert [c["relative_yaw_noise"] for c in components] == [0.02, 0.02, 0.05]
  assert distribution["fixed_board"] is False
  assert distribution["full_floor_start"] is False
  assert curriculum.board_mount_start_distribution("floor_free")["full_floor_start"]
  nominal = curriculum.board_mount_start_distribution(
    "floor_free", xy_noise=0, yaw_noise=0, relative_yaw_noise=0
  )
  assert all(
    c["xy_noise"] == c["yaw_noise"] == c["relative_yaw_noise"] == 0
    for c in nominal["components"]
  )


def test_all_curriculum_seed_joints_have_the_selected_interior_margin():
  model = get_spec().compile()
  ranges = np.stack([model.joint(name).range for name in JOINT_NAMES])
  for stage in range(3):
    q = np.asarray(curriculum.board_mount_seed(stage)[2])
    clearance = np.minimum(q - ranges[:, 0], ranges[:, 1] - q)
    assert clearance.min() >= 0.02


@pytest.mark.parametrize("value", (-0.01, 1.01, float("nan"), float("inf")))
def test_invalid_mixture_is_rejected(value):
  with pytest.raises(ValueError, match="easier_start_fraction"):
    curriculum.reset_board_mount_layout(
      cast(ManagerBasedRlEnv, _reset_env(False)),
      None,
      "floor_free",
      easier_start_fraction=value,
    )


def test_stage_constraint_mismatch_is_rejected_before_any_reset_write():
  raw = _reset_env(False)
  with pytest.raises(ValueError, match="root constraint disagree"):
    curriculum.reset_board_mount_layout(
      cast(ManagerBasedRlEnv, raw), None, "settle_fixed"
    )
  assert (raw.scene["robot"].pose == -11).all()


def test_margin_penalty_is_interior_anticipatory_and_normalized():
  q = torch.zeros(4, 12)
  q[:, 0] = torch.tensor((0.47, 0.48, 0.49, 0.5))
  limits = torch.tensor((-0.5, 0.5)).expand(4, 12, 2)
  raw = SimpleNamespace(
    scene={
      "robot": SimpleNamespace(
        data=SimpleNamespace(
          joint_pos=q,
          joint_pos_limits=limits,
        )
      )
    }
  )
  result = curriculum.board_mount_joint_margin(cast(ManagerBasedRlEnv, raw))
  torch.testing.assert_close(
    result, torch.tensor((0.0, 0.0, 0.25, 1.0)), atol=2e-6, rtol=0
  )


def test_alignment_has_signal_before_contact_and_is_bounded(monkeypatch):
  monkeypatch.setattr(
    curriculum,
    "mount_metrics",
    lambda env: {
      "offset_error": torch.tensor(((0.0, 0.0), (0.04, 0.0), (0.0, 0.025), (0.0, 0.0))),
      "yaw_error": torch.zeros(4),
      "stable": torch.zeros(4, dtype=torch.bool),
    },
  )
  raw = SimpleNamespace(
    device="cpu",
    scene={
      "robot": SimpleNamespace(
        data=SimpleNamespace(
          projected_gravity_b=torch.tensor(
            ((0.0, 0.0, -1.0), (0.0, 0.0, -1.0), (0.0, 0.0, -1.0), (0.0, 0.0, 1.0))
          ),
        )
      )
    },
  )
  value = curriculum.board_mount_alignment(cast(ManagerBasedRlEnv, raw))
  torch.testing.assert_close(
    value, torch.tensor((1.0, np.exp(-1), np.exp(-1), 0.0), dtype=torch.float32)
  )


@pytest.mark.parametrize("play", (False, True))
def test_new_task_configs_preserve_evaluation_goal_and_sensor_noise(play):
  legacy = pupper_skate_mount_env_cfg(play=play, stage=2)
  for stage in curriculum.BOARD_MOUNT_STAGES:
    cfg = pupper_skate_mount_board_env_cfg(play=play, stage=stage.name)
    assert cfg.episode_length_s == legacy.episode_length_s == 15
    assert cfg.terminations["mount_success"] == legacy.terminations["mount_success"]
    assert "mount_joint_limit_violation" not in cfg.terminations
    assert cfg.events["reset_mount"].params["easier_start_fraction"] == 0
    assert cfg.observations["actor"].history_length == 4
    assert cfg.observations["actor"].terms["policy"].params["add_noise"] is True
    old_actor = pupper_skate_mount_env_cfg(play=play, stage=stage.reset_stage)
    expected_latency = (
      old_actor.observations["actor"].terms["policy"].params["imu_latency_distribution"]
    )
    assert len(expected_latency) > 1
    assert (
      cfg.observations["actor"].terms["policy"].params["imu_latency_distribution"]
      == expected_latency
    )
    assert not cfg.observations["actor"].enable_corruption
    assert cfg.rewards["board_mount_alignment"].weight == 2
    assert cfg.rewards["board_mount_joint_margin"].params["margin_rad"] == 0.02
  assert "board_mount_alignment" not in legacy.rewards
  assert "board_mount_joint_margin" not in legacy.rewards
