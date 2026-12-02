"""Tests for the skateboard-mount tracking task on the caster board."""

import numpy as np
import torch

from mjlab.tasks.tracking.config.pupper.export_trick import TRICK_OBS_COMPONENTS
from mjlab.tasks.tracking.config.pupper.skate_mount_env_cfg import (
  SKATE_MOUNT_MOTION,
  WHEEL_STOP_HEIGHT,
  WHEEL_STOP_HEIGHT_RANGE,
  pupper_skate_mount_tracking_env_cfg,
  wheel_stop_spec,
)
from mjlab.tasks.tracking.config.pupper.tricks import skate_mount
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.mdp.commands import MotionLoader


def test_tracking_task_keeps_the_trick_contract():
  cfg = pupper_skate_mount_tracking_env_cfg()
  actor = list(cfg.observations["actor"].terms)
  assert actor == [
    "command",
    "motion_anchor_ori_b",
    "base_ang_vel",
    "joint_pos",
    "joint_vel",
    "actions",
  ]
  assert len(actor) == len(TRICK_OBS_COMPONENTS)
  motion = cfg.commands["motion"]
  assert isinstance(motion, MotionCommandCfg)
  assert motion.sampling_mode == "start"
  assert motion.motion_file == SKATE_MOUNT_MOTION
  assert set(cfg.scene.entities) == {"robot", "board", "wheel_stop"}
  assert "board_tipped" in cfg.terminations
  assert cfg.rewards["mounted"].weight > 0


def test_tracking_episode_ends_before_the_reference_wraps():
  cfg = pupper_skate_mount_tracking_env_cfg()
  step_dt = cfg.sim.mujoco.timestep * cfg.decimation
  frames = len(np.load(SKATE_MOUNT_MOTION)["joint_pos"])
  assert cfg.episode_length_s / step_dt < frames - 1


def test_tracking_play_cfg_builds():
  cfg = pupper_skate_mount_tracking_env_cfg(play=True)
  assert "push_robot" not in cfg.events
  assert cfg.events["reset_board"].params["board_offset"] == skate_mount.BOARD_START


def test_wheel_stop_is_off_unless_asked_for():
  make = pupper_skate_mount_tracking_env_cfg
  off = make().events["reset_board"].params["stop_height_range"]
  assert max(off) < 0.0  # the strips are under the floor
  train = make(wheel_stop=True).events["reset_board"].params["stop_height_range"]
  play = make(play=True, wheel_stop=True).events["reset_board"].params
  assert train == WHEEL_STOP_HEIGHT_RANGE
  assert train[0] < 0.0 < WHEEL_STOP_HEIGHT < train[1]  # some floors have no stop
  assert play["stop_height_range"] == (WHEEL_STOP_HEIGHT, WHEEL_STOP_HEIGHT)


def test_tracking_floor_is_carpet_first():
  cfg = pupper_skate_mount_tracking_env_cfg()
  low, high = cfg.events["wheel_drag"].params["scale_range"]
  assert low <= 1.0 and high >= 10.0
  board = cfg.events["reset_board"].params
  assert board["x_range"] == (-0.02, 0.02) and board["y_range"] == (-0.02, 0.02)
  assert board["yaw_range"] == (-0.1, 0.1)
  caster = cfg.events["reset_caster_swivel"].params["position_range"]
  assert caster[0] < -3.1 and caster[1] > 3.1


def test_wheel_stop_is_two_strips_with_tops_at_the_body_origin():
  model = wheel_stop_spec().compile()
  assert model.ngeom == 2
  tops = model.geom_pos[:, 2] + model.geom_size[:, 2]
  np.testing.assert_allclose(tops, 0.0, atol=1e-9)
  assert model.geom_pos[0, 0] == -model.geom_pos[1, 0] > 0.0


def test_reference_carries_the_feed_forward_and_resets_use_the_design():
  # The actor (and the exported trick) sees the commanded angles; a reset puts
  # the robot at the designed ones, which the body arrays were made from.
  loader = MotionLoader(SKATE_MOUNT_MOTION, torch.tensor([0]))
  np.testing.assert_allclose(
    loader.joint_pos.numpy(), skate_mount.pd_targets(), atol=1e-5
  )
  np.testing.assert_allclose(
    loader.reset_joint_pos.numpy(), skate_mount.build().joint_pos, atol=1e-5
  )
