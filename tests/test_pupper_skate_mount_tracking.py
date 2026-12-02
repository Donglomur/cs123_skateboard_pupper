"""Tests for the skateboard-mount tracking task on the caster board."""

import numpy as np

from mjlab.tasks.tracking.config.pupper.export_trick import TRICK_OBS_COMPONENTS
from mjlab.tasks.tracking.config.pupper.skate_mount_env_cfg import (
  SKATE_MOUNT_MOTION,
  pupper_skate_mount_tracking_env_cfg,
)
from mjlab.tasks.tracking.config.pupper.tricks import skate_mount
from mjlab.tasks.tracking.mdp import MotionCommandCfg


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
  assert set(cfg.scene.entities) == {"robot", "board"}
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
