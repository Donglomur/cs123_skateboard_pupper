"""Tests for the skateboard-mount trick (tricks/skate_mount.py)."""

import numpy as np
import pytest

from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import (
  DEFAULT_POSE,
  SKATE_SPLIT_BOARD_OFFSET,
  SKATE_SPLIT_POSE,
)
from mjlab.tasks.tracking.config.pupper import motion_design as md
from mjlab.tasks.tracking.config.pupper.tricks import skate_mount


@pytest.fixture(scope="module")
def mount_motion():
  return skate_mount.build()


def test_mount_motion_is_clean(mount_motion):
  r = mount_motion.report
  assert r["duration_s"] == pytest.approx(
    skate_mount.SETTLE_S + skate_mount.SETTLE_HOLD_S
  )
  assert 4.0 <= skate_mount.SETTLE_S <= 14.0
  assert r["max_ik_error_m"] < 0.002
  assert r["lowest_foot_bottom_m"] > -0.001
  assert r["lowest_body_point_m"] > -0.001
  assert r["max_joint_speed_rad_s"] < 15.0
  assert r["fraction_of_joint_samples_at_limit"] == 0.0


def test_mount_starts_at_the_stand(mount_motion):
  # md.stand is the default pose re-solved at STAND_HEIGHT: within 0.01 rad.
  np.testing.assert_allclose(mount_motion.joint_pos[0], DEFAULT_POSE, atol=0.01)
  np.testing.assert_allclose(
    mount_motion.root_pos[0], (0.0, 0.0, md.STAND_HEIGHT), atol=1e-3
  )


def test_mount_ends_near_the_split_stance_at_the_ride_offset(mount_motion):
  # The teammate's end pose: inside the mount readiness window (joint RMS 0.3,
  # board within 3 cm fore-aft and 2.5 cm lateral of the ride's offset).
  settle = round(skate_mount.SETTLE_S * skate_mount.FPS)
  for frame in (settle, -1):
    error = mount_motion.joint_pos[frame] - np.array(SKATE_SPLIT_POSE)
    assert np.abs(error).max() < 0.16
    assert np.sqrt((error**2).mean()) < 0.12
  board = np.array(skate_mount.BOARD_START)
  offset = board - mount_motion.root_pos[-1, :2]
  np.testing.assert_allclose(offset, SKATE_SPLIT_BOARD_OFFSET, atol=0.008)


def test_mount_keeps_the_centre_of_mass_over_the_feet(mount_motion):
  assert skate_mount.support_margins(mount_motion).min() > 0.01


def test_mount_joint_limits_and_speeds(mount_motion):
  k = md.kinematics()
  assert (mount_motion.joint_pos > k.lower).all()
  assert (mount_motion.joint_pos < k.upper).all()
  speed = np.abs(np.diff(mount_motion.joint_pos, axis=0)) * mount_motion.fps
  assert speed.max() < 15.0


def test_committed_motion_file_matches_the_design(mount_motion):
  # The joint reference (what the actor sees and the trick exports) is the
  # commanded angles and their rate; resets start from the designed angles.
  data = np.load(skate_mount.HERE / "skate_mount.npz")
  targets = skate_mount.pd_targets()
  np.testing.assert_allclose(data["joint_pos"], targets, atol=1e-5)
  rate = np.gradient(targets, 1.0 / skate_mount.FPS, axis=0)
  np.testing.assert_allclose(data["joint_vel"], rate, atol=1e-4)
  np.testing.assert_allclose(
    data["joint_pos_kinematic"], mount_motion.joint_pos, atol=1e-5
  )


def test_commanded_angles_stay_inside_limits_and_speeds(mount_motion):
  k = md.kinematics()
  targets = skate_mount.pd_targets()
  assert (targets > k.lower + 0.02).all()
  assert (targets < k.upper - 0.02).all()
  speed = np.abs(np.diff(targets, axis=0)) * skate_mount.FPS
  assert speed.max() < 15.0
  # At the stand the feed-forward is small: resets use the designed angles.
  assert np.abs(targets[0] - mount_motion.joint_pos[0]).max() < 0.08


def test_deck_feet_land_near_the_centre_line_and_stay(mount_motion):
  # Board frame y of the left feet once down: within 1.5 cm of the centre line
  # (the front foot is 1.4 cm on the dog's side), and they do not move again.
  feet = skate_mount.foot_path()
  for leg, down_s in ((1, 4.4), (3, 12.5)):
    rows = feet[round(down_s * skate_mount.FPS) :, leg]
    assert np.abs(rows[:, 1] - skate_mount.BOARD_START[1]).max() < 0.015
    assert np.ptp(rows[:, :2], axis=0).max() < 1e-4


def test_stance_stays_wide(mount_motion):
  # Never both right feet stepped in while both left feet are on the floor:
  # that 11.5 cm stance rolls over under the leg gains (task 26).
  feet = skate_mount.foot_path()
  width = feet[:, (1, 3), 1].max(axis=1) - feet[:, (0, 2), 1].min(axis=1)
  assert width.min() > 0.19


def test_pd_targets_add_a_bounded_feed_forward(mount_motion):
  targets = skate_mount.pd_targets()
  assert targets.shape == mount_motion.joint_pos.shape
  assert np.abs(targets - mount_motion.joint_pos).max() < 0.3
