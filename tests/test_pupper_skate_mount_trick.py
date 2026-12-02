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
  assert 4.0 <= skate_mount.SETTLE_S <= 8.0
  assert r["max_ik_error_m"] < 0.002
  assert r["lowest_foot_bottom_m"] > -0.001
  assert r["lowest_body_point_m"] > -0.001
  assert r["max_joint_speed_rad_s"] < 15.0
  assert r["fraction_of_joint_samples_at_limit"] == 0.0


def test_mount_starts_at_the_stand(mount_motion):
  # md.stand is the default pose re-solved at STAND_HEIGHT: within 0.01 rad.
  np.testing.assert_allclose(mount_motion.joint_pos[0], DEFAULT_POSE, atol=0.01)
  np.testing.assert_allclose(
    mount_motion.root_pos[0], (0.0, 0.0, md.STAND_HEIGHT), atol=1e-6
  )


def test_mount_ends_in_the_split_stance_at_the_ride_offset(mount_motion):
  settle = round(skate_mount.SETTLE_S * skate_mount.FPS)
  for frame in (settle, -1):
    np.testing.assert_allclose(
      mount_motion.joint_pos[frame], SKATE_SPLIT_POSE, atol=2e-3
    )
  board = np.array(skate_mount.BOARD_START)
  offset = board - mount_motion.root_pos[-1, :2]
  np.testing.assert_allclose(offset, SKATE_SPLIT_BOARD_OFFSET, atol=1e-6)


def test_mount_keeps_the_centre_of_mass_over_the_feet(mount_motion):
  assert skate_mount.support_margins(mount_motion).min() > 0.01


def test_mount_joint_limits_and_speeds(mount_motion):
  k = md.kinematics()
  assert (mount_motion.joint_pos > k.lower).all()
  assert (mount_motion.joint_pos < k.upper).all()
  speed = np.abs(np.diff(mount_motion.joint_pos, axis=0)) * mount_motion.fps
  assert speed.max() < 15.0


def test_committed_motion_file_matches_the_design(mount_motion):
  data = np.load(skate_mount.HERE / "skate_mount.npz")
  np.testing.assert_allclose(data["joint_pos"], mount_motion.joint_pos, atol=1e-5)
