"""ABI 3 yaw-hold transport checks, without policy models or simulation.

Native checks require an explicitly supplied, already built cache. They cannot
compile or silently substitute an older ABI artifact.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from skateboard.tools.board_handoff import bridge


def sample(now=0.0):
  return bridge.BoardAwareInput(
    angular_velocity_body=np.zeros(3, np.float32),
    projected_gravity_body=np.asarray([0, 0, -1], np.float32),
    joint_position_relative_home=np.zeros(12, np.float32),
    joint_velocity=np.zeros(12, np.float32),
    deck_position_body=np.asarray([0, 0.23, 0.1], np.float32),
    deck_rotation_columns=np.asarray([1, 0, 0, 0, 1, 0], np.float32),
    foot_positions_body=np.zeros(12, np.float32),
    support_flags=np.ones(4, np.float32),
    board_stamp_s=now,
    contact_stamp_s=now,
    tilt_rad=0,
    angular_speed_rad_s=0,
    max_joint_speed_rad_s=0,
    max_pose_error_rad=0,
    imu_age_s=0,
    joy_age_s=0,
  )


ARRAYS = (
  np.zeros(12),
  -np.ones(12),
  np.ones(12),
  np.full(12, 0.1),
  np.full(12, 0.75),
)


class YawHoldTransportTests(unittest.TestCase):
  def test_input_and_policy_states_have_no_alignment_extension(self):
    self.assertEqual(bridge.ABI_VERSION, 3)
    self.assertEqual(
      [x.name for x in bridge.Policy], ["HOLD", "MOUNT", "RIDER", "FAULT"]
    )
    self.assertEqual(
      [x.name for x in bridge.Stage],
      ["MOUNTING", "READY", "BLENDING", "RIDING", "FAULT"],
    )
    self.assertEqual(bridge._Input._fields_[-1][0], "joy_age_s")
    value = sample()._as_c()
    np.testing.assert_array_equal(np.asarray(value.requested_commands), np.zeros(3))

  def test_profile_is_disabled_unless_explicitly_selected(self):
    library = mock.Mock()
    library.ba_create.return_value = 1
    owner = mock.Mock()
    owner._lib.return_value = library
    for selected in (None, False, True):
      kwargs = {} if selected is None else {"board_relative_yaw_hold": selected}
      with bridge.BoardAwareControl(owner, *ARRAYS, **kwargs):
        self.assertEqual(len(library.ba_create.call_args.args), 9)
        self.assertEqual(library.ba_create.call_args.args[-1], selected is True)
        self.assertFalse(library.ba_create.call_args.args[-2])

  def test_snapshot_keeps_current_commands_separate_from_committed_state(self):
    library = mock.Mock()
    library.ba_create.return_value = 1
    owner = mock.Mock()
    owner._lib.return_value = library

    def populate(_handle, output):
      value = ct.cast(output, ct.POINTER(bridge._Snapshot)).contents
      value.policy = int(bridge.Policy.RIDER)
      value.stage = int(bridge.Stage.RIDING)
      value.yaw_hold_enabled = value.yaw_hold_active = value.yaw_source_valid = 1
      value.yaw_diagnostics_committed = 0
      value.yaw_error_rad = -0.3
      value.yaw_filtered_error_rad = -0.1
      value.yaw_preslew_command_rad_s = -0.08
      value.yaw_command_rad_s = -0.004
      value.yaw_source_age_s = 0.02
      value.yaw_committed_filtered_error_rad = -0.02
      value.yaw_committed_command_rad_s = 0
      value.effective_commands = (ct.c_float * 3)(0, 0, -0.004)
      return 1

    library.ba_snapshot.side_effect = populate
    with bridge.BoardAwareControl(
      owner, *ARRAYS, board_relative_yaw_hold=True
    ) as control:
      got = control.snapshot()
    self.assertTrue(got["yaw_hold_enabled"])
    self.assertTrue(got["yaw_hold_active"])
    self.assertTrue(got["yaw_source_valid"])
    self.assertFalse(got["yaw_diagnostics_committed"])
    self.assertEqual(got["yaw_error_rad"], -0.3)
    self.assertEqual(got["yaw_filtered_error_rad"], -0.1)
    self.assertEqual(got["yaw_preslew_command_rad_s"], -0.08)
    self.assertEqual(got["yaw_command_rad_s"], -0.004)
    self.assertEqual(got["yaw_source_age_s"], 0.02)
    self.assertEqual(got["yaw_committed_filtered_error_rad"], -0.02)
    self.assertEqual(got["yaw_committed_command_rad_s"], 0)
    np.testing.assert_array_equal(
      got["effective_commands"], np.asarray([0, 0, -0.004], np.float32)
    )
    self.assertEqual(got["effective_commands"].dtype, np.float32)

  def test_inactive_unobserved_diagnostics_are_nullable_not_fabricated_zero(self):
    library = mock.Mock()
    library.ba_create.return_value = 1
    owner = mock.Mock()
    owner._lib.return_value = library

    def populate(_handle, output):
      value = ct.cast(output, ct.POINTER(bridge._Snapshot)).contents
      value.yaw_error_rad = math.nan
      value.yaw_source_age_s = math.nan
      return 1

    library.ba_snapshot.side_effect = populate
    with bridge.BoardAwareControl(owner, *ARRAYS) as control:
      got = control.snapshot()
    self.assertIsNone(got["yaw_error_rad"])
    self.assertIsNone(got["yaw_source_age_s"])
    self.assertEqual(got["yaw_command_rad_s"], 0)
    self.assertFalse(got["yaw_hold_active"])

  def test_loader_rejects_missing_or_wrong_abi_before_layout_symbols(self):
    class Library:
      def __init__(self, version):
        self.version, self.requested = version, []

      def __getattr__(self, name):
        self.requested.append(name)
        if name == "ba_abi_version" and self.version is not None:
          return mock.Mock(return_value=self.version)
        raise AttributeError(name)

    with tempfile.TemporaryDirectory() as temp:
      path = Path(temp) / "fake-library"
      path.write_bytes(b"transport-only fixture, never loaded natively")
      owner = object.__new__(bridge.Bridge)
      owner._loaded = owner._loaded_key = owner._loaded_sha256 = None
      owner._built_key = owner._built_sha256 = None
      owner.probe = lambda: {
        "cache_key": "fixture",
        "cache_valid": True,
        "library_path": str(path),
        "library_sha256": bridge._hash(path),
      }
      for version in (None, 1, 2, 4):
        library = Library(version)
        with (
          self.subTest(version=version),
          mock.patch.object(bridge.ct, "CDLL", return_value=library),
        ):
          with self.assertRaisesRegex(bridge.BoardBridgeError, "ABI"):
            owner._lib()
        self.assertEqual(library.requested, ["ba_abi_version"])
        self.assertIsNone(owner._loaded)

  def test_cache_manifest_requires_abi3_even_with_matching_binary_hash(self):
    identity = {"format_version": 1, "abi_version": 3}
    with tempfile.TemporaryDirectory() as temp:
      path = Path(temp)
      library = path / "bridge-fixture"
      library.write_bytes(b"fixture")
      metadata = {
        "identity": identity,
        "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
      }
      for version in (None, 1, 2, 3):
        value = dict(metadata)
        if version is not None:
          value["abi_version"] = version
        (path / "manifest.json").write_text(json.dumps(value))
        self.assertEqual(
          bridge.Bridge._cache_valid(path, identity, library), version == 3
        )


class YawHoldNativeTransportTests(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cache, deploy = (
      os.environ.get("BOARD_YAW_HOLD_CACHE"),
      os.environ.get("BOARD_HANDOFF_DEPLOY_REPO"),
    )
    if not cache or not deploy:
      raise unittest.SkipTest(
        "explicit already-built yaw-hold cache and companion required"
      )
    cls.owner = bridge.Bridge(Path(deploy), cache_dir=Path(cache))
    if not cls.owner.probe()["cache_valid"]:
      raise AssertionError("tests require a verified existing native cache")
    cls.owner.build = mock.Mock(side_effect=AssertionError("implicit build prohibited"))

  def test_actual_abi_version_layout_and_profile_flag(self):
    library = self.owner._lib()
    self.assertEqual(library.ba_abi_version(), 3)
    self.assertEqual(library.ba_input_size(), ct.sizeof(bridge._Input))
    self.assertEqual(library.ba_snapshot_size(), ct.sizeof(bridge._Snapshot))
    for enabled in (False, True):
      with self.owner.create_control(
        *ARRAYS, board_relative_yaw_hold=enabled
      ) as control:
        control.activate(0, np.zeros(12, np.float32), sample())
        got = control.snapshot()
        self.assertEqual(got["yaw_hold_enabled"], enabled)
        self.assertFalse(got["yaw_hold_active"])
        self.assertEqual(got["yaw_committed_filtered_error_rad"], 0)
        self.assertEqual(got["yaw_committed_command_rad_s"], 0)
        np.testing.assert_array_equal(got["effective_commands"], np.zeros(3))

  def test_actual_raw_motion_command_is_not_generated_feedback(self):
    value = sample()
    value.requested_commands = np.asarray([0, 0, 0.01], np.float32)
    for enabled in (False, True):
      with self.owner.create_control(
        *ARRAYS, board_relative_yaw_hold=enabled
      ) as control:
        control.activate(0, np.zeros(12, np.float32), sample())
        with self.assertRaisesRegex(bridge.BoardBridgeError, "neutral commands"):
          control.prepare(0, value)
        self.assertEqual(control.snapshot()["stage"], bridge.Stage.FAULT)


if __name__ == "__main__":
  unittest.main()
