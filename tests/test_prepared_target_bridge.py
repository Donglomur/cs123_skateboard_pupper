"""Prepared activation transport checks with fake libraries; no native execution."""

from __future__ import annotations

import ctypes as ct
import importlib.util
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
  "prepared_target_bridge_under_test",
  ROOT / "skateboard/tools/board_handoff/bridge.py",
)
if SPEC is None or SPEC.loader is None:
  raise ImportError("cannot load isolated bridge source")
bridge = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = bridge
SPEC.loader.exec_module(bridge)


def sample():
  return bridge.BoardAwareInput(
    angular_velocity_body=np.asarray([0.1, -0.2, 0.3], np.float32),
    projected_gravity_body=np.asarray([0, 0, -1], np.float32),
    joint_position_relative_home=np.arange(12, dtype=np.float32) * 0.002,
    joint_velocity=np.arange(12, dtype=np.float32) * 0.03,
    deck_position_body=np.asarray([0.01, 0.23, 0.1], np.float32),
    deck_rotation_columns=np.asarray([1, 0, 0, 0, 1, 0], np.float32),
    foot_positions_body=np.arange(12, dtype=np.float32) * 0.01,
    support_flags=np.asarray([0, 0, 1, 1], np.float32),
    board_stamp_s=0.0,
    contact_stamp_s=0.0,
    tilt_rad=0.1,
    angular_speed_rad_s=0.2,
    max_joint_speed_rad_s=0.3,
    max_pose_error_rad=0.08,
    imu_age_s=0.0,
    joy_age_s=0.0,
  )


class PreparedActivationTransport(unittest.TestCase):
  def setUp(self):
    self.library = SimpleNamespace(
      ba_activate=mock.Mock(return_value=1),
      ba_activate_prepared=mock.Mock(return_value=1),
      ba_last_error=mock.Mock(return_value=b"rejected prepared activation"),
      ba_destroy=mock.Mock(),
    )
    self.control = object.__new__(bridge.BoardAwareControl)
    self.control._handle = 1234
    self.control._library = self.library
    self.addCleanup(self.control.close)
    self.actual = np.linspace(-0.35, 0.47, 12, dtype=np.float64)
    self.previous = np.asarray([0.26, 0.0, -0.52, -0.26, 0.0, 0.52] * 2, np.float32)
    self.sensor = sample()

  def test_two_roles_and_real_sensor_features_remain_distinct(self):
    received = {}

    def activate(handle, now, q_pointer, target_pointer, input_pointer):
      received["handle"] = handle
      received["now"] = now
      received["actual"] = np.ctypeslib.as_array(q_pointer, shape=(12,)).copy()
      received["previous"] = np.ctypeslib.as_array(target_pointer, shape=(12,)).copy()
      encoded = ct.cast(input_pointer, ct.POINTER(bridge._Input)).contents
      received["sensor"] = bytes(encoded)
      return 1

    self.library.ba_activate_prepared.side_effect = activate
    self.control.activate_prepared(0.0, self.actual, self.previous, self.sensor)
    self.assertEqual(received["handle"], 1234)
    self.assertEqual(received["now"], 0.0)
    np.testing.assert_array_equal(received["actual"], self.actual.astype(np.float32))
    np.testing.assert_array_equal(received["previous"], self.previous)
    self.assertFalse(np.array_equal(received["actual"], received["previous"]))
    self.assertEqual(received["sensor"], bytes(self.sensor._as_c()))
    self.library.ba_activate.assert_not_called()

  def test_old_activation_still_uses_only_original_abi(self):
    captured = {}

    def activate(handle, now, target_pointer, input_pointer):
      captured["target"] = np.ctypeslib.as_array(target_pointer, shape=(12,)).copy()
      return 1

    self.library.ba_activate.side_effect = activate
    self.control.activate(0.0, self.actual, self.sensor)
    np.testing.assert_array_equal(captured["target"], self.actual.astype(np.float32))
    self.library.ba_activate_prepared.assert_not_called()

  def test_bad_actual_shape_never_reaches_either_activation(self):
    with self.assertRaisesRegex(ValueError, "shape"):
      self.control.activate_prepared(0.0, self.actual[:11], self.previous, self.sensor)
    self.library.ba_activate_prepared.assert_not_called()
    self.library.ba_activate.assert_not_called()

  def test_bad_target_shape_never_reaches_either_activation(self):
    with self.assertRaisesRegex(ValueError, "shape"):
      self.control.activate_prepared(
        0.0, self.actual, self.previous.reshape(3, 4), self.sensor
      )
    self.library.ba_activate_prepared.assert_not_called()
    self.library.ba_activate.assert_not_called()

  def test_bad_sensor_transport_never_falls_back(self):
    malformed = replace(self.sensor, joint_velocity=[0.0] * 11)
    with self.assertRaisesRegex(ValueError, "joint_velocity"):
      self.control.activate_prepared(0.0, self.actual, self.previous, malformed)
    self.library.ba_activate_prepared.assert_not_called()
    self.library.ba_activate.assert_not_called()

  def test_native_rejection_propagates_without_default_fallback(self):
    self.library.ba_activate_prepared.return_value = 0
    with self.assertRaisesRegex(bridge.BoardBridgeError, "rejected prepared"):
      self.control.activate_prepared(0.0, self.actual, self.previous, self.sensor)
    self.library.ba_activate_prepared.assert_called_once()
    self.library.ba_activate.assert_not_called()

  def test_nonfinite_values_reach_core_for_latched_rejection_without_clipping(self):
    self.actual[3] = float("nan")
    self.previous[7] = float("inf")
    observed = {}

    def reject(handle, now, q_pointer, target_pointer, input_pointer):
      observed["actual"] = np.ctypeslib.as_array(q_pointer, shape=(12,)).copy()
      observed["previous"] = np.ctypeslib.as_array(target_pointer, shape=(12,)).copy()
      return 0

    self.library.ba_activate_prepared.side_effect = reject
    with self.assertRaises(bridge.BoardBridgeError):
      self.control.activate_prepared(0.0, self.actual, self.previous, self.sensor)
    self.assertTrue(np.isnan(observed["actual"][3]))
    self.assertTrue(np.isposinf(observed["previous"][7]))
    self.library.ba_activate.assert_not_called()

  def test_closed_control_rejects_without_any_call(self):
    self.control._handle = None
    with self.assertRaisesRegex(bridge.BoardBridgeError, "closed"):
      self.control.activate_prepared(0.0, self.actual, self.previous, self.sensor)
    self.library.ba_activate_prepared.assert_not_called()


class PreparedAbiAdmission(unittest.TestCase):
  def setUp(self):
    self.owner = object.__new__(bridge.Bridge)
    self.owner._loaded = None
    self.owner._loaded_key = None
    self.owner._loaded_sha256 = None
    self.owner._built_key = None
    self.owner._built_sha256 = None
    self.owner.probe = mock.Mock(
      return_value={
        "cache_valid": True,
        "cache_key": "fake-key",
        "library_sha256": "fake-sha",
        "library_path": str(ROOT / "validation/fake-key/never-created.dylib"),
      }
    )
    self.owner.build = mock.Mock(side_effect=AssertionError("build is forbidden"))
    names = (
      "ba_input_size",
      "ba_snapshot_size",
      "ba_last_error",
      "ba_make_frame",
      "ba_compose_target",
      "ba_effective_action",
      "ba_create",
      "ba_destroy",
      "ba_deactivate",
      "ba_activate",
      "ba_activate_prepared",
      "ba_prepare",
      "ba_complete",
      "ba_commit_applied",
      "ba_fail",
      "ba_history",
      "ba_history_size",
      "ba_snapshot",
    )
    self.library = SimpleNamespace(**{name: mock.Mock() for name in names})
    self.library.ba_input_size.return_value = ct.sizeof(bridge._Input)
    self.library.ba_snapshot_size.return_value = ct.sizeof(bridge._Snapshot)
    self.addCleanup(mock.patch.stopall)
    self.load = mock.patch.object(bridge.ct, "CDLL", return_value=self.library).start()
    mock.patch.object(bridge, "_hash", return_value="fake-sha").start()

  def test_explicit_two_array_signature_is_required(self):
    self.assertIs(self.owner._lib(), self.library)
    self.assertEqual(
      self.library.ba_activate_prepared.argtypes,
      [
        ct.c_void_p,
        ct.c_double,
        ct.POINTER(ct.c_float),
        ct.POINTER(ct.c_float),
        ct.POINTER(bridge._Input),
      ],
    )
    self.assertIs(self.library.ba_activate_prepared.restype, ct.c_int)
    self.assertEqual(len(self.library.ba_activate.argtypes), 4)
    self.owner.build.assert_not_called()
    self.library.ba_activate_prepared.assert_not_called()
    self.library.ba_activate.assert_not_called()

  def test_old_library_missing_prepared_symbol_is_not_admitted(self):
    del self.library.ba_activate_prepared
    with self.assertRaisesRegex(
      bridge.BoardBridgeError, "required ABI symbol: ba_activate_prepared"
    ):
      self.owner._lib()
    self.assertIsNone(self.owner._loaded)
    self.assertIsNone(self.owner._loaded_sha256)
    self.owner.build.assert_not_called()
    self.library.ba_activate.assert_not_called()


if __name__ == "__main__":
  unittest.main()
