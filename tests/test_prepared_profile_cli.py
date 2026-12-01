"""Prepared walking profile admission with inert fixtures; no native execution."""

from __future__ import annotations

import builtins
import hashlib
import json
import unittest
from dataclasses import replace
from unittest.mock import patch

import test_board_button_cli as fixtures
import test_board_walking_cli as walking_fixtures
from test_board_button_cli import cli, sha

PROFILE = "walking_prepared_measured_q_20ms_sim_v1"
YAW_PROFILE = "board_relative_yaw_hold_v1"
PROTOCOL = "board_aware_cpp_walking_prepared_measured_q_board_relative_yaw_hold_v1"
MOUNT_SHA = "9dd6d0ec1439ad7b8935a11b366545de04769c8ac8d46f6d170015734c9d52cc"


class PreparedProfileCliTests(unittest.TestCase):
  # Reuse fixture construction without inheriting the old tests.
  args = fixtures.PortableCliUnitTests.args
  config = fixtures.PortableCliUnitTests.config
  walking_args = walking_fixtures.WalkingCliTests.walking_args

  def setUp(self):
    walking_fixtures.WalkingCliTests.setUp(self)

  def prepared_args(self):
    return self.walking_args("walking") + [
      "--startup-profile",
      PROFILE,
      "--rider-control-profile",
      YAW_PROFILE,
    ]

  def test_closed_profile_requires_full_walking_and_yaw_hold(self):
    config, check = cli.parse_config(self.prepared_args())
    self.assertTrue(check)
    self.assertTrue(config.prepared_walking_entry)
    self.assertEqual(config.mount_fade_s, 0.02)
    self.assertEqual(cli.controller_protocol(config), PROTOCOL)
    for changed in (
      replace(config, entry_mode="nominal"),
      replace(config, entry_mode="walking-preparation"),
      replace(config, rider_control_profile="nominal_neutral"),
      replace(config, rider_control_profile="unknown"),
    ):
      with (
        self.subTest(config=changed),
        self.assertRaisesRegex(
          ValueError, "requires full walking entry and board-relative yaw hold"
        ),
      ):
        _ = changed.mount_fade_s

  def test_selected_defaults_and_explicit_caps_are_distinct(self):
    config, _ = cli.parse_config(self.prepared_args())
    self.assertEqual(
      (config.max_control_steps, config.max_physics_steps, config.max_wall_seconds),
      (1975, 9875, 300),
    )
    config, _ = cli.parse_config(
      self.prepared_args()
      + ["--max-control-steps", "800", "--max-physics-steps", "4000"]
    )
    self.assertEqual((config.max_control_steps, config.max_physics_steps), (800, 4000))
    for args, expected in (
      (self.args(), (1400, 7000)),
      (self.walking_args("walking"), (1400, 7000)),
      (self.walking_args(), (650, 3250)),
    ):
      with self.subTest(args=args):
        previous, _ = cli.parse_config(args)
        self.assertFalse(previous.prepared_walking_entry)
        self.assertEqual(
          (previous.max_control_steps, previous.max_physics_steps), expected
        )

  def test_wrong_actor_hash_stops_before_bridge_probe(self):
    config, _ = cli.parse_config(self.prepared_args())
    self.assertEqual(cli.PREPARED_MOUNT_POLICY_SHA256, MOUNT_SHA)
    with self.assertRaisesRegex(ValueError, "calibrated, unchanged mount policy"):
      cli.preflight(config)
    self.probe_mock.assert_not_called()
    self.assertFalse(self.output.exists())

  def test_preflight_binds_calibration_and_truthful_selected_sequence(self):
    config, _ = cli.parse_config(self.prepared_args())
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
      if name.split(".")[0] in {"mujoco", "torch", "mjlab"}:
        raise AssertionError(f"preflight imported a runtime: {name}")
      return original_import(name, *args, **kwargs)

    with (
      patch.object(cli, "PREPARED_MOUNT_POLICY_SHA256", sha(self.mount)),
      patch("builtins.__import__", side_effect=guarded_import),
    ):
      data = cli.preflight(config)
    manifest = data["manifest"]
    self.assertEqual(manifest["protocol"], PROTOCOL)
    self.assertEqual(manifest["startup_profile"], PROFILE)
    calibration = manifest["prepared_entry_calibration"]
    canonical = json.dumps(
      calibration, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    self.assertEqual(
      manifest["prepared_entry_calibration_sha256"],
      hashlib.sha256(canonical).hexdigest(),
    )
    self.assertEqual(calibration["calibration"]["mount_policy_sha256"], MOUNT_SHA)
    self.assertEqual(calibration["xy_half_width_m"], 0.01)
    self.assertEqual(calibration["yaw_half_width_rad"], 0.05)
    self.assertEqual(manifest["buttons"]["automatic_mount_tick"], 450)
    entry = manifest["entry"]
    for name, expected in (
      ("alignment_controls", 100),
      ("home_settle_controls", 75),
      ("cpp_hold_controls", 100),
      ("automatic_capture_control", 625),
      ("automatic_prefix_controls", 725),
      ("handoff_start_mode", "measured_q"),
      ("mount_deadline_s", 15.0),
    ):
      self.assertEqual(entry[name], expected)
    self.assertEqual(entry["home_settle_gains"], {"kp": 7.5, "kd": 0.25})
    self.assertIn("prepared-nominal", entry["post_hold_gate"])
    self.assertIn("physical dwell and effort", entry["post_hold_gate"])
    self.assertFalse(self.output.exists())

  def test_live_manifest_does_not_claim_fixed_global_capture_tick(self):
    config, _ = cli.parse_config(self.prepared_args())
    with patch.object(cli, "PREPARED_MOUNT_POLICY_SHA256", sha(self.mount)):
      manifest = cli.preflight(
        replace(config, button_mode="live", live_device="keyboard")
      )["manifest"]
    self.assertIsNone(manifest["buttons"]["automatic_mount_tick"])
    self.assertIsNone(manifest["entry"]["automatic_capture_control"])
    self.assertIsNone(manifest["entry"]["automatic_prefix_controls"])
    self.assertEqual(manifest["entry"]["home_settle_controls"], 75)

  def test_previous_profiles_keep_their_activation_and_manifest(self):
    for args in (self.args(), self.walking_args("walking"), self.walking_args()):
      with self.subTest(args=args):
        config, _ = cli.parse_config(args)
        manifest = cli.preflight(config)["manifest"]
        self.assertNotIn("prepared_entry_calibration", manifest)
        self.assertNotIn("prepared_entry_calibration_sha256", manifest)
        if "entry" in manifest:
          self.assertEqual(manifest["entry"]["handoff_start_mode"], "committed_home_v1")
          self.assertNotIn("home_settle_controls", manifest["entry"])
          self.assertIn("source reset placement", manifest["entry"]["post_hold_gate"])


if __name__ == "__main__":
  unittest.main()
