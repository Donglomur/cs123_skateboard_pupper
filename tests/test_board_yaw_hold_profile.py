"""Yaw-hold host boundaries with fake controls; no native library or simulation."""

from __future__ import annotations

import ast
import contextlib
import io
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np
from skateboard.tools.board_handoff import cli
from skateboard.tools.board_handoff.actor import BoardAwareHandoffActor
from skateboard.tools.board_handoff.bridge import Policy, Stage
from skateboard.tools.board_handoff.measurements import (
  FEATURE_NAMES,
  FEATURE_SIZES,
  MeasuredBoardFrame,
)
from skateboard.tools.board_handoff.settings import RunConfig, controller_protocol

ROOT = Path(__file__).resolve().parents[1]
YAW_PROFILE = "board_relative_yaw_hold_v1"
NEUTRAL_PROFILE = "nominal_neutral"


class FakeControl:
  """Deterministic transport fixture, not a physical controller surrogate."""

  def __init__(
    self, history=None, command=None, *, active=True, armed=True, stage=Stage.RIDING
  ):
    self.history = np.zeros((20, 48), np.float32) if history is None else history.copy()
    self.command = (
      np.zeros(3, np.float32) if command is None else np.asarray(command, np.float32)
    )
    self.active, self.armed, self.stage = active, armed, stage
    self.enabled = True
    self.failure = None
    self.prepared = False
    self.committed = False
    self.calls = []
    self.committed_command = 0.0

  def snapshot(self):
    return {
      "policy": Policy.RIDER,
      "stage": self.stage,
      "commands_armed": self.armed,
      "target_ready": self.prepared,
      "switched_this_step": False,
      "applied_target": np.zeros(12, np.float32),
      "pending_target": np.zeros(12, np.float32) if self.prepared else None,
      "fade_fraction": 1.0,
      "blend_fraction": 1.0,
      "first_inference_time": 0.0,
      "fault_reason": self.failure or "",
      "effective_commands": self.command.copy(),
      "yaw_hold_enabled": self.enabled,
      "yaw_hold_active": self.active,
      "yaw_source_valid": self.active,
      "yaw_diagnostics_committed": self.committed,
      "yaw_error_rad": 0.03 if self.active else None,
      "yaw_source_age_s": 0.0 if self.active else None,
      "yaw_filtered_error_rad": float(self.command[2]),
      "yaw_preslew_command_rad_s": float(self.command[2]),
      "yaw_command_rad_s": float(self.command[2]),
      "yaw_committed_filtered_error_rad": self.committed_command,
      "yaw_committed_command_rad_s": self.committed_command,
    }

  def prepare(self, now, sample, **kwargs):
    self.calls.append((now, sample, kwargs))
    self.prepared, self.committed = True, False
    return Policy.RIDER

  def rider_history(self):
    return self.history.copy()

  def complete(self, output):
    self.calls.append(("complete", np.asarray(output).copy()))
    return np.zeros(12, np.float32)

  def commit_applied(self):
    self.committed = True
    self.prepared = False
    self.committed_command = float(self.command[2])

  def fail(self, reason):
    self.failure = str(reason)

  def close(self):
    pass


def measured(sequence=1):
  features = {
    key: np.zeros(size, np.float32)
    for key, size in zip(FEATURE_NAMES, FEATURE_SIZES, strict=True)
  }
  features["projected_gravity_body"][2] = -1.0
  features["deck_rotation_columns"][:] = [1, 0, 0, 0, 1, 0]
  features["support_flags"][:] = 1.0
  return MeasuredBoardFrame(sequence, features, np.zeros(67, np.float32))


def sensor_arguments():
  return {
    "board_stamp_s": 1.0,
    "contact_stamp_s": 1.0,
    "guard": {
      "tilt_rad": 0.0,
      "angular_speed_rad_s": 0.0,
      "max_joint_speed_rad_s": 0.0,
      "max_pose_error_rad": 0.0,
      "imu_age_s": 0.0,
      "joy_age_s": 0.0,
    },
  }


def make_actor(control, *, enabled=None):
  mount = {
    "contract_version": 4,
    "board_aware_mount": {"joint_names": [f"joint{i}" for i in range(12)]},
    "default_joint_pos": [0.0] * 12,
    "joint_lower_limits": [-2.0] * 12,
    "joint_upper_limits": [2.0] * 12,
  }
  rider = {"default_joint_pos": [0.0] * 12, "action_scale": 0.75}
  control.enabled = enabled is True
  owner = mock.Mock()
  owner.create_control.return_value = control
  forward = mock.Mock(return_value=np.zeros((1, 12), np.float32))
  kwargs = {} if enabled is None else {"board_relative_yaw_hold": enabled}
  actor = BoardAwareHandoffActor(
    mount, rider, forward, bridge=owner, validator=mock.Mock(), **kwargs
  )
  return actor, owner, forward


class YawHoldProfileTests(unittest.TestCase):
  def config(self):
    return RunConfig(
      ROOT,
      Path("/unused/deploy"),
      None,
      Path("/unused/rider"),
      Path("/unused/output"),
      Path("/unused/cache"),
    )

  def test_closed_profiles_keep_neutral_default_and_reject_preparation(self):
    for mode in ("nominal", "walking", "walking-preparation"):
      config = replace(self.config(), entry_mode=mode)
      self.assertEqual(config.rider_control_profile, NEUTRAL_PROFILE)
      self.assertFalse(config.board_relative_yaw_hold)
    for mode in ("nominal", "walking"):
      self.assertTrue(
        replace(
          self.config(), entry_mode=mode, rider_control_profile=YAW_PROFILE
        ).board_relative_yaw_hold
      )
    for config in (
      replace(self.config(), rider_control_profile="unknown"),
      replace(
        self.config(),
        entry_mode="walking-preparation",
        rider_control_profile=YAW_PROFILE,
      ),
    ):
      with self.assertRaises(ValueError):
        _ = config.board_relative_yaw_hold

  def test_cli_routes_both_full_entries_and_rejects_unknown_profile(self):
    base = [
      "--deploy-repo",
      "/unused/deploy",
      "--rider",
      "/unused/rider",
      "--output",
      "/unused/output",
      "--check",
    ]
    walking = [
      "--walk-policy",
      "/unused/walk",
      "--walk-library",
      "/unused/library",
      "--walk-manifest",
      "/unused/admission",
    ]
    for mode in ("nominal", "walking"):
      config, check = cli.parse_config(
        base
        + [
          "--mount",
          "/unused/mount",
          "--entry-mode",
          mode,
          "--rider-control-profile",
          YAW_PROFILE,
        ]
        + (walking if mode == "walking" else [])
      )
      self.assertTrue(check)
      self.assertTrue(config.board_relative_yaw_hold)
      self.assertEqual(config.mount_fade_s, 2.0)
    with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
      cli.parse_config(
        base + ["--mount", "/unused/mount", "--rider-control-profile", "unknown"]
      )
    with self.assertRaises(ValueError):
      cli.parse_config(
        base
        + walking
        + [
          "--entry-mode",
          "walking-preparation",
          "--rider-control-profile",
          YAW_PROFILE,
        ]
      )

  def test_nominal_and_walking_actual_actor_constructors_forward_profile(self):
    for relative in (
      "skateboard/tools/board_handoff/runtime.py",
      "skateboard/tools/teleop_mount/native_entry.py",
    ):
      tree = ast.parse((ROOT / relative).read_text())
      calls = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "BoardAwareHandoffActor"
      ]
      self.assertEqual(len(calls), 1)
      option = next(
        k.value for k in calls[0].keywords if k.arg == "board_relative_yaw_hold"
      )
      self.assertEqual(ast.unparse(option), "config.board_relative_yaw_hold")

  def test_native_profile_is_explicit_and_defaults_off(self):
    for enabled in (None, False, True):
      actor, owner, _ = make_actor(FakeControl(), enabled=enabled)
      with actor:
        self.assertEqual(
          owner.create_control.call_args.kwargs["board_relative_yaw_hold"],
          enabled is True,
        )
        self.assertEqual(owner.create_control.call_args.kwargs["hold_s"], 2.0)
        self.assertFalse(owner.create_control.call_args.kwargs["auto_handoff"])

  def test_protocol_names_preserve_original_and_separate_assisted_feedback(self):
    original_cases = (
      ({}, "board_aware_cpp_nominal_neutral_handoff_v1"),
      ({"button_mode": "live"}, "board_aware_cpp_live_neutral_handoff_v1"),
      (
        {"startup_profile": "board_mount_fade_20ms_sim_v1"},
        "board_aware_cpp_fade20ms_sim_handoff_v1",
      ),
      ({"entry_mode": "walking"}, "board_aware_cpp_walking_neutral_handoff_v2"),
      (
        {"entry_mode": "walking", "startup_profile": "board_mount_fade_20ms_sim_v1"},
        "board_aware_cpp_walking_fade20ms_handoff_v1",
      ),
      ({"entry_mode": "walking-preparation"}, "board_aware_cpp_walking_preparation_v2"),
    )
    for options, expected in original_cases:
      self.assertEqual(controller_protocol(replace(self.config(), **options)), expected)
    for mode, expected in (
      ("nominal", "board_aware_cpp_board_relative_yaw_hold_v1"),
      ("walking", "board_aware_cpp_walking_board_relative_yaw_hold_v1"),
    ):
      for startup in ("standard_2s_v1", "board_mount_fade_20ms_sim_v1"):
        config = replace(
          self.config(),
          entry_mode=mode,
          startup_profile=startup,
          rider_control_profile=YAW_PROFILE,
        )
        self.assertEqual(controller_protocol(config), expected)
        self.assertNotIn(expected, [name for _, name in original_cases])
    with self.assertRaises(ValueError):
      controller_protocol(replace(self.config(), rider_control_profile="unknown"))


class YawHoldActorTests(unittest.TestCase):
  def history(self):
    history = np.zeros((20, 48), np.float32)
    history[:, 0] = np.arange(20, dtype=np.float32) * 0.01
    history[:, 12:24] = 0.123
    history[:, 8] = np.linspace(0.02, -0.04, 20, dtype=np.float32)
    return history

  def test_actual_command_and_entire_history_reach_forward_without_rewriting(self):
    history = self.history()
    control = FakeControl(history, history[0, 6:9])
    actor, _, forward = make_actor(control, enabled=True)
    with actor:
      _, _, trace = actor.prepare(1.0, measured(), **sensor_arguments())
      forward.assert_called_once()
      np.testing.assert_array_equal(forward.call_args.args[1], history.reshape(1, -1))
      np.testing.assert_array_equal(actor.last_input, history)
      np.testing.assert_array_equal(control.history, history)
      self.assertEqual(trace["requested_commands"], [0.0, 0.0, 0.0])
      np.testing.assert_array_equal(trace["effective_commands"], history[0, 6:9])
      self.assertFalse(trace["committed"])
      self.assertFalse(trace["yaw_hold"]["yaw_diagnostics_committed"])
      actor.commit_applied()
      self.assertTrue(trace["committed"])
      self.assertTrue(trace["yaw_hold"]["yaw_diagnostics_committed"])
      self.assertEqual(
        trace["yaw_hold"]["yaw_committed_command_rad_s"], float(history[0, 8])
      )
      np.testing.assert_array_equal(trace["effective_commands"], history[0, 6:9])

  def test_inactive_feedback_preserves_prior_nonzero_history(self):
    history = self.history()
    history[0, 8] = 0.0
    actor, _, forward = make_actor(FakeControl(history, active=False), enabled=True)
    with actor:
      actor.prepare(1.0, measured(), **sensor_arguments())
      np.testing.assert_array_equal(forward.call_args.args[1], history.reshape(1, -1))
      self.assertTrue(np.any(actor.last_input[1:, 8]))

  def test_original_neutral_profile_still_rejects_any_history_command(self):
    history = self.history()
    actor, _, forward = make_actor(FakeControl(history, history[0, 6:9]), enabled=False)
    with actor, self.assertRaises(RuntimeError):
      actor.prepare(1.0, measured(), **sensor_arguments())
    forward.assert_not_called()

  def test_new_profile_rejects_nonzero_xy_reference_and_out_of_bound_yaw(self):
    for row, column, value in (
      (7, 6, 0.01),
      (3, 7, -0.01),
      (8, 36, 0.01),
      (19, 8, 0.081),
    ):
      history = self.history()
      history[row, column] = value
      actor, _, forward = make_actor(
        FakeControl(history, history[0, 6:9]), enabled=True
      )
      with actor, self.assertRaises(RuntimeError):
        actor.prepare(1.0, measured(), **sensor_arguments())
      forward.assert_not_called()

  def test_current_frame_command_must_equal_actual_native_command(self):
    history = self.history()
    control = FakeControl(history, [0, 0, 0.03])
    actor, _, forward = make_actor(control, enabled=True)
    with actor, self.assertRaises(RuntimeError):
      actor.prepare(1.0, measured(), **sensor_arguments())
    self.assertIsNotNone(control.failure)
    forward.assert_not_called()

  def test_active_nonzero_command_requires_riding_and_armed(self):
    history = self.history()
    for armed, stage in ((False, Stage.RIDING), (True, Stage.BLENDING)):
      control = FakeControl(
        history, history[0, 6:9], active=True, armed=armed, stage=stage
      )
      actor, _, forward = make_actor(control, enabled=True)
      with actor, self.assertRaises(RuntimeError):
        actor.prepare(1.0, measured(), **sensor_arguments())
      forward.assert_not_called()

  def test_inactive_current_command_cannot_be_nonzero(self):
    history = self.history()
    actor, _, forward = make_actor(
      FakeControl(history, history[0, 6:9], active=False), enabled=True
    )
    with actor, self.assertRaises(RuntimeError):
      actor.prepare(1.0, measured(), **sensor_arguments())
    forward.assert_not_called()

  def test_neutral_default_forward_input_is_unchanged(self):
    history = self.history()
    history[:, 6:9] = 0
    control = FakeControl(history, active=False)
    actor, _, forward = make_actor(control)
    with actor:
      _, _, trace = actor.prepare(1.0, measured(), **sensor_arguments())
      np.testing.assert_array_equal(forward.call_args.args[1], history.reshape(1, -1))
      self.assertEqual(trace["requested_commands"], [0.0, 0.0, 0.0])
      actor.commit_applied()
      self.assertTrue(trace["committed"])


if __name__ == "__main__":
  unittest.main()
