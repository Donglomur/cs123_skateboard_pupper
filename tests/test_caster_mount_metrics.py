"""Failure-oriented checks of independent caster-mount acceptance metrics."""

import json

import numpy as np
from skateboard.caster_mount.metrics import SequenceAccumulator


def sample(step=1):
  return {
    "deck_contacts": np.ones((1, 2), bool),
    "ground_contacts": np.ones((1, 2), bool),
    "yaw_error": np.zeros(1),
    "offset_error": np.zeros((1, 2)),
    "joint_rms": np.zeros(1),
    "body_tilt": np.zeros((1, 2)),
    "robot_speed": np.zeros(1),
    "board_speed": np.zeros(1),
    "robot_angular_speed": np.zeros(1),
    "board_angular_speed": np.zeros(1),
    "body_collision": np.zeros(1, bool),
    "joint_pos": np.zeros((1, 12)),
    "joint_limits": np.broadcast_to([-1.0, 1.0], (1, 12, 2)),
    "board_tilt": np.zeros((1, 4)),
    "robot_tilt": np.zeros((1, 2)),
    "torque_use": np.zeros(1),
    "board_forward_speed": np.full(1, 0.2),
    "physics_samples": np.full(1, step * 5),
    "saturated_physics_samples": np.zeros(1),
    "physics_joint_limit_ever": np.zeros(1, bool),
    "physics_nonfinite_ever": np.zeros(1, bool),
    "physics_peak_torque_use": np.zeros(1),
  }


def hold(acc, steps=150, start=0):
  for i in range(start, start + steps):
    acc.add((i + 1) * 0.02, "hold", sample(i + 1))


def test_good_hold_and_forward_ride():
  acc = SequenceAccumulator(1, 0.02, require_ride=True)
  hold(acc)
  for i in range(150, 650):
    m = sample(i + 1)
    # A riding gait alternates floor feet, and is not stationary.
    m["ground_contacts"][0, i % 2] = False
    m["board_speed"][:] = 0.2
    m["robot_speed"][:] = 0.2
    acc.add((i + 1) * 0.02, "ride", m, command_forward_mps=0.2)
  assert acc.summarize()["pass"]


def test_reset_cannot_be_repaired_by_good_hold():
  acc = SequenceAccumulator(1, 0.02)
  acc.add(0.02, "mount", sample(), reset=True)
  hold(acc, start=1)
  assert "reset" in acc.summarize()["failure_reasons"][0]


def test_physics_joint_crossing_cannot_hide_between_control_samples():
  acc = SequenceAccumulator(1, 0.02)
  hold(acc)
  m = sample(151)
  m["physics_joint_limit_ever"][:] = True
  acc.add(3.02, "hold", m)
  assert "joint_limit" in acc.summarize()["failure_reasons"][0]


def test_terminal_dwell_restarts_on_lost_support():
  acc = SequenceAccumulator(1, 0.02)
  hold(acc)
  m = sample(151)
  m["deck_contacts"][0, 0] = False
  acc.add(3.02, "hold", m)
  hold(acc, steps=74, start=151)
  assert not acc.summarize()["pass"]
  hold(acc, steps=1, start=225)
  assert acc.summarize()["pass"]


def test_separated_short_holds_do_not_make_three_seconds():
  acc = SequenceAccumulator(1, 0.02)
  hold(acc, steps=75)
  acc.add(1.52, "mount", sample(76))
  hold(acc, steps=75, start=76)
  assert not acc.summarize()["pass"]


def test_missing_substep_evidence_fails_closed():
  acc = SequenceAccumulator(1, 0.02)
  hold(acc)
  m = {
    k: v
    for k, v in sample(151).items()
    if not k.startswith("physics_") and k != "saturated_physics_samples"
  }
  acc.add(3.02, "hold", m)
  assert "missing_physics_substep_monitor" in acc.summarize()["failure_reasons"][0]


def test_saturation_is_measured_across_all_physics_samples():
  acc = SequenceAccumulator(1, 0.02)
  hold(acc)
  m = sample(151)
  m["saturated_physics_samples"][:] = 40
  acc.add(3.02, "hold", m)
  assert "torque_saturation" in acc.summarize()["failure_reasons"][0]


def test_stationary_rider_cannot_pass_nonzero_command():
  acc = SequenceAccumulator(1, 0.02, require_ride=True)
  hold(acc)
  for i in range(150, 650):
    m = sample(i + 1)
    m["board_forward_speed"][:] = 0
    acc.add((i + 1) * 0.02, "ride", m, command_forward_mps=0.2)
  assert "ride_duration_contact_or_speed" in acc.summarize()["failure_reasons"][0]


def test_nonfinite_failure_report_remains_serializable():
  acc = SequenceAccumulator(1, 0.02, require_ride=True)
  hold(acc)
  m = sample(151)
  m["board_forward_speed"][:] = np.nan
  m["torque_use"][:] = np.inf
  acc.add(3.02, "ride", m, command_forward_mps=0.2)
  report = acc.summarize()
  assert "nonfinite" in report["failure_reasons"][0]
  assert report["ride_speed_ratio"] == [None]
  json.dumps(report, allow_nan=False)
