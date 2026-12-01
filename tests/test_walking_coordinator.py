"""Pure host protocol tests: fake policy ports; no network, C++, or physics."""

import json
import math
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from skateboard.tools.board_handoff.measurements import MeasuredBoardFrame
from skateboard.tools.legacy_walk.contract import HOME, LOWER
from skateboard.tools.legacy_walk.control import WalkPhase
from skateboard.tools.teleop_mount.coordinator import (
  CoordinatorError,
  DevelopmentProfile,
  EntryMeasurement,
  MountCoordinator,
  OperatorInput,
  Phase,
)
from skateboard.tools.teleop_mount.entry import FloorResetEnvelope

FIXTURE = json.loads(
  (Path(__file__).parent / "fixtures/measured_boundaries.json").read_text()
)


def pose(x=0.0, y=0.0, yaw=0.0):
  return (x, y, 0.18, math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))


def measurement(tick, *, boundary=None, q=HOME):
  now = tick * 0.02
  q = np.asarray(q, np.float32)
  f = {
    "angular_velocity_body": np.zeros(3),
    "projected_gravity_body": np.array([0.0, 0.0, -1.0]),
    "joint_position_relative_home": q - np.asarray(HOME, np.float32),
    "joint_velocity": np.zeros(12),
  }
  b = FIXTURE[boundary] if boundary else {"root": pose(), "board": pose(-0.01, 0.23)}
  return EntryMeasurement(
    now,
    MeasuredBoardFrame(tick + 2, f, np.zeros(67, np.float32)),
    tuple(q),
    tuple(b["root"]),
    tuple(b["board"]),
    (True,) * 4,
    (0.0, 0.0),
    0.0,
    0.0,
    False,
    False,
    (0.0,) * 12,
    {
      "tilt_rad": 0.0,
      "angular_speed_rad_s": 0.0,
      "max_joint_speed_rad_s": 0.0,
      "max_pose_error_rad": 0.0,
      "imu_age_s": 0.0,
      "joy_age_s": 0.0,
    },
    "sim:test-epoch",
  )


class FakeWalkControl:
  def __init__(self):
    self.phase = WalkPhase.WALKING
    self.history = np.zeros((20, 36), np.float32)
    self.previous_raw_action = np.zeros(12, np.float32)
    self.commits = 0
    self.fault = None

  def activate(self, *_):
    pass

  def commit_applied(self):
    self.commits += 1

  def fail(self, reason):
    self.fault = reason


class FakeWalk:
  def __init__(self):
    self.control = FakeWalkControl()
    self.requests = []

  def prepare(self, now, measured, commands):
    self.requests.append((now, commands, measured.sequence))
    return SimpleNamespace(
      target=np.array(HOME, np.float32),
      request=SimpleNamespace(kp=5.0, kd=0.25, phase=WalkPhase.WALKING),
    )


class FakeHandoff:
  def __init__(self):
    self.latest = None
    self.requests = []
    self.actor_requests = 0
    self.commits = 0
    self.stage = "MOUNTING"
    self.fault = None

  def activate(self, now, q, measured, **kwargs):
    self.start = now
    self.held = q.copy()
    self.activation_sequence = measured.sequence

  def prepare(self, now, measured, **kwargs):
    p = "HOLD" if now - self.start < 2.0 else "MOUNT"
    self.actor_requests += int(p != "HOLD")
    self.requests.append((now, measured.sequence, kwargs))
    self.latest = {"policy": p, "stage": self.stage}
    return np.zeros(12), self.held.copy(), self.latest

  def commit_applied(self):
    self.commits += 1

  def fail(self, reason):
    self.fault = reason

  def close(self):
    pass


class CoordinatorTests(unittest.TestCase):
  def setUp(self):
    self.walk = FakeWalk()
    self.hand = FakeHandoff()
    self.factories = 0

    def factory():
      self.factories += 1
      return self.hand

    self.c = MountCoordinator(self.walk, factory)
    self.c.activate(0.0, measurement(0))

  def step(self, tick, *, op=None, sensor=None, commit=True):
    now = tick * 0.02
    value = self.c.prepare(
      now, sensor or measurement(tick), op or OperatorInput(now), wall_now=now
    )
    if commit:
      self.c.commit_applied()
    return value

  def start_mount(self):
    for i in range(75):
      self.step(i)
    return self.step(
      75,
      op=OperatorInput(1.5, mount=True),
      sensor=measurement(75, q=FIXTURE["request"]["q"]),
    )

  def through_hold(self):
    self.start_mount()
    for i in range(76, 275):
      self.step(i)

  def test_caps_deadman_and_no_heading_hold(self):
    a = self.step(0, op=OperatorInput(0.0, (2.0, -2.0, 2.0), True))
    self.assertEqual(a.commands, (0.1, -0.05, 0.25))
    b = self.step(1, op=OperatorInput(0.02, (1.0, 1.0, 1.0), False))
    self.assertEqual(b.commands, (0.0, 0.0, 0.0))

  def test_wall_clock_stale_even_with_fresh_sim_time(self):
    with self.assertRaises(CoordinatorError):
      self.c.prepare(0.0, measurement(0), OperatorInput(10.0), wall_now=10.251)
    self.assertEqual(self.c.phase, Phase.FAULT)

  def test_focus_loss_stop_and_disconnect_latch(self):
    for kwargs in ({"focused": False}, {"stop": True}, {"connected": False}):
      c = MountCoordinator(FakeWalk(), FakeHandoff)
      c.activate(0.0, measurement(0))
      with self.assertRaises(CoordinatorError):
        c.prepare(0.0, measurement(0), OperatorInput(0.0, **kwargs), wall_now=0.0)
      with self.assertRaises(CoordinatorError):
        c.prepare(0.0, measurement(0), OperatorInput(0.0), wall_now=0.0)

  def test_requires_commit_before_next_prepare(self):
    self.step(0, commit=False)
    self.assertEqual(self.walk.control.commits, 0)
    with self.assertRaises(CoordinatorError):
      self.step(1)
    self.assertEqual(self.c.phase, Phase.FAULT)

  def test_held_initial_mount_button_requires_release(self):
    for i in range(75):
      self.step(i, op=OperatorInput(i * 0.02, mount=True))
    self.assertEqual(self.c.mount_requests, 0)
    self.step(75)
    self.step(76, op=OperatorInput(1.52, mount=True))
    self.assertEqual(self.c.mount_requests, 1)

  def test_single_request_exact100_alignment_and_separate_histories(self):
    first = self.start_mount()
    self.assertEqual(
      first.target, tuple(np.asarray(FIXTURE["request"]["q"], np.float32))
    )
    self.assertEqual(self.walk.control.commits, 75)
    self.assertEqual(self.c.entry_capture["walking_history"].shape, (20, 36))
    for i in range(76, 175):
      last = self.step(i)
    self.assertEqual(last.target, tuple(np.asarray(HOME, np.float32)))
    self.assertEqual(self.c.alignment_steps, 100)
    self.assertEqual(self.factories, 0)
    self.step(175)
    self.assertEqual(self.factories, 1)
    self.assertEqual(self.hand.activation_sequence, 177)
    self.assertEqual(self.c.mount_requests, 1)
    self.assertEqual(len(self.walk.requests), 75)

  def test_actual_saved_post_hold_geometry_blocks_first_actor_request(self):
    self.through_hold()
    self.assertEqual(len(self.hand.requests), 100)
    self.assertEqual(self.hand.actor_requests, 0)
    with self.assertRaises(CoordinatorError):
      self.step(
        275, sensor=measurement(275, boundary="post_hold", q=FIXTURE["post_hold"]["q"])
      )
    self.assertEqual(self.hand.actor_requests, 0)
    self.assertEqual(len(self.hand.requests), 100)
    self.assertFalse(self.c.post_geometry.allowed)
    self.assertEqual(self.c.phase, Phase.FAULT)
    self.assertEqual(self.c.snapshot()["fault_code"], "POLICY_ENTRY_GEOMETRY")
    self.assertEqual(self.c.snapshot()["cpp_committed_controls"], 100)
    self.assertEqual(self.c.snapshot()["cpp_next_local_time_s"], 2.0)

  def test_synthetic_inside_geometry_can_reach_factory_actor_port(self):
    self.through_hold()
    self.step(275)
    self.assertEqual(self.hand.actor_requests, 1)
    self.assertEqual(self.c.phase, Phase.HANDOFF)

  def test_final_hold_posture_gate_precedes_actor_port(self):
    self.through_hold()
    with self.assertRaises(CoordinatorError):
      self.step(275, sensor=measurement(275, q=FIXTURE["request"]["q"]))
    self.assertEqual(self.hand.actor_requests, 0)

  def test_l1_requires_fresh_edge_ready_and_independent_mount_dwell(self):
    self.through_hold()
    self.step(275, op=OperatorInput(5.5, confirm=True))
    self.assertFalse(self.hand.requests[-1][2]["confirm_button"])
    self.hand.stage = "READY"
    self.hand.latest["stage"] = "READY"
    s = replace(measurement(276), strict_mount_qualified=True)
    self.step(276, op=OperatorInput(5.52, confirm=True), sensor=s)
    self.assertFalse(self.hand.requests[-1][2]["confirm_button"])
    for i in range(277, 351):
      self.step(
        i,
        op=OperatorInput(i * 0.02, confirm=True),
        sensor=replace(measurement(i), strict_mount_qualified=True),
      )
    self.assertFalse(self.hand.requests[-1][2]["confirm_button"])
    self.step(351, sensor=replace(measurement(351), strict_mount_qualified=True))
    self.step(
      352,
      op=OperatorInput(7.04, confirm=True),
      sensor=replace(measurement(352), strict_mount_qualified=True),
    )
    self.assertTrue(self.hand.requests[-1][2]["confirm_button"])

  def test_lost_current_strict_placement_resets_confirmation_dwell(self):
    self.through_hold()
    self.step(275)
    self.hand.stage = "READY"
    self.hand.latest["stage"] = "READY"
    for i in range(276, 351):
      self.step(i, sensor=replace(measurement(i), strict_mount_qualified=True))
    self.step(
      351,
      op=OperatorInput(7.02, confirm=True),
      sensor=replace(measurement(351), strict_mount_qualified=False),
    )
    self.assertFalse(self.hand.requests[-1][2]["confirm_button"])
    self.assertEqual(self.c._mount_stable_samples, 0)

  def test_alignment_saturation_cannot_hide_in_walking_prefix(self):
    self.start_mount()
    for i in range(76, 275):
      effort = (2.9,) + (0.0,) * 11 if 76 <= i < 82 else (0.0,) * 12
      self.step(i, sensor=replace(measurement(i), actuator_force=effort))
    with self.assertRaises(CoordinatorError):
      self.step(275)
    self.assertEqual(self.hand.actor_requests, 0)

  def test_missing_frame_or_replaced_plant_latches_stop(self):
    self.step(0)
    with self.assertRaises(CoordinatorError):
      self.step(1, sensor=replace(measurement(1), plant_epoch="sim:reset"))

  def test_bad_measurement_timestamp_rejected(self):
    with self.assertRaises(CoordinatorError):
      self.step(0, sensor=replace(measurement(0), time_s=float("nan")))

  def test_actual_joint_limit_latches_before_actor_request(self):
    q = list(HOME)
    q[0] = LOWER[0] - 0.001
    with self.assertRaises(CoordinatorError):
      self.step(0, sensor=measurement(0, q=q))
    self.assertEqual(len(self.walk.requests), 0)

  def test_reused_sensor_frame_rejected(self):
    self.step(0)
    s = measurement(1)
    s = replace(s, board_frame=replace(s.board_frame, sequence=2))
    with self.assertRaises(CoordinatorError):
      self.step(1, sensor=s)

  def test_mount_cannot_skip_original_walking_startup(self):
    for i in range(75):
      self.step(i)
    self.walk.control.phase = WalkPhase.FADING
    with self.assertRaises(CoordinatorError):
      self.step(75, op=OperatorInput(1.5, mount=True))
    self.assertEqual(self.factories, 0)

  def test_queued_request_has_bounded_settle_timeout(self):
    self.step(0)
    for i in range(1, 251):
      self.step(
        i,
        op=OperatorInput(i * 0.02, mount=i == 1),
        sensor=replace(measurement(i), floor_supports=(False,) * 4),
      )
    with self.assertRaises(CoordinatorError):
      self.step(251, sensor=replace(measurement(251), floor_supports=(False,) * 4))
    self.assertEqual(self.factories, 0)

  def test_preparation_does_not_require_post_policy_entry_box(self):
    for i in range(75):
      self.step(i)
    self.step(
      75,
      op=OperatorInput(1.5, mount=True),
      sensor=measurement(75, boundary="post_hold"),
    )
    self.assertFalse(self.c.pre_geometry.allowed)
    self.assertEqual(self.c.phase, Phase.ALIGNING)
    self.assertEqual(self.factories, 0)

  def test_native_preparation_reach_boundary_is_retained(self):
    for i in range(75):
      self.step(i)
    s = replace(measurement(75), board_root_world=pose(0.5, 0.0))
    with self.assertRaises(CoordinatorError):
      self.step(75, op=OperatorInput(1.5, mount=True), sensor=s)

  def test_exact_cpp_phase_clock_avoids_absolute_subtraction_extra_hold(self):
    for i in range(76):
      self.step(i)
    self.step(76, op=OperatorInput(1.52, mount=True))
    for i in range(77, 276):
      self.step(i)
    self.assertEqual(self.hand.actor_requests, 0)
    self.assertEqual(self.hand.requests[-1][0], 1.98)
    now = 276 * 0.02 - 5e-7
    s = replace(measurement(276), time_s=now)
    self.c.prepare(now, s, OperatorInput(now), wall_now=now)
    self.assertEqual(self.hand.requests[-1][0], 2.0)
    self.assertEqual(self.hand.actor_requests, 1)
    self.c.commit_applied()

  def test_queued_mount_commands_zero_even_while_stick_held(self):
    for i in range(75):
      self.step(i, op=OperatorInput(i * 0.02, (1.0, 0.0, 0.0), True))
    v = self.step(75, op=OperatorInput(1.5, (1.0, 0.0, 0.0), True, mount=True))
    self.assertEqual(v.commands, (0.0, 0.0, 0.0))
    self.assertEqual(self.c.phase, Phase.SETTLING)
    for i in range(76, 149):
      self.step(i, op=OperatorInput(i * 0.02, (1.0, 0.0, 0.0), True))
    self.step(149, op=OperatorInput(2.98, (1.0, 0.0, 0.0), True))
    self.assertEqual(self.c.phase, Phase.ALIGNING)


class GeometryTests(unittest.TestCase):
  def test_measured_pre_pass_post_fail_without_widening(self):
    e = FloorResetEnvelope()
    outcomes = [
      e.check(
        FIXTURE[k]["root"], FIXTURE[k]["board"], source="sim_ground_truth_root_poses"
      )
      for k in ["request", "post_alignment", "post_hold"]
    ]
    self.assertEqual([x.allowed for x in outcomes], [True, False, False])
    self.assertAlmostEqual(
      outcomes[-1].inferred_reset_xy[0], -0.015462340074984201, places=12
    )

  def test_common_yaw_invariance_and_relative_yaw_coupling(self):
    e = FloorResetEnvelope()
    psi = 0.8
    c, s = math.cos(psi), math.sin(psi)
    a = e.check(pose(yaw=0.04), pose(-0.01, 0.23), source="sim_ground_truth_root_poses")
    b = e.check(
      pose(yaw=psi + 0.04),
      pose(-0.01 * c - 0.23 * s, -0.01 * s + 0.23 * c, psi),
      source="sim_ground_truth_root_poses",
    )
    self.assertTrue(a.allowed and b.allowed)
    for x, y in zip(a.inferred_reset_xy, b.inferred_reset_xy, strict=True):
      self.assertAlmostEqual(x, y)

  def test_noisy_actor_body_source_cannot_establish_exact_membership(self):
    with self.assertRaises(ValueError):
      FloorResetEnvelope().check(
        pose(), pose(-0.01, 0.23), source="noisy_actor_deck_BODY"
      )

  def test_cannot_silently_widen_versioned_envelope_or_profile(self):
    with self.assertRaises(ValueError):
      FloorResetEnvelope(xy_half_width=0.02)
    with self.assertRaises(ValueError):
      DevelopmentProfile(command_caps=(1.0, 1.0, 1.0))


if __name__ == "__main__":
  unittest.main()
