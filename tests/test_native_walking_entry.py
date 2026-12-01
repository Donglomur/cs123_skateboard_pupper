"""Pure port/provider tests; no native libraries, environment or physics calls."""

import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skateboard.tools.board_handoff.bridge import Policy, Stage
from skateboard.tools.board_handoff.measurements import MeasuredBoardFrame
from skateboard.tools.legacy_walk.contract import HOME
from skateboard.tools.legacy_walk.control import WalkPhase
from skateboard.tools.teleop_mount.coordinator import OperatorInput
from skateboard.tools.teleop_mount.native_entry import (
  CppHoldPort,
  NativeEntryMeasurements,
  NativeWalkingEntry,
)


def frame(sequence):
  features = {
    "angular_velocity_body": np.zeros(3, np.float32),
    "projected_gravity_body": np.array([0, 0, -1], np.float32),
    "joint_position_relative_home": np.zeros(12, np.float32),
    "joint_velocity": np.zeros(12, np.float32),
    "previous_issued_action": np.zeros(12, np.float32),
    "deck_position_body": np.array([-0.01, 0.23, 0.04], np.float32),
    "deck_rotation_columns": np.array([1, 0, 0, 0, 1, 0], np.float32),
    "foot_positions_body": np.zeros(12, np.float32),
    # Deliberately empty: actor split-support flags cannot certify floor entry.
    "support_flags": np.zeros(4, np.float32),
  }
  return MeasuredBoardFrame(sequence, features, np.zeros(67, np.float32))


GUARD = dict(
  tilt_rad=0.0,
  angular_speed_rad_s=0.0,
  max_joint_speed_rad_s=0.0,
  max_pose_error_rad=0.0,
  imu_age_s=0.0,
  joy_age_s=0.0,
)


def arguments(now):
  return dict(board_stamp_s=now, contact_stamp_s=now, guard=GUARD)


class FakeControl:
  def __init__(self):
    self.calls = []
    self.held = None
    self.selected = Policy.HOLD
    self.commits = self.closes = 0
    self.fault = None

  def activate(self, now, target, sample):
    self.held = target.copy()
    self.calls.append(("activate", now, sample))

  def snapshot(self):
    return dict(
      policy=self.selected,
      stage=Stage.MOUNTING,
      applied_target=self.held.copy(),
      commands_armed=False,
      switched_this_step=False,
    )

  def prepare(self, now, sample, **kwargs):
    self.calls.append(("prepare", now, sample, kwargs))
    return self.selected

  def complete(self, output):
    np.testing.assert_array_equal(output, np.zeros(12, np.float32))
    return self.held.copy()

  def commit_applied(self):
    self.commits += 1

  def fail(self, reason):
    self.fault = reason

  def close(self):
    self.closes += 1


class HoldPortTests(unittest.TestCase):
  def make_port(self):
    self.control = FakeControl()
    self.bridge = SimpleNamespace(create_control=Mock(return_value=self.control))
    rider = dict(default_joint_pos=list(HOME), action_scale=0.75)
    port = CppHoldPort(self.bridge, rider)
    held = np.asarray(HOME, np.float32) + np.float32(0.01)
    port.activate(0.0, held, frame(1), **arguments(0.0))
    return port, held

  def test_exact_100_committed_holds_then_reject_before_cpp_request(self):
    port, held = self.make_port()
    for tick in range(100):
      action, target, transition = port.prepare(
        tick * 0.02, frame(tick + 1), **arguments(tick * 0.02)
      )
      self.assertFalse(transition["committed"])
      np.testing.assert_array_equal(target, held)
      np.testing.assert_array_equal(
        action, (held - np.asarray(HOME, np.float32)) / np.float32(0.75)
      )
      self.assertIsNone(port.last_input)
      port.commit_applied()
      self.assertTrue(transition["committed"])
    self.assertEqual(self.control.commits, 100)
    self.assertEqual(port.steps, 100)
    before = len(self.control.calls)
    with self.assertRaisesRegex(RuntimeError, "exhausted"):
      port.prepare(2.0, frame(101), **arguments(2.0))
    self.assertEqual(len(self.control.calls), before)
    self.assertEqual(
      self.bridge.create_control.call_args.kwargs,
      dict(hold_s=2.0, fade_s=2.0, auto_handoff=False),
    )

  def test_no_second_target_without_native_write_acknowledgment(self):
    port, _ = self.make_port()
    port.prepare(0.0, frame(1), **arguments(0.0))
    with self.assertRaisesRegex(RuntimeError, "pending"):
      port.prepare(0.02, frame(2), **arguments(0.02))
    self.assertEqual(self.control.commits, 0)
    self.assertIsNotNone(self.control.fault)

  def test_actor_request_and_reused_frame_latch_fault(self):
    port, _ = self.make_port()
    self.control.selected = Policy.MOUNT
    with self.assertRaisesRegex(RuntimeError, "actor request"):
      port.prepare(0.0, frame(1), **arguments(0.0))
    self.assertIsNone(port.last_input)
    port, _ = self.make_port()
    port.prepare(0.0, frame(1), **arguments(0.0))
    port.commit_applied()
    with self.assertRaisesRegex(RuntimeError, "reused"):
      port.prepare(0.02, frame(1), **arguments(0.02))


class Scene(dict):
  pass


def fake_provider():
  """Actual tensor reads with explicit native predicate test doubles."""
  provider = object.__new__(NativeEntryMeasurements)
  q = torch.tensor([HOME], dtype=torch.float32)
  robot = SimpleNamespace(
    data=SimpleNamespace(
      joint_pos=q,
      joint_vel=torch.zeros((1, 12)),
      site_pos_w=torch.zeros((1, 4, 3)),
      root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
      root_link_lin_vel_w=torch.zeros((1, 3)),
      root_link_ang_vel_w=torch.zeros((1, 3)),
      root_link_ang_vel_b=torch.zeros((1, 3)),
      projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]),
      root_link_pose_w=torch.tensor([[0.0, 0.0, 0.16, 1.0, 0.0, 0.0, 0.0]]),
      root_link_pos_w=torch.tensor([[0.0, 0.0, 0.16]]),
      actuator_force=torch.zeros((1, 12)),
    )
  )
  board = SimpleNamespace(
    data=SimpleNamespace(
      root_link_pose_w=torch.tensor([[-0.01, 0.23, 0.01, 1.0, 0.0, 0.0, 0.0]]),
      root_link_pos_w=torch.tensor([[-0.01, 0.23, 0.01]]),
    )
  )
  scene = Scene(robot=robot, board=board, feet_ground_contact=object())
  scene.env_origins = torch.zeros((1, 3))
  raw = SimpleNamespace(
    scene=scene,
    sim=SimpleNamespace(
      data=SimpleNamespace(qpos=torch.zeros((1, 23)), qvel=torch.zeros((1, 21)))
    ),
    termination_manager=SimpleNamespace(
      active_terms=(), terminated=torch.tensor([False])
    ),
    reset_terminated=torch.tensor([False]),
  )
  provider.raw, provider.robot, provider.board = raw, robot, board
  provider.home = np.asarray(HOME, np.float32)
  provider.rider_default = provider.home.astype(np.float64) + 0.2
  provider.plant_epoch = "test-live-plant"
  provider.site_ids = [0, 1, 2, 3]
  provider.normal = torch.tensor([[0.0, 0.0, 1.0]])
  provider._torch = torch
  provider._supports = Mock(
    side_effect=lambda *args: torch.ones((1, 4), dtype=torch.bool)
  )
  provider._collision = Mock(return_value=torch.tensor([False]))
  provider._limits = Mock(return_value=torch.tensor([False]))
  provider._metrics = Mock(return_value={"stable": torch.tensor([True])})
  provider._euler = Mock(return_value=(torch.zeros(1), torch.zeros(1), torch.zeros(1)))
  return provider


class NativeMeasurementsTests(unittest.TestCase):
  def test_four_floor_support_is_native_and_height_guarded_not_actor_flags(self):
    provider = fake_provider()
    sample = frame(7)
    measured, state = provider.physical_entry_state(sample, 6)
    self.assertIs(measured.board_frame, sample)
    self.assertEqual(measured.floor_supports, (True,) * 4)
    self.assertTrue(state["standing"])
    provider.robot.data.site_pos_w[0, 1, 2] = 0.035
    measured, state = provider.physical_entry_state(sample, 6)
    self.assertEqual(measured.floor_supports, (True, False, True, True))
    self.assertFalse(state["standing"])
    self.assertNotIn("strict_mount_qualified", state)

  def test_actual_effort_hard_failure_and_pose_guard_are_distinct(self):
    provider = fake_provider()
    provider.robot.data.actuator_force[0, 0] = 2.85
    measured, state = provider.physical_entry_state(frame(1), 0)
    self.assertAlmostEqual(state["torque_fraction"], 0.95, places=6)
    self.assertEqual(
      measured.actuator_force[0], provider.robot.data.actuator_force[0, 0]
    )
    self.assertEqual(measured.guard["max_pose_error_rad"], 0.0)
    measured, _ = provider.physical_entry_state(frame(1), 0, rider_pose=True)
    self.assertAlmostEqual(measured.guard["max_pose_error_rad"], 0.2)
    provider.raw.reset_terminated[0] = True
    measured, _ = provider.physical_entry_state(frame(1), 0)
    self.assertTrue(measured.native_hard_failure)
    self.assertFalse(measured.strict_mount_qualified)

  def test_nonfinite_plant_state_never_qualifies_entry(self):
    provider = fake_provider()
    provider.raw.sim.data.qvel[0, 0] = float("nan")
    measured, state = provider.physical_entry_state(frame(1), 0)
    self.assertFalse(state["finite"])
    self.assertTrue(measured.native_hard_failure)
    self.assertFalse(measured.strict_mount_qualified)


class AdapterAccountingTests(unittest.TestCase):
  def test_native_input_is_copied_and_call_cap_precedes_forward(self):
    adapter = object.__new__(NativeWalkingEntry)
    adapter.native = SimpleNamespace(
      stats=Mock(return_value={"calls_started": 349}),
      forward=Mock(return_value=np.zeros((1, 12), np.float32)),
    )
    adapter._active_tick, adapter._max_walk_calls = 449, 350
    adapter.walking_inputs, adapter.walking_input_control_steps = [], []
    batch = np.ones((1, 720), np.float32)
    adapter._walking_forward({}, batch)
    batch[:] = 0
    self.assertEqual(adapter.walking_input_control_steps, [450])
    np.testing.assert_array_equal(
      adapter.walking_inputs[0], np.ones((20, 36), np.float32)
    )
    adapter.native.stats.return_value = {"calls_started": 350}
    with self.assertRaisesRegex(RuntimeError, "budget"):
      adapter._walking_forward({}, batch)
    self.assertEqual(adapter.native.forward.call_count, 1)

  def test_close_preserves_preclose_snapshot_and_native_statistics(self):
    adapter = object.__new__(NativeWalkingEntry)
    adapter._closed, adapter._final_snapshot = False, None
    adapter._handoff_claimed, adapter._handoff_port = True, None
    adapter.coordinator = SimpleNamespace(
      snapshot=Mock(return_value={"phase": "cpp_hold_mount_rider"}), close=Mock()
    )
    adapter.native = SimpleNamespace(
      close=Mock(), stats=Mock(return_value={"calls_completed": 350})
    )
    adapter.close()
    adapter.coordinator.snapshot.return_value = {"phase": "latched_stop"}
    self.assertEqual(adapter.snapshot(), {"phase": "cpp_hold_mount_rider"})
    self.assertEqual(adapter.native_stats(), {"calls_completed": 350})
    adapter.close()
    self.assertEqual(adapter.native.close.call_count, 1)


class HandoffConstructionTests(unittest.TestCase):
  def setup_adapter(self, stack, *, mode="walking", coordinator_error=None):
    module = "skateboard.tools.teleop_mount.native_entry"
    provider = fake_provider()
    native = SimpleNamespace(policy=object(), close=Mock())
    control = SimpleNamespace(
      phase=WalkPhase.WALKING,
      activate=Mock(),
      commit_applied=Mock(),
      fail=Mock(),
      history=np.zeros((20, 36), np.float32),
      previous_raw_action=np.zeros(12),
    )
    walking = SimpleNamespace(
      control=control,
      prepare=Mock(
        return_value=SimpleNamespace(
          target=np.asarray(HOME, np.float32),
          request=SimpleNamespace(kp=5.0, kd=0.25, phase=WalkPhase.WALKING),
        )
      ),
    )
    port = SimpleNamespace(
      activate=Mock(),
      close=Mock(),
      fail=Mock(),
      latest=None,
      prepare=Mock(
        return_value=(np.zeros(12), np.asarray(HOME, np.float32), {"policy": "HOLD"})
      ),
      commit_applied=Mock(),
    )
    stack.enter_context(
      patch(module + ".NativeEntryMeasurements", return_value=provider)
    )
    stack.enter_context(patch(module + ".NativeWalkEvaluator", return_value=native))
    stack.enter_context(patch(module + ".LegacyWalkActor", return_value=walking))
    constructor = stack.enter_context(
      patch(
        module
        + (
          ".CppHoldPort" if mode == "walking-preparation" else ".BoardAwareHandoffActor"
        ),
        return_value=port,
      )
    )
    if coordinator_error is not None:
      stack.enter_context(
        patch(module + ".MountCoordinator", side_effect=coordinator_error)
      )
    config = SimpleNamespace(
      entry_mode=mode,
      max_control_steps=650,
      walk_policy_path="policy",
      walk_library_path="library",
      walk_manifest_path="manifest",
    )
    loaded = dict(
      rider={"default_joint_pos": list(HOME)},
      mount={} if mode == "walking" else None,
      walking=dict(
        library_sha256="library pin", binding_manifest_sha256="manifest pin"
      ),
    )
    kwargs = dict(
      config=config,
      loaded=loaded,
      raw=object(),
      bridge=object(),
      json_forward=Mock(),
      validator=Mock(),
    )
    return kwargs, constructor, port, native

  def test_validation_precedes_controls_activation_stays_at_measured_hold_boundary(
    self,
  ):
    with ExitStack() as stack:
      kwargs, constructor, port, _ = self.setup_adapter(stack)
      adapter = NativeWalkingEntry(**kwargs)
      constructor.assert_called_once()
      port.activate.assert_not_called()
      adapter.activate(frame(1))
      for tick in range(550):
        adapter.prepare(
          tick,
          frame(tick + 1),
          OperatorInput(time_s=tick * 0.02, mount=tick == 450),
          wall_now=tick * 0.02,
        )
        adapter.commit_applied()
      constructor.assert_called_once()
      port.activate.assert_not_called()
      adapter.prepare(550, frame(551), OperatorInput(time_s=11.0), wall_now=11.0)
      constructor.assert_called_once()
      port.activate.assert_called_once()
      args = port.activate.call_args.args
      self.assertEqual(args[0], 0.0)
      np.testing.assert_array_equal(args[1], np.asarray(HOME, np.float32))
      self.assertEqual(args[2].sequence, 551)
      adapter.commit_applied()
      with self.assertRaisesRegex(RuntimeError, "already been claimed"):
        adapter.coordinator.handoff_factory()
      adapter.close()
      port.close.assert_called_once()

  def test_unused_prevalidated_port_closes_once_for_both_modes(self):
    for mode in ("walking", "walking-preparation"):
      with self.subTest(mode=mode), ExitStack() as stack:
        kwargs, constructor, port, native = self.setup_adapter(stack, mode=mode)
        adapter = NativeWalkingEntry(**kwargs)
        constructor.assert_called_once()
        adapter.close()
        adapter.close()
        port.activate.assert_not_called()
        port.close.assert_called_once()
        native.close.assert_called_once()

  def test_constructor_failure_closes_the_unclaimed_port_and_evaluator(self):
    with ExitStack() as stack:
      kwargs, _, port, native = self.setup_adapter(
        stack, coordinator_error=RuntimeError("bad coordinator")
      )
      with self.assertRaisesRegex(RuntimeError, "bad coordinator"):
        NativeWalkingEntry(**kwargs)
      port.activate.assert_not_called()
      port.close.assert_called_once()
      native.close.assert_called_once()


if __name__ == "__main__":
  unittest.main()
