"""Prepared-command admission with fake ports only; no native calls or physics."""

from contextlib import ExitStack
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from skateboard.tools.board_handoff.actor import BoardAwareHandoffActor
from skateboard.tools.board_handoff.bridge import Policy, Stage
from skateboard.tools.legacy_walk.contract import HOME, LOWER
from skateboard.tools.teleop_mount.coordinator import (
  CoordinatorError,
  MountCoordinator,
  OperatorInput,
  Phase,
)
from skateboard.tools.teleop_mount.native_entry import CppHoldPort, NativeWalkingEntry
from test_walking_coordinator import FakeHandoff, FakeWalk, measurement

HOME32 = np.asarray(HOME, np.float32)


class PreparedHandoff(FakeHandoff):
  def __init__(self):
    super().__init__()
    self.default_activations = self.prepared_activations = 0

  def activate(self, *args, **kwargs):
    self.default_activations += 1
    return super().activate(*args, **kwargs)

  def activate_prepared(self, now, actual_q, target, measured, **kwargs):
    self.prepared_activations += 1
    self.actual_q = actual_q.copy()
    self.activation_frame = measured
    self.activation_arguments = kwargs
    self.start, self.held = now, target.copy()


def step(coordinator, tick, *, measured=None, operator=None, commit=True):
  now = tick * 0.02
  target = coordinator.prepare(
    now,
    measured or measurement(tick),
    operator or OperatorInput(now),
    wall_now=now,
  )
  if commit:
    coordinator.commit_applied()
  return target


def aligned(*, mode="committed_home_v1", port=None, commit_last=True):
  hand = PreparedHandoff() if port is None else port
  factory = Mock(return_value=hand)
  walk = FakeWalk()
  coordinator = MountCoordinator(walk, factory, handoff_start_mode=mode)
  coordinator.activate(0.0, measurement(0))
  for tick in range(75):
    step(coordinator, tick)
  for tick in range(75, 175):
    step(
      coordinator,
      tick,
      measured=measurement(tick, q=HOME32 + np.float32(0.04)),
      operator=OperatorInput(tick * 0.02, mount=tick == 75),
      commit=commit_last or tick != 174,
    )
  assert factory.call_count == 0
  return coordinator, hand, factory


def test_prepared_activation_preserves_distinct_actual_q_command_and_sensor_frame():
  coordinator, hand, factory = aligned()
  current = measurement(175, q=HOME32 + np.float32(0.07))
  current.board_frame.features["joint_position_relative_home"] += np.float32(0.001)
  current.board_frame.features["joint_velocity"][:] = 0.03
  current.guard["max_joint_speed_rad_s"] = 0.03
  current.guard["max_pose_error_rad"] = 0.07
  before_q = current.board_frame.features["joint_position_relative_home"].copy()
  proposed = step(coordinator, 175, measured=current)
  assert factory.call_count == 1
  assert (hand.default_activations, hand.prepared_activations) == (0, 1)
  assert (
    hand.actual_q.tobytes()
    == np.asarray(current.actual_joint_position, np.float32).tobytes()
  )
  assert hand.held.tobytes() == HOME32.tobytes()
  assert hand.actual_q.tobytes() != hand.held.tobytes()
  assert hand.activation_frame is current.board_frame
  np.testing.assert_array_equal(
    current.board_frame.features["joint_position_relative_home"], before_q
  )
  assert hand.activation_arguments["guard"] == current.guard
  assert np.asarray(proposed.target, np.float32).tobytes() == HOME32.tobytes()
  evidence = coordinator.snapshot()["prepared_target_capture"]
  assert evidence["previous_command_time_s"] == 174 * 0.02
  assert evidence["previous_measurement_sequence"] == current.sequence - 1
  assert evidence["plant_epoch"] == current.plant_epoch
  assert evidence["previous_gains"] == (7.5, 0.25)
  assert evidence["source"] == "same_coordinator_native_write_acknowledgment"


def test_default_mode_keeps_measured_q_activation_and_existing_snapshot_schema():
  coordinator, hand, _ = aligned(mode="measured_q")
  q = HOME32 + np.float32(0.07)
  target = step(coordinator, 175, measured=measurement(175, q=q))
  assert (hand.default_activations, hand.prepared_activations) == (1, 0)
  assert np.asarray(target.target, np.float32).tobytes() == q.tobytes()
  assert coordinator.prepared_target_capture is None
  assert "prepared_target_capture" not in coordinator.snapshot()
  assert "handoff_start_mode" not in coordinator.snapshot()


def test_default_constructor_is_measured_q_and_mode_has_no_public_setter():
  coordinator = MountCoordinator(FakeWalk(), PreparedHandoff)
  assert coordinator.handoff_start_mode == "measured_q"
  with pytest.raises(AttributeError):
    coordinator.handoff_start_mode = "committed_home_v1"


@pytest.mark.parametrize("invalid", [None, "HOME", "prepared", True])
def test_unknown_mode_rejected(invalid):
  with pytest.raises(ValueError, match="activation mode"):
    MountCoordinator(FakeWalk(), PreparedHandoff, handoff_start_mode=invalid)


@pytest.mark.parametrize(
  "field,value",
  [
    ("_last_target", None),
    ("_last_gains", (5.0, 0.25)),
    ("_last_gains", (7.5, 0.3)),
    ("_last_commit_plant_epoch", "other-plant"),
    ("_last_label", "walking"),
    ("alignment_steps", 101),
    ("walking_released", False),
    ("_handoff_controls", 1),
    ("_last_time", float("nan")),
    ("_last_time", 173 * 0.02),
    ("_last_sequence", None),
    ("_last_sequence", 174),
  ],
)
def test_bad_commit_provenance_rejected_before_claiming_port(field, value):
  coordinator, hand, factory = aligned()
  setattr(coordinator, field, value)
  with pytest.raises(CoordinatorError):
    step(coordinator, 175)
  assert factory.call_count == 0
  assert hand.prepared_activations == 0
  assert coordinator.phase == Phase.FAULT


@pytest.mark.parametrize("signed_zero", [False, True])
def test_changed_home_command_bytes_rejected(signed_zero):
  coordinator, _, factory = aligned()
  changed = HOME32.copy()
  if signed_zero:
    index = int(np.flatnonzero(changed == 0)[0])
    changed[index] = np.float32(-0.0)
  else:
    changed[0] = np.nextafter(changed[0], np.float32(np.inf))
  coordinator._last_target = tuple(map(float, changed))
  with pytest.raises(CoordinatorError, match="exact acknowledged"):
    step(coordinator, 175)
  assert factory.call_count == 0


def test_prepared_but_unacknowledged_final_alignment_cannot_activate():
  coordinator, _, factory = aligned(commit_last=False)
  assert coordinator.alignment_steps == 99
  assert coordinator._last_target != coordinator.pending.target
  with pytest.raises(CoordinatorError, match="not committed"):
    step(coordinator, 175)
  assert factory.call_count == 0


@pytest.mark.parametrize(
  "change", ["epoch", "sequence", "stop", "stale", "actual_limit"]
)
def test_measurement_and_operator_guards_still_precede_prepared_activation(change):
  coordinator, _, factory = aligned()
  current, op = measurement(175), OperatorInput(3.5)
  if change == "epoch":
    current = replace(current, plant_epoch="new-plant")
  elif change == "sequence":
    current = replace(
      current, board_frame=replace(current.board_frame, sequence=current.sequence - 1)
    )
  elif change == "stop":
    op = replace(op, stop=True)
  elif change == "stale":
    op = replace(op, time_s=3.0)
  else:
    q = HOME32.copy()
    q[0] = np.float32(LOWER[0] - 0.001)
    current = replace(current, actual_joint_position=tuple(q))
  with pytest.raises(CoordinatorError):
    step(coordinator, 175, measured=current, operator=op)
  assert factory.call_count == 0
  assert coordinator.phase == Phase.FAULT


def test_wrong_phase_is_not_eligible_for_prepared_command_admission():
  coordinator, _, _ = aligned()
  coordinator.phase = Phase.WALKING
  with pytest.raises(CoordinatorError, match="acknowledged alignment"):
    coordinator._committed_home_target(3.5, measurement(175))


def test_missing_new_port_api_fails_without_default_fallback():
  coordinator, hand, factory = aligned(port=FakeHandoff())
  with pytest.raises(AttributeError, match="activate_prepared"):
    step(coordinator, 175)
  assert factory.call_count == 1
  assert not hasattr(hand, "held")
  assert coordinator.phase == Phase.FAULT
  assert hand.fault is not None


def test_original_geometry_gate_still_precedes_any_mount_request():
  coordinator, hand, _ = aligned()
  for tick in range(175, 275):
    target = step(coordinator, tick, measured=measurement(tick, q=HOME32 + 0.04))
    assert np.asarray(target.target, np.float32).tobytes() == HOME32.tobytes()
  assert len(hand.requests) == 100
  assert hand.actor_requests == 0
  with pytest.raises(CoordinatorError):
    step(coordinator, 275, measured=measurement(275, boundary="post_hold"))
  assert coordinator.snapshot()["fault_code"] == "POLICY_ENTRY_GEOMETRY"
  assert hand.actor_requests == 0


class FakeControl:
  def __init__(self):
    self.activate = Mock()
    self.activate_prepared = Mock(side_effect=self._activate_prepared)
    self.fail = Mock()
    self.commits = 0

  def _activate_prepared(self, now, q, target, sample):
    self.actual_q, self.held, self.sample = q.copy(), target.copy(), sample

  def prepare(self, now, sample, **kwargs):
    self.sample = sample
    return Policy.HOLD

  def snapshot(self):
    return dict(stage=Stage.MOUNTING, applied_target=self.held)

  def complete(self, _):
    return self.held.copy()

  def commit_applied(self):
    self.commits += 1


def port_and_frame():
  control = FakeControl()
  bridge = SimpleNamespace(create_control=Mock(return_value=control))
  port = CppHoldPort(bridge, dict(default_joint_pos=HOME, action_scale=0.75))
  current = measurement(175, q=HOME32 + np.float32(0.07))
  # Supply the additional canonical feature fields expected by BoardAwareInput.
  current.board_frame.features.update(
    deck_position_body=np.zeros(3, np.float32),
    deck_rotation_columns=np.asarray([1, 0, 0, 0, 1, 0], np.float32),
    foot_positions_body=np.zeros(12, np.float32),
    support_flags=np.zeros(4, np.float32),
  )
  return port, control, current


def sensor_arguments(current, now=0.0):
  return dict(board_stamp_s=now, contact_stamp_s=now, guard=current.guard)


def test_hold_port_preserves_real_sample_and_exact_command_for100_controls():
  port, control, current = port_and_frame()
  q = np.asarray(current.actual_joint_position, np.float32)
  port.activate_prepared(
    0.0, q, HOME32, current.board_frame, **sensor_arguments(current)
  )
  assert control.actual_q.tobytes() == q.tobytes()
  assert control.held.tobytes() == HOME32.tobytes()
  np.testing.assert_array_equal(
    control.sample.joint_position_relative_home,
    current.board_frame.features["joint_position_relative_home"],
  )
  control.activate.assert_not_called()
  for tick in range(100):
    frame = replace(current.board_frame, sequence=current.sequence + tick)
    _, target, _ = port.prepare(
      tick * 0.02, frame, **sensor_arguments(current, tick * 0.02)
    )
    assert target.tobytes() == HOME32.tobytes()
    port.commit_applied()
  assert control.commits == port.steps == 100
  with pytest.raises(RuntimeError, match="exhausted"):
    port.prepare(
      2.0,
      replace(current.board_frame, sequence=current.sequence + 100),
      **sensor_arguments(current, 2.0),
    )


@pytest.mark.parametrize(
  "bad_q,bad_target",
  [
    ([0.0], HOME32),
    (HOME32, [0.0]),
    (np.full(12, np.nan), HOME32),
    (HOME32, np.full(12, np.inf)),
  ],
)
def test_hold_port_malformed_arrays_latch_before_bridge_call(bad_q, bad_target):
  port, control, current = port_and_frame()
  with pytest.raises(ValueError, match="finite q and command"):
    port.activate_prepared(
      0.0, bad_q, bad_target, current.board_frame, **sensor_arguments(current)
    )
  control.activate_prepared.assert_not_called()
  control.activate.assert_not_called()
  control.fail.assert_called_once()
  assert port._fault is not None


def test_hold_port_missing_abi_latches_without_fallback():
  port, control, current = port_and_frame()
  del control.activate_prepared
  with pytest.raises(AttributeError):
    port.activate_prepared(
      0.0, HOME32, HOME32, current.board_frame, **sensor_arguments(current)
    )
  control.activate.assert_not_called()
  control.fail.assert_called_once()
  assert not port._activated


def test_full_actor_passes_two_arrays_and_transport_errors_latch():
  _, control, current = port_and_frame()
  actor = object.__new__(BoardAwareHandoffActor)
  actor.control, actor._pending = control, False
  q = np.asarray(current.actual_joint_position, np.float32)
  actor.activate_prepared(
    0.0, q, HOME32, current.board_frame, **sensor_arguments(current)
  )
  assert control.actual_q.tobytes() == q.tobytes()
  assert control.held.tobytes() == HOME32.tobytes()
  control.activate.assert_not_called()
  control.activate_prepared.side_effect = ValueError("bad typed transport")
  with pytest.raises(ValueError, match="typed transport"):
    actor.activate_prepared(
      0.0, q, HOME32, current.board_frame, **sensor_arguments(current)
    )
  control.fail.assert_called_once_with("bad typed transport")


def test_native_entry_explicit_keyword_selects_mode_without_cli_target_values():
  module = "skateboard.tools.teleop_mount.native_entry"
  native = SimpleNamespace(policy=object(), close=Mock())
  hand = PreparedHandoff()
  with ExitStack() as stack:
    stack.enter_context(patch(module + ".NativeEntryMeasurements"))
    stack.enter_context(patch(module + ".NativeWalkEvaluator", return_value=native))
    stack.enter_context(patch(module + ".LegacyWalkActor", return_value=FakeWalk()))
    stack.enter_context(patch(module + ".CppHoldPort", return_value=hand))
    adapter = NativeWalkingEntry(
      config=SimpleNamespace(
        entry_mode="walking-preparation",
        walk_policy_path="policy",
        walk_library_path="library",
        walk_manifest_path="manifest",
      ),
      loaded=dict(
        rider={"default_joint_pos": HOME},
        walking=dict(library_sha256="pin", binding_manifest_sha256="pin"),
      ),
      raw=object(),
      bridge=object(),
      json_forward=Mock(),
      validator=Mock(),
      handoff_start_mode="committed_home_v1",
    )
    assert adapter.coordinator.handoff_start_mode == "committed_home_v1"
    assert hand.prepared_activations == 0
    assert hand.default_activations == 0
    adapter.close()
    native.close.assert_called_once()
