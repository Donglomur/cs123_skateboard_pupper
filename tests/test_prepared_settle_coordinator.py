"""Selected HOME settling with fake ports; no native model, NN, or physics."""

from contextlib import ExitStack
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from skateboard.tools.legacy_walk.contract import HOME
from skateboard.tools.teleop_mount.coordinator import (
  CoordinatorError,
  MountCoordinator,
  OperatorInput,
  Phase,
)
from skateboard.tools.teleop_mount.entry import PreparedEntryEnvelope
from skateboard.tools.teleop_mount.native_entry import NativeWalkingEntry
from test_walking_coordinator import FakeHandoff, FakeWalk, measurement

HOME32 = np.asarray(HOME, np.float32)


def create(*, settle=75, envelope=None):
  hand, walk = FakeHandoff(), FakeWalk()
  factory = Mock(return_value=hand)
  coordinator = MountCoordinator(
    walk,
    factory,
    home_settle_controls=settle,
    policy_entry_envelope=envelope,
  )
  coordinator.activate(0.0, measurement(0))
  return coordinator, hand, walk, factory


def step(coordinator, tick, *, sensor=None, operator=None, commit=True):
  now = tick * 0.02
  target = coordinator.prepare(
    now,
    measurement(tick) if sensor is None else sensor,
    OperatorInput(now, mount=tick == 450) if operator is None else operator,
    wall_now=now,
  )
  if commit:
    coordinator.commit_applied()
  return target


def through_hold(*, envelope=None):
  coordinator, hand, walk, factory = create(envelope=envelope)
  for tick in range(725):
    step(coordinator, tick)
  return coordinator, hand, walk, factory


def test_725_sequence_delays_capture_until75_home_acknowledgments():
  coordinator, hand, walk, factory = create()
  for tick in range(550):
    step(coordinator, tick)
  assert coordinator.alignment_steps == 100
  assert len(walk.requests) == 450
  assert factory.call_count == 0
  for tick in range(550, 625):
    # Real q deliberately differs both from HOME and from the later capture.
    target = step(coordinator, tick, sensor=measurement(tick, q=HOME32 + 0.04))
    assert target.phase == "home_settle"
    assert np.asarray(target.target, np.float32).tobytes() == HOME32.tobytes()
    assert (target.kp, target.kd) == (7.5, 0.25)
    assert factory.call_count == 0
  assert coordinator.home_settle_steps == 75
  assert coordinator.snapshot()["home_settle_start_sim_time_s"] == 11.0
  q = HOME32 + np.float32(0.07)
  target = step(coordinator, 625, sensor=measurement(625, q=q))
  assert factory.call_count == 1
  assert np.asarray(target.target, np.float32).tobytes() == q.tobytes()
  assert hand.activation_sequence == 627
  assert hand.requests[0][0] == 0.0
  capture = coordinator.snapshot()["measured_target_capture"]
  assert capture["actual_q"] == tuple(map(float, q))
  assert capture["previous_issued_target"] == tuple(map(float, HOME32))
  assert capture["previous_command_time_s"] == 12.48
  assert capture["home_settle_committed_controls"] == 75
  for tick in range(626, 725):
    target = step(coordinator, tick)
    assert target.phase == "hold"
    assert np.asarray(target.target, np.float32).tobytes() == q.tobytes()
  assert hand.actor_requests == 0
  assert hand.commits == 100
  assert coordinator.snapshot()["cpp_next_local_time_s"] == 2.0
  target = step(coordinator, 725)
  assert target.phase == "mount"
  assert (target.kp, target.kd) == (5.5, 0.25)
  assert hand.actor_requests == 1
  assert hand.requests[-1][0] == 2.0
  assert coordinator.saturation_counts["home_settle"] == [75, 0]
  assert coordinator.saturation_counts["hold"] == [100, 0]


def test_unacknowledged75th_home_target_cannot_capture_or_claim_actor():
  coordinator, hand, _, factory = create()
  for tick in range(624):
    step(coordinator, tick)
  step(coordinator, 624, commit=False)
  assert coordinator.home_settle_steps == 74
  with pytest.raises(CoordinatorError, match="not committed"):
    step(coordinator, 625)
  assert factory.call_count == 0
  assert hand.actor_requests == 0
  assert coordinator.phase == Phase.FAULT


@pytest.mark.parametrize("problem", ["target", "gains", "sample_count"])
def test_capture_rejects_changed_home_provenance_before_claiming_actor(problem):
  coordinator, _, _, factory = create()
  for tick in range(625):
    step(coordinator, tick)
  if problem == "target":
    coordinator._last_target = tuple(HOME32 + np.float32(0.001))
  elif problem == "gains":
    coordinator._last_gains = (5.5, 0.25)
  else:
    coordinator.home_settle_steps = 76
  with pytest.raises(CoordinatorError, match="75 acknowledged"):
    step(coordinator, 625)
  assert factory.call_count == 0
  assert coordinator.phase == Phase.FAULT


@pytest.mark.parametrize("problem", ["stop", "stale", "epoch", "hard_failure"])
def test_extra_settle_keeps_live_fault_checks_before_next_target(problem):
  coordinator, hand, _, factory = create()
  for tick in range(600):
    step(coordinator, tick)
  current, operator = measurement(600), OperatorInput(12.0)
  if problem == "stop":
    operator = replace(operator, stop=True)
  elif problem == "stale":
    operator = replace(operator, time_s=11.0)
  elif problem == "epoch":
    current = replace(current, plant_epoch="replacement-plant")
  else:
    current = replace(current, native_hard_failure=True)
  with pytest.raises(CoordinatorError):
    step(coordinator, 600, sensor=current, operator=operator)
  assert coordinator.home_settle_steps == 50
  assert coordinator.phase == Phase.FAULT
  assert factory.call_count == 0
  assert hand.actor_requests == 0


def test_prepared_envelope_is_post_hold_only_and_raw_request_diagnostic_remains():
  coordinator, hand, _, _ = create(envelope=PreparedEntryEnvelope())
  for tick in range(725):
    sensor = measurement(tick, boundary="post_hold") if tick == 450 else None
    step(coordinator, tick, sensor=sensor)
  assert not coordinator.pre_geometry.allowed
  assert "inferred_reset_xy" in coordinator.snapshot()["pre_placement_diagnostic"]
  current = measurement(725, boundary="post_hold")
  preview = coordinator.preview_policy_entry(
    14.5, current, OperatorInput(14.5), wall_now=14.5
  )
  assert preview.allowed and preview.projected_final_sample
  assert preview.saturation_counts["home_settle"] == (75, 0)
  assert preview.saturation_counts["hold"] == (100, 0)
  assert sum(count for count, _ in preview.saturation_counts.values()) == 725
  assert hand.actor_requests == 0
  assert step(coordinator, 725, sensor=current).phase == "mount"
  gate = coordinator.snapshot()["post_policy_entry_gate"]
  assert "inferred_reset_xy" not in gate
  assert gate["allowed"]


@pytest.mark.parametrize(
  "problem", ["missing_settle_sample", "settle_saturation", "hold_dwell"]
)
def test_new_effort_phase_and_original_hold_dwell_block_first_mount(problem):
  coordinator, hand, _, _ = through_hold()
  expected = "ENTRY_EFFORT"
  if problem == "missing_settle_sample":
    coordinator.saturation_counts["home_settle"][0] = 74
  elif problem == "settle_saturation":
    coordinator.saturation_counts["home_settle"][1] = 4
  else:
    coordinator._hold_stable_samples = 73
    expected = "ENTRY_PHYSICAL_DWELL"
  with pytest.raises(CoordinatorError) as error:
    step(coordinator, 725)
  assert error.value.code == expected
  assert hand.actor_requests == 0


def test_zero_settle_keeps650_boundary_and_old_snapshot_fields():
  coordinator, hand, _, _ = create(settle=0)
  for tick in range(650):
    step(coordinator, tick)
  assert coordinator.home_settle_steps == 0
  assert "home_settle" not in coordinator.saturation_counts
  assert "home_settle_controls" not in coordinator.snapshot()
  assert "measured_target_capture" not in coordinator.snapshot()
  assert "handoff_start_mode" not in coordinator.snapshot()
  assert hand.commits == 100 and hand.actor_requests == 0
  assert step(coordinator, 650).phase == "mount"


@pytest.mark.parametrize("value", [1, 74, 76, -1, True, 75.0, None])
def test_unselected_settle_count_rejected(value):
  with pytest.raises(ValueError, match="selected 0 or 75"):
    create(settle=value)


def test_settle_rejects_committed_home_activation():
  with pytest.raises(ValueError, match="requires measured-q"):
    MountCoordinator(
      FakeWalk(),
      FakeHandoff,
      home_settle_controls=75,
      handoff_start_mode="committed_home_v1",
    )


def test_native_adapter_forwards_settle_and_post_envelope_without_activation():
  module = "skateboard.tools.teleop_mount.native_entry"
  native = SimpleNamespace(policy=object(), close=Mock())
  hand, envelope = FakeHandoff(), PreparedEntryEnvelope()
  with ExitStack() as stack:
    stack.enter_context(patch(module + ".NativeEntryMeasurements"))
    stack.enter_context(patch(module + ".NativeWalkEvaluator", return_value=native))
    stack.enter_context(patch(module + ".LegacyWalkActor", return_value=FakeWalk()))
    stack.enter_context(patch(module + ".BoardAwareHandoffActor", return_value=hand))
    adapter = NativeWalkingEntry(
      config=SimpleNamespace(
        entry_mode="walking",
        max_control_steps=1975,
        mount_fade_s=0.02,
        board_relative_yaw_hold=True,
        walk_policy_path="policy",
        walk_library_path="library",
        walk_manifest_path="manifest",
      ),
      loaded=dict(
        mount={},
        rider={"default_joint_pos": HOME},
        walking=dict(library_sha256="pin", binding_manifest_sha256="pin"),
      ),
      raw=object(),
      bridge=object(),
      json_forward=Mock(),
      validator=Mock(),
      home_settle_controls=75,
      policy_entry_envelope=envelope,
    )
    assert adapter.coordinator.home_settle_controls == 75
    assert adapter.coordinator.policy_entry_envelope is envelope
    assert adapter.coordinator.handoff_start_mode == "measured_q"
    assert not hand.requests and not hasattr(hand, "held")
    adapter.close()
    native.close.assert_called_once()
