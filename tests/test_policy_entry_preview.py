"""Shared entry predicate using fake ports only; no model, C++, or physics."""

import pickle
from dataclasses import asdict, replace

import numpy as np
import pytest
from skateboard.tools.legacy_walk.contract import HOME, LOWER
from skateboard.tools.teleop_mount.coordinator import (
  CoordinatorError,
  MountCoordinator,
  OperatorInput,
  Phase,
)
from test_walking_coordinator import FakeHandoff, FakeWalk, measurement


class PreparedHandoff(FakeHandoff):
  def activate_prepared(self, now, actual_q, target, measured, **kwargs):
    self.actual_q = actual_q.copy()
    super().activate(now, target, measured, **kwargs)


def make_boundary(*, mode="committed_home_v1"):
  walk, hand = FakeWalk(), PreparedHandoff()
  coordinator = MountCoordinator(walk, lambda: hand, handoff_start_mode=mode)
  coordinator.activate(0.0, measurement(0))
  for tick in range(650):
    now = tick * 0.02
    coordinator.prepare(
      now,
      measurement(tick),
      OperatorInput(now, mount=tick == 450),
      wall_now=now,
    )
    coordinator.commit_applied()
  assert coordinator.saturation_counts["hold"] == [99, 0]
  assert coordinator._handoff_controls == 100
  assert len(hand.requests) == hand.commits == 100
  return coordinator, hand


@pytest.fixture
def boundary():
  return make_boundary()


def state_bytes(coordinator):
  """Include private clocks, edges, history, pending authority and port state."""
  state = {
    key: value
    for key, value in vars(coordinator).items()
    if key not in ("walking", "handoff") and not callable(value)
  }
  state["walking_requests"] = coordinator.walking.requests
  state["walking_control"] = vars(coordinator.walking.control)
  state["handoff"] = (
    vars(coordinator.handoff) if coordinator.handoff is not None else None
  )
  return pickle.dumps(state, protocol=5)


def preview(coordinator, measured=None, operator=None, *, now=13.0, wall_now=13.0):
  return coordinator.preview_policy_entry(
    now,
    measured if measured is not None else measurement(650),
    operator if operator is not None else OperatorInput(13.0),
    wall_now=wall_now,
  )


def prepare(coordinator, measured=None, operator=None):
  return coordinator.prepare(
    13.0,
    measured if measured is not None else measurement(650),
    operator if operator is not None else OperatorInput(13.0),
    wall_now=13.0,
  )


def test_repeated_preview_projects_final_outcome_once_without_mutation(boundary):
  coordinator, hand = boundary
  before = state_bytes(coordinator)
  op = OperatorInput(13.0, mount=True, confirm=True)
  first = preview(coordinator, operator=op)
  second = preview(coordinator, operator=op)
  assert first == second
  assert first.allowed and first.code is None and first.geometry.allowed
  assert first.projected_final_sample
  assert first.time_s == 13.0 and first.measurement_sequence == 652
  assert first.saturation_counts["hold"] == (100, 0)
  assert first.saturation_counts[Phase.ALIGNING.value] == (100, 0)
  assert sum(row[0] for row in first.saturation_counts.values()) == 650
  assert coordinator.saturation_counts["hold"] == [99, 0]
  assert coordinator.post_geometry is None
  assert state_bytes(coordinator) == before
  assert hand.actor_requests == 0
  # Returned data owns its maps and cannot corrupt live bookkeeping.
  first.saturation_counts["hold"] = (999, 999)
  assert state_bytes(coordinator) == before


def test_actual_prepare_after_preview_consumes_once_and_reaches_real_port(boundary):
  coordinator, hand = boundary
  expected = preview(coordinator)
  target = prepare(coordinator)
  assert target.phase == "mount"
  assert len(hand.requests) == 101 and hand.actor_requests == 1
  assert coordinator.post_geometry == expected.geometry
  assert coordinator.saturation_counts == {
    key: list(value) for key, value in expected.saturation_counts.items()
  }
  assert sum(row[0] for row in coordinator.saturation_counts.values()) == 650
  assert hand.requests[-1][0] == 2.0
  assert hand.commits == 100
  coordinator.commit_applied()
  assert hand.commits == 101


def test_default_measured_q_path_retains_same_entry_predicate_and_schema():
  coordinator, hand = make_boundary(mode="measured_q")
  before = state_bytes(coordinator)
  result = preview(coordinator)
  assert result.allowed
  assert state_bytes(coordinator) == before
  assert "handoff_start_mode" not in coordinator.snapshot()
  assert "prepared_target_capture" not in coordinator.snapshot()
  assert prepare(coordinator).phase == "mount"
  assert hand.actor_requests == 1
  assert coordinator.post_geometry == result.geometry


@pytest.mark.parametrize(
  "problem", ["geometry", "current_stance", "prior_dwell", "effort"]
)
def test_shared_negative_verdict_matches_actual_gate_before_port(boundary, problem):
  coordinator, hand = boundary
  current = measurement(650)
  expected = {
    "geometry": "POLICY_ENTRY_GEOMETRY",
    "current_stance": "ENTRY_PHYSICAL_DWELL",
    "prior_dwell": "ENTRY_PHYSICAL_DWELL",
    "effort": "ENTRY_EFFORT",
  }[problem]
  if problem == "geometry":
    current = measurement(650, boundary="post_hold")
  elif problem == "current_stance":
    current = replace(current, floor_supports=(True, True, True, False))
  elif problem == "prior_dwell":
    coordinator._hold_stable_samples = 73
  else:
    coordinator.saturation_counts["hold"][1] = 5
    current = replace(current, actuator_force=(2.85,) + (0.0,) * 11)
  before = state_bytes(coordinator)
  verdict = preview(coordinator, current)
  assert not verdict.allowed and verdict.code == expected
  assert state_bytes(coordinator) == before
  with pytest.raises(CoordinatorError) as error:
    prepare(coordinator, current)
  assert error.value.code == verdict.code
  assert str(error.value) == verdict.reason
  assert coordinator.post_geometry == verdict.geometry
  assert coordinator.phase == Phase.FAULT
  assert coordinator.fault_code == verdict.code
  assert hand.actor_requests == 0 and len(hand.requests) == 100


def test_entry_gate_precedence_is_geometry_then_dwell_then_effort(boundary):
  coordinator, _ = boundary
  coordinator._hold_stable_samples = 73
  coordinator.saturation_counts["hold"][1] = 10
  current = replace(measurement(650, boundary="post_hold"), shell_contact=True)
  assert preview(coordinator, current).code == "POLICY_ENTRY_GEOMETRY"
  assert preview(coordinator).code == "ENTRY_PHYSICAL_DWELL"
  coordinator._hold_stable_samples = 74
  assert preview(coordinator).code == "ENTRY_EFFORT"


def test_exactly_prior74_and_current_standing_pass_without_increment(boundary):
  coordinator, _ = boundary
  coordinator._hold_stable_samples = 74
  before = state_bytes(coordinator)
  assert preview(coordinator).allowed
  assert coordinator._hold_stable_samples == 74
  assert state_bytes(coordinator) == before


@pytest.mark.parametrize(
  "prior,force,allowed", [(4, 2.85, True), (5, 2.85, False), (5, 2.849, True)]
)
def test_final_effort_sample_uses_original_threshold_and_100_denominator(
  boundary, prior, force, allowed
):
  coordinator, _ = boundary
  coordinator.saturation_counts["hold"][1] = prior
  current = replace(measurement(650), actuator_force=(force,) + (0.0,) * 11)
  before = state_bytes(coordinator)
  result = preview(coordinator, current)
  assert result.allowed is allowed
  assert result.saturation_counts["hold"] == (100, prior + int(force >= 2.85))
  assert state_bytes(coordinator) == before


@pytest.mark.parametrize("phase", ["walking", Phase.ALIGNING.value])
def test_overall_and_alignment_effort_budget_still_apply(boundary, phase):
  coordinator, _ = boundary
  coordinator.saturation_counts[phase][1] = 34 if phase == "walking" else 6
  assert preview(coordinator).code == "ENTRY_EFFORT"


def test_preview_is_not_authorization_for_changed_actual_measurement(boundary):
  coordinator, hand = boundary
  assert preview(coordinator).allowed
  with pytest.raises(CoordinatorError) as error:
    prepare(coordinator, measurement(650, boundary="post_hold"))
  assert error.value.code == "POLICY_ENTRY_GEOMETRY"
  assert hand.actor_requests == 0


@pytest.mark.parametrize(
  "field,value",
  [
    ("phase", Phase.WALKING),
    ("phase", Phase.FAULT),
    ("fault", "existing fault"),
    ("pending", object()),
    ("handoff", None),
    ("_handoff_controls", 99),
    ("_handoff_controls", 101),
    ("_last_label", "mount"),
    ("post_geometry", object()),
  ],
)
def test_preview_invalid_lifecycle_raises_without_mutation(boundary, field, value):
  coordinator, _ = boundary
  setattr(coordinator, field, value)
  before = state_bytes(coordinator)
  with pytest.raises(CoordinatorError):
    preview(coordinator)
  assert state_bytes(coordinator) == before


@pytest.mark.parametrize(
  "change",
  [
    "tick",
    "nan_tick",
    "measurement_time",
    "sequence",
    "epoch",
    "joint_source",
    "support_source",
    "effort_source",
    "strict_source",
    "actual_limit",
    "nonfinite",
    "hard_failure",
    "floor_layout",
    "geometry_source",
  ],
)
def test_preview_invalid_measurement_is_read_only(boundary, change):
  coordinator, _ = boundary
  current, now = measurement(650), 13.0
  if change == "tick":
    now = 13.02
  elif change == "nan_tick":
    now = float("nan")
  elif change == "measurement_time":
    current = replace(current, time_s=12.98)
  elif change == "sequence":
    current = replace(current, board_frame=replace(current.board_frame, sequence=651))
  elif change == "epoch":
    current = replace(current, plant_epoch="another-plant")
  elif change in ("joint_source", "support_source", "effort_source", "geometry_source"):
    current = replace(current, **{change: "unsupported"})
  elif change == "strict_source":
    current = replace(current, strict_mount_source="unsupported")
  elif change in ("actual_limit", "nonfinite"):
    q = np.asarray(HOME, np.float64)
    q[0] = LOWER[0] - 0.01 if change == "actual_limit" else np.nan
    current = replace(current, actual_joint_position=tuple(q))
  elif change == "hard_failure":
    current = replace(current, native_hard_failure=True)
  else:
    current = replace(current, floor_supports=(True, True, True))
  before = state_bytes(coordinator)
  with pytest.raises((CoordinatorError, ValueError)):
    preview(coordinator, current, now=now)
  assert state_bytes(coordinator) == before


@pytest.mark.parametrize(
  "change",
  [
    "missing",
    "stop",
    "stale",
    "future",
    "disconnected",
    "unfocused",
    "nan_axes",
    "axes_shape",
    "wall_reverse",
    "wall_nonfinite",
  ],
)
def test_preview_operator_errors_do_not_latch_or_consume_edges(boundary, change):
  coordinator, _ = boundary
  op, wall = OperatorInput(13.0, mount=True, confirm=True), 13.0
  if change == "missing":
    op = object()
  elif change == "stop":
    op = replace(op, stop=True)
  elif change == "stale":
    op = replace(op, time_s=12.749)
  elif change == "future":
    op = replace(op, time_s=13.001)
  elif change == "disconnected":
    op = replace(op, connected=False)
  elif change == "unfocused":
    op = replace(op, focused=False)
  elif change == "nan_axes":
    op = replace(op, sticks=(0.0, float("nan"), 0.0))
  elif change == "axes_shape":
    op = replace(op, sticks=(0.0, 0.0))
  elif change == "wall_reverse":
    wall = 12.97
  else:
    wall = float("nan")
  before = state_bytes(coordinator)
  with pytest.raises(CoordinatorError):
    preview(coordinator, operator=op, wall_now=wall)
  assert state_bytes(coordinator) == before
  assert coordinator.fault is None


def test_operator_preview_does_not_consume_confirm_edge_for_actual_prepare(boundary):
  coordinator, hand = boundary
  hand.latest = {"stage": "READY"}
  coordinator._mount_stable_samples = 75
  current = replace(measurement(650), strict_mount_qualified=True)
  op = OperatorInput(13.0, confirm=True)
  before = state_bytes(coordinator)
  assert preview(coordinator, current, op).allowed
  assert state_bytes(coordinator) == before
  prepare(coordinator, current, op)
  assert coordinator._confirm_previous
  # Existing prepare resets mount dwell after a HOLD sample, as before.
  assert not hand.requests[-1][2]["confirm_button"]


def test_verdict_is_serializable_with_explicit_projection_metadata(boundary):
  coordinator, _ = boundary
  result = asdict(preview(coordinator))
  assert result["allowed"]
  assert result["geometry"]["allowed"]
  assert result["projected_final_sample"]
  assert result["saturation_counts"]["hold"] == (100, 0)
