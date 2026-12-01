"""Prepared walking wiring with fake ports only; no native or physics execution."""

import ast
import copy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from skateboard.tools.board_handoff import runtime
from skateboard.tools.teleop_mount.native_entry import NativeWalkingEntry


@dataclass(frozen=True)
class Verdict:
  allowed: bool
  code: str | None
  reason: str


def diagnostic(allowed=True):
  verdict = Verdict(
    allowed,
    None if allowed else "POLICY_ENTRY_GEOMETRY",
    "inside" if allowed else "outside",
  )
  walking = SimpleNamespace(
    preview_policy_entry=Mock(return_value=verdict),
    prepare=Mock(side_effect=AssertionError("diagnostic cannot issue a command")),
    snapshot=Mock(return_value={"mount_requests": 1, "cpp_committed_controls": 100}),
    physical_state=Mock(return_value={"finite": True}),
    native_stats=Mock(return_value={"calls_completed": 350}),
    last_handoff_input=None,
  )
  budget = SimpleNamespace(control_steps=650, physics_steps=3250)
  report = dict(
    passed=False,
    preparation_final_75_standing=True,
    preparation_saturation_pass=True,
  )
  return walking, budget, report


@pytest.mark.parametrize("allowed", [True, False])
def test_preparation_reports_actual_verdict_without_another_control(allowed):
  walking, budget, report = diagnostic(allowed)
  frame, operator = object(), object()
  runtime.finish_walking_preparation(
    walking, budget, frame, operator, wall_now=19.0, report=report
  )
  walking.preview_policy_entry.assert_called_once_with(
    650, frame, operator, wall_now=19.0
  )
  walking.prepare.assert_not_called()
  assert (budget.control_steps, budget.physics_steps) == (650, 3250)
  assert report["entry_preparation_criteria_met"] is allowed
  assert report["entry_gate_result"]["allowed"] is allowed
  assert report["status"] == "completed"
  assert report["passed"] is False


@pytest.mark.parametrize(
  "condition",
  ["controls", "physics", "mounts", "holds", "walking", "actor", "standing", "effort"],
)
def test_inside_geometry_does_not_override_any_preparation_requirement(condition):
  walking, budget, report = diagnostic()
  if condition == "controls":
    budget.control_steps -= 1
  elif condition == "physics":
    budget.physics_steps -= 1
  elif condition == "mounts":
    walking.snapshot.return_value["mount_requests"] = 2
  elif condition == "holds":
    walking.snapshot.return_value["cpp_committed_controls"] = 99
  elif condition == "walking":
    walking.native_stats.return_value["calls_completed"] = 351
  elif condition == "actor":
    walking.last_handoff_input = [0.0]
  elif condition == "standing":
    report["preparation_final_75_standing"] = False
  else:
    report["preparation_saturation_pass"] = False
  runtime.finish_walking_preparation(
    walking, budget, object(), object(), wall_now=19.0, report=report
  )
  assert not report["entry_preparation_criteria_met"]
  walking.prepare.assert_not_called()


def test_invalid_operator_or_measurement_is_not_a_completed_diagnostic():
  walking, budget, report = diagnostic()
  walking.preview_policy_entry.side_effect = RuntimeError("stale input")
  with pytest.raises(RuntimeError, match="stale input"):
    runtime.finish_walking_preparation(
      walking, budget, object(), object(), wall_now=19.0, report=report
    )
  assert "entry_preparation_criteria_met" not in report
  assert "status" not in report


def test_only_shared_walking_constructor_selects_prepared_mode():
  tree = ast.parse(Path(runtime.__file__).read_text())
  constructors = [
    node
    for node in ast.walk(tree)
    if isinstance(node, ast.Call)
    and isinstance(node.func, ast.Name)
    and node.func.id == "NativeWalkingEntry"
  ]
  assert len(constructors) == 1
  keyword = next(item for item in constructors[0].keywords if item.arg is None)
  assert isinstance(keyword.value, ast.Name)
  assert keyword.value.id == "startup_options"
  assert runtime.walking_startup_options(
    SimpleNamespace(prepared_walking_entry=False)
  ) == {"handoff_start_mode": "committed_home_v1"}
  nominal = [
    node
    for node in ast.walk(tree)
    if isinstance(node, ast.Call)
    and isinstance(node.func, ast.Name)
    and node.func.id == "BoardAwareHandoffActor"
  ]
  assert len(nominal) == 1
  assert all(item.arg != "handoff_start_mode" for item in nominal[0].keywords)


def wrapper():
  entry = object.__new__(NativeWalkingEntry)
  entry._closed = False
  entry._active_tick = None
  entry.last_measurement = "previous measured input"
  entry.last_physical_state = {"previous": True}
  entry.walking_inputs = ["existing history"]
  entry.physical_entry_state = Mock(return_value=("current measurement", {}))
  entry.coordinator = SimpleNamespace(
    preview_policy_entry=Mock(return_value="valid verdict"), fail=Mock()
  )
  return entry


def test_native_wrapper_reads_existing_measurement_without_publishing_an_input():
  entry = wrapper()
  before = copy.deepcopy(
    (entry.last_measurement, entry.last_physical_state, entry.walking_inputs)
  )
  frame, operator = object(), object()
  assert (
    entry.preview_policy_entry(650, frame, operator, wall_now=21.0) == "valid verdict"
  )
  entry.physical_entry_state.assert_called_once_with(frame, 650)
  entry.coordinator.preview_policy_entry.assert_called_once_with(
    13.0, "current measurement", operator, wall_now=21.0
  )
  assert before == (
    entry.last_measurement,
    entry.last_physical_state,
    entry.walking_inputs,
  )
  assert entry._active_tick is None
  entry.coordinator.fail.assert_not_called()


def test_native_wrapper_latches_an_invalid_preview_through_existing_fail_path():
  entry = wrapper()
  entry.coordinator.preview_policy_entry.side_effect = RuntimeError("plant changed")
  with pytest.raises(RuntimeError, match="plant changed"):
    entry.preview_policy_entry(650, object(), object(), wall_now=21.0)
  entry.coordinator.fail.assert_called_once_with("plant changed", "CONTRACT")
  assert entry._active_tick is None


def test_native_wrapper_closed_port_cannot_read_or_preview():
  entry = wrapper()
  entry._closed = True
  with pytest.raises(RuntimeError, match="closed"):
    entry.preview_policy_entry(650, object(), object(), wall_now=21.0)
  entry.physical_entry_state.assert_not_called()
  entry.coordinator.preview_policy_entry.assert_not_called()
  entry.coordinator.fail.assert_called_once_with("walking entry is closed", "CONTRACT")
