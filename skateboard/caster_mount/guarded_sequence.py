"""Replay a C++ adapter's accepted button plan through the continuous simulator.

The guard plan is compiled from the published adapter with a disclosed test
clock and fake ROS services. Python never decides ride eligibility. Each actual
router transition must match the mode that the C++ plan used for confirmation.
This is simulated protocol qualification, not a ROS or hardware execution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

ARCHIVE_SHA256 = "ccf8759e49ee8ce745bf7c0159517486ea6286718cf59e0dd34719cd7b5e941d"
CONTROL_HZ = 52
CONTROL_STEPS = 2288
EXPECTED_EDGES = {0: "x", 364: "circle", 1560: "square", 2288: "stop"}


def file_sha256(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def load_selected_plan(path: Path, expected_sha256: str) -> dict[str, Any]:
  """Require the plan hash frozen separately when the experiment was selected."""
  contents = path.read_bytes()
  if hashlib.sha256(contents).hexdigest() != expected_sha256:
    raise ValueError(
      "Guard plan differs from the separately selected experiment SHA256"
    )
  plan = json.loads(contents)
  validate_plan(plan)
  return plan


def validate_plan(plan: dict[str, Any]) -> None:
  """Check the selected experiment contract; do not recompute guard decisions."""
  from skateboard.caster_mount.guard_plan import validate_guard_plan

  validate_guard_plan(plan)
  if (
    plan.get("schema_version") != 1
    or plan.get("control_hz") != CONTROL_HZ
    or plan.get("control_steps") != CONTROL_STEPS
    or plan.get("minimum_seconds") != 22.02
  ):
    raise ValueError("Guard plan differs from the selected 44s/52Hz experiment")
  provenance = plan.get("provenance", {})
  if provenance.get("archive_sha256") != ARCHIVE_SHA256:
    raise ValueError("Guard plan does not use the selected published overlay")
  rows = plan.get("rows")
  if not isinstance(rows, list) or len(rows) != CONTROL_STEPS + 1:
    raise ValueError("Guard plan must include every control and the final stop")
  for tick, row in enumerate(rows):
    if row.get("tick") != tick or not math.isclose(
      row.get("time_s", float("nan")), tick / CONTROL_HZ, abs_tol=1e-9
    ):
      raise ValueError("Guard plan has a missing or mistimed control row")
    if row.get("mode_before") not in {"off", "walk", "mount", "ride"} or row.get(
      "mode_after"
    ) not in {"off", "walk", "mount", "ride"}:
      raise ValueError("Guard plan contains an unsupported controller mode")
    if any(mode != row["mode_before"] for mode in row["list_confirmation_modes"]):
      raise ValueError("C++ ListControllers inputs differ from the route mode")
    for field in ("raw_buttons", "accepted_buttons"):
      value = row.get(field)
      if (
        not isinstance(value, list)
        or len(value) != len(set(value))
        or any(x not in {"x", "circle", "square", "stop"} for x in value)
      ):
        raise ValueError(f"Malformed guard-plan {field}")
  accepted = {
    row["tick"]: row["accepted_buttons"] for row in rows if row["accepted_buttons"]
  }
  if accepted != {tick: [button] for tick, button in EXPECTED_EDGES.items()}:
    raise ValueError("Actual C++ accepted edges do not complete the selected route")


def active_mode(router: Any) -> str:
  return "off" if router.stopped else router.mode


def checked_router_type(base: Any, plan: dict[str, Any], instances: list[Any]):
  """Bind a precomputed C++ execution to actual simulator state at each tick."""
  validate_plan(plan)

  class GuardPlanRouter(base):
    def __init__(self, *args, **kwargs):
      super().__init__(*args, **kwargs)
      self.guard_trace: list[dict[str, Any]] = []
      self.guard_failures: list[str] = []
      instances.append(self)

    def update(self, t, sensors, buttons):
      tick = len(self.guard_trace)
      if tick > CONTROL_STEPS or not math.isclose(t, tick / CONTROL_HZ, abs_tol=1e-9):
        raise RuntimeError(
          "Guard replay received a skipped, repeated or mistimed update"
        )
      row = plan["rows"][tick]
      actual_before = active_mode(self)
      entry = {
        "tick": tick,
        "time_s": float(t),
        "actual_mode_before": actual_before,
        "expected_mode_before": row["mode_before"],
        "raw_buttons": row["raw_buttons"],
        "accepted_buttons": row["accepted_buttons"],
        "list_confirmation_times": row["list_confirmation_times"],
        "list_confirmation_modes": row["list_confirmation_modes"],
      }
      self.guard_trace.append(entry)
      expected_input = {EXPECTED_EDGES[tick]} if tick in EXPECTED_EDGES else set()
      try:
        if set(buttons) != expected_input:
          raise RuntimeError("Harness button schedule differs from the C++ plan")
        if actual_before != row["mode_before"]:
          raise RuntimeError(
            "Actual simulator mode differs from C++ confirmation input"
          )
        if any(mode != actual_before for mode in row["list_confirmation_modes"]):
          raise RuntimeError(
            "C++ ListControllers input differs from actual simulator mode"
          )
        previous_events = len(self.events)
        # Only the shipped C++ adapter's emitted requests reach the simulator.
        # The early held Square levels in raw_buttons never bypass that result.
        super().update(t, sensors, set(row["accepted_buttons"]))
        actual_after = active_mode(self)
        entry["actual_mode_after"] = actual_after
        entry["expected_mode_after"] = row["mode_after"]
        if actual_after != row["mode_after"]:
          raise RuntimeError(
            "Simulator did not complete the C++ plan's acknowledged switch"
          )
        emitted = [event["button"] for event in self.events[previous_events:]]
        if emitted != row["accepted_buttons"]:
          raise RuntimeError("Actual router events differ from accepted C++ requests")
        entry["matched"] = True
      except Exception as error:
        entry["matched"] = False
        entry["failure"] = str(error)
        self.guard_failures.append(str(error))
        raise

  return GuardPlanRouter


def validate_route_arguments(args: Any, policy: dict[str, Any]) -> None:
  required = {
    "control_hz": 52,
    "walk_motion_seconds": 1.0,
    "walk_speed": 0.1,
    "walk_settle_seconds": 2.0,
    "mount_final_hold_seconds": 4.0,
    "ride_seconds": 10.0,
    "ride_speed": 0.2,
    "include_triangle": False,
    "reference_mount": False,
    "encoder_limit_teacher": False,
    "max_control_steps": 2288,
  }
  for key, expected in required.items():
    if getattr(args, key) != expected:
      raise ValueError(f"Guarded experiment requires {key}={expected}")
  if policy.get("in_shape") != [None, 69] or policy.get("observation_history") != 1:
    raise ValueError("Guarded mount requires the ordinary 69-input actor")
  trick = policy.get("trick", {})
  if trick.get("frames") != 751 or trick.get("fps") != 50 or trick.get("clips"):
    raise ValueError("Selected guard timing requires the single 751-frame/50fps motion")


def validate_physical_report(report: dict[str, Any], router: Any) -> list[str]:
  failures = list(router.guard_failures)
  if len(router.guard_trace) != CONTROL_STEPS + 1:
    failures.append("Guarded route did not reach the final stop")
  if any(not row.get("matched") for row in router.guard_trace):
    failures.append("At least one actual controller-mode correspondence failed")
  for name, value in (
    ("control_steps", 2288),
    ("physics_steps", 22880),
    ("policy_inferences", 1976),
  ):
    if report.get(name) != value:
      failures.append(f"Physical report has unexpected {name}")
  expected = [(tick / CONTROL_HZ, button) for tick, button in EXPECTED_EDGES.items()]
  actual = [(event["time_s"], event["button"]) for event in router.events]
  reported = [(event["time_s"], event["button"]) for event in report.get("buttons", [])]
  if actual != expected or reported != expected:
    failures.append("Recorded simulator events differ from the accepted C++ plan")
  if not report.get("pass") or not report.get("learned_goal_pass"):
    failures.append("Independent physical full-sequence qualification failed")
  return failures


def main(argv=None) -> int:
  parser = argparse.ArgumentParser(description=__doc__, add_help=False)
  parser.add_argument("--guard-plan", type=Path, required=True)
  parser.add_argument("--guard-plan-sha256", required=True)
  known, sequence_args = parser.parse_known_args(argv)
  plan = load_selected_plan(known.guard_plan, known.guard_plan_sha256)
  # Importing the harness does not create an environment or execute an actor.
  # The explicit call to main below is the selected physical experiment.
  from skateboard.caster_mount import controller_sequence as sequence

  args = sequence.parse_args(sequence_args)
  policy = json.loads(args.mount_policy.read_text())
  validate_route_arguments(args, policy)
  output = args.output
  if output.exists():
    raise FileExistsError("Use a fresh output directory for guarded qualification")
  source_paths = {
    "wrapper": Path(__file__),
    "harness": Path(sequence.__file__),
    "runtime": Path(sequence.__file__).with_name("controller_runtime.py"),
  }
  source_hashes = {name: file_sha256(path) for name, path in source_paths.items()}
  original = sequence.ButtonRouter
  instances: list[Any] = []
  sequence.ButtonRouter = checked_router_type(original, plan, instances)
  caught = None
  result = 1
  try:
    result = sequence.main(sequence_args)
  except Exception as error:
    caught = f"{type(error).__name__}: {error}"
  finally:
    sequence.ButtonRouter = original
  output.mkdir(parents=True, exist_ok=True)
  physical_path = output / "report.json"
  report = json.loads(physical_path.read_text()) if physical_path.exists() else {}
  failures = []
  if len(instances) != 1:
    failures.append("Expected exactly one continuous simulator router")
  else:
    failures.extend(validate_physical_report(report, instances[0]))
  if caught is not None:
    failures.append(caught)
  if result != 0:
    failures.append(f"Physical harness exited with status {result}")
  if file_sha256(known.guard_plan) != known.guard_plan_sha256:
    failures.append("Selected guard plan file changed during the physical run")
  for name, path in source_paths.items():
    if file_sha256(path) != source_hashes[name]:
      failures.append(f"{name} source changed during the physical run")
  for name in ("harness", "runtime"):
    if report.get(f"{name}_source_sha256") != source_hashes[name]:
      failures.append(f"Physical report does not match the selected {name} source")
  trace_path = output / "guard_trace.json"
  trace_path.write_text(
    json.dumps(instances[0].guard_trace if instances else [], indent=2) + "\n"
  )
  receipt = {
    "contract": "caster_cpp_guarded_sequence_v1",
    "pass": not failures,
    "failure_reasons": failures,
    "guard_plan_sha256": file_sha256(known.guard_plan),
    "selected_guard_plan_sha256": known.guard_plan_sha256,
    "guard_provenance": plan["provenance"],
    "physical_report_sha256": file_sha256(physical_path)
    if physical_path.exists()
    else None,
    "guard_trace_sha256": file_sha256(trace_path),
    "source_sha256": source_hashes,
    "mode_correspondence_controls": len(instances[0].guard_trace) if instances else 0,
    "execution": "precomputed_cpp_adapter_plan_with_live_simulator_mode_checks",
    "clock_and_services": "injected simulation clock and fake ROS; successful ACK assumptions checked against actual router transitions",
    "board_contact_gate": False,
    "runtime_hardware_verified": False,
    "physical_report": "report.json",
  }
  (output / "guarded_report.json").write_text(json.dumps(receipt, indent=2) + "\n")
  print(
    json.dumps(
      {"guarded_pass": receipt["pass"], "report": str(output / "guarded_report.json")}
    )
  )
  return 0 if receipt["pass"] else 1


if __name__ == "__main__":
  raise SystemExit(main())
