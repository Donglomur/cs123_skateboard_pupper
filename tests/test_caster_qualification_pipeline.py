"""Gate, receipt and signal behavior with synthetic reports; no NN or physics."""

from __future__ import annotations

import json
import os
import signal

import pytest
from skateboard.caster_mount import qualification_batch as batch


def setup_batch(tmp_path):
  source, run, durable = (tmp_path / name for name in ("source", "run", "durable"))
  recipe = {
    "source_sha256": {path: "f" * 64 for path in batch.SOURCES},
    "case_max_seconds": 360,
    "threads": 4,
    "archive_sha256": "a" * 64,
  }
  stop = batch.StopLatch(tmp_path / "stop.flag")
  return source, run, durable, recipe, stop


def report_writer(calls, *, failed=(), signal_after=None, malformed=False):
  def runner(source, output, case, recipe, stop):
    calls.append(case["name"])
    passed = case["name"] not in failed
    artifacts = {}
    for name in ("trace.npz", "template_model.mjb", "model_fields.npz"):
      (output / name).write_bytes(b"synthetic test fixture, not simulation data")
      artifacts[name] = {"sha256": batch.sha(output / name)}
    report = {
      **batch.CONTROLLER_CONTRACT,
      "seed": case["seed"],
      "initialization_target_updates": 3120,
      "max_target_transport_error_rad": 1e-7,
      "max_physical_target_transport_error_rad": 1e-7,
      "profile": case["profile"],
      "control_hz": 52,
      "physics_hz": 520,
      "decimation": 10,
      "mount_kind": "learned_exported_policy",
      "approach_required": True,
      "walk_command_duration_s": 1,
      "walk_command_mps": 0.1,
      "no_reset_after_initialization": True,
      "scripted_reference_evaluations": 0,
      "failure": None,
      "physical_stop": None,
      "triangle_hold": None,
      "harness_source_sha256": recipe["source_sha256"][batch.SOURCES[2]],
      "runtime_source_sha256": recipe["source_sha256"][batch.SOURCES[3]],
      "policies": {
        name: {"sha256": batch.INPUTS[name][1]} for name in ("walk", "mount", "ride")
      },
      "criteria": {"version": "caster_mount_physical_v1"},
      "physics_substep_monitor_present": True,
      "artifacts": artifacts,
      "pass": passed,
      "learned_goal_pass": passed and not malformed,
      "approach_pass": passed,
      "terminal_hold": {"pass": True},
      "pass_per_trial": [True],
      "failure_reasons": [[]],
      "mount_entry": {
        "xy_error_m": [0, 0] if passed else [0.03, 0],
        "relative_yaw_rad": 0,
      },
      "walking_displacement_m": [0.1, 0, 0],
      **{
        flag: [False]
        for flag in (
          "joint_limit_ever",
          "shell_collision_ever",
          "tipped_ever",
          "reset_ever",
          "nonfinite_ever",
        )
      },
      **batch.EXPECTED,
    }
    batch.atomic_json(output / "report.json", report)
    if case["name"] == signal_after:
      # Real delivery to the installed production latch while this case is
      # active. The result below still commits; later cases may not launch.
      os.kill(os.getpid(), signal.SIGUSR1)
    return {
      "returncode": 0 if passed else 1,
      "wall_seconds": 0.2,
      "child_cpu_seconds": 0.1,
    }

  return runner


def test_development_failure_never_exposes_protected_and_separates_parking(tmp_path):
  source, run, durable, recipe, stop = setup_batch(tmp_path)
  calls = []
  runner = report_writer(calls, failed={"development_prepared_43"})
  assert (
    batch.run_batch(source, run, durable, recipe, stop, resume=False, runner=runner)
    == 1
  )
  assert calls == ["development_nominal_44", "development_prepared_43"]
  assert not list((run / "cases").glob("protected*"))
  summary = json.loads((durable / "summary.json").read_text())
  assert summary["protected_completed"] == 0 and not summary["all_pass"]
  failed = summary["cases"][-1]
  assert failed["approach_pass"] is False
  assert failed["mount_hold_ride_pass_without_approach_gate"] is True
  assert summary["costs_known"]["physics_steps"] == 2 * 22360


def test_protected_failure_retains_all_sixteen_fixed_candidate_outcomes(tmp_path):
  source, run, durable, recipe, stop = setup_batch(tmp_path)
  calls = []
  runner = report_writer(calls, failed={"protected_prepared_101"})
  assert (
    batch.run_batch(source, run, durable, recipe, stop, resume=False, runner=runner)
    == 1
  )
  assert calls == [case["name"] for case in batch.CASES]
  summary = json.loads((durable / "summary.json").read_text())
  assert summary["protected_denominator_complete"]
  assert summary["protected_passes"] == 15 and summary["protected_pass_rate"] == 15 / 16
  assert summary["all_pass"] is False
  assert summary["costs_known"]["control_steps"] == 19 * 2236
  assert summary["costs_known"]["policy_inferences"] == 19 * 1924


def test_real_signal_finishes_current_case_then_resume_skips_verified_work(tmp_path):
  source, run, durable, recipe, stop = setup_batch(tmp_path)
  calls = []
  old = signal.signal(signal.SIGUSR1, stop.request)
  try:
    assert (
      batch.run_batch(
        source,
        run,
        durable,
        recipe,
        stop,
        resume=False,
        runner=report_writer(calls, signal_after="development_nominal_44"),
      )
      == 75
    )
  finally:
    signal.signal(signal.SIGUSR1, old)
  assert calls == ["development_nominal_44"]
  complete = durable / "cases/development_nominal_44/complete.json"
  assert complete.exists()
  snapshot = complete.read_bytes()
  new_allocation_stop = batch.StopLatch(tmp_path / "next_allocation.flag")
  assert (
    batch.run_batch(
      source,
      run,
      durable,
      recipe,
      new_allocation_stop,
      resume=True,
      runner=report_writer(calls),
    )
    == 0
  )
  assert calls.count("development_nominal_44") == 1
  assert len(calls) == 19 and complete.read_bytes() == snapshot
  assert json.loads((durable / "summary.json").read_text())["all_pass"] is True
  # A later warned allocation must not erase already completed progress while
  # skipping cached cases; all receipts remain revalidated without execution.
  new_allocation_stop.request()
  assert (
    batch.run_batch(
      source,
      run,
      durable,
      recipe,
      new_allocation_stop,
      resume=True,
      runner=report_writer(calls),
    )
    == 75
  )
  assert json.loads((durable / "summary.json").read_text())["completed_cases"] == 19
  assert len(calls) == 19


def test_latched_warning_before_launch_runs_nothing(tmp_path):
  source, run, durable, recipe, stop = setup_batch(tmp_path)
  stop.request()
  calls = []
  assert (
    batch.run_batch(
      source, run, durable, recipe, stop, resume=False, runner=report_writer(calls)
    )
    == 75
  )
  assert not calls
  assert json.loads((durable / "summary.json").read_text())["exit_code"] == 75


def test_false_learned_pass_is_runtime_failure_with_costs_preserved(tmp_path):
  source, run, durable, recipe, stop = setup_batch(tmp_path)
  calls = []
  with pytest.raises(ValueError, match="strict learned-goal"):
    batch.run_batch(
      source,
      run,
      durable,
      recipe,
      stop,
      resume=False,
      runner=report_writer(calls, malformed=True),
    )
  assert len(calls) == 1
  summary = json.loads((durable / "summary.json").read_text())
  assert summary["exit_code"] == 2 and summary["completed_cases"] == 0
  assert summary["costs_known"]["physics_steps"] == 22360
  assert not list((run / "cases").glob("protected*"))


def test_resume_rejects_modified_report_before_any_new_case(tmp_path):
  source, run, durable, recipe, stop = setup_batch(tmp_path)
  calls = []
  old = signal.signal(signal.SIGUSR1, stop.request)
  try:
    batch.run_batch(
      source,
      run,
      durable,
      recipe,
      stop,
      resume=False,
      runner=report_writer(calls, signal_after="development_nominal_44"),
    )
  finally:
    signal.signal(signal.SIGUSR1, old)
  report = run / "cases/development_nominal_44/attempt_001/report.json"
  report.write_text(report.read_text() + " ")
  with pytest.raises(ValueError, match="artifact changed"):
    batch.run_batch(
      source,
      run,
      durable,
      recipe,
      batch.StopLatch(tmp_path / "next.flag"),
      resume=True,
      runner=report_writer(calls),
    )
  assert calls == ["development_nominal_44"]


def test_explicit_resume_preserves_interrupted_attempt_and_counts(tmp_path):
  source, run, durable, recipe, stop = setup_batch(tmp_path)

  def interrupted(source, output, case, recipe, stop):
    stop.request()
    return {"returncode": 75, "wall_seconds": 0.3, "child_cpu_seconds": 0.2}

  assert (
    batch.run_batch(
      source, run, durable, recipe, stop, resume=False, runner=interrupted
    )
    == 75
  )
  first = run / "cases/development_nominal_44/attempt_001"
  original = (first / "exposure.json").read_bytes()
  assert (
    batch.run_batch(
      source,
      run,
      durable,
      recipe,
      batch.StopLatch(tmp_path / "next.flag"),
      resume=True,
      runner=report_writer([]),
    )
    == 0
  )
  assert (first / "exposure.json").read_bytes() == original
  assert (first.parent / "attempt_002/report.json").exists()
  summary = json.loads((durable / "summary.json").read_text())
  assert summary["attempts_with_process_receipts"] == 20
  assert summary["attempts_with_unknown_physics_counts"] == 1
  assert summary["costs_known"]["child_cpu_seconds"] == pytest.approx(2.1)


def test_truncated_runtime_report_preserves_measured_process_spend(tmp_path):
  source, run, durable, recipe, stop = setup_batch(tmp_path)

  def killed(source, output, case, recipe, stop):
    (output / "report.json").write_text('{"control_steps":')
    return {"returncode": 2, "wall_seconds": 360.1, "child_cpu_seconds": 81.2}

  with pytest.raises(json.JSONDecodeError):
    batch.run_batch(source, run, durable, recipe, stop, resume=False, runner=killed)
  summary = json.loads((durable / "summary.json").read_text())
  assert summary["exit_code"] == 2 and summary["completed_cases"] == 0
  assert summary["costs_known"]["wall_seconds"] == 360.1
  assert summary["costs_known"]["child_cpu_seconds"] == 81.2
  assert summary["attempts_with_unknown_physics_counts"] == 1


@pytest.mark.parametrize(
  "field,value",
  [
    ("contract", "caster_controller_sequence_v1"),
    ("initialization_target_hz", 52),
    ("policy_inference_hz", 520),
    ("joint_measurement", "joint_pos"),
    ("target_coordinates", "physical_target"),
    ("max_target_transport_error_rad", 2.1e-6),
    ("max_physical_target_transport_error_rad", 2.1e-6),
    ("max_physical_target_transport_error_rad", None),
    ("initialization_target_updates", 3110),
  ],
)
def test_approximate_or_inconsistent_controller_report_cannot_unlock_next_gate(
  tmp_path, field, value
):
  source, run, durable, recipe, stop = setup_batch(tmp_path)
  calls = []
  write = report_writer(calls)

  def inconsistent(source, output, case, recipe, stop):
    result = write(source, output, case, recipe, stop)
    path = output / "report.json"
    report = json.loads(path.read_text())
    report[field] = value
    batch.atomic_json(path, report)
    return result

  with pytest.raises(ValueError):
    batch.run_batch(
      source, run, durable, recipe, stop, resume=False, runner=inconsistent
    )
  assert calls == ["development_nominal_44"]
  summary = json.loads((durable / "summary.json").read_text())
  assert summary["exit_code"] == 2 and summary["protected_completed"] == 0


def test_v2_early_physical_stop_keeps_partial_init_count_as_physical_failure(tmp_path):
  source, run, durable, recipe, stop = setup_batch(tmp_path)
  calls = []
  write = report_writer(calls, failed={"development_nominal_44"})

  def physically_stopped(source, output, case, recipe, stop):
    result = write(source, output, case, recipe, stop)
    path = output / "report.json"
    report = json.loads(path.read_text())
    report.update(
      initialization_target_updates=1000,
      control_steps=100,
      physics_steps=1000,
      policy_inferences=0,
      physical_stop={"reason": "shell_collision"},
      pass_per_trial=[False],
      shell_collision_ever=[True],
      terminal_hold={"pass": False},
      failure_reasons=[["shell_collision"]],
    )
    batch.atomic_json(path, report)
    return result

  assert (
    batch.run_batch(
      source, run, durable, recipe, stop, resume=False, runner=physically_stopped
    )
    == 1
  )
  assert calls == ["development_nominal_44"]
  summary = json.loads((durable / "summary.json").read_text())
  assert summary["exit_code"] == 1 and summary["completed_cases"] == 1
  assert summary["costs_known"]["physics_steps"] == 1000
  assert summary["attempts_with_incomplete_counts"] == 0
  assert summary["sample_count_totals_status"] == "exact_completed_intervals"
  assert summary["cases"][0]["mount_hold_ride_pass_without_approach_gate"] is False
  assert not list((run / "cases").glob("protected*"))


def test_numeric_runtime_counts_remain_explicitly_incomplete_in_receipt_and_summary(
  tmp_path,
):
  source, run, durable, recipe, stop = setup_batch(tmp_path)
  calls = []
  write = report_writer(calls)

  def runtime_failure(source, output, case, recipe, stop):
    result = write(source, output, case, recipe, stop)
    path = output / "report.json"
    report = json.loads(path.read_text())
    # Transport verification may fail after integration but before accumulator
    # and trace updates; apparently numeric counters do not prove completeness.
    report.update(
      failure="target transport mismatch",
      control_steps=100,
      physics_steps=1010,
      policy_inferences=0,
    )
    batch.atomic_json(path, report)
    result["returncode"] = 2
    return result

  with pytest.raises(RuntimeError, match="runtime/configuration"):
    batch.run_batch(
      source, run, durable, recipe, stop, resume=False, runner=runtime_failure
    )
  process = json.loads(
    (durable / "cases/development_nominal_44/attempt_001/process.json").read_text()
  )
  assert process["physics_steps"] == 1010
  assert process["sample_counts_status"] == "incomplete_lower_bound"
  summary = json.loads((durable / "summary.json").read_text())
  assert summary["exit_code"] == 2 and summary["completed_cases"] == 0
  assert summary["attempts_with_unknown_physics_counts"] == 0
  assert summary["attempts_with_incomplete_counts"] == 1
  assert summary["sample_count_totals_status"] == "incomplete_lower_bound"
  assert summary["costs_known"]["physics_steps"] == 1010
  assert summary["costs_known"]["child_cpu_seconds"] == 0.1
