"""Fixed-candidate qualification orchestration; imports no ML runtime in parent.

Completion receipts are the checkpoints. A resumed allocation skips only
hash-verified completed cases. Explicit --resume retries an interrupted case
in a fresh attempt directory, preserving prior exposure and all compute costs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

INPUTS = {
  "mount": (
    "inputs/mount_policy.json",
    "176dd31ecd9d8c8211b3a9351dc18a3d7deae7c00c31cd690297f3da7e6fbbf2",
  ),
  "walk": (
    "inputs/default_policy.json",
    "ecf3a4ab8ea392dccda64977faa29d813dadc0d6099ae3abff5f84cc57156712",
  ),
  "ride": (
    "skateboard/policies/split_caster1_steer_v19_max0.3_policy.json",
    "d8e0d211a744dd1381434c07b41655f0a4525e6dfac7e3065a0da3b7e1d73f85",
  ),
  "motion": (
    "src/mjlab/tasks/tracking/config/pupper/tricks/skate_mount.npz",
    "77ff9aa2d128295c94914167ab014f9cb0a18bd92b2d11a7d0e2f42ab7d74855",
  ),
}
SOURCES = (
  "skateboard/caster_mount/qualification_pipeline.sh",
  "skateboard/caster_mount/qualification_batch.py",
  "skateboard/caster_mount/controller_sequence.py",
  "skateboard/caster_mount/controller_runtime.py",
  "skateboard/caster_mount/evaluate.py",
  "skateboard/caster_mount/metrics.py",
  "skateboard/caster_mount/evaluation_protocol.json",
)
CASES: tuple[dict[str, Any], ...] = (
  {
    "name": "development_nominal_44",
    "profile": "nominal",
    "seed": 44,
    "protected": False,
  },
  {
    "name": "development_prepared_43",
    "profile": "prepared",
    "seed": 43,
    "protected": False,
  },
  {
    "name": "development_prepared_44",
    "profile": "prepared",
    "seed": 44,
    "protected": False,
  },
  *(
    {
      "name": f"protected_prepared_{seed}",
      "profile": "prepared",
      "seed": seed,
      "protected": True,
    }
    for seed in range(101, 117)
  ),
)
EXPECTED = {"control_steps": 2236, "physics_steps": 22360, "policy_inferences": 1924}
CONTROLLER_CONTRACT = {
  "contract": "caster_controller_sequence_v2",
  "initialization_target_hz": 520,
  "policy_inference_hz": 52,
  "joint_measurement": "joint_pos_biased",
  "target_coordinates": "encoder_command_then_single_bias_subtraction_before_actuator_delay",
}
TRANSPORT_ERROR_LIMIT = 2e-6
PASS_INITIALIZATION_UPDATES = 3120


def sha(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, value) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  temp = path.with_name(path.name + ".tmp")
  temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
  temp.replace(path)


def make_recipe(
  source: Path, archive_sha256: str, threads: int, case_max_seconds: int
) -> dict:
  if len(archive_sha256) != 64 or any(
    c not in "0123456789abcdef" for c in archive_sha256
  ):
    raise ValueError("Expected lowercase SHA256 for the complete frozen archive")
  for name, (path, expected) in INPUTS.items():
    if sha(source / path) != expected:
      raise ValueError(f"Frozen {name} input SHA mismatch")
  return {
    "contract": "caster_fixed_controller_qualification_v1",
    "archive_sha256": archive_sha256,
    "inputs": {
      name: {"relative_path": path, "sha256": expected}
      for name, (path, expected) in INPUTS.items()
    },
    "source_sha256": {path: sha(source / path) for path in SOURCES},
    "cases": CASES,
    "expected_per_full_case": EXPECTED,
    "control_hz": 52,
    "physics_hz": 520,
    "device": "cuda:0",
    "required_controller_report": CONTROLLER_CONTRACT,
    "maximum_target_transport_error_rad": TRANSPORT_ERROR_LIMIT,
    "passing_initialization_target_updates": PASS_INITIALIZATION_UPDATES,
    "walk_motion_seconds": 1,
    "walk_speed": 0.1,
    "walk_settle_seconds": 2,
    "board_start_x_offset": 0.12730,
    "mount_final_hold_seconds": 3,
    "ride_seconds": 10,
    "ride_speed": 0.2,
    "include_triangle": False,
    "threads": threads,
    "case_max_seconds": case_max_seconds,
    "protected_rule": "All three exact development cases must strictly pass first; then retain all 16 protected outcomes unless runtime/preemption stops the batch.",
    "weights_updated": False,
    "qualified": False,
  }


def recipe_sha(recipe: dict) -> str:
  return hashlib.sha256(
    json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode()
  ).hexdigest()


def case_argv(source: Path, output: Path, case: dict) -> list[str]:
  return [
    "--mount-policy",
    str(source / INPUTS["mount"][0]),
    "--walk-policy",
    str(source / INPUTS["walk"][0]),
    "--ride-policy",
    str(source / INPUTS["ride"][0]),
    "--reference-motion",
    str(source / INPUTS["motion"][0]),
    "--profile",
    case["profile"],
    "--seed",
    str(case["seed"]),
    "--device",
    "cuda:0",
    "--control-hz",
    "52",
    "--walk-motion-seconds",
    "1",
    "--walk-speed",
    "0.1",
    "--walk-settle-seconds",
    "2",
    "--board-start-x-offset",
    "0.12730",
    "--mount-final-hold-seconds",
    "3",
    "--ride-seconds",
    "10",
    "--ride-speed",
    "0.2",
    "--skip-triangle",
    "--max-control-steps",
    "2236",
    "--output",
    str(output),
  ]


class StopLatch:
  def __init__(self, path: Path):
    self.path = path

  def requested(self) -> bool:
    return self.path.exists()

  def request(self, *_args) -> None:
    self.path.touch()


def preserve(run: Path, durable: Path) -> None:
  """Publish each file atomically, then the hash manifest last."""
  hashes = {}
  for path in sorted(run.rglob("*")):
    if not path.is_file() or path.is_symlink() or path.name.endswith((".tmp", ".flag")):
      continue
    if path.name == "artifact_manifest.json":
      continue
    relative = path.relative_to(run)
    target = durable / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = sha(path)
    if not target.exists() or sha(target) != digest:
      temp = target.with_name(target.name + ".tmp")
      shutil.copyfile(path, temp)
      temp.replace(target)
    hashes[str(relative)] = digest
  manifest = {"sha256": hashes, "qualified": False, "weights_updated": False}
  atomic_json(durable / "artifact_manifest.json", manifest)
  atomic_json(run / "artifact_manifest.json", manifest)


def validate_report(output: Path, case: dict, recipe: dict, returncode: int) -> dict:
  report = json.loads((output / "report.json").read_text())
  required = {
    **CONTROLLER_CONTRACT,
    "seed": case["seed"],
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
  }
  for key, expected in required.items():
    if report.get(key) != expected:
      raise ValueError(f"Report contract mismatch: {key}")
  for key in (
    "max_target_transport_error_rad",
    "max_physical_target_transport_error_rad",
  ):
    error = report.get(key)
    if (
      type(error) not in (int, float)
      or not math.isfinite(error)
      or not 0 <= error <= TRANSPORT_ERROR_LIMIT
    ):
      raise ValueError(f"Report target transport mismatch: {key}")
  initialization_updates = report.get("initialization_target_updates")
  if type(initialization_updates) is not int or initialization_updates < 0:
    raise ValueError("Invalid initialization target update count")
  if report.get("failure") is not None or returncode not in (0, 1):
    raise RuntimeError("Case runtime/configuration failure")
  if report.get("triangle_hold") is not None:
    raise ValueError("Unexpected optional triangle route")
  for key, path in (
    ("harness_source_sha256", SOURCES[2]),
    ("runtime_source_sha256", SOURCES[3]),
  ):
    if report.get(key) != recipe["source_sha256"][path]:
      raise ValueError(f"Report source mismatch: {key}")
  for name in ("walk", "mount", "ride"):
    if report["policies"][name]["sha256"] != INPUTS[name][1]:
      raise ValueError(f"Report {name} SHA mismatch")
  if report["criteria"]["version"] != "caster_mount_physical_v1":
    raise ValueError("Unexpected physical criteria version")
  if report.get("physics_substep_monitor_present") is not True:
    raise ValueError("Missing physics-substep evidence")
  for name in ("trace.npz", "template_model.mjb", "model_fields.npz"):
    if sha(output / name) != report["artifacts"][name]["sha256"]:
      raise ValueError(f"Case artifact mismatch: {name}")
  passed = report.get("pass") is True
  if (returncode == 0) != passed:
    raise ValueError("CLI exit and physical outcome disagree")
  if passed:
    if initialization_updates != PASS_INITIALIZATION_UPDATES:
      raise ValueError("Passing case lacks complete 520Hz initialization updates")
    if not (
      report.get("learned_goal_pass") is True
      and report.get("approach_pass") is True
      and report["terminal_hold"]["pass"] is True
      and report.get("physical_stop") is None
    ):
      raise ValueError("Incomplete strict learned-goal pass")
    for flag in (
      "joint_limit_ever",
      "shell_collision_ever",
      "tipped_ever",
      "reset_ever",
      "nonfinite_ever",
    ):
      if report.get(flag) != [False]:
        raise ValueError(f"Contradictory physical pass: {flag}")
    if any(report.get(key) != value for key, value in EXPECTED.items()):
      raise ValueError("Passing case did not complete the selected workload")
  return report


def execute_case(
  source: Path, output: Path, case: dict, recipe: dict, stop: StopLatch
) -> dict:
  """One Python child owns the only CUDA context; parent remains standard library."""
  command = [
    sys.executable,
    str(Path(__file__).resolve()),
    "--case-worker",
    "--stop-file",
    str(stop.path),
    "--threads",
    str(recipe["threads"]),
    "--case-max-seconds",
    str(recipe["case_max_seconds"]),
    "--",
    *case_argv(source, output, case),
  ]
  started = time.monotonic()
  usage_before = resource.getrusage(resource.RUSAGE_CHILDREN)
  with (output / "stdout_stderr.log").open("w") as log:
    child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
    try:
      result = child.wait(timeout=recipe["case_max_seconds"] + 10)
    except subprocess.TimeoutExpired:
      child.kill()
      child.wait()
      result = 2
  usage_after = resource.getrusage(resource.RUSAGE_CHILDREN)
  return {
    "returncode": result,
    "wall_seconds": time.monotonic() - started,
    "child_cpu_seconds": usage_after.ru_utime
    + usage_after.ru_stime
    - usage_before.ru_utime
    - usage_before.ru_stime,
    "command": command,
  }


def summarize(receipts: list[dict], run: Path) -> dict:
  protected = [r for r in receipts if r["case"]["protected"]]
  successes = sum(r["strict_pass"] for r in protected)
  processes = [
    json.loads(path.read_text()) for path in (run / "cases").rglob("process.json")
  ]
  incomplete_counts = sum(
    p.get("sample_counts_status") != "exact_completed_intervals" for p in processes
  )
  return {
    "completed_cases": len(receipts),
    "protected_completed": len(protected),
    "protected_planned": 16,
    "protected_passes": successes,
    "protected_pass_rate": successes / len(protected) if protected else None,
    "protected_denominator_complete": len(protected) == 16,
    "all_pass": len(receipts) == len(CASES) and all(r["strict_pass"] for r in receipts),
    "attempts_with_process_receipts": len(processes),
    "attempts_with_unknown_physics_counts": sum(
      p.get("physics_steps") is None for p in processes
    ),
    "attempts_with_incomplete_counts": incomplete_counts,
    "sample_count_totals_status": "incomplete_lower_bound"
    if incomplete_counts
    else "exact_completed_intervals",
    "costs_known": {
      key: sum(p.get(key) or 0 for p in processes)
      for key in (
        "wall_seconds",
        "child_cpu_seconds",
        "control_steps",
        "physics_steps",
        "policy_inferences",
      )
    },
    "unfinished_attempt_directories": [
      str(p.parent.relative_to(run))
      for p in (run / "cases").rglob("exposure.json")
      if not (p.parent / "process.json").exists()
    ],
    "cases": [{"name": r["case"]["name"], **r["outcome"]} for r in receipts],
    "qualified": False,
    "scope": "Fixed-candidate simulation evidence; no physical robot/gamepad qualification.",
  }


def load_complete(case_dir: Path, case: dict, recipe: dict, identity: str) -> dict:
  record = json.loads((case_dir / "complete.json").read_text())
  if record["recipe_sha256"] != identity or record["case"] != case:
    raise ValueError("Completed case identity mismatch")
  output = case_dir / record["output_relative"]
  if output.parent != case_dir or not output.name.startswith("attempt_"):
    raise ValueError("Invalid completed attempt path")
  for filename, digest in record["artifact_sha256"].items():
    if sha(output / filename) != digest:
      raise ValueError("Completed case artifact changed")
  report = validate_report(output, case, recipe, record["returncode"])
  if record["strict_pass"] != (report["pass"] is True):
    raise ValueError("Completed case result changed")
  return record


def run_batch(
  source: Path,
  run: Path,
  durable: Path,
  recipe: dict,
  stop: StopLatch,
  *,
  resume: bool,
  runner=execute_case,
) -> int:
  run.mkdir(parents=True, exist_ok=True)
  durable.mkdir(parents=True, exist_ok=True)
  identity = recipe_sha(recipe)
  campaign = run / "batch.json"
  if campaign.exists():
    if not resume or json.loads(campaign.read_text())["recipe_sha256"] != identity:
      raise ValueError(
        "Existing batch requires explicit resume with identical frozen recipe"
      )
  elif resume:
    raise ValueError("Cannot resume without a batch identity")
  else:
    atomic_json(campaign, {"recipe": recipe, "recipe_sha256": identity})
  receipts = []
  verified = {}
  result = 2
  try:
    # Resume progress is durable campaign state, not merely the prefix visited
    # before this allocation receives its next warning. Revalidate all cached
    # evidence before honoring a stop; this performs no policy/physics work.
    for case in CASES:
      case_dir = run / "cases" / case["name"]
      if (case_dir / "complete.json").exists():
        verified[case["name"]] = load_complete(case_dir, case, recipe, identity)
    for case in CASES:
      if stop.requested():
        result = 75
        break
      case_dir = run / "cases" / case["name"]
      complete = case_dir / "complete.json"
      if complete.exists():
        record = verified[case["name"]]
      else:
        attempts = sorted(case_dir.glob("attempt_*"))
        if attempts and not resume:
          raise RuntimeError(
            f"Incomplete case retained; explicit resume required: {case_dir}"
          )
        if case["protected"] and (
          len(receipts) < 3 or not all(r["strict_pass"] for r in receipts[:3])
        ):
          raise RuntimeError("Protected launch denied: development gates not complete")
        output = case_dir / f"attempt_{len(attempts) + 1:03d}"
        output.mkdir(parents=True, exist_ok=False)
        # Persist exposure before child launch; a crashed or interrupted case
        # is never subsequently described as unexposed.
        atomic_json(
          output / "exposure.json",
          {
            "case": case,
            "recipe_sha256": identity,
            "argv": case_argv(source, output, case),
            "started_unix": time.time(),
            "status": "launch_committed",
            "protected_exposed_conservatively": case["protected"],
          },
        )
        preserve(run, durable)
        if stop.requested():
          atomic_json(
            output / "not_started.json", {"reason": "preemption before launch"}
          )
          result = 75
          break
        costs = runner(source, output, case, recipe, stop)
        # Persist measured spend before touching a possibly truncated report.
        # A resource kill can interrupt the controller's non-atomic JSON write.
        costs.update({key: None for key in EXPECTED})
        costs["sample_counts_status"] = "unknown"
        atomic_json(output / "process.json", costs)
        partial_report = output / "report.json"
        partial_counts = (
          json.loads(partial_report.read_text()) if partial_report.exists() else {}
        )
        costs.update({key: partial_counts.get(key) for key in EXPECTED})
        if any(costs[key] is not None for key in EXPECTED):
          costs["sample_counts_status"] = "incomplete_lower_bound"
        costs["sample_counts_note"] = (
          "Runtime or interrupted reports can omit the failing control interval, NN calls, or partial physics substeps; "
          "numeric counts remain incomplete lower bounds until the physical result is validated. "
          "Measured process wall/CPU costs are independent of these sample counts."
        )
        atomic_json(output / "process.json", costs)
        if costs["returncode"] == 75:
          result = 75
          break
        report = validate_report(output, case, recipe, costs["returncode"])
        costs["sample_counts_status"] = "exact_completed_intervals"
        costs["sample_counts_note"] = (
          "Validated physical result; counts cover completed control intervals, including an early physical safety stop."
        )
        atomic_json(output / "process.json", costs)
        mount_hold_ride_pass = (
          all(report.get("pass_per_trial", [False]))
          and report["terminal_hold"]["pass"] is True
          and report.get("physical_stop") is None
        )
        outcome = {
          "strict_pass": report["pass"] is True,
          "approach_pass": report["approach_pass"],
          "mount_hold_ride_pass_without_approach_gate": mount_hold_ride_pass,
          "mount_entry": report.get("mount_entry"),
          "walking_displacement_m": report.get("walking_displacement_m"),
          "failure_reasons": report.get("failure_reasons"),
          "physical_stop": report.get("physical_stop"),
        }
        record = {
          "case": case,
          "recipe_sha256": identity,
          "output_relative": output.name,
          "strict_pass": outcome["strict_pass"],
          "returncode": costs["returncode"],
          "costs": costs,
          "outcome": outcome,
          "artifact_sha256": {p.name: sha(p) for p in output.iterdir() if p.is_file()},
        }
        atomic_json(complete, record)
        verified[case["name"]] = record
      receipts.append(record)
      atomic_json(run / "summary.json", summarize(list(verified.values()), run))
      preserve(run, durable)
      if stop.requested():
        result = 75
        break
      if not case["protected"] and not record["strict_pass"]:
        result = 1
        break
    else:
      result = 0 if all(r["strict_pass"] for r in receipts) else 1
    return result
  finally:
    summary = summarize(list(verified.values()), run)
    summary["exit_code"] = result
    atomic_json(run / "summary.json", summary)
    preserve(run, durable)


def case_worker(args, controller_args) -> int:
  # A signal delivered to the whole allocation must not kill the current
  # case. The parent latches it and refuses subsequent cases.
  for signum in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
    signal.signal(signum, signal.SIG_IGN)
  if args.stop_file.exists():
    return 75
  output = Path(controller_args[controller_args.index("--output") + 1])
  started, cpu_started = time.monotonic(), time.process_time()
  result = 2
  error = None

  def timeout(*_args):
    raise TimeoutError("Qualification case wall limit reached")

  signal.signal(signal.SIGALRM, timeout)
  signal.alarm(args.case_max_seconds)
  try:
    import torch

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(args.threads)
    if not torch.cuda.is_available():
      raise RuntimeError("Qualification allocation requires CUDA; no CPU fallback")
    from skateboard.caster_mount.controller_sequence import main

    result = main(controller_args)
    return result
  except BaseException:
    error = traceback.format_exc()
    print(error, file=sys.stderr, flush=True)
    return 2
  finally:
    signal.alarm(0)
    atomic_json(
      output / "worker.json",
      {
        "exit_code": result,
        "traceback": error,
        "wall_seconds": time.monotonic() - started,
        "cpu_seconds": time.process_time() - cpu_started,
      },
    )


def main(argv=None) -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--source", type=Path)
  parser.add_argument("--archive-sha256")
  parser.add_argument("--run", type=Path)
  parser.add_argument("--durable", type=Path)
  parser.add_argument("--stop-file", type=Path, required=True)
  parser.add_argument("--resume", action="store_true")
  parser.add_argument("--threads", type=int, default=4)
  parser.add_argument("--case-max-seconds", type=int, default=360)
  parser.add_argument("--case-worker", action="store_true")
  args, remainder = parser.parse_known_args(argv)
  if args.case_worker:
    return case_worker(args, remainder[1:] if remainder[:1] == ["--"] else remainder)
  if remainder or None in (args.source, args.archive_sha256, args.run, args.durable):
    parser.error(
      "Batch mode requires source/archive-sha256/run/durable and no extra arguments"
    )
  stop = StopLatch(args.stop_file)
  for signum in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
    signal.signal(signum, stop.request)
  started = time.monotonic()
  result = 2
  error = None
  try:
    recipe = make_recipe(
      args.source, args.archive_sha256, args.threads, args.case_max_seconds
    )
    result = run_batch(
      args.source, args.run, args.durable, recipe, stop, resume=args.resume
    )
    return result
  except BaseException:
    error = traceback.format_exc()
    print(error, file=sys.stderr, flush=True)
    return 2
  finally:
    job = os.environ.get("SLURM_JOB_ID", "local_unsubmitted")
    atomic_json(
      args.run / "allocations" / f"{job}.json",
      {
        "job_id": job,
        "host": socket.gethostname(),
        "exit_code": result,
        "wall_seconds": time.monotonic() - started,
        "traceback": error,
        "archive_sha256": args.archive_sha256,
        "qualified": False,
      },
    )
    preserve(args.run, args.durable)


if __name__ == "__main__":
  raise SystemExit(main())
