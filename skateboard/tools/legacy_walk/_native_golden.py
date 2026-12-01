"""Setup-only, exactly 18-call native golden worker; never a runtime fallback."""

from __future__ import annotations

import argparse
import hashlib
import json
import signal
import time
import traceback
from pathlib import Path

from .setup_native import (
  _load_attempt,
  _source_unchanged,
  _worker_deadline,
  _write_json,
)


def _progress(output, report):
  temporary = output / "golden_progress.pending"
  temporary.write_text(
    json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
  )
  temporary.replace(output / "golden_progress.json")


def golden(policy, output):
  from .native_package import (
    read_json,
    safe_file,
    sha,
    validate_build_report,
    validate_host,
  )

  started, cpu_started = time.monotonic(), time.process_time()
  report = {
    "schema_version": 2,
    "status": "golden_failed",
    "bit_exact": False,
    "source_unchanged": False,
    "calls_attempted": 0,
    "calls_started": 0,
    "calls_completed": 0,
    "model_loads": 0,
    "physics_steps": 0,
    "optimizer_updates": 0,
  }
  evaluator = None
  bundle = identity = built = None
  library = None
  build_report_hash = None
  try:
    _worker_deadline(started, 25.0)
    bundle, identity, _ = _load_attempt(output, policy)
    validate_host(bundle.manifest["build_profile"])
    built = read_json(output / "build_report.json")
    validate_build_report(bundle, built)
    process = read_json(output / "build_process.json")
    if (
      process.get("status") != "completed"
      or process.get("returncode") != 0
      or process.get("wall_limit_s") != 120
      or process.get("budget_compliant") is not True
      or process.get("full_child_wall_seconds", float("inf")) > 120
    ):
      raise ValueError("golden requires a completed bounded build child")
    build_report_hash = sha(output / "build_report.json")
    library = safe_file(output, built["library"]["path"])
    if sha(library) != built["library"]["sha256"]:
      raise ValueError("candidate library differs from its build proof")
    fixture = safe_file(bundle.root, "fixtures/inputs_float32.bin").read_bytes()
    reference = safe_file(bundle.root, "fixtures/native_float_outputs.bin").read_bytes()
    if len(fixture) != 18 * 720 * 4 or len(reference) != 18 * 12 * 4:
      raise ValueError("golden fixture dimensions changed")
    report.update(
      source_manifest_sha256=bundle.digest,
      code_identity=identity,
      build_report_sha256=build_report_hash,
      inputs_sha256=hashlib.sha256(fixture).hexdigest(),
      reference_sha256=hashlib.sha256(reference).hexdigest(),
      library_sha256=built["library"]["sha256"],
      package_root=str(Path(__file__).resolve().parent),
      library_path=str(library.resolve()),
      policy_path=str(policy.resolve()),
    )
    with (output / "golden_inputs_float32.bin").open("xb") as stream:
      stream.write(fixture)
    # Numeric imports and native loading occur only in this bounded child,
    # after source/build proof validation. This private constructor cannot
    # require the successful golden receipt that this worker is producing.
    import numpy as np

    from .native_walk import NativeWalkEvaluator

    inputs = np.frombuffer(fixture, dtype="<f4").reshape(18, 720)
    if not np.isfinite(inputs).all() or np.any(np.abs(inputs) > 100):
      raise ValueError("golden inputs are not finite clipped observations")
    evaluator = NativeWalkEvaluator._for_setup_candidate(
      policy, library, output / "build_report.json"
    )
    report["native_metadata"] = evaluator.metadata
    if report["native_metadata"] != read_json(
      safe_file(bundle.root, "reference_metadata.json")
    ):
      raise ValueError(
        "candidate metadata differs from the selected arithmetic reference"
      )
    if evaluator.stats() != {
      "calls_started": 0,
      "calls_completed": 0,
      "model_loads": 1,
    }:
      raise ValueError("golden candidate has already executed a model")
    report.update(evaluator.stats())
    with (output / "golden_outputs_float32.bin").open("xb") as stream:
      for index in range(18):
        report["calls_attempted"] = index + 1
        _progress(output, report)
        batch = inputs[index : index + 1].copy()
        values = evaluator.forward(evaluator.policy.document, batch)
        if values.shape != (1, 12) or values.dtype != np.dtype("float32"):
          raise ValueError("native golden output layout changed")
        stream.write(values.astype("<f4", copy=False).tobytes())
        stream.flush()
        report.update(evaluator.stats())
        if (
          report["calls_started"] != index + 1
          or report["calls_completed"] != index + 1
          or report["model_loads"] != 1
        ):
          raise ValueError("golden model counters differ from its one-pass budget")
        _progress(output, report)
    actual = (output / "golden_outputs_float32.bin").read_bytes()
    report["outputs"] = {
      "path": "golden_outputs_float32.bin",
      "sha256": hashlib.sha256(actual).hexdigest(),
      "bytes": len(actual),
    }
    report["bit_exact"] = actual == reference
    report["source_unchanged"] = _source_unchanged(bundle, identity)
    if (
      len(actual) != 864
      or not report["bit_exact"]
      or not report["source_unchanged"]
      or sha(library) != built["library"]["sha256"]
      or sha(output / "build_report.json") != build_report_hash
    ):
      raise ValueError("golden parity or immutable input proof failed; no admission")
    report["status"] = "bit_exact_pass"
  except BaseException as error:
    report.update(
      status="golden_failed", error=repr(error), traceback=traceback.format_exc()
    )
  finally:
    signal.setitimer(signal.ITIMER_REAL, 0)
    if evaluator is not None:
      try:
        report.update(evaluator.stats())
        evaluator.close()
      except BaseException as error:
        report.update(status="golden_failed", cleanup_error=repr(error))
    if bundle is not None:
      report["source_unchanged"] = _source_unchanged(bundle, identity)
      if not report["source_unchanged"]:
        report["status"] = "source_changed"
    report["worker_wall_seconds"] = time.monotonic() - started
    report["worker_self_cpu_seconds"] = time.process_time() - cpu_started
    _write_json(output / "golden_report.json", report)
  return 0 if report["status"] == "bit_exact_pass" else 1


def main(argv=None):
  parser = argparse.ArgumentParser(
    description="Internal bounded setup golden worker; no physics."
  )
  parser.add_argument("--policy", type=Path, required=True)
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args(argv)
  return golden(args.policy.resolve(), args.output.resolve())


if __name__ == "__main__":
  raise SystemExit(main())
