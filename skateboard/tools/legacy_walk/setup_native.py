"""Explicit, bounded native walking setup; normal runtime never invokes this.

The setup supervisor owns one build worker and one conditional golden worker.
No dependency download, package installation, retry, physics or runtime fallback
belongs in this command. All paths in its final admission are installation-local.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

BUILD_WALL_SECONDS = 120
GOLDEN_WALL_SECONDS = 30


def _write_json(path, value):
  """Never replace a previous result from this explicit setup attempt."""
  with Path(path).open("x", encoding="utf-8") as stream:
    json.dump(value, stream, indent=2, allow_nan=False)
    stream.write("\n")


def _atomic_admission(path, value):
  """Publish a complete receipt only after its referenced proof files exist."""
  path = Path(path)
  if path.exists() or path.is_symlink():
    raise FileExistsError("an admitted installation cannot be overwritten")
  temporary = path.with_name(path.name + ".pending")
  with temporary.open("x", encoding="utf-8") as stream:
    json.dump(value, stream, indent=2, allow_nan=False)
    stream.write("\n")
    stream.flush()
    os.fsync(stream.fileno())
  os.replace(temporary, path)


def _environment():
  """A fixed build environment cannot inherit user include/optimization flags."""
  result = dict(os.environ)
  for name in (
    "CFLAGS",
    "CXXFLAGS",
    "CPPFLAGS",
    "LDFLAGS",
    "ARCHFLAGS",
    "CPATH",
    "C_INCLUDE_PATH",
    "CPLUS_INCLUDE_PATH",
    "OBJC_INCLUDE_PATH",
    "LIBRARY_PATH",
    "SDKROOT",
    "MACOSX_DEPLOYMENT_TARGET",
    "CC",
    "CXX",
    "DYLD_LIBRARY_PATH",
    "DYLD_FALLBACK_LIBRARY_PATH",
    "DYLD_INSERT_LIBRARIES",
  ):
    result.pop(name, None)
  result.update(
    OMP_NUM_THREADS="2",
    OPENBLAS_NUM_THREADS="2",
    MKL_NUM_THREADS="2",
    VECLIB_MAXIMUM_THREADS="2",
    NUMEXPR_NUM_THREADS="2",
    PYTHONDONTWRITEBYTECODE="1",
  )
  return result


def _stop_group(process):
  if process is None:
    return
  try:
    os.killpg(process.pid, signal.SIGKILL)
  except ProcessLookupError:
    pass
  if process.poll() is None:
    process.wait(timeout=2)


def _run_child(command, limit, log_path, environment, *, cwd=None):
  """Account for the complete child, including imports, probes and descendants."""
  before = resource.getrusage(resource.RUSAGE_CHILDREN)
  started = time.monotonic()
  process = None
  report = {
    "command": list(command),
    "wall_limit_s": limit,
    "status": "launch_failed",
    "returncode": None,
  }
  try:
    with Path(log_path).open("x", encoding="utf-8") as log:
      process = subprocess.Popen(
        command,
        stdout=log,
        stderr=subprocess.STDOUT,
        env=environment,
        cwd=cwd,
        start_new_session=True,
      )
      try:
        report["returncode"] = process.wait(timeout=limit - 2)
        report["status"] = "completed"
      except subprocess.TimeoutExpired:
        report["status"] = "wall_budget_timeout"
        _stop_group(process)
        report["returncode"] = process.returncode
  except BaseException as error:
    report["error"] = repr(error)
    report["traceback"] = traceback.format_exc()
  finally:
    try:
      _stop_group(process)
    except BaseException as error:
      report["cleanup_error"] = repr(error)
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    report.update(
      full_child_wall_seconds=time.monotonic() - started,
      complete_child_user_cpu_seconds=after.ru_utime - before.ru_utime,
      complete_child_system_cpu_seconds=after.ru_stime - before.ru_stime,
    )
    report["complete_child_cpu_seconds"] = (
      report["complete_child_user_cpu_seconds"]
      + report["complete_child_system_cpu_seconds"]
    )
    report["budget_compliant"] = (
      report["full_child_wall_seconds"] <= limit and "cleanup_error" not in report
    )
  return report


def _worker_deadline(started, seconds):
  def expired(_signal, _frame):
    raise TimeoutError("setup worker deadline; supervisor owns the full-child cap")

  signal.signal(signal.SIGALRM, expired)
  signal.setitimer(
    signal.ITIMER_REAL, max(0.001, seconds - (time.monotonic() - started))
  )


def _load_attempt(output, policy):
  from .native_package import code_identity, load_source_bundle, read_json, sha

  bundle = load_source_bundle()
  attempt = read_json(output / "attempt.json")
  identity = code_identity()
  if (
    attempt.get("schema_version") != 2
    or attempt.get("attempt") != 1
    or attempt.get("source_manifest_sha256") != bundle.digest
    or attempt.get("code_identity") != identity
    or attempt.get("policy_sha256") != sha(policy)
    or attempt.get("build_wall_seconds") != BUILD_WALL_SECONDS
    or attempt.get("golden_wall_seconds") != GOLDEN_WALL_SECONDS
  ):
    raise ValueError("setup attempt source, policy or budget changed")
  return bundle, identity, attempt


def _source_unchanged(bundle, identity):
  from .native_package import code_identity, load_source_bundle

  try:
    return load_source_bundle().digest == bundle.digest and code_identity() == identity
  except Exception:
    return False


def _probe(command, started):
  remaining = 113.0 - (time.monotonic() - started)
  if remaining <= 0:
    raise TimeoutError("build worker budget exhausted before compiler probe")
  result = subprocess.run(
    command,
    check=True,
    text=True,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    timeout=min(10.0, remaining),
  )
  return result.stdout.strip()


def _build_worker(policy, output):
  """All discovery, extraction and compiler execution occur in this one child."""
  from .native_package import (
    extract_vendor,
    safe_file,
    sha,
    validate_build_report,
    validate_host,
  )

  started, cpu_started = time.monotonic(), time.process_time()
  report = {"schema_version": 2, "status": "build_failed", "source_unchanged": False}
  bundle = identity = None
  try:
    _worker_deadline(started, 115.0)
    bundle, identity, _ = _load_attempt(output, policy)
    profile = bundle.manifest["build_profile"]
    report.update(
      source_manifest_sha256=bundle.digest,
      code_identity=identity,
      host=validate_host(profile),
      recipe=profile["recipe"],
    )
    driver = Path("/usr/bin/clang++")
    compiler = Path(_probe(["/usr/bin/xcrun", "--find", "clang++"], started))
    if not compiler.is_absolute() or not compiler.is_file():
      raise ValueError("xcrun did not identify a compiler file")
    compiler = compiler.resolve()
    expected = profile["compiler"]
    compiler_evidence = {
      "driver_sha256": sha(driver),
      "compiler_sha256": sha(compiler),
      "driver_path": str(driver),
      "compiler_path": str(compiler),
    }
    if any(
      compiler_evidence[k] != expected[k] for k in ("driver_sha256", "compiler_sha256")
    ):
      raise ValueError("compiler bytes differ from the qualified build profile")
    version = _probe([str(driver), "--version"], started)
    lines = version.splitlines()
    target_lines = [
      line.removeprefix("Target: ") for line in lines if line.startswith("Target: ")
    ]
    if not lines or len(target_lines) != 1:
      raise ValueError("compiler version/target output is ambiguous")
    compiler_evidence.update(
      version_line=lines[0], target=target_lines[0], version_output=version
    )
    if any(compiler_evidence[k] != expected[k] for k in ("version_line", "target")):
      raise ValueError("compiler version or target is unqualified")
    compiler_evidence["sdk_path"] = _probe(
      ["/usr/bin/xcrun", "--show-sdk-path"], started
    )
    compiler_evidence["sdk_version"] = _probe(
      ["/usr/bin/xcrun", "--show-sdk-version"], started
    )
    report["compiler"] = compiler_evidence
    vendor = output / "vendor"
    extract_vendor(bundle, vendor)
    recipe = profile["recipe"]
    source = safe_file(bundle.root, recipe["source"])
    library = output / recipe["library_name"]
    if library.exists() or library.is_symlink():
      raise FileExistsError("setup will not reuse or replace a candidate library")
    include_paths = []
    for relative in recipe["include_roots"]:
      directory = (vendor / relative).resolve()
      if not directory.is_relative_to(vendor.resolve()) or not directory.is_dir():
        raise ValueError("vendor include directory escaped the extracted bundle")
      include_paths.append("-I" + str(directory))
    command = [
      str(driver),
      *recipe["flags"],
      *include_paths,
      str(source),
      "-o",
      str(library),
    ]
    report["command"] = command
    remaining = 113.0 - (time.monotonic() - started)
    if remaining <= 0:
      raise TimeoutError("build budget exhausted before compilation")
    completed = subprocess.run(command, check=False, timeout=remaining)
    report["compiler_returncode"] = completed.returncode
    if completed.returncode != 0:
      raise RuntimeError("native compilation failed; no retry")
    if not library.is_file() or library.is_symlink():
      raise ValueError("compiler did not produce a regular candidate library")
    report["library"] = {
      "path": recipe["library_name"],
      "sha256": sha(library),
      "bytes": library.stat().st_size,
    }
    report["source_unchanged"] = _source_unchanged(bundle, identity)
    if (
      not report["source_unchanged"]
      or sha(driver) != expected["driver_sha256"]
      or sha(compiler) != expected["compiler_sha256"]
    ):
      raise ValueError("source or compiler changed during compilation")
    report["status"] = "built"
    validate_build_report(bundle, report)
  except BaseException as error:
    report.update(
      status="build_failed", error=repr(error), traceback=traceback.format_exc()
    )
  finally:
    signal.setitimer(signal.ITIMER_REAL, 0)
    if bundle is not None:
      report["source_unchanged"] = _source_unchanged(bundle, identity)
      if not report["source_unchanged"]:
        report["status"] = "source_changed"
    report["worker_wall_seconds"] = time.monotonic() - started
    report["worker_self_cpu_seconds"] = time.process_time() - cpu_started
    _write_json(output / "build_report.json", report)
  return 0 if report["status"] == "built" else 1


def _process_passed(report, limit):
  return (
    report.get("status") == "completed"
    and report.get("returncode") == 0
    and report.get("wall_limit_s") == limit
    and report.get("budget_compliant") is True
    and report.get("full_child_wall_seconds", float("inf")) <= limit
  )


def _relocate(bundle, identity, policy, original_output, destination):
  """Copy the actual sources and build artifacts before any native evaluation."""
  from .native_package import sha

  started, cpu_started = time.monotonic(), time.process_time()
  package = Path(__file__).resolve().parent
  destination = Path(destination).expanduser().absolute()
  if (
    destination.exists()
    or destination.is_symlink()
    or destination.resolve().is_relative_to(package)
  ):
    raise ValueError("relocation requires a new directory outside the source package")
  if any(path.is_symlink() for path in package.rglob("*")):
    raise ValueError("source package symlinks cannot be relocated")
  destination.mkdir(parents=False, exist_ok=False)
  destination = destination.resolve()
  import_root = destination / "package with spaces"
  copied_package = import_root / "skateboard" / "tools" / "legacy_walk"
  copied_package.parent.mkdir(parents=True, exist_ok=False)
  shutil.copytree(
    package, copied_package, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
  )
  copied_files = 0
  for path in package.rglob("*"):
    if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
      continue
    copied = copied_package / path.relative_to(package)
    if not copied.is_file() or copied.is_symlink() or sha(copied) != sha(path):
      raise ValueError(
        "relocated package file differs: " + str(path.relative_to(package))
      )
    copied_files += 1
  for name, digest in identity.items():
    if sha(copied_package / name) != digest:
      raise ValueError("relocated setup/runtime source identity changed")
  for path, digest in bundle.tracked.items():
    copied = copied_package / path.relative_to(package)
    if sha(copied) != digest:
      raise ValueError("relocated native source bundle changed")
  copied_output = destination / "backend with spaces"
  copied_output.mkdir(exist_ok=False)
  library_name = bundle.manifest["build_profile"]["recipe"]["library_name"]
  for name in (library_name, "build_report.json", "build_process.json", "attempt.json"):
    source, target = original_output / name, copied_output / name
    if not source.is_file() or source.is_symlink():
      raise ValueError("relocation build artifact is not a regular file")
    shutil.copyfile(source, target)
    if sha(source) != sha(target):
      raise ValueError("relocated build artifact changed")
  copied_policy = copied_output / "policy.json"
  shutil.copyfile(policy, copied_policy)
  if sha(copied_policy) != bundle.manifest["policy_sha256"]:
    raise ValueError("relocated walking policy changed")
  evidence = {
    "status": "copied_and_verified",
    "before_any_native_evaluation": True,
    "package_root": str(copied_package),
    "import_root": str(import_root),
    "backend_root": str(copied_output),
    "policy_path": str(copied_policy),
    "source_manifest_sha256": bundle.digest,
    "code_identity": identity,
    "copied_package_files": copied_files,
    "relocation_wall_seconds": time.monotonic() - started,
    "relocation_self_cpu_seconds": time.process_time() - cpu_started,
  }
  _write_json(original_output / "relocation_report.json", evidence)
  _write_json(copied_output / "relocation_report.json", evidence)
  return import_root, copied_output, copied_policy, evidence


def setup(policy, output, *, relocate_to=None):
  from .native_package import (
    POLICY_SHA256,
    code_identity,
    load_source_bundle,
    read_json,
    sha,
    validate_admission_record,
    validate_build_report,
    validate_host,
  )

  started, cpu_started = time.monotonic(), time.process_time()
  bundle = load_source_bundle()
  identity = code_identity()
  host = validate_host(bundle.manifest["build_profile"])
  policy = Path(policy).expanduser().resolve()
  if not policy.is_file() or sha(policy) != POLICY_SHA256:
    raise ValueError(
      "setup requires the exact local legacy walking policy; no download is performed"
    )
  output = Path(output).expanduser().absolute()
  package = Path(__file__).resolve().parent
  import_root = package.parents[2]
  if output.exists() or output.is_symlink() or output.resolve().is_relative_to(package):
    raise FileExistsError(
      "setup requires a new output directory; no retry or overwrite"
    )
  if relocate_to is not None:
    target = Path(relocate_to).expanduser().absolute()
    if (
      target.exists()
      or target.is_symlink()
      or target.resolve().is_relative_to(package)
      or target.resolve() == output.resolve()
    ):
      raise ValueError(
        "relocation destination must be new and outside the source package"
      )
  output.mkdir(parents=False, exist_ok=False)
  output = output.resolve()
  _write_json(
    output / "attempt.json",
    {
      "schema_version": 2,
      "attempt": 1,
      "no_retries": True,
      "source_manifest_sha256": bundle.digest,
      "code_identity": identity,
      "policy_sha256": POLICY_SHA256,
      "host": host,
      "build_wall_seconds": BUILD_WALL_SECONDS,
      "golden_wall_seconds": GOLDEN_WALL_SECONDS,
      "golden_calls": 18,
      "physics_steps": 0,
      "optimizer_updates": 0,
    },
  )
  environment = _environment()
  environment["PYTHONPATH"] = str(import_root)
  report = {
    "schema_version": 2,
    "status": "failed",
    "source_manifest_sha256": bundle.digest,
    "code_identity": identity,
    "build_attempts": 1,
    "golden_attempts": 0,
    "physics_steps": 0,
    "optimizer_updates": 0,
    "no_retries": True,
  }
  admission = None
  active_output, active_policy, active_import_root = output, policy, import_root
  try:
    command = [
      sys.executable,
      "-m",
      "skateboard.tools.legacy_walk.setup_native",
      "--_build-worker",
      "--policy",
      str(policy),
      "--output",
      str(output),
    ]
    report["build"] = _run_child(
      command, BUILD_WALL_SECONDS, output / "build.log", environment, cwd=import_root
    )
    _write_json(output / "build_process.json", report["build"])
    if not _process_passed(report["build"], BUILD_WALL_SECONDS):
      raise RuntimeError(
        "build worker failed or exceeded its budget; golden not launched"
      )
    built = read_json(output / "build_report.json")
    validate_build_report(bundle, built)
    if not _source_unchanged(bundle, identity):
      raise ValueError("source changed before golden admission")
    if relocate_to is not None:
      active_import_root, active_output, active_policy, evidence = _relocate(
        bundle, identity, policy, output, relocate_to
      )
      report["relocation"] = evidence
    golden_environment = dict(environment)
    golden_environment["PYTHONPATH"] = str(active_import_root)
    report["golden_attempts"] = 1
    command = [
      sys.executable,
      "-m",
      "skateboard.tools.legacy_walk._native_golden",
      "--policy",
      str(active_policy),
      "--output",
      str(active_output),
    ]
    report["golden"] = _run_child(
      command,
      GOLDEN_WALL_SECONDS,
      active_output / "golden.log",
      golden_environment,
      cwd=active_import_root,
    )
    _write_json(active_output / "golden_process.json", report["golden"])
    if not _process_passed(report["golden"], GOLDEN_WALL_SECONDS):
      raise RuntimeError("golden worker failed or exceeded its budget; no admission")
    golden = read_json(active_output / "golden_report.json")
    if (
      golden.get("package_root")
      != str(active_import_root / "skateboard/tools/legacy_walk")
      or golden.get("library_path") != str(active_output / built["library"]["path"])
      or golden.get("policy_path") != str(active_policy)
    ):
      raise ValueError(
        "golden worker did not use the selected relocated package/artifacts"
      )
    proofs = {
      name: {"path": name + ".json", "sha256": sha(active_output / (name + ".json"))}
      for name in ("build_report", "build_process", "golden_report", "golden_process")
    }
    admission = {
      "schema_version": 2,
      "status": "admitted",
      "source_manifest_sha256": bundle.digest,
      "code_identity": identity,
      "host": host,
      "policy_sha256": POLICY_SHA256,
      "library": built["library"],
      "proofs": proofs,
      "scope": "Bounded source/toolchain and 18-input numeric admission; no robot or physical qualification",
    }
    validate_admission_record(admission, active_output, active_policy)
    if not _source_unchanged(bundle, identity):
      raise ValueError("source changed before final admission publication")
    # The proof graph intentionally does not depend on supervisor_report,
    # so publication can be included in the supervisor's own elapsed cost.
    _atomic_admission(active_output / "admission.json", admission)
    report["status"] = "admitted"
  except BaseException as error:
    admission = None
    report.update(error=repr(error), traceback=traceback.format_exc())
  finally:
    report["source_unchanged"] = (
      True if report["status"] == "admitted" else _source_unchanged(bundle, identity)
    )
    if not report["source_unchanged"]:
      admission = None
      report["status"] = "source_changed"
    report["complete_child_cpu_seconds"] = sum(
      report.get(stage, {}).get("complete_child_cpu_seconds", 0.0)
      for stage in ("build", "golden")
    )
    report["supervisor_wall_seconds"] = time.monotonic() - started
    report["supervisor_self_cpu_seconds"] = time.process_time() - cpu_started
    report["admission_path"] = "admission.json" if admission is not None else None
    _write_json(output / "supervisor_report.json", report)
    if active_output != output:
      _write_json(active_output / "supervisor_report.json", report)
  if admission is not None:
    print(str(active_output / "admission.json"))
    return 0
  print(json.dumps(report, indent=2, allow_nan=False))
  return 1


def main(argv=None):
  parser = argparse.ArgumentParser(
    description="Explicitly build and admit the pinned native walking evaluator."
  )
  parser.add_argument(
    "--policy", type=Path, required=True, help="existing exact legacy walking JSON"
  )
  parser.add_argument(
    "--output", type=Path, required=True, help="new installation directory"
  )
  parser.add_argument(
    "--relocate-to",
    type=Path,
    help="new directory; copy sources/artifacts before the sole golden check",
  )
  parser.add_argument("--_build-worker", action="store_true", help=argparse.SUPPRESS)
  args = parser.parse_args(argv)
  if args._build_worker:
    if args.relocate_to is not None:
      parser.error("relocation belongs to the supervisor, not the build worker")
    return _build_worker(args.policy.resolve(), args.output.resolve())
  return setup(args.policy, args.output, relocate_to=args.relocate_to)


if __name__ == "__main__":
  raise SystemExit(main())
