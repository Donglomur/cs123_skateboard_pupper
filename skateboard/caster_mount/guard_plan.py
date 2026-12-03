"""Generate a deterministic button plan using the published C++ guard adapter.

Only the adapter's steady-clock function is rebound in a temporary copy. The
unchanged published adapter callbacks decide every accepted switch. Fake ROS
services apply each emitted route before ACK and confirm it on a later poll.
This creates a precomputed plan; it does not execute ROS, a policy, or physics.
The simulation wrapper must assert its actual mode against every plan row.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

ARCHIVE_SHA256 = "ccf8759e49ee8ce745bf7c0159517486ea6286718cf59e0dd34719cd7b5e941d"
ADAPTER_SHA256 = "6e4d39b6c963251fe982b823c0ab7e1bd51214e18037b41bf4985ac231e8d8f0"
EXPECTED_EVENTS = [
  {"tick": 0, "button": "x"},
  {"tick": 364, "button": "circle"},
  {"tick": 1560, "button": "square"},
  {"tick": 2288, "button": "stop"},
]
CLOCK_ORIGINAL = """  static double now() {
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
  }"""
CLOCK_REPLACEMENT = """  static double now() {
    return guard_plan_clock::now_seconds();
  }"""
MANIFEST_PATH = "patches/estop_mount_guard_manifest.json"
STUB_PREFIX = "test/mount_guard_stubs/"


def _sha256(data: bytes) -> str:
  return hashlib.sha256(data).hexdigest()


def _bind_clock(adapter: bytes) -> tuple[bytes, dict[str, Any]]:
  original, replacement = CLOCK_ORIGINAL.encode(), CLOCK_REPLACEMENT.encode()
  if adapter.count(original) != 1:
    raise ValueError("Expected exactly one unchanged adapter clock body")
  transformed = adapter.replace(original, replacement, 1)
  return transformed, {
    "kind": "one_exact_static_now_body_replacement",
    "occurrences": 1,
    "original_text": CLOCK_ORIGINAL,
    "replacement_text": CLOCK_REPLACEMENT,
    "original_adapter_sha256": _sha256(adapter),
    "transformed_adapter_sha256": _sha256(transformed),
    "private_guard_timestamp_writes": False,
  }


def _read_archive(archive: Path) -> dict[str, bytes]:
  data = archive.read_bytes()
  if _sha256(data) != ARCHIVE_SHA256:
    raise ValueError("Published guard archive SHA256 mismatch")
  files = {}
  with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as bundle:
    for member in bundle:
      name = PurePosixPath(member.name)
      if name.is_absolute() or ".." in name.parts or not member.isfile():
        raise ValueError("Guard archive must contain regular relative files only")
      if member.name in files:
        raise ValueError("Duplicate archive member")
      stream = bundle.extractfile(member)
      if stream is None:
        raise ValueError("Unreadable archive member")
      files[member.name] = stream.read()
  return files


def _reconstruct_adapter(files: dict[str, bytes]) -> tuple[bytes, dict[str, Any]]:
  manifest = json.loads(files[MANIFEST_PATH])
  patch = files[manifest["patch"]["path"]]
  if _sha256(patch) != manifest["patch"]["sha256"]:
    raise ValueError("Adapter patch digest differs from published manifest")
  lines = patch.decode().splitlines(keepends=True)
  if (
    len(lines) < 3 or not lines[0].startswith("--- ") or not lines[1].startswith("+++ ")
  ):
    raise ValueError("Expected one unified source patch")
  match = re.fullmatch(r"@@ -1,(\d+) \+1,(\d+) @@\n", lines[2])
  if not match or any(line.startswith("@@ ") for line in lines[3:]):
    raise ValueError("Expected one complete-file adapter patch hunk")
  old, new = [], []
  for line in lines[3:]:
    if not line or line[0] not in " +-":
      raise ValueError("Unsupported adapter patch line")
    if line[0] in " -":
      old.append(line[1:])
    if line[0] in " +":
      new.append(line[1:])
  if (len(old), len(new)) != (int(match[1]), int(match[2])):
    raise ValueError("Adapter patch counts differ")
  if _sha256("".join(old).encode()) != manifest["source"]["sha256"]:
    raise ValueError("Adapter patch does not reconstruct the pinned upstream source")
  adapter = "".join(new).encode()
  if _sha256(adapter) != manifest["patched_sha256"]:
    raise ValueError("Generated adapter differs from published digest")
  header = files[manifest["header"]["path"]]
  if _sha256(header) != manifest["header"]["sha256"]:
    raise ValueError("Published guard header digest mismatch")
  return adapter, manifest


def _read_rows(output: str) -> list[dict[str, Any]]:
  rows = [json.loads(line) for line in output.splitlines()]
  if len(rows) != 2289:
    raise ValueError("C++ driver did not emit exactly 2289 plan rows")
  for tick, row in enumerate(rows):
    if row["tick"] != tick or row["time_s"] != tick / 52:
      raise ValueError("C++ driver emitted a different control clock")
    if row["mode_before"] not in {"off", "walk", "mount", "ride"} or row[
      "mode_after"
    ] not in {"off", "walk", "mount", "ride"}:
      raise ValueError("Unexpected simulated manager mode")
    for field in ("raw_buttons", "accepted_buttons"):
      if not isinstance(row[field], list) or any(
        name not in {"x", "circle", "square", "stop"} for name in row[field]
      ):
        raise ValueError("Unexpected C++ button transcript")
  return rows


def _rows_sha256(rows: list[dict[str, Any]]) -> str:
  return _sha256(
    json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
  )


def _current_source_provenance() -> dict[str, Any]:
  """Reconstruct expected sources from the frozen archive, without execution."""
  generator = Path(__file__)
  archive = (
    generator.parent / "deployment_guard/caster_mount_button_guard_overlay.tar.gz"
  )
  files = _read_archive(archive)
  adapter, manifest = _reconstruct_adapter(files)
  _, binding = _bind_clock(adapter)
  return {
    "archive_sha256": ARCHIVE_SHA256,
    "published_manifest_sha256": _sha256(files[MANIFEST_PATH]),
    "published_adapter_sha256": manifest["patched_sha256"],
    "published_header_sha256": manifest["header"]["sha256"],
    "published_upstream_source": manifest["source"],
    "clock_binding": binding,
    "driver_sha256": _sha256(generator.with_name("guard_plan_driver.cpp").read_bytes()),
    "plan_generator_sha256": _sha256(generator.read_bytes()),
    "fake_ros_sha256": {
      name: _sha256(content)
      for name, content in files.items()
      if name.startswith(STUB_PREFIX)
    },
    "private_guard_timestamp_writes": False,
  }


def validate_guard_plan(plan: dict[str, Any]) -> None:
  """Check current source binding and structure, not guard decisions or authenticity.

  The execution wrapper must separately verify an externally pinned SHA256 for
  the complete plan file. A self-described row digest cannot authenticate it.
  """
  for key, expected in {
    "schema_version": 1,
    "control_hz": 52,
    "physics_hz": 520,
    "control_steps": 2288,
    "stop_time_s": 44,
    "expected_policy_inferences": 1976,
    "expected_events": EXPECTED_EVENTS,
  }.items():
    if plan.get(key) != expected:
      raise ValueError(f"Unexpected guard plan {key}")
  minimum = plan.get("minimum_seconds")
  if (
    isinstance(minimum, bool)
    or not isinstance(minimum, (int, float))
    or not math.isfinite(minimum)
    or minimum <= 0
  ):
    raise ValueError("Invalid guard plan minimum_seconds")
  provenance = plan.get("provenance")
  if not isinstance(provenance, dict):
    raise ValueError("Missing guard plan provenance")
  for key, expected in _current_source_provenance().items():
    if provenance.get(key) != expected:
      raise ValueError(f"Guard plan source provenance changed: {key}")
  for key in ("binary_sha256", "driver_stdout_sha256"):
    if not re.fullmatch(r"[0-9a-f]{64}", str(provenance.get(key, ""))):
      raise ValueError(f"Invalid guard plan digest {key}")
  rows = plan.get("rows")
  if not isinstance(rows, list) or len(rows) != 2289:
    raise ValueError("Guard plan requires 2289 rows")
  prior_mode = "off"
  for tick, row in enumerate(rows):
    if (
      not isinstance(row, dict)
      or row.get("tick") != tick
      or row.get("time_s") != tick / 52
    ):
      raise ValueError("Guard plan control clock changed")
    if row.get("mode_before") != prior_mode or row.get("mode_after") not in {
      "off",
      "walk",
      "mount",
      "ride",
    }:
      raise ValueError("Guard plan mode transcript is discontinuous")
    prior_mode = row["mode_after"]
    for field in ("raw_buttons", "accepted_buttons"):
      values = row.get(field)
      if not isinstance(values, list) or any(
        name not in {"x", "circle", "square", "stop"} for name in values
      ):
        raise ValueError("Guard plan button transcript changed")
    times = row.get("list_confirmation_times")
    modes = row.get("list_confirmation_modes")
    if (
      not isinstance(times, list)
      or not isinstance(modes, list)
      or len(times) != len(modes)
      or any(time != tick / 52 for time in times)
      or any(mode not in {"off", "walk", "mount", "ride"} for mode in modes)
      or type(row.get("ride_eligible_before_joy")) is not bool
    ):
      raise ValueError("Guard plan confirmation transcript changed")
  if provenance.get("rows_sha256") != _rows_sha256(rows):
    raise ValueError("Guard plan row digest changed")
  events = [
    {"tick": row["tick"], "button": button}
    for row in rows
    for button in row["accepted_buttons"]
  ]
  if plan.get("accepted_events") != events or plan.get(
    "route_matches_expected"
  ) is not (events == EXPECTED_EVENTS):
    raise ValueError("Guard plan event summary differs from C++ rows")


def build_guard_plan(
  *, archive: Path, output: Path, minimum_seconds: float = 22.02
) -> dict[str, Any]:
  """Compile the frozen guard in a temporary directory and write one new plan."""
  if (
    isinstance(minimum_seconds, bool)
    or not isinstance(minimum_seconds, (float, int))
    or not math.isfinite(minimum_seconds)
    or minimum_seconds <= 0
  ):
    raise ValueError("minimum_seconds must be positive and finite")
  archive, output = Path(archive), Path(output)
  if output.exists():
    raise FileExistsError(f"Preserve existing guard plan: {output}")
  files = _read_archive(archive)
  adapter, manifest = _reconstruct_adapter(files)
  transformed, binding = _bind_clock(adapter)
  driver = Path(__file__).with_name("guard_plan_driver.cpp")
  compiler = shutil.which(os.environ.get("CXX", "c++"))
  if compiler is None:
    raise RuntimeError("A C++14 compiler is required to execute the actual guard")
  version = subprocess.run(
    [compiler, "--version"], check=True, capture_output=True, text=True, timeout=15
  ).stdout
  with tempfile.TemporaryDirectory(prefix="caster-guard-plan-") as directory:
    build = Path(directory)
    source = build / "estop_controller_mount_guard.cpp"
    source.write_bytes(transformed)
    (build / "mount_switch_guard.hpp").write_bytes(files[manifest["header"]["path"]])
    for name, content in files.items():
      if name.startswith(STUB_PREFIX):
        target = build / "stubs" / name.removeprefix(STUB_PREFIX)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    binary = build / "guard_plan_driver"
    command = [
      compiler,
      "-std=c++14",
      "-O2",
      "-Wall",
      "-Wextra",
      "-Werror",
      "-pedantic",
      "-I",
      str(build / "stubs"),
      "-I",
      str(build),
      f'-DGUARD_ADAPTER_SOURCE="{source}"',
      str(driver),
      "-o",
      str(binary),
    ]
    subprocess.run(command, check=True, capture_output=True, text=True, timeout=60)
    binary_sha = _sha256(binary.read_bytes())
    result = subprocess.run(
      [str(binary), repr(float(minimum_seconds))],
      check=True,
      capture_output=True,
      text=True,
      timeout=15,
    )
  rows = _read_rows(result.stdout)
  events = [
    {"tick": row["tick"], "button": name}
    for row in rows
    for name in row["accepted_buttons"]
  ]
  first_mount_confirmation = next(
    row for row in rows if "mount" in row["list_confirmation_modes"]
  )
  plan = {
    "schema_version": 1,
    "control_hz": 52,
    "physics_hz": 520,
    "control_steps": 2288,
    "stop_time_s": 44,
    "minimum_seconds": float(minimum_seconds),
    "expected_policy_inferences": 1976,
    "expected_events": [dict(event) for event in EXPECTED_EVENTS],
    "accepted_events": events,
    "route_matches_expected": events == EXPECTED_EVENTS,
    "rows": rows,
    "provenance": {
      "scope": "Precomputed published-adapter decisions with simulated clock and ROS services; no NN/physics",
      "qualification_requirement": "Simulation wrapper must verify actual mode before/after every row and route only accepted buttons",
      "archive_sha256": ARCHIVE_SHA256,
      "published_manifest_sha256": _sha256(files[MANIFEST_PATH]),
      "published_adapter_sha256": manifest["patched_sha256"],
      "published_header_sha256": manifest["header"]["sha256"],
      "published_upstream_source": manifest["source"],
      "clock_binding": binding,
      "driver_sha256": _sha256(driver.read_bytes()),
      "plan_generator_sha256": _sha256(Path(__file__).read_bytes()),
      "fake_ros_sha256": {
        name: _sha256(content)
        for name, content in files.items()
        if name.startswith(STUB_PREFIX)
      },
      "timer_schedule": "first52Hz control tick at/after every100ms boundary; integer floor(tick*10/52) change, poll before Joy",
      "first_circle_confirmation": {
        "tick": first_mount_confirmation["tick"],
        "time_s": first_mount_confirmation["time_s"],
      },
      "circle_confirmation_delay_seconds": (first_mount_confirmation["tick"] - 364)
      / 52,
      "service_semantics": "List returns currently routed mode; new emitted switch applies route before immediate successful ACK; no queued operator events",
      "compiler": compiler,
      "compiler_version": version,
      "compiler_command": command,
      "binary_sha256": binary_sha,
      "driver_stdout_sha256": _sha256(result.stdout.encode()),
      "rows_sha256": _rows_sha256(rows),
      "private_guard_timestamp_writes": False,
    },
  }
  validate_guard_plan(plan)
  output.parent.mkdir(parents=True, exist_ok=True)
  with output.open("x") as stream:
    json.dump(plan, stream, indent=2, allow_nan=False)
    stream.write("\n")
  return plan


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--archive", type=Path, required=True)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--minimum-seconds", type=float, default=22.02)
  args = parser.parse_args()
  plan = build_guard_plan(
    archive=args.archive, output=args.output, minimum_seconds=args.minimum_seconds
  )
  print(
    json.dumps(
      {key: plan[key] for key in ("accepted_events", "route_matches_expected")}
    )
  )


if __name__ == "__main__":
  main()
