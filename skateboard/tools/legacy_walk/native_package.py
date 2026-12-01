"""Relocatable native source and local-build admission checks (stdlib only).

Receipts are reproducibility records from explicit setup, not adversarial
attestations. Normal launch performs no build, subprocess, CDLL or inference here.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import re
import sys
import tarfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

PACKAGE_DIR = Path(__file__).resolve().parent
SOURCE_DIR = PACKAGE_DIR / "native_sources"
SOURCE_MANIFEST_SHA256 = (
  "761dd599583f30734e4a05ca9cffd4ea26b48338020253d0cadcf0f05dc854af"
)
POLICY_SHA256 = "647f45d4020a4890014063ca71515231a7bd2477d9aff927571b521fc39a5833"
INPUT_SHA256 = "34a2863a8e06b5b7d248fa8c76474b7d3547b5653e9f083efcdc8c1f83ae0be9"
OUTPUT_SHA256 = "df5ce243e37b658f2fc2a1447d0277302521785938c7d799e322c0f149828743"
RTNEURAL_TREE = "a6bc18b10ffbcbe43229f24859ec10163ef432da"
EIGEN_TREE = "bdda52e308f4a83c6247d8ea836d8696ab693a89"
CODE_FILES = (
  "native_package.py",
  "native_walk.py",
  "setup_native.py",
  "_native_golden.py",
  "contract.py",
)


def require(condition, message):
  if not condition:
    raise ValueError(message)


def sha(path):
  result = hashlib.sha256()
  with Path(path).open("rb") as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b""):
      result.update(block)
  return result.hexdigest()


def _digest(value):
  require(
    isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value),
    "invalid SHA256 digest",
  )
  return value


def _pairs(items):
  out = {}
  for key, value in items:
    require(key not in out, "duplicate JSON key")
    out[key] = value
  return out


def read_json(path):
  path = Path(path)
  require(path.stat().st_size <= 2_000_000, "JSON proof exceeds size bound")

  def bad_constant(value):
    raise ValueError("nonfinite JSON proof: " + value)

  value = json.loads(
    path.read_text(), object_pairs_hook=_pairs, parse_constant=bad_constant
  )
  require(isinstance(value, dict), "JSON proof must be an object")
  return value


def relative_name(value):
  require(
    isinstance(value, str) and value and "\\" not in value and "\0" not in value,
    "artifact name must be a relative POSIX path",
  )
  name = PurePosixPath(value)
  require(
    not name.is_absolute()
    and str(name) == value
    and value != "."
    and all(part not in (".", "..") for part in name.parts),
    "unsafe relative artifact path",
  )
  return name


def safe_file(root, relative):
  root = Path(root).resolve()
  parts = relative_name(relative).parts
  path = root
  for part in parts:
    path /= part
    require(not path.is_symlink(), "artifact symlinks are not permitted")
  require(
    path.is_file() and path.resolve().is_relative_to(root),
    "artifact missing or outside its root",
  )
  return path


def _file_record(root, record, tracked):
  require(isinstance(record, dict), "invalid artifact record")
  path = safe_file(root, record["path"])
  digest = _digest(record["sha256"])
  require(sha(path) == digest, "artifact hash mismatch: " + record["path"])
  if "bytes" in record:
    require(
      type(record["bytes"]) is int
      and record["bytes"] >= 0
      and path.stat().st_size == record["bytes"],
      "artifact size mismatch",
    )
  require(
    path not in tracked or tracked[path] == digest, "conflicting artifact fingerprints"
  )
  tracked[path] = digest
  return path


def code_identity():
  return {name: sha(safe_file(PACKAGE_DIR, name)) for name in CODE_FILES}


@dataclass(frozen=True)
class SourceBundle:
  root: Path
  manifest: dict
  digest: str
  tracked: dict


def load_source_bundle(root=None):
  root = Path(SOURCE_DIR if root is None else root).resolve()
  path = safe_file(root, "source_manifest.json")
  require(sha(path) == SOURCE_MANIFEST_SHA256, "native source manifest pin mismatch")
  manifest = read_json(path)
  require(
    manifest.get("schema_version") == 2
    and manifest.get("policy_sha256") == POLICY_SHA256,
    "unsupported native source bundle",
  )
  require(
    manifest["upstream"]["rtneural_tree"] == RTNEURAL_TREE
    and manifest["upstream"]["eigen_tree"] == EIGEN_TREE,
    "native dependency tree mismatch",
  )
  tracked = {path: SOURCE_MANIFEST_SHA256}
  names = set()
  for record in manifest["files"]:
    require(record["path"] not in names, "duplicate source path")
    names.add(record["path"])
    _file_record(root, record, tracked)
  required = {
    "vendor.tar.gz",
    "native_walk_abi.cpp",
    "native_walk_abi.h",
    "fixtures/inputs_float32.bin",
    "fixtures/native_float_outputs.bin",
    "reference_metadata.json",
  }
  require(required <= names, "native source bundle is incomplete")
  require(
    sha(safe_file(root, "fixtures/inputs_float32.bin")) == INPUT_SHA256
    and safe_file(root, "fixtures/inputs_float32.bin").stat().st_size == 18 * 720 * 4,
    "native input fixture differs from selected reference",
  )
  require(
    sha(safe_file(root, "fixtures/native_float_outputs.bin")) == OUTPUT_SHA256
    and safe_file(root, "fixtures/native_float_outputs.bin").stat().st_size == 864,
    "native output fixture differs from selected reference",
  )
  members = set()
  for record in manifest["vendor_members"]:
    relative_name(record["path"])
    _digest(record["sha256"])
    require(
      record["path"] not in members
      and type(record["bytes"]) is int
      and record["bytes"] >= 0,
      "duplicate or invalid vendor member",
    )
    members.add(record["path"])
  require(
    sum(r["bytes"] for r in manifest["vendor_members"]) <= 20_000_000,
    "vendor source closure exceeds staged size bound",
  )
  return SourceBundle(root, manifest, SOURCE_MANIFEST_SHA256, tracked)


def validate_host(profile):
  host = {
    "system": platform.system(),
    "machine": platform.machine(),
    "release": platform.release(),
    "byteorder": sys.byteorder,
  }
  require(
    host == profile["host"],
    "native reference profile is unqualified on this platform: " + str(host),
  )
  return host


def extract_vendor(bundle, destination):
  """Extract only pinned regular members; no shell archive tools or links."""
  destination = Path(destination)
  require(not destination.exists(), "vendor extraction destination must be new")
  expected = {record["path"]: record for record in bundle.manifest["vendor_members"]}
  with tarfile.open(safe_file(bundle.root, "vendor.tar.gz"), "r:gz") as archive:
    members = archive.getmembers()
    require(len(members) == len(expected), "unexpected vendor archive members")
    seen = set()
    # Validate every header before creating any source files.
    for member in members:
      relative_name(member.name)
      require(
        member.isfile()
        and member.name in expected
        and member.name not in seen
        and member.size == expected[member.name]["bytes"],
        "unsafe or mismatched vendor member",
      )
      seen.add(member.name)
    destination.mkdir(parents=True, exist_ok=False)
    for member in members:
      data = archive.extractfile(member).read()
      require(
        hashlib.sha256(data).hexdigest() == expected[member.name]["sha256"],
        "vendor member bytes changed",
      )
      target = destination.joinpath(*relative_name(member.name).parts)
      target.parent.mkdir(parents=True, exist_ok=True)
      with target.open("xb") as stream:
        stream.write(data)


def validate_build_report(bundle, report):
  profile = bundle.manifest["build_profile"]
  require(
    report.get("schema_version") == 2
    and report.get("status") == "built"
    and report.get("source_unchanged") is True,
    "native build is incomplete or failed",
  )
  require(
    report.get("source_manifest_sha256") == bundle.digest
    and report.get("code_identity") == code_identity(),
    "native build source/code identity mismatch",
  )
  require(
    report.get("host") == validate_host(profile),
    "native build host differs from admitted profile",
  )
  require(report.get("recipe") == profile["recipe"], "native build recipe changed")
  compiler = report.get("compiler", {})
  require(
    all(compiler.get(k) == v for k, v in profile["compiler"].items()),
    "native compiler is not the qualified build",
  )
  require(
    report["library"]["path"] == profile["recipe"]["library_name"],
    "native library name changed",
  )
  _digest(report["library"]["sha256"])


def _validate_process(report, limit):
  require(
    report.get("status") == "completed"
    and report.get("returncode") == 0
    and report.get("budget_compliant") is True
    and report.get("wall_limit_s") == limit,
    "native setup subprocess failed or exceeded its budget",
  )
  keys = (
    "full_child_wall_seconds",
    "complete_child_user_cpu_seconds",
    "complete_child_system_cpu_seconds",
    "complete_child_cpu_seconds",
  )
  require(
    all(
      type(report.get(k)) in (int, float)
      and math.isfinite(report[k])
      and report[k] >= 0
      for k in keys
    ),
    "native setup subprocess costs are missing or nonfinite",
  )
  require(
    report["full_child_wall_seconds"] <= limit
    and abs(
      report["complete_child_cpu_seconds"]
      - report["complete_child_user_cpu_seconds"]
      - report["complete_child_system_cpu_seconds"]
    )
    < 1e-6,
    "native setup subprocess costs are inconsistent",
  )


@dataclass(frozen=True)
class VerifiedBackend:
  library_path: Path
  library_sha256: str
  policy_path: Path
  source_manifest_sha256: str
  tracked: dict
  receipt: dict
  manifest_path: Path | None = None
  manifest_sha256: str | None = None


def validate_admission_record(document, root, policy_path):
  """Validate an in-memory receipt before setup publishes it atomically."""
  bundle = load_source_bundle()
  root = Path(root).resolve()
  policy_path = Path(policy_path).resolve()
  require(
    policy_path.is_file() and sha(policy_path) == POLICY_SHA256,
    "native walking policy byte pin mismatch",
  )
  require(
    document.get("schema_version") == 2 and document.get("status") == "admitted",
    "native backend has no successful admission",
  )
  require(
    document.get("source_manifest_sha256") == bundle.digest
    and document.get("code_identity") == code_identity()
    and document.get("policy_sha256") == POLICY_SHA256,
    "native admission source/code/policy identity mismatch",
  )
  require(
    document.get("host") == validate_host(bundle.manifest["build_profile"]),
    "native admission host mismatch",
  )
  tracked = dict(bundle.tracked)
  tracked[policy_path] = POLICY_SHA256
  for name, digest in code_identity().items():
    tracked[safe_file(PACKAGE_DIR, name)] = digest
  proofs = document.get("proofs", {})
  require(
    set(proofs) == {"build_report", "build_process", "golden_report", "golden_process"},
    "native admission proof set is incomplete",
  )
  paths = {name: _file_record(root, record, tracked) for name, record in proofs.items()}
  require(len(set(paths.values())) == 4, "native proof paths must be distinct")
  build = read_json(paths["build_report"])
  validate_build_report(bundle, build)
  _validate_process(read_json(paths["build_process"]), 120)
  _validate_process(read_json(paths["golden_process"]), 30)
  require(
    document["library"] == build["library"],
    "native admission library differs from built artifact",
  )
  library_path = _file_record(root, document["library"], tracked)
  require(
    library_path not in paths.values() and library_path != policy_path,
    "native artifact paths alias",
  )
  golden = read_json(paths["golden_report"])
  require(
    golden.get("schema_version") == 2
    and golden.get("status") == "bit_exact_pass"
    and golden.get("bit_exact") is True
    and golden.get("source_unchanged") is True,
    "native golden proof did not pass",
  )
  require(
    golden.get("source_manifest_sha256") == bundle.digest
    and golden.get("code_identity") == code_identity()
    and golden.get("build_report_sha256") == proofs["build_report"]["sha256"],
    "native golden source/build identity mismatch",
  )
  require(
    golden.get("calls_started") == 18
    and golden.get("calls_completed") == 18
    and golden.get("model_loads") == 1
    and golden.get("calls_attempted") == 18
    and golden.get("physics_steps") == 0
    and golden.get("optimizer_updates") == 0,
    "native golden call budget differs from selected 18-vector case",
  )
  require(
    golden.get("library_sha256") == document["library"]["sha256"],
    "native golden library differs from the admitted build",
  )
  require(
    golden.get("inputs_sha256") == INPUT_SHA256
    and golden.get("reference_sha256") == OUTPUT_SHA256,
    "native golden reference identity changed",
  )
  require(
    golden.get("native_metadata")
    == read_json(safe_file(bundle.root, "reference_metadata.json")),
    "native golden ABI/compiler/arithmetic metadata changed",
  )
  output = _file_record(root, golden["outputs"], tracked)
  require(
    output.stat().st_size == 864
    and sha(output) == OUTPUT_SHA256
    and golden["outputs"].get("bytes") == 864,
    "native output is not bit-exact to saved 864-byte fixture",
  )
  require(
    output not in paths.values() and output not in (library_path, policy_path),
    "native output/proof paths alias",
  )
  return VerifiedBackend(
    library_path,
    document["library"]["sha256"],
    policy_path,
    bundle.digest,
    tracked,
    document,
  )


def verify_admitted_backend(receipt_path, policy_path):
  receipt_path = Path(receipt_path).expanduser()
  require(
    not receipt_path.is_symlink() and receipt_path.is_file(),
    "native admission receipt is missing or a symlink",
  )
  receipt_path = receipt_path.resolve()
  digest = sha(receipt_path)
  verified = validate_admission_record(
    read_json(receipt_path), receipt_path.parent, policy_path
  )
  require(
    sha(receipt_path) == digest, "native admission receipt changed during validation"
  )
  tracked = dict(verified.tracked)
  require(receipt_path not in tracked, "native receipt aliases a proof/source artifact")
  tracked[receipt_path] = digest
  return VerifiedBackend(
    verified.library_path,
    verified.library_sha256,
    verified.policy_path,
    verified.source_manifest_sha256,
    tracked,
    verified.receipt,
    receipt_path,
    digest,
  )
