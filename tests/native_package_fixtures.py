"""Inert receipt graphs for orchestration tests; nothing here can be executed.

Tests replace the trusted pins with these local fixture hashes. This is never a
production admission and does not test or claim native numeric equivalence.
"""

from __future__ import annotations

import hashlib
import io
import json
import platform
import sys
import tarfile
from pathlib import Path
from unittest.mock import patch

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
  sys.path.insert(0, str(PACKAGE_ROOT))
from skateboard.tools.legacy_walk import native_package  # noqa: E402


def sha(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
  Path(path).write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")


def record(path, root):
  return {
    "path": str(Path(path).relative_to(root)),
    "sha256": sha(path),
    "bytes": Path(path).stat().st_size,
  }


def snapshot(root):
  return {
    str(path.relative_to(root)): path.read_bytes()
    for path in Path(root).rglob("*")
    if path.is_file()
  }


class InertNativePackage:
  """A valid, relocatable admission graph with deliberately unusable binaries."""

  def __init__(self, root):
    self.root = Path(root).resolve()
    self.package = self.root / "inert package"
    self.source = self.package / "native_sources"
    self.backend = self.root / "admitted backend"
    self.source.mkdir(parents=True)
    self.backend.mkdir(parents=True)
    for name in native_package.CODE_FILES:
      (self.package / name).write_text("# inert code-identity fixture: " + name + "\n")
    self.policy = self.root / "inert walking policy.json"
    self.policy.write_text('{"inert": "never evaluate this policy"}\n')
    self.library = self.backend / "libnative_walk.inert"
    self.library.write_bytes(b"NOT A LIBRARY: metadata validation only\n")
    (self.source / "native_walk_abi.cpp").write_text("// inert source\n")
    (self.source / "native_walk_abi.h").write_text("// inert header\n")
    (self.source / "fixtures").mkdir()
    self.inputs = self.source / "fixtures/inputs_float32.bin"
    self.inputs.write_bytes(b"\0" * (18 * 720 * 4))
    self.outputs = self.source / "fixtures/native_float_outputs.bin"
    self.outputs.write_bytes(b"\0" * 864)
    self.native_metadata = {"fixture": "inert ABI metadata, never queried"}
    write_json(self.source / "reference_metadata.json", self.native_metadata)
    self.vendor_data = b"// inert vendored header\n"
    self.vendor_name = "dependency/include/inert.h"
    self.write_archive([(self.vendor_name, self.vendor_data, tarfile.REGTYPE)])
    self.host = {
      "system": platform.system(),
      "machine": platform.machine(),
      "release": platform.release(),
      "byteorder": sys.byteorder,
    }
    self.profile = {
      "host": self.host,
      "compiler": {"version_line": "INERT TEST COMPILER", "sha256": "a" * 64},
      "recipe": {"library_name": self.library.name, "flags": ["INERT-NO-BUILD"]},
    }
    files = [
      "vendor.tar.gz",
      "native_walk_abi.cpp",
      "native_walk_abi.h",
      "fixtures/inputs_float32.bin",
      "fixtures/native_float_outputs.bin",
      "reference_metadata.json",
    ]
    self.source_document = {
      "schema_version": 2,
      "policy_sha256": sha(self.policy),
      "upstream": {
        "rtneural_tree": native_package.RTNEURAL_TREE,
        "eigen_tree": native_package.EIGEN_TREE,
      },
      "files": [record(self.source / name, self.source) for name in files],
      "vendor_members": [
        {
          "path": self.vendor_name,
          "sha256": hashlib.sha256(self.vendor_data).hexdigest(),
          "bytes": len(self.vendor_data),
        }
      ],
      "build_profile": self.profile,
    }
    self.source_manifest = self.source / "source_manifest.json"
    write_json(self.source_manifest, self.source_document)
    identity = {name: sha(self.package / name) for name in native_package.CODE_FILES}
    self.build = self.backend / "build_report.json"
    self.build_process = self.backend / "build_process.json"
    self.golden = self.backend / "golden_report.json"
    self.golden_process = self.backend / "golden_process.json"
    self.actual_outputs = self.backend / "native_outputs.bin"
    self.actual_outputs.write_bytes(self.outputs.read_bytes())
    self.receipt = self.backend / "admission.json"
    self.build_document = {
      "schema_version": 2,
      "status": "built",
      "source_unchanged": True,
      "source_manifest_sha256": sha(self.source_manifest),
      "code_identity": identity,
      "host": self.host,
      "recipe": self.profile["recipe"],
      "compiler": self.profile["compiler"],
      "library": record(self.library, self.backend),
    }
    write_json(self.build, self.build_document)
    write_json(self.build_process, self.process_document(120))
    write_json(self.golden_process, self.process_document(30))
    self.golden_document = {
      "schema_version": 2,
      "status": "bit_exact_pass",
      "bit_exact": True,
      "source_unchanged": True,
      "source_manifest_sha256": sha(self.source_manifest),
      "code_identity": identity,
      "build_report_sha256": sha(self.build),
      "calls_attempted": 18,
      "calls_started": 18,
      "calls_completed": 18,
      "model_loads": 1,
      "physics_steps": 0,
      "optimizer_updates": 0,
      "library_sha256": sha(self.library),
      "inputs_sha256": sha(self.inputs),
      "reference_sha256": sha(self.outputs),
      "native_metadata": self.native_metadata,
      "outputs": record(self.actual_outputs, self.backend),
    }
    write_json(self.golden, self.golden_document)
    self.receipt_document = {
      "schema_version": 2,
      "status": "admitted",
      "source_manifest_sha256": sha(self.source_manifest),
      "code_identity": identity,
      "policy_sha256": sha(self.policy),
      "host": self.host,
      "library": self.build_document["library"],
    }
    self.refresh_receipt_proofs()

  @staticmethod
  def process_document(limit):
    return {
      "status": "completed",
      "returncode": 0,
      "budget_compliant": True,
      "wall_limit_s": limit,
      "full_child_wall_seconds": 1.5,
      "complete_child_user_cpu_seconds": 0.75,
      "complete_child_system_cpu_seconds": 0.25,
      "complete_child_cpu_seconds": 1.0,
    }

  def write_archive(self, members):
    with tarfile.open(self.source / "vendor.tar.gz", "w:gz") as archive:
      for name, data, kind in members:
        info = tarfile.TarInfo(name)
        info.type = kind
        info.size = len(data) if kind == tarfile.REGTYPE else 0
        if kind in (tarfile.SYMTYPE, tarfile.LNKTYPE):
          info.linkname = "outside"
        archive.addfile(info, io.BytesIO(data) if info.isfile() else None)

  def activate(self, test):
    for name, value in {
      "PACKAGE_DIR": self.package,
      "SOURCE_DIR": self.source,
      "SOURCE_MANIFEST_SHA256": sha(self.source_manifest),
      "POLICY_SHA256": sha(self.policy),
      "INPUT_SHA256": sha(self.inputs),
      "OUTPUT_SHA256": sha(self.outputs),
    }.items():
      changed = patch.object(native_package, name, value)
      changed.start()
      test.addCleanup(changed.stop)

  def repin_source(self):
    """Only for semantic source-manifest rejection tests; not an admission."""
    write_json(self.source_manifest, self.source_document)
    native_package.SOURCE_MANIFEST_SHA256 = sha(self.source_manifest)

  def refresh_receipt_proofs(self):
    self.receipt_document["proofs"] = {
      name: record(path, self.backend)
      for name, path in (
        ("build_report", self.build),
        ("build_process", self.build_process),
        ("golden_report", self.golden),
        ("golden_process", self.golden_process),
      )
    }
    write_json(self.receipt, self.receipt_document)

  def rewrite_proof(self, path, **changes):
    document = json.loads(Path(path).read_text())
    document.update(changes)
    write_json(path, document)
    self.refresh_receipt_proofs()

  def verify(self):
    return native_package.verify_admitted_backend(self.receipt, self.policy)
