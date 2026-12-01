"""Pure receipt/source tests: inert binary bytes are never loaded or evaluated."""

from __future__ import annotations

import builtins
import shutil
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from native_package_fixtures import (
  InertNativePackage,
  record,
  sha,
  snapshot,
  write_json,
)
from native_package_fixtures import (
  native_package as package,
)


class NativePackageTests(unittest.TestCase):
  def setUp(self):
    self.temporary = tempfile.TemporaryDirectory(prefix="inert native package ")
    self.addCleanup(self.temporary.cleanup)
    self.root = Path(self.temporary.name).resolve()
    self.fixture = InertNativePackage(self.root / "original")
    self.fixture.activate(self)

  def test_valid_receipt_tracks_all_proofs_source_and_code(self):
    verified = self.fixture.verify()
    self.assertEqual(verified.library_path, self.fixture.library)
    self.assertEqual(verified.library_sha256, sha(self.fixture.library))
    self.assertEqual(verified.manifest_path, self.fixture.receipt)
    self.assertEqual(verified.manifest_sha256, sha(self.fixture.receipt))
    self.assertEqual(verified.source_manifest_sha256, sha(self.fixture.source_manifest))
    for path in self.fixture.root.rglob("*"):
      if path.is_file():
        self.assertEqual(verified.tracked[path], sha(path))

  def test_complete_package_and_backend_relocate_without_original_path(self):
    old_root = self.fixture.root
    destination = self.root / "relocated source and backend with spaces"
    shutil.copytree(old_root, destination)
    old_receipt = self.fixture.receipt.relative_to(old_root)
    old_policy = self.fixture.policy.relative_to(old_root)
    shutil.rmtree(old_root)
    with (
      patch.object(package, "PACKAGE_DIR", destination / "inert package"),
      patch.object(package, "SOURCE_DIR", destination / "inert package/native_sources"),
    ):
      verified = package.verify_admitted_backend(
        destination / old_receipt, destination / old_policy
      )
    self.assertEqual(
      verified.library_path, destination / "admitted backend/libnative_walk.inert"
    )
    self.assertTrue(all(path.is_relative_to(destination) for path in verified.tracked))

  def test_verification_is_read_only_and_does_not_import_runtime_or_spawn(self):
    before = snapshot(self.fixture.root)
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
      if name.split(".")[0] in {"numpy", "torch", "ctypes", "mujoco", "mjlab", "warp"}:
        raise AssertionError("runtime imported during pure verification: " + name)
      return original_import(name, *args, **kwargs)

    with (
      patch("builtins.__import__", side_effect=guarded_import),
      patch("subprocess.run", side_effect=AssertionError("subprocess forbidden")),
      patch("subprocess.Popen", side_effect=AssertionError("subprocess forbidden")),
    ):
      self.fixture.verify()
    self.assertEqual(snapshot(self.fixture.root), before)

  def test_policy_library_source_code_and_proof_tampering_fail_closed(self):
    paths = [
      self.fixture.policy,
      self.fixture.library,
      self.fixture.source / "native_walk_abi.cpp",
      self.fixture.source / "vendor.tar.gz",
      self.fixture.package / "native_walk.py",
      self.fixture.actual_outputs,
      self.fixture.build,
      self.fixture.golden_process,
      self.fixture.inputs,
      self.fixture.outputs,
    ]
    for path in paths:
      original = path.read_bytes()
      try:
        path.write_bytes(original + b" ")
        with self.subTest(path=path), self.assertRaises(ValueError):
          self.fixture.verify()
      finally:
        path.write_bytes(original)

  def test_pending_failed_or_incomplete_admission_is_not_accepted(self):
    original = dict(self.fixture.receipt_document)
    cases = [
      {"status": "pending"},
      {"status": "failed"},
      {"schema_version": 1},
      {"proofs": {}},
    ]
    for changes in cases:
      document = original | changes
      write_json(self.fixture.receipt, document)
      with self.subTest(changes=changes), self.assertRaises(ValueError):
        self.fixture.verify()

  def test_build_report_must_match_profile_and_current_sources(self):
    original = self.fixture.build.read_bytes()
    cases = [
      {"status": "failed"},
      {"source_unchanged": False},
      {"source_manifest_sha256": "0" * 64},
      {"code_identity": {}},
      {"host": {}},
      {"recipe": {}},
      {"compiler": {"version_line": "unqualified compiler", "sha256": "a" * 64}},
    ]
    for changes in cases:
      self.fixture.build.write_bytes(original)
      self.fixture.rewrite_proof(self.fixture.build, **changes)
      with self.subTest(changes=changes), self.assertRaises(ValueError):
        self.fixture.verify()

  def test_unsupported_host_is_rejected_before_admission(self):
    with patch.object(
      package.platform, "machine", return_value="unqualified-fixture-architecture"
    ):
      with self.assertRaisesRegex(ValueError, "unqualified on this platform"):
        self.fixture.verify()

  def test_golden_proof_requires_exact_18_calls_one_model_and_reference_identity(self):
    original = self.fixture.golden.read_bytes()
    cases = [
      {"status": "pending"},
      {"status": "failed"},
      {"bit_exact": False},
      {"source_unchanged": False},
      {"source_manifest_sha256": "0" * 64},
      {"code_identity": {}},
      {"build_report_sha256": "0" * 64},
      {"calls_attempted": 19},
      {"calls_started": 17},
      {"calls_completed": 19},
      {"model_loads": 2},
      {"physics_steps": 1},
      {"optimizer_updates": 1},
      {"library_sha256": "0" * 64},
      {"inputs_sha256": "0" * 64},
      {"reference_sha256": "0" * 64},
      {"native_metadata": {"fixture": "different ABI"}},
    ]
    for changes in cases:
      self.fixture.golden.write_bytes(original)
      self.fixture.rewrite_proof(self.fixture.golden, **changes)
      with self.subTest(changes=changes), self.assertRaises(ValueError):
        self.fixture.verify()

  def test_matching_output_record_hash_cannot_replace_golden_reference(self):
    self.fixture.actual_outputs.write_bytes(b"\1" * 864)
    self.fixture.rewrite_proof(
      self.fixture.golden,
      outputs=record(self.fixture.actual_outputs, self.fixture.backend),
    )
    with self.assertRaisesRegex(ValueError, "not bit-exact"):
      self.fixture.verify()

  def test_process_proofs_require_bounded_complete_costs(self):
    cases = [
      {"status": "running"},
      {"returncode": 1},
      {"budget_compliant": False},
      {"wall_limit_s": 999},
      {"full_child_wall_seconds": 121},
      {"complete_child_cpu_seconds": -1},
      {"complete_child_cpu_seconds": 2},
      {"complete_child_user_cpu_seconds": None},
    ]
    original = self.fixture.build_process.read_bytes()
    for changes in cases:
      self.fixture.build_process.write_bytes(original)
      self.fixture.rewrite_proof(self.fixture.build_process, **changes)
      with self.subTest(changes=changes), self.assertRaises(ValueError):
        self.fixture.verify()

  def test_proof_paths_must_be_distinct(self):
    self.fixture.receipt_document["proofs"]["golden_report"] = (
      self.fixture.receipt_document["proofs"]["build_report"]
    )
    write_json(self.fixture.receipt, self.fixture.receipt_document)
    with self.assertRaisesRegex(ValueError, "proof paths must be distinct"):
      self.fixture.verify()

  def test_receipt_and_artifact_symlinks_are_rejected(self):
    alias = self.fixture.backend / "receipt alias.json"
    alias.symlink_to(self.fixture.receipt)
    with self.assertRaisesRegex(ValueError, "symlink"):
      package.verify_admitted_backend(alias, self.fixture.policy)
    moved = self.fixture.library.with_name("actual inert bytes")
    self.fixture.library.rename(moved)
    self.fixture.library.symlink_to(moved)
    with self.assertRaisesRegex(ValueError, "symlink"):
      self.fixture.verify()

  def test_nested_source_symlink_is_rejected(self):
    fixtures = self.fixture.source / "fixtures"
    moved = self.fixture.root / "external fixtures"
    fixtures.rename(moved)
    fixtures.symlink_to(moved, target_is_directory=True)
    with self.assertRaisesRegex(ValueError, "symlink"):
      package.load_source_bundle()

  def test_receipt_change_during_validation_is_rejected(self):
    original_sha = package.sha
    calls = 0

    def changing_sha(path):
      nonlocal calls
      digest = original_sha(path)
      if Path(path) == self.fixture.receipt:
        calls += 1
        if calls == 1:
          self.fixture.receipt.write_text(self.fixture.receipt.read_text() + " ")
      return digest

    with patch.object(package, "sha", side_effect=changing_sha):
      with self.assertRaisesRegex(ValueError, "receipt changed during validation"):
        self.fixture.verify()

  def test_unsafe_relative_names_are_rejected(self):
    for name in (
      "",
      ".",
      "..",
      "../outside",
      "/absolute",
      "a/../b",
      "a//b",
      "a/./b",
      "a/",
      "a\\b",
      "x\0y",
    ):
      with self.subTest(name=name), self.assertRaises(ValueError):
        package.relative_name(name)

  def test_duplicate_json_keys_and_nonfinite_numbers_are_rejected(self):
    path = self.fixture.root / "invalid proof.json"
    for text in (
      '{"a":1,"a":2}',
      '{"a":{"x":1,"x":2}}',
      '{"a":NaN}',
      '{"a":Infinity}',
      "[]",
    ):
      path.write_text(text)
      with self.subTest(text=text), self.assertRaises(ValueError):
        package.read_json(path)

  def test_duplicate_source_records_and_vendor_records_are_rejected(self):
    for key in ("files", "vendor_members"):
      self.fixture.source_document[key].append(
        self.fixture.source_document[key][0].copy()
      )
      self.fixture.repin_source()
      with self.subTest(key=key), self.assertRaisesRegex(ValueError, "duplicate"):
        package.load_source_bundle()
      self.fixture.source_document[key].pop()

  def test_source_records_cannot_escape_bundle(self):
    self.fixture.source_document["files"][0]["path"] = "../outside"
    self.fixture.repin_source()
    with self.assertRaisesRegex(ValueError, "unsafe relative"):
      package.load_source_bundle()

  def test_source_fixture_pin_and_size_are_not_replaceable(self):
    self.fixture.inputs.write_bytes(b"\0" * 4)
    for item in self.fixture.source_document["files"]:
      if item["path"] == "fixtures/inputs_float32.bin":
        item.update(record(self.fixture.inputs, self.fixture.source))
    self.fixture.repin_source()
    with self.assertRaisesRegex(ValueError, "input fixture differs"):
      package.load_source_bundle()

  def test_vendor_extraction_preserves_only_pinned_regular_bytes(self):
    destination = self.fixture.root / "extracted inert sources"
    package.extract_vendor(package.load_source_bundle(), destination)
    self.assertEqual(
      (destination / self.fixture.vendor_name).read_bytes(), self.fixture.vendor_data
    )
    with self.assertRaisesRegex(ValueError, "destination must be new"):
      package.extract_vendor(package.load_source_bundle(), destination)

  def test_vendor_links_traversal_duplicates_and_changed_bytes_are_rejected(self):
    cases = [
      [("../outside", self.fixture.vendor_data, tarfile.REGTYPE)],
      [(self.fixture.vendor_name, b"", tarfile.SYMTYPE)],
      [(self.fixture.vendor_name, b"", tarfile.LNKTYPE)],
      [(self.fixture.vendor_name, self.fixture.vendor_data, tarfile.REGTYPE)] * 2,
      [
        (
          self.fixture.vendor_name,
          b"X" * len(self.fixture.vendor_data),
          tarfile.REGTYPE,
        )
      ],
    ]
    for index, members in enumerate(cases):
      self.fixture.write_archive(members)
      for item in self.fixture.source_document["files"]:
        if item["path"] == "vendor.tar.gz":
          item.update(
            record(self.fixture.source / "vendor.tar.gz", self.fixture.source)
          )
      self.fixture.repin_source()
      destination = self.fixture.root / ("rejected extraction " + str(index))
      with self.subTest(index=index), self.assertRaises(ValueError):
        package.extract_vendor(package.load_source_bundle(), destination)
      self.assertFalse((self.fixture.root / "outside").exists())


if __name__ == "__main__":
  unittest.main()
