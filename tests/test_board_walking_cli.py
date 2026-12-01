"""Walking CLI orchestration only; no native library, model or physics is loaded."""

from __future__ import annotations

import builtins
import io
import json
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import test_board_button_cli as fixtures
from native_package_fixtures import InertNativePackage, native_package, write_json
from test_board_button_cli import bridge, cli, sha, snapshot


class WalkingCliTests(unittest.TestCase):
  # Reuse fixture setup, without inheriting and rerunning the nominal test suite.
  args = fixtures.PortableCliUnitTests.args
  config = fixtures.PortableCliUnitTests.config

  def setUp(self):
    fixtures.PortableCliUnitTests.setUp(self)
    validator_path = self.deploy / "mount_policy_validation.py"
    validator_path.write_text(
      validator_path.read_text()
      + "\ndef _policy_contract(policy, names, role, mounting):\n"
      + "    if role != 'rider' or mounting or len(names) != 12:\n"
      + "        raise ValueError('wrong rider-only contract call')\n"
      + "    return {}\n"
    )
    self.contract["files"]["mount_policy_validation.py"] = sha(validator_path)
    self.native = InertNativePackage(self.inputs / "inert native admission")
    self.native.activate(self)
    self.walk = self.native.policy
    self.library = self.native.library
    self.binding = self.native.receipt
    self.vendor = self.native.source_manifest
    self.native_source = self.native.source / "native_walk_abi.cpp"
    self.vendor_source = self.native.source / "vendor.tar.gz"
    changed = patch.object(cli, "WALK_POLICY_SHA256", sha(self.walk))
    changed.start()
    self.addCleanup(changed.stop)

  def walking_args(self, mode="walking-preparation", *, check=True, alias=False):
    result = self.args(check=check)
    if mode == "walking-preparation":
      index = result.index("--mount")
      del result[index : index + 2]
    result += [
      "--entry-mode",
      mode,
      "--walk-policy",
      str(self.walk),
    ]
    if alias:
      return result + ["--walk-backend", str(self.binding)]
    return result + [
      "--walk-library",
      str(self.library),
      "--walk-manifest",
      str(self.binding),
    ]

  def test_preparation_uses_no_mount_and_tracks_complete_native_source_closure(self):
    config, _ = cli.parse_config(self.walking_args())
    self.assertIsNone(config.mount_path)
    self.assertEqual(
      (config.max_control_steps, config.max_physics_steps, config.max_wall_seconds),
      (650, 3250, 180),
    )
    data = cli.preflight(config)
    self.assertIsNone(data["mount"])
    self.assertIsNone(data["manifest"]["mount"])
    self.assertNotIn(self.mount, data["tracked"])
    for path in self.native.verify().tracked:
      self.assertEqual(data["tracked"][path], sha(path))
    self.assertTrue(data["manifest"]["entry"]["hold_only"])
    self.assertEqual(
      data["manifest"]["entry"]["preparation_observation_horizon_s"], 15.0
    )
    self.assertFalse(data["manifest"]["entry"]["mount_inference_allowed"])
    self.assertEqual(data["manifest"]["buttons"]["automatic_mount_tick"], 450)
    self.assertEqual(data["walking"]["library_sha256"], sha(self.library))
    self.assertEqual(data["walking"]["binding_manifest_sha256"], sha(self.binding))
    self.assertEqual(data["walking"]["source_manifest_sha256"], sha(self.vendor))
    self.assertFalse(self.output.exists())

  def test_backend_alias_resolves_admitted_library_without_runtime_loading(self):
    config, _ = cli.parse_config(self.walking_args(alias=True))
    self.assertEqual(config.walk_library_path, self.library)
    self.assertEqual(config.walk_manifest_path, self.binding)
    self.assertEqual(
      cli.preflight(config)["walking"]["library_sha256"], sha(self.library)
    )

  def test_backend_alias_rejects_mixed_flags_and_failed_admission(self):
    for extra in (
      ["--walk-library", str(self.library)],
      ["--walk-manifest", str(self.binding)],
    ):
      with self.subTest(extra=extra), self.assertRaises(ValueError):
        cli.parse_config(self.walking_args(alias=True) + extra)
    self.native.receipt_document["status"] = "pending"
    write_json(self.binding, self.native.receipt_document)
    with self.assertRaisesRegex(ValueError, "no successful admission"):
      cli.parse_config(self.walking_args(alias=True))

  def test_explicit_library_must_match_receipt_even_if_present(self):
    config, _ = cli.parse_config(self.walking_args())
    other_library = self.inputs / "different inert library"
    other_library.write_bytes(self.library.read_bytes())
    with self.assertRaisesRegex(ValueError, "differs from its admitted"):
      cli.preflight(replace(config, walk_library_path=other_library))

  def test_full_walking_retains_mount_pair_validation(self):
    config, _ = cli.parse_config(self.walking_args("walking"))
    data = cli.preflight(config)
    self.assertEqual(data["manifest"]["mount"]["sha256"], sha(self.mount))
    self.assertFalse(data["manifest"]["entry"]["hold_only"])
    self.assertEqual(
      data["manifest"]["development_profile"]["earliest_mount_tick"], 201
    )
    self.assertEqual(
      data["manifest"]["development_profile"]["earliest_mount_time_s"], 4.02
    )
    self.assertEqual(
      data["manifest"]["entry"]["preparation_observation_horizon_s"], 28.02
    )
    self.mount.write_text('{"contract_version":4,"fixture_rejected":true}')
    with self.assertRaisesRegex(ValueError, "inert validator rejected"):
      cli.preflight(config)

  def test_mode_and_policy_paths_cannot_silently_change_scope(self):
    cases = [
      self.args() + ["--walk-policy", str(self.walk)],
      self.args() + ["--entry-mode", "walking"],
      self.walking_args() + ["--mount", str(self.mount)],
      self.walking_args() + ["--max-control-steps", "651"],
      self.walking_args() + ["--max-physics-steps", "3251"],
      self.walking_args() + ["--max-wall-seconds", "181"],
      self.walking_args() + ["--max-control-steps", "0"],
    ]
    for args in cases:
      with self.subTest(args=args), self.assertRaises(ValueError):
        cli.parse_config(args)

  def test_nominal_defaults_and_manifest_remain_nominal(self):
    config, _ = cli.parse_config(self.args())
    data = cli.preflight(config)
    self.assertEqual(config.entry_mode, "nominal")
    self.assertEqual(
      (config.max_control_steps, config.max_physics_steps, config.max_wall_seconds),
      (1400, 7000, 300),
    )
    self.assertNotIn("entry_mode", data["manifest"])
    self.assertNotIn("walking", data)
    self.assertEqual(
      data["manifest"]["buttons"]["clock"], "50Hz ticks from beginning of HOME settle"
    )

  def test_artifact_and_transitive_source_modification_are_rejected(self):
    config, _ = cli.parse_config(self.walking_args())
    for path in (
      self.walk,
      self.library,
      self.vendor,
      self.native_source,
      self.vendor_source,
      self.native.build,
      self.native.golden,
      self.native.actual_outputs,
      self.native.package / "native_walk.py",
    ):
      original = path.read_bytes()
      try:
        path.write_bytes(original + b" ")
        with (
          self.subTest(path=path),
          self.assertRaisesRegex(ValueError, "mismatch|changed|differs"),
        ):
          cli.preflight(config)
      finally:
        path.write_bytes(original)
    self.probe_mock.assert_not_called()

  def test_aliasing_artifact_paths_cannot_overwrite_an_earlier_pin(self):
    config, _ = cli.parse_config(self.walking_args())
    for changed in (
      replace(config, walk_policy_path=config.walk_manifest_path),
      replace(config, walk_policy_path=config.walk_library_path),
      replace(config, walk_library_path=config.walk_manifest_path),
    ):
      with (
        self.subTest(config=changed),
        self.assertRaisesRegex(ValueError, "distinct artifact paths"),
      ):
        cli.preflight(changed)
    self.probe_mock.assert_not_called()

  def test_native_source_replacement_during_preflight_is_detected(self):
    config, _ = cli.parse_config(self.walking_args())
    original_sha = native_package.sha
    original = self.native_source.read_bytes()
    replaced = False

    def changing_sha(path):
      nonlocal replaced
      digest = original_sha(path)
      if Path(path) == self.native_source and not replaced:
        replaced = True
        self.native_source.write_bytes(original.replace(b"inert", b"alter"))
      return digest

    with patch.object(native_package, "sha", side_effect=changing_sha):
      with self.assertRaisesRegex(ValueError, "input changed during preflight"):
        cli.preflight(config)
    self.probe_mock.assert_not_called()

  def test_check_does_not_import_or_load_runtime_and_reports_absent_mount(self):
    before = snapshot(self.root)
    original_import = builtins.__import__
    forbidden = {"numpy", "torch", "mujoco", "mjlab", "warp", "ctypes"}

    def guarded_import(name, *args, **kwargs):
      if (
        name.split(".")[0] in forbidden
        or name.endswith("native_walk")
        or name.endswith("runtime")
      ):
        raise AssertionError(f"walking --check loaded a runtime: {name}")
      return original_import(name, *args, **kwargs)

    output = io.StringIO()
    with (
      patch("builtins.__import__", side_effect=guarded_import),
      patch("subprocess.run", side_effect=AssertionError("process during --check")),
      patch("subprocess.Popen", side_effect=AssertionError("process during --check")),
      patch.object(
        bridge.Bridge, "build", side_effect=AssertionError("build during --check")
      ),
      redirect_stdout(output),
    ):
      self.assertEqual(cli.main(self.walking_args(alias=True)), 0)
    self.assertIsNone(json.loads(output.getvalue())["mount_sha256"])
    self.assertEqual(snapshot(self.root), before)

  def test_walking_events_use_global_clock_and_keep_nominal_schema_unchanged(self):
    events = self.inputs / "events.json"

    def write(at):
      events.write_text(
        json.dumps(
          {
            "version": 1,
            "events": [
              {"time_s": at, "button": "square", "pressed": True},
            ],
          }
        )
      )

    for at in (4.02, 9.0, 12.0):
      write(at)
      self.assertEqual(
        cli.load_events(events, entry_mode="walking")[0]["tick"], round(at / 0.02)
      )
    for at in (3.98, 4.0):
      write(at)
      with self.subTest(time_s=at), self.assertRaisesRegex(ValueError, "tick 201"):
        cli.load_events(events, entry_mode="walking")
    write(9.0)
    self.assertEqual(
      cli.load_events(events, entry_mode="walking-preparation", max_control_steps=650)[
        0
      ]["tick"],
      450,
    )
    with self.assertRaisesRegex(ValueError, "time_s=1.0"):
      cli.load_events(events)
    write(4.0)
    with self.assertRaisesRegex(ValueError, "time_s=9.0"):
      cli.load_events(events, entry_mode="walking-preparation", max_control_steps=650)


if __name__ == "__main__":
  unittest.main()
