"""Portable CLI checks; no test compiles a bridge or constructs a simulator.

Unit tests use a hash-pinned inert validator to test orchestration, not policy
semantics. Optional integration tests copy the real companion validator and
real riders from HANDOFF_TEST_DEPLOY_REPO/HANDOFF_TEST_SIM_REPO into temporary
roots, then validate a synthetic zero-weight actor without executing it.
"""

from __future__ import annotations

import builtins
import hashlib
import importlib
import io
import json
import os
import runpy
import shutil
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from typing import Any, TypedDict, cast
from unittest.mock import patch

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
TOOLS_ROOT = PACKAGE_ROOT / "skateboard/tools"
if str(TOOLS_ROOT) not in sys.path:
  sys.path.insert(0, str(TOOLS_ROOT))
cli = importlib.import_module("board_handoff.cli")
bridge = importlib.import_module("board_handoff.bridge")

JOINT_NAMES = [
  f"leg_{position}_{side}_{joint}"
  for position in ("front", "back")
  for side in ("r", "l")
  for joint in (1, 2, 3)
]
INERT_VALIDATOR = """import json
def read_policy(path):
    return json.loads(path.read_text())
def validate_mount_pair(mount, rider, names):
    if mount.get("fixture_rejected"):
        raise ValueError("inert validator rejected fixture")
"""


class ButtonEventFixture(TypedDict):
  time_s: float
  button: str
  pressed: bool


def sha(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def snapshot(root):
  return {
    str(path.relative_to(root)): path.read_bytes()
    for path in root.rglob("*")
    if path.is_file()
  }


def native_source_fixture(root):
  for name in (
    "src/mjlab/tasks/pupper_skate/mdp/mount_board_aware.py",
    "src/mjlab/other_native_source.py",
    "skateboard/tools/mount_audit.py",
    "pyproject.toml",
    "uv.lock",
  ):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# inert native source fixture\n")


def synthetic_mount(validator, rider):
  """Full-sized contract-4 weights are test data, never a selected actor."""
  metadata = validator.board_aware_mount_metadata()
  result: dict[str, Any] = {
    "contract_version": 4,
    "observation_history": 4,
    "single_observation_size": 67,
    "use_imu": True,
    "control_orientation": False,
    "board_aware_mount": metadata,
    "default_joint_pos": [0.26, 0.0, -0.52, -0.26, 0.0, 0.52] * 2,
    "action_scale": 0.75,
    "in_shape": [None, 268],
    "joint_lower_limits": rider["joint_lower_limits"],
    "joint_upper_limits": rider["joint_upper_limits"],
    "kp": rider["kp"],
    "kd": rider["kd"],
    "obs_spec": {
      "frame_order": "oldest_first",
      "history": 4,
      "components": [
        {"name": part["name"], "size": part["size"]} for part in metadata["components"]
      ],
    },
    "mount_skill": {
      "schema_version": 3,
      "stage": "floor_free",
      "entry": "manually_aligned_floor_stand",
      "hardware_qualified": False,
      "full_floor_start": True,
      "fixed_board": False,
      "board_center_offset_m": [-0.01, 0.23],
      "deck_top_m": 0.103,
    },
    "layers": [],
  }
  previous = 268
  for width, activation in zip(
    (512, 256, 128, 12), ("elu", "elu", "elu", ""), strict=True
  ):
    result["layers"].append(
      {
        "type": "dense",
        "activation": activation,
        "shape": [None, width],
        "weights": [[[0.0] * width for _ in range(previous)], [0.0] * width],
      }
    )
    previous = width
  return result


@contextmanager
def cwd(path):
  original = Path.cwd()
  os.chdir(path)
  try:
    yield
  finally:
    os.chdir(original)


class PortableCliUnitTests(unittest.TestCase):
  def setUp(self):
    self.temporary = tempfile.TemporaryDirectory(prefix="board cli paths with spaces ")
    self.addCleanup(self.temporary.cleanup)
    self.root = Path(self.temporary.name).resolve()
    self.sim = self.root / "sim source"
    self.deploy = self.root / "controller source"
    self.inputs = self.root / "input policies"
    self.output = self.root / "new output"
    self.cache = self.root / "external cache"
    native_source_fixture(self.sim)
    (self.deploy / "src").mkdir(parents=True)
    self.inputs.mkdir()
    (self.deploy / "mount_policy_validation.py").write_text(INERT_VALIDATOR)
    (self.deploy / "src/mount_board_aware.hpp").write_text(
      "// inert controller header\n"
    )
    self.mount = self.inputs / "synthetic mount.json"
    self.rider = self.inputs / "rider.json"
    self.mount.write_text(
      json.dumps(
        {"contract_version": 4, "board_aware_mount": {"joint_names": JOINT_NAMES}}
      )
    )
    self.rider.write_text('{"inert_rider_fixture": true}\n')
    self.contract = {
      "version": 1,
      "controller": "inert-orchestration-fixture",
      "files": {
        name: sha(self.deploy / name)
        for name in ("mount_policy_validation.py", "src/mount_board_aware.hpp")
      },
      "rider_sha256": {"v6": sha(self.rider)},
    }
    self.contract_patch = patch.object(
      cli, "load_controller_contract", return_value=self.contract
    )
    self.contract_patch.start()
    self.addCleanup(self.contract_patch.stop)
    self.probe_patch = patch.object(
      bridge.Bridge,
      "probe",
      return_value={"compiler_available": True, "fixture": "read-only probe"},
    )
    self.probe_mock = self.probe_patch.start()
    self.addCleanup(self.probe_patch.stop)

  def args(self, *, check=True):
    result = [
      "--sim-repo",
      str(self.sim),
      "--deploy-repo",
      str(self.deploy),
      "--mount",
      str(self.mount),
      "--rider",
      str(self.rider),
      "--output",
      str(self.output),
      "--cache-dir",
      str(self.cache),
    ]
    return result + (["--check"] if check else ["--buttons", "auto"])

  def config(self):
    return cli.parse_config(self.args())[0]

  def test_paths_with_spaces_and_unrelated_cwd_preserve_provenance(self):
    unrelated = self.root / "unrelated working directory"
    unrelated.mkdir()
    with cwd(unrelated):
      config, check = cli.parse_config(self.args())
      data = cli.preflight(config)
    self.assertTrue(check)
    self.assertEqual(config.sim_repo, self.sim.resolve())
    self.assertEqual(data["rider_label"], "v6")
    self.assertEqual(data["manifest"]["mount"]["sha256"], sha(self.mount))
    self.assertEqual(data["manifest"]["rider"]["sha256"], sha(self.rider))
    self.assertIn(self.sim / "src/mjlab/other_native_source.py", data["tracked"])
    self.assertIn(self.deploy / "mount_policy_validation.py", data["tracked"])
    self.assertEqual(data["manifest"]["sim_repo"], str(self.sim.resolve()))
    self.assertFalse(self.output.exists())
    self.assertFalse(self.cache.exists())

  def test_package_relocation_infers_its_own_sim_root(self):
    relocated = self.root / "relocated checkout"
    destination = relocated / "skateboard/tools/board_handoff"
    shutil.copytree(
      cli.PACKAGE_DIR, destination, ignore=shutil.ignore_patterns("__pycache__")
    )
    shutil.copy2(
      cli.PACKAGE_DIR.parent / "button_mount.py", destination.parent / "button_mount.py"
    )
    native_source_fixture(relocated)
    module = types.ModuleType("board_handoff._relocated_cli_test")
    module.__file__ = str(destination / "cli.py")
    module.__package__ = "board_handoff"
    exec(
      compile(Path(module.__file__).read_bytes(), module.__file__, "exec"),
      module.__dict__,
    )
    args = self.args()[2:]
    with (
      patch.object(module, "load_controller_contract", return_value=self.contract),
      cwd(self.inputs),
    ):
      config, _ = module.parse_config(args)
      data = module.preflight(config)
    self.assertEqual(config.sim_repo, relocated.resolve())
    self.assertEqual(module.DEFAULT_SIM_REPO, relocated.resolve())
    self.assertIn(relocated / "src/mjlab/other_native_source.py", data["tracked"])
    self.assertNotIn(self.sim / "src/mjlab/other_native_source.py", data["tracked"])

  def test_companion_hashes_are_checked_before_validator_execution(self):
    validator = self.deploy / "mount_policy_validation.py"
    validator.write_text("raise AssertionError('unverified validator executed')\n")
    with (
      patch.object(cli, "load_validator") as load,
      self.assertRaisesRegex(ValueError, "companion source mismatch"),
    ):
      cli.preflight(self.config())
    load.assert_not_called()
    self.probe_mock.assert_not_called()

  def test_modified_header_and_unknown_rider_bytes_are_rejected(self):
    header = self.deploy / "src/mount_board_aware.hpp"
    original = header.read_bytes()
    header.write_bytes(original + b"// changed\n")
    with self.assertRaisesRegex(ValueError, "companion source mismatch"):
      cli.preflight(self.config())
    header.write_bytes(original)
    # JSON-equivalent content still is not the shipped immutable rider.
    self.rider.write_text('{ "inert_rider_fixture": true }\n')
    with self.assertRaisesRegex(ValueError, "shipped capped v6 or v13"):
      cli.preflight(self.config())

  def test_malformed_policy_wrong_family_and_validator_refusal_stop_preflight(self):
    for content in (
      "{",
      "[]",
      '{"contract_version":3}',
      '{"contract_version":4,"fixture_rejected":true}',
      '{"contract_version":4,"extra":NaN}',
      '{"contract_version":4,"extra":1e999}',
    ):
      with self.subTest(content=content):
        self.mount.write_text(content)
        with self.assertRaises(ValueError):
          cli.preflight(self.config())
    self.probe_mock.assert_not_called()

  def test_policy_replacement_after_parse_is_rejected_instead_of_relabeling_snapshot(
    self,
  ):
    original_snapshot = cli.finite_json_snapshot
    for target in (self.mount, self.rider):
      original = target.read_bytes()

      def replace_after_snapshot(path, target=target, original=original):
        result = original_snapshot(path)
        if Path(path) == target:
          target.write_bytes(original + b" \n")
        return result

      try:
        with (
          self.subTest(target=target.name),
          patch.object(cli, "finite_json_snapshot", side_effect=replace_after_snapshot),
          self.assertRaisesRegex(ValueError, "input changed during preflight"),
        ):
          cli.preflight(self.config())
        self.probe_mock.assert_not_called()
      finally:
        target.write_bytes(original)

  def test_companion_replacement_after_first_hash_is_rejected_before_execution_or_probe(
    self,
  ):
    original_sha = cli.sha
    for name in ("mount_policy_validation.py", "src/mount_board_aware.hpp"):
      target = self.deploy / name
      original = target.read_bytes()
      replaced = False

      def replace_after_hash(path, target=target, original=original, name=name):
        nonlocal replaced
        digest = original_sha(path)
        if Path(path) == target and not replaced:
          replaced = True
          target.write_bytes(
            b"raise AssertionError('replacement validator executed')\n"
            if name.endswith(".py")
            else original + b"// replacement\n"
          )
        return digest

      try:
        with (
          self.subTest(name=name),
          patch.object(cli, "sha", side_effect=replace_after_hash),
          self.assertRaisesRegex(ValueError, "changed"),
        ):
          cli.preflight(self.config())
        self.assertTrue(replaced)
        self.probe_mock.assert_not_called()
      finally:
        target.write_bytes(original)

  def test_existing_output_and_source_cache_are_rejected_without_mutation(self):
    self.output.mkdir()
    sentinel = self.output / "keep.txt"
    sentinel.write_text("existing attempt")
    with self.assertRaisesRegex(ValueError, "new directory"):
      cli.preflight(self.config())
    self.assertEqual(sentinel.read_text(), "existing attempt")
    sentinel.unlink()
    self.output.rmdir()
    config = self.config()
    for cache in (
      self.sim,
      self.sim / "cache",
      self.deploy / "cache",
      cli.PACKAGE_DIR / "cache",
    ):
      with self.subTest(cache=cache), self.assertRaisesRegex(ValueError, "outside"):
        cli.preflight(replace(config, cache_dir=cache))
    for output in (
      self.sim / "src/new output",
      self.sim / "skateboard/tools/new output",
      self.deploy / "new output",
      cli.PACKAGE_DIR / "new output",
    ):
      with self.subTest(output=output), self.assertRaisesRegex(ValueError, "source"):
        cli.preflight(replace(config, output_dir=output))

  def test_default_external_cache_and_explicit_run_mode(self):
    args = self.args()
    cache_at = args.index("--cache-dir")
    del args[cache_at : cache_at + 2]
    with patch.dict(os.environ, {"XDG_CACHE_HOME": str(self.root / "cache home")}):
      config, check = cli.parse_config(args)
    self.assertTrue(check)
    self.assertEqual(config.cache_dir, self.root / "cache home/pupper-board-handoff")
    self.assertFalse(config.cache_dir.exists())
    self.assertEqual(config.button_mode, "auto")
    with self.assertRaisesRegex(ValueError, "running requires --buttons"):
      cli.parse_config(self.args()[:-1])
    for extra in (
      ["--seed", "-1"],
      ["--max-wall-seconds", "nan"],
      ["--max-wall-seconds", "0"],
      ["--compiler", " "],
      ["--buttons", "events"],
      ["--events", "missing.json"],
    ):
      with self.subTest(extra=extra), self.assertRaises(ValueError):
        cli.parse_config(self.args() + extra)

  def test_output_and_cache_must_not_equal_or_contain_each_other(self):
    config = self.config()
    cases = [
      replace(config, cache_dir=config.output_dir),
      replace(config, cache_dir=config.output_dir / "bridge cache"),
      replace(config, output_dir=config.cache_dir / "attempt output"),
    ]
    before = snapshot(self.root)
    for overlap in cases:
      with (
        self.subTest(output=overlap.output_dir, cache=overlap.cache_dir),
        self.assertRaisesRegex(ValueError, "must not overlap"),
      ):
        cli.preflight(overlap)
    self.probe_mock.assert_not_called()
    self.assertEqual(snapshot(self.root), before)

  def test_check_has_no_runtime_imports_processes_writes_or_environment_changes(self):
    before = snapshot(self.root)
    environment = dict(os.environ)
    stdout = io.StringIO()
    original_import = builtins.__import__
    forbidden = {"numpy", "torch", "mujoco", "mjlab", "warp", "mount_audit", "runtime"}

    def guarded_import(name, *args, **kwargs):
      if name.split(".")[0] in forbidden or name == "board_handoff.runtime":
        raise AssertionError(f"--check imported runtime dependency: {name}")
      return original_import(name, *args, **kwargs)

    with (
      patch("builtins.__import__", side_effect=guarded_import),
      patch("subprocess.run", side_effect=AssertionError("subprocess during --check")),
      patch("subprocess.Popen", side_effect=AssertionError("process during --check")),
      patch.object(
        bridge.Bridge, "build", side_effect=AssertionError("build during --check")
      ),
      patch.object(Path, "mkdir", side_effect=AssertionError("mkdir during --check")),
      patch.object(
        Path, "write_text", side_effect=AssertionError("write during --check")
      ),
      patch.object(
        Path, "write_bytes", side_effect=AssertionError("write during --check")
      ),
      redirect_stdout(stdout),
    ):
      self.assertEqual(cli.main(self.args()), 0)
    report = json.loads(stdout.getvalue())
    self.assertTrue(report["interface_check_passed"])
    self.assertEqual((report["physics_steps"], report["writes"]), (0, 0))
    self.assertEqual(snapshot(self.root), before)
    self.assertEqual(dict(os.environ), environment)

  def test_main_calls_only_mocked_runtime_after_successful_preflight(self):
    fake_runtime = cast(Any, types.ModuleType("board_handoff.runtime"))
    from unittest.mock import Mock

    fake_runtime.execute = Mock(return_value=7)
    with (
      patch.dict(sys.modules, {"board_handoff.runtime": fake_runtime}),
      redirect_stdout(io.StringIO()),
    ):
      self.assertEqual(cli.main(self.args(check=False)), 7)
    config, data = fake_runtime.execute.call_args.args
    self.assertEqual(config.output_dir, self.output)
    self.assertEqual(data["rider_label"], "v6")
    self.assertFalse(self.output.exists())
    fake_runtime.execute.reset_mock()
    self.mount.write_text("{")
    with (
      patch.dict(sys.modules, {"board_handoff.runtime": fake_runtime}),
      redirect_stderr(io.StringIO()),
    ):
      self.assertEqual(cli.main(self.args(check=False)), 2)
    fake_runtime.execute.assert_not_called()

  def test_entrypoint_disables_bytecode_before_cli_import(self):
    original_import = builtins.__import__
    saw_cli_import = []

    def guarded_import(name, *args, **kwargs):
      if name == "board_handoff.cli":
        self.assertTrue(sys.dont_write_bytecode)
        saw_cli_import.append(name)
      return original_import(name, *args, **kwargs)

    before = snapshot(self.root)
    with (
      patch.object(sys, "argv", [str(TOOLS_ROOT / "button_mount.py"), *self.args()]),
      patch.object(sys, "dont_write_bytecode", False),
      patch("builtins.__import__", side_effect=guarded_import),
      patch(
        "subprocess.run", side_effect=AssertionError("entrypoint must not compile")
      ),
      redirect_stdout(io.StringIO()),
      self.assertRaises(SystemExit) as caught,
    ):
      runpy.run_path(str(TOOLS_ROOT / "button_mount.py"), run_name="__main__")
    self.assertEqual(caught.exception.code, 0)
    self.assertEqual(saw_cli_import, ["board_handoff.cli"])
    self.assertEqual(snapshot(self.root), before)

  def test_event_source_and_levels_are_recorded_in_preflight_manifest(self):
    event_path = self.inputs / "held button events.json"
    event_path.write_text(
      json.dumps(
        {
          "version": 1,
          "events": [
            {"time_s": 0.2, "button": "l1", "pressed": True},
            {"time_s": 1.0, "button": "square", "pressed": True},
          ],
        }
      )
    )
    config, _ = cli.parse_config(
      self.args() + ["--buttons", "events", "--events", str(event_path)]
    )
    data = cli.preflight(config)
    self.assertEqual(data["tracked"][event_path], sha(event_path))
    self.assertEqual(data["manifest"]["buttons"]["source_path"], str(event_path))
    self.assertEqual(data["manifest"]["buttons"]["source_sha256"], sha(event_path))
    self.assertEqual(
      data["manifest"]["buttons"]["events"],
      [
        {"tick": 10, "button": "l1", "pressed": True},
        {"tick": 50, "button": "square", "pressed": True},
      ],
    )

  def test_event_replacement_after_config_parse_is_rejected(self):
    event_path = self.inputs / "changing events.json"
    event_path.write_text(
      json.dumps(
        {"version": 1, "events": [{"time_s": 1.0, "button": "square", "pressed": True}]}
      )
    )
    original_digest = sha(event_path)
    original_snapshot = cli.finite_json_snapshot

    def replace_after_snapshot(path):
      result = original_snapshot(path)
      if Path(path) == event_path:
        event_path.write_text(
          json.dumps(
            {
              "version": 1,
              "events": [
                {"time_s": 1.0, "button": "square", "pressed": True},
                {"time_s": 2.0, "button": "l1", "pressed": True},
              ],
            }
          )
        )
      return result

    with patch.object(cli, "finite_json_snapshot", side_effect=replace_after_snapshot):
      config, _ = cli.parse_config(
        self.args() + ["--buttons", "events", "--events", str(event_path)]
      )
    self.assertEqual(config.events_sha256, original_digest)
    self.assertEqual(len(config.events), 1)
    with self.assertRaisesRegex(ValueError, "input changed during preflight"):
      cli.preflight(config)
    self.probe_mock.assert_not_called()


class ButtonEventSchemaTests(unittest.TestCase):
  def setUp(self):
    self.temporary = tempfile.TemporaryDirectory(prefix="board event schema ")
    self.addCleanup(self.temporary.cleanup)
    self.path = Path(self.temporary.name).resolve() / "events.json"

  def load(self, events, version: Any = 1):
    self.path.write_text(json.dumps({"version": version, "events": events}))
    return cli.load_events(self.path)

  def test_early_held_l1_is_preserved_as_levels_without_fabricated_edges(self):
    events: list[ButtonEventFixture] = [
      {"time_s": 0.1, "button": "l1", "pressed": True},
      {"time_s": 1.0, "button": "square", "pressed": True},
      {"time_s": 1.02, "button": "square", "pressed": False},
      {"time_s": 2.0, "button": "l1", "pressed": False},
      {"time_s": 4.0, "button": "l1", "pressed": True},
      {"time_s": 5.0, "button": "estop", "pressed": True},
    ]
    result = self.load(events)
    self.assertEqual(
      result,
      tuple(
        {
          "tick": round(event["time_s"] / 0.02),
          "button": event["button"],
          "pressed": event["pressed"],
        }
        for event in events
      ),
    )
    self.assertEqual(len(result), len(events))

  def test_square_requires_one_rising_edge_at_one_second(self):
    square = {"time_s": 1.0, "button": "square", "pressed": True}
    cases = [
      [],
      [{**square, "time_s": 0.98}],
      [{**square, "time_s": 1.02}],
      [{"time_s": 1.0, "button": "l1", "pressed": True}],
      [
        square,
        {"time_s": 1.02, "button": "square", "pressed": False},
        {"time_s": 2.0, "button": "square", "pressed": True},
      ],
    ]
    for events in cases:
      with self.subTest(events=events), self.assertRaises(ValueError):
        self.load(events)
    self.assertEqual(self.load([square])[0]["tick"], 50)

  def test_event_grid_types_order_duplicates_and_redundant_levels(self):
    square = {"time_s": 1.0, "button": "square", "pressed": True}
    cases = [
      [{**square, "time_s": True}],
      [{**square, "time_s": float("nan")}],
      [{**square, "time_s": float("inf")}],
      [{**square, "time_s": -1}],
      [{**square, "time_s": 10**1000}],
      [{**square, "time_s": 28}],
      [{**square, "time_s": 1.001}],
      [{**square, "pressed": 1}],
      [{**square, "button": "triangle"}],
      [{**square, "extra": 1}],
      [square, {**square, "pressed": False}],
      [square, {**square, "time_s": 1.02}],
      [square, {"time_s": 0.5, "button": "l1", "pressed": True}],
      [{"time_s": 0.5, "button": "l1", "pressed": False}, square],
    ]
    for events in cases:
      with self.subTest(events=events), self.assertRaises(ValueError):
        self.load(events)
    for version in (True, 1.0, 2):
      with self.subTest(version=version), self.assertRaises(ValueError):
        self.load([square], version)
    for content in ("{", "[]", '{"version":1,"events":[],"extra":1}'):
      self.path.write_text(content)
      with self.subTest(content=content), self.assertRaises(ValueError):
        cli.load_events(self.path)

  def test_parse_records_events_source_and_preserves_levels(self):
    self.load(
      [
        {"time_s": 0.2, "button": "l1", "pressed": True},
        {"time_s": 1.0, "button": "square", "pressed": True},
      ]
    )
    args = [
      "--deploy-repo",
      str(self.path.parent / "deploy"),
      "--mount",
      str(self.path.parent / "mount.json"),
      "--rider",
      str(self.path.parent / "rider.json"),
      "--output",
      str(self.path.parent / "output"),
      "--buttons",
      "events",
      "--events",
      str(self.path),
      "--check",
    ]
    config, check = cli.parse_config(args)
    self.assertTrue(check)
    self.assertEqual(config.events_path, self.path.resolve())
    self.assertEqual(config.events[0], {"tick": 10, "button": "l1", "pressed": True})


@unittest.skipUnless(
  os.environ.get("HANDOFF_TEST_DEPLOY_REPO")
  and os.environ.get("HANDOFF_TEST_SIM_REPO"),
  "real validator integration needs explicit companion/simulator fixture roots",
)
class RealCompanionPreflightTests(unittest.TestCase):
  def setUp(self):
    self.temporary = tempfile.TemporaryDirectory(
      prefix="real handoff roots with spaces "
    )
    self.addCleanup(self.temporary.cleanup)
    self.root = Path(self.temporary.name).resolve()
    self.sim = self.root / "relocated simulator"
    self.deploy = self.root / "relocated companion"
    native_source_fixture(self.sim)
    source_deploy = Path(os.environ["HANDOFF_TEST_DEPLOY_REPO"])
    source_sim = Path(os.environ["HANDOFF_TEST_SIM_REPO"])
    self.contract = cli.load_controller_contract()
    for name, expected in self.contract["files"].items():
      destination = self.deploy / name
      destination.parent.mkdir(parents=True, exist_ok=True)
      shutil.copy2(source_deploy / name, destination)
      self.assertEqual(
        sha(destination),
        expected,
        f"integration fixture differs from pinned snapshot: {name}",
      )
    self.riders = {}
    for label in ("v6", "v13"):
      destination = self.root / f"real rider {label}.json"
      shutil.copy2(
        source_sim / f"skateboard/policies/split_steer_{label}_max0.3_policy.json",
        destination,
      )
      self.riders[label] = destination
    self.validator = cli.load_validator(self.deploy)
    self.mount = self.root / "synthetic full mount.json"
    self.mount_data = synthetic_mount(
      self.validator, self.validator.read_policy(self.riders["v6"])
    )
    self.mount.write_text(json.dumps(self.mount_data, allow_nan=False))
    self.probe_patch = patch.object(
      bridge.Bridge,
      "probe",
      return_value={"compiler_available": True, "fixture": "no build or process"},
    )
    self.probe_patch.start()
    self.addCleanup(self.probe_patch.stop)

  def config(self, rider="v6"):
    return cli.parse_config(
      [
        "--sim-repo",
        str(self.sim),
        "--deploy-repo",
        str(self.deploy),
        "--mount",
        str(self.mount),
        "--rider",
        str(self.riders[rider]),
        "--output",
        str(self.root / "unused output"),
        "--cache-dir",
        str(self.root / "unused cache"),
        "--check",
      ]
    )[0]

  def test_real_validator_accepts_native_synthetic_actor_and_both_exact_riders(self):
    before = snapshot(self.root)
    with (
      patch("subprocess.run", side_effect=AssertionError("no compiler")),
      patch("subprocess.Popen", side_effect=AssertionError("no process")),
      patch.object(
        bridge.Bridge, "build", side_effect=AssertionError("no bridge build")
      ),
    ):
      for rider in self.riders:
        with self.subTest(rider=rider):
          data = cli.preflight(self.config(rider))
          self.assertEqual(data["rider_label"], rider)
          self.assertEqual(data["mount"]["obs_spec"]["frame_order"], "oldest_first")
          self.assertEqual(data["mount"]["in_shape"], [None, 268])
    self.assertEqual(snapshot(self.root), before)

  def test_real_validator_rejects_partial_stages_and_noncanonical_actor(self):
    for stage in ("settle_fixed", "one_foot_fixed", "floor_fixed"):
      self.mount_data["mount_skill"]["stage"] = stage
      self.mount.write_text(json.dumps(self.mount_data))
      with self.subTest(stage=stage), self.assertRaisesRegex(ValueError, "floor_free"):
        cli.preflight(self.config())
    self.mount_data["mount_skill"]["stage"] = "floor_free"
    self.mount_data["obs_spec"]["frame_order"] = "newest_first"
    self.mount.write_text(json.dumps(self.mount_data))
    with self.assertRaisesRegex(ValueError, "oldest_first"):
      cli.preflight(self.config())


if __name__ == "__main__":
  unittest.main()
