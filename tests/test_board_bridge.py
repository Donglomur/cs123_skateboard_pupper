"""Portable bridge host tests; synthetic samples only, no models or physics.

The companion defaults to ~/pupper_gait_deploy and rider policies to this
package's skateboard/policies. Set BOARD_HANDOFF_DEPLOY_REPO or
BOARD_HANDOFF_POLICIES to override those paths. Frozen-C++ comparisons run only
when BOARD_HANDOFF_FROZEN_BRIDGE names an existing, hash-verified oracle; these
tests never rebuild or modify it. BOARD_HANDOFF_VALIDATION_ROOT overrides the
system temporary directory used for generated fixtures and caches.
All fixture copies and caches stay in the validation directory. Source trees
are never used as build destinations.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

sys.dont_write_bytecode = True
PACKAGE = Path(__file__).resolve().parents[1]
BRIDGE_FILE = PACKAGE / "skateboard/tools/board_handoff/bridge.py"
DEPLOY = Path(
  os.environ.get("BOARD_HANDOFF_DEPLOY_REPO", Path.home() / "pupper_gait_deploy")
).expanduser()
FROZEN_FILE = (
  Path(os.environ["BOARD_HANDOFF_FROZEN_BRIDGE"]).expanduser()
  if os.environ.get("BOARD_HANDOFF_FROZEN_BRIDGE")
  else None
)
POLICIES = Path(
  os.environ.get("BOARD_HANDOFF_POLICIES", PACKAGE / "skateboard/policies")
).expanduser()
VALIDATION = Path(
  os.environ.get("BOARD_HANDOFF_VALIDATION_ROOT", tempfile.gettempdir())
).expanduser()
HEADERS = ("mount_board_aware.hpp", "mount_handoff.hpp", "mount_reference.hpp")
HOME = np.asarray([0.26, 0.0, -0.52, -0.26, 0.0, 0.52] * 2, np.float64)
LOWER, UPPER = np.full(12, -2.0, np.float64), np.full(12, 2.0, np.float64)
RIDER_DEFAULT, RIDER_SCALE = HOME + 0.1, np.linspace(0.4, 0.8, 12)
ZERO = np.zeros(12, np.float32)


def load_module(path: Path, name: str) -> Any:
  """Load the dynamically selected portable or frozen bridge API."""
  spec = importlib.util.spec_from_file_location(name, path)
  if spec is None or spec.loader is None:
    raise ImportError(f"cannot load bridge module from {path}")
  module = importlib.util.module_from_spec(spec)
  sys.modules[name] = module
  spec.loader.exec_module(module)
  return module


bridge = load_module(BRIDGE_FILE, "portable_board_bridge_under_test")


def sha256(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree_snapshot(root):
  """Names, modes, mtimes and content: detects writes, including bytecode."""
  root = Path(root)
  if not root.exists():
    return None
  result = {}
  for path in (root, *sorted(root.rglob("*"))):
    stat = path.stat()
    result[str(path.relative_to(root))] = (
      stat.st_mode,
      stat.st_mtime_ns,
      sha256(path) if path.is_file() else None,
    )
  return result


def make_read_only(root):
  for path in sorted(root.rglob("*"), reverse=True):
    path.chmod(0o555 if path.is_dir() else 0o444)
  root.chmod(0o555)


def remove_fixture(root):
  if root.exists():
    for path in (root, *root.rglob("*")):
      if not path.is_symlink():
        path.chmod(0o755 if path.is_dir() else 0o644)
    shutil.rmtree(root)


def sample(now, index=0, **changes):
  value = bridge.BoardAwareInput(
    angular_velocity_body=np.asarray([0.1 + 0.001 * index, -0.2, 0.3], np.float32),
    projected_gravity_body=np.asarray([0.0, 0.0, -1.0], np.float32),
    joint_position_relative_home=np.arange(12, dtype=np.float32) * 0.002
    + np.float32(index * 0.0001),
    joint_velocity=np.arange(12, dtype=np.float32) * 0.03 - np.float32(0.1),
    deck_position_body=np.asarray([0.01 + index * 0.0001, 0.23, 0.1], np.float32),
    deck_rotation_columns=np.asarray([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], np.float32),
    foot_positions_body=np.arange(12, dtype=np.float32) * 0.01,
    support_flags=np.ones(4, np.float32),
    board_stamp_s=now,
    contact_stamp_s=now,
    tilt_rad=0.1,
    angular_speed_rad_s=0.1,
    max_joint_speed_rad_s=0.1,
    max_pose_error_rad=0.1,
    imu_age_s=0.0,
    joy_age_s=0.0,
  )
  return replace(value, **changes)


WORKER = r"""
import importlib.util, json, pathlib, sys
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("portable_worker_bridge", sys.argv[1])
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
owner = module.Bridge(sys.argv[2], cache_dir=sys.argv[3])
if sys.argv[4] == "probe":
    before = "numpy" in sys.modules
    result = owner.probe()
    print(json.dumps({"probe": result, "numpy_imported": before or "numpy" in sys.modules,
                      "cache_exists": pathlib.Path(sys.argv[3]).exists()}))
else:
    result = owner.compose_board_aware_target([.4] * 12, [0.] * 12, [-2.] * 12, [2.] * 12)
    print(json.dumps({"target": result.tolist(), "probe": owner.probe()}))
"""


class PortableBoardBridgeTests(unittest.TestCase):
  # The optional oracle is selected by path and exposes a dynamic ctypes API.
  frozen: Any = None

  @classmethod
  def setUpClass(cls):
    if not (DEPLOY / "src/mount_board_aware.hpp").is_file():
      raise unittest.SkipTest(
        "set BOARD_HANDOFF_DEPLOY_REPO to the board-aware companion"
      )
    VALIDATION.mkdir(parents=True, exist_ok=True)
    cls.root = Path(tempfile.mkdtemp(prefix="portable bridge host ", dir=VALIDATION))
    cls.addClassCleanup(remove_fixture, cls.root)
    cls.temp = cls.root / "compiler temporary files"
    cls.temp.mkdir()
    cls.environment = dict(
      os.environ, TMPDIR=str(cls.temp), PYTHONDONTWRITEBYTECODE="1"
    )
    cls.owner = bridge.Bridge(DEPLOY, cache_dir=cls.root / "shared numeric cache")
    cls.deploy_before = tree_snapshot(DEPLOY / "src")
    cls.frozen = None
    if FROZEN_FILE is not None:
      frozen = load_module(FROZEN_FILE, "frozen_board_bridge_read_only_oracle")
      manifest = json.loads(frozen.BUILD_INFO.read_text())
      if sha256(frozen.LIBRARY) != manifest["library_sha256"]:
        raise AssertionError("frozen oracle library does not match its recorded hash")
      for path, expected in manifest["source_hashes"].items():
        if sha256(path) != expected:
          raise AssertionError(f"frozen oracle source hash changed: {path}")
      # Replace only the in-memory build callback: loading the oracle must
      # never invoke its scratch builder or mutate its manifest/library.
      frozen.build_library = lambda: frozen.LIBRARY
      cls.frozen = frozen
      cls.frozen_before = tree_snapshot(FROZEN_FILE.parent)

  @classmethod
  def tearDownClass(cls):
    if cls.frozen is not None:
      if FROZEN_FILE is None:
        raise AssertionError("frozen oracle exists without its configured path")
      if tree_snapshot(FROZEN_FILE.parent) != cls.frozen_before:
        raise AssertionError("tests modified the frozen bridge tree")
    if tree_snapshot(DEPLOY / "src") != cls.deploy_before:
      raise AssertionError("tests modified the selected companion source tree")

  def fixture(self, name, *, changed_scale=False, read_only=False):
    root = self.root / name
    source = root / "read only package" / "skateboard/tools/board_handoff"
    source.mkdir(parents=True)
    for name in ("bridge.py", "bridge.cpp", "__init__.py"):
      shutil.copy2(BRIDGE_FILE.with_name(name), source / name)
    deploy = root / "selected companion repo" / "src"
    deploy.mkdir(parents=True)
    for name in HEADERS:
      shutil.copy2(DEPLOY / "src" / name, deploy / name)
    if changed_scale:
      header = deploy / "mount_board_aware.hpp"
      text = header.read_text()
      literal = "multiply(.75f, action[j])"
      self.assertEqual(text.count(literal), 1)
      header.write_text(text.replace(literal, "multiply(.5f, action[j])"))
    if read_only:
      make_read_only(root / "read only package")
      make_read_only(deploy.parent)
    return (
      source / "bridge.py",
      deploy.parent,
      root / "external compiled cache with spaces",
    )

  def worker(self, source, deploy, cache, operation="math"):
    completed = subprocess.run(
      [
        sys.executable,
        "-B",
        "-c",
        WORKER,
        str(source),
        str(deploy),
        str(cache),
        operation,
      ],
      env=self.environment,
      capture_output=True,
      text=True,
      timeout=60,
    )
    self.assertEqual(completed.returncode, 0, completed.stderr)
    return json.loads(completed.stdout)

  def cache_artifacts(self, cache):
    libraries = list(cache.rglob("*.dylib")) + list(cache.rglob("*.so"))
    manifests = list(cache.rglob("*.json"))
    self.assertEqual(len(libraries), 1, str(libraries))
    self.assertEqual(len(manifests), 1, str(manifests))
    return libraries[0], manifests[0]

  def assert_float_bits(self, actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    self.assertEqual(actual.dtype, np.float32)
    self.assertEqual(expected.dtype, np.float32)
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))

  def assert_controls_equal(self, actual, expected):
    self.assert_float_bits(actual.mount_history(), expected.mount_history())
    self.assert_float_bits(actual.rider_history(), expected.rider_history())
    left, right = actual.snapshot(), expected.snapshot()
    self.assertEqual(set(left), set(right))
    for key in left:
      with self.subTest(snapshot=key):
        if isinstance(left[key], np.ndarray):
          self.assert_float_bits(left[key], right[key])
        else:
          self.assertEqual(left[key], right[key])

  def pair(self, *, mapping=None, hold_s=0.04, fade_s=0.04):
    if self.frozen is None:
      self.skipTest("set BOARD_HANDOFF_FROZEN_BRIDGE for frozen-C++ parity tests")
    mapping = (
      (HOME, LOWER, UPPER, RIDER_DEFAULT, RIDER_SCALE) if mapping is None else mapping
    )
    actual = self.owner.create_control(*mapping, hold_s=hold_s, fade_s=fade_s)
    expected = self.frozen.BoardAwareControl(*mapping, hold_s=hold_s, fade_s=fade_s)
    self.addCleanup(actual.close)
    self.addCleanup(expected.close)
    held = HOME.astype(np.float32) + np.float32(0.02)
    value = sample(0.0)
    actual.activate(0.0, held, value)
    expected.activate(0.0, held, self.frozen.BoardAwareInput(**vars(value)))
    self.assert_controls_equal(actual, expected)
    return actual, expected

  def paired_tick(self, pair, tick, *, raw=None, value=None, **options):
    now = 0.02 * tick
    value = sample(now, tick) if value is None else value
    actual, expected = pair
    selected = actual.prepare(now, value, **options)
    self.assertEqual(
      selected,
      expected.prepare(now, self.frozen.BoardAwareInput(**vars(value)), **options),
    )
    self.assert_controls_equal(actual, expected)
    raw = ZERO if raw is None else raw
    target, reference_target = actual.complete(raw), expected.complete(raw)
    self.assert_float_bits(target, reference_target)
    self.assert_controls_equal(actual, expected)
    actual.commit_applied()
    expected.commit_applied()
    self.assert_controls_equal(actual, expected)
    return selected, target, actual.snapshot()

  def paired_fault(self, pair, tick, **changes):
    value = sample(tick * 0.02, tick, **changes)
    errors = []
    for owner, measured, error_type in (
      (pair[0], value, bridge.BoardBridgeError),
      (
        pair[1],
        self.frozen.BoardAwareInput(**vars(value)),
        self.frozen.BoardBridgeError,
      ),
    ):
      with self.assertRaises(error_type) as caught:
        owner.prepare(tick * 0.02, measured)
      errors.append(str(caught.exception))
    self.assertEqual(*errors)
    self.assert_controls_equal(*pair)
    state = pair[0].snapshot()
    self.assertEqual(state["policy"], bridge.Policy.FAULT)
    self.assertIsNone(state["pending_target"])

  def test_probe_is_stdlib_only_read_only_and_does_not_create_cache(self):
    source, deploy, cache = self.fixture("probe only", read_only=True)
    before = tree_snapshot(source.parents[3]), tree_snapshot(deploy)
    result = self.worker(source, deploy, cache, "probe")
    self.assertFalse(result["numpy_imported"])
    self.assertFalse(result["cache_exists"])
    self.assertFalse(cache.exists())
    self.assertEqual(before, (tree_snapshot(source.parents[3]), tree_snapshot(deploy)))
    metadata = json.dumps(result["probe"])
    for name in HEADERS:
      self.assertIn(name, metadata)
      self.assertIn(sha256(deploy / "src" / name), metadata)

  def test_read_only_source_build_paths_with_spaces_and_warm_cache_reuse(self):
    source, deploy, cache = self.fixture("read only build", read_only=True)
    before = tree_snapshot(source.parents[3]), tree_snapshot(deploy)
    first = self.worker(source, deploy, cache)
    library, manifest = self.cache_artifacts(cache)
    artifacts = tree_snapshot(cache)
    second = self.worker(source, deploy, cache)
    self.assertEqual(first["target"], second["target"])
    self.assertEqual(
      artifacts, tree_snapshot(cache), "warm build rewrote cache artifacts"
    )
    self.assertEqual(before, (tree_snapshot(source.parents[3]), tree_snapshot(deploy)))
    self.assertIn(sha256(library), manifest.read_text())
    self.assertFalse(any(source.parents[3].rglob("__pycache__")))

  def test_cache_tampering_is_repaired_in_fresh_processes(self):
    source, deploy, cache = self.fixture("tamper repair")
    original = self.worker(source, deploy, cache)["target"]
    library, manifest = self.cache_artifacts(cache)
    for kind in ("library bytes", "invalid manifest", "forged source hash"):
      with self.subTest(tamper=kind):
        if kind == "library bytes":
          library.write_bytes(b"not a loadable shared library\n")
        elif kind == "invalid manifest":
          manifest.write_text("{incomplete JSON\n")
        else:
          text = manifest.read_text()
          original_hash = sha256(deploy / "src/mount_board_aware.hpp")
          self.assertIn(original_hash, text)
          manifest.write_text(text.replace(original_hash, "0" * 64))
        result = self.worker(source, deploy, cache)
        self.assertEqual(result["target"], original)
        self.assertIn(sha256(library), manifest.read_text())
        json.loads(manifest.read_text())

  def test_concurrent_cold_builds_publish_one_valid_cache(self):
    source, deploy, cache = self.fixture("concurrent cold builds", read_only=True)
    before = tree_snapshot(source.parents[3]), tree_snapshot(deploy)
    command = [
      sys.executable,
      "-B",
      "-c",
      WORKER,
      str(source),
      str(deploy),
      str(cache),
      "math",
    ]
    processes = [
      subprocess.Popen(
        command,
        env=self.environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
      )
      for _ in range(3)
    ]
    try:
      outputs = [process.communicate(timeout=60) for process in processes]
    finally:
      for process in processes:
        if process.poll() is None:
          process.kill()
          process.communicate()
    values = []
    for process, (stdout, stderr) in zip(processes, outputs, strict=True):
      self.assertEqual(process.returncode, 0, stderr)
      values.append(json.loads(stdout)["target"])
    self.assertTrue(all(value == values[0] for value in values))
    library, manifest = self.cache_artifacts(cache)
    self.assertIn(sha256(library), manifest.read_text())
    self.assertEqual(before, (tree_snapshot(source.parents[3]), tree_snapshot(deploy)))

  def test_separate_companion_repos_keep_distinct_loaded_libraries(self):
    _, first_repo, cache = self.fixture("isolation first")
    _, second_repo, _ = self.fixture("isolation second", changed_scale=True)
    first = bridge.Bridge(first_repo, cache_dir=cache)
    second = bridge.Bridge(second_repo, cache_dir=cache)
    raw = np.full(12, 0.4, np.float32)
    expected = [
      np.full(12, np.float32(0.75) * np.float32(0.4), np.float32),
      np.full(12, np.float32(0.5) * np.float32(0.4), np.float32),
    ]
    for _ in range(3):
      for owner, target in zip((first, second), expected, strict=True):
        self.assert_float_bits(
          owner.compose_board_aware_target(raw, ZERO, LOWER, UPPER), target
        )
    self.assertNotEqual(first.probe(), second.probe())

  def test_compiler_symlink_keeps_invocation_name_and_build_command(self):
    _, deploy, cache = self.fixture("compiler invocation symlink")
    compiler = shutil.which("c++")
    if compiler is None:
      raise AssertionError("a C++17 compiler is required for host tests")
    selected = self.root / "compiler alias with spaces" / "c++"
    selected.parent.mkdir()
    selected.symlink_to(compiler)
    owner = bridge.Bridge(deploy, cache_dir=cache, compiler=str(selected))
    identity = owner.probe()["identity"]["compiler"]
    self.assertEqual(identity["executable"], str(selected.absolute()))
    self.assertEqual(identity["resolved_executable"], str(selected.resolve()))
    self.assertNotEqual(identity["executable"], identity["resolved_executable"])
    expected = np.full(12, np.float32(0.75) * np.float32(0.4), np.float32)
    self.assert_float_bits(
      owner.compose_board_aware_target(
        np.full(12, 0.4, np.float32), ZERO, LOWER, UPPER
      ),
      expected,
    )
    evidence = owner.probe()
    self.assertTrue(evidence["cache_valid"])
    manifest = json.loads(Path(evidence["manifest_path"]).read_text())
    self.assertEqual(manifest["command"][0], str(selected.absolute()))

  def test_compiler_timeout_kills_child_group_and_publishes_no_artifact(self):
    _, deploy, cache = self.fixture("compiler deadline")
    compiler = cache.parent / "slow compiler"
    started = cache.parent / "compiler children.json"
    compiler.write_text(
      f"#!{sys.executable}\n"
      + "import json, os, pathlib, subprocess, sys, time\n"
      + "child = subprocess.Popen([sys.executable, '-B', '-c', "
      "'import time; time.sleep(60)'])\n"
      + f"pathlib.Path({str(started)!r}).write_text(json.dumps([os.getpid(), child.pid]))\n"
      + "time.sleep(60)\n"
    )
    compiler.chmod(0o755)
    owner = bridge.Bridge(deploy, cache_dir=cache, compiler=str(compiler))
    children = []
    began = time.monotonic()
    try:
      with self.assertRaises(TimeoutError):
        owner.build(timeout_s=0.5)
      self.assertLess(time.monotonic() - began, 3.0)
      self.assertTrue(started.is_file(), "compiler wrapper never started")
      children = json.loads(started.read_text())
      self.assertEqual(len(children), 2)
      for pid in children:
        deadline = time.monotonic() + 2.0
        status = "not observed"
        while time.monotonic() < deadline:
          status = subprocess.run(
            ["ps", "-p", str(pid), "-o", "stat="],
            capture_output=True,
            text=True,
            timeout=2,
          ).stdout.strip()
          if not status or status.startswith("Z"):
            break
          time.sleep(0.02)
        self.assertTrue(
          not status or status.startswith("Z"),
          f"compiler child {pid} remains running after timeout: {status}",
        )
      evidence = owner.probe()
      self.assertFalse(evidence["cache_valid"])
      self.assertFalse(Path(evidence["library_path"]).exists())
      self.assertFalse(Path(evidence["manifest_path"]).exists())
      self.assertFalse(list(cache.glob(".build-*")))
    finally:
      if not children and started.exists():
        children = json.loads(started.read_text())
      if children:
        try:
          os.killpg(children[0], signal.SIGKILL)
        except ProcessLookupError:
          pass

  def test_build_timeout_includes_lock_wait_and_allows_later_build(self):
    _, deploy, cache = self.fixture("lock deadline")
    owner = bridge.Bridge(deploy, cache_dir=cache)
    evidence = owner.probe()
    cache.mkdir(parents=True)
    lock = cache / ("." + evidence["cache_key"] + ".lock")
    ready = cache.parent / "lock held"
    script = (
      "import fcntl, pathlib, sys, time\n"
      "with open(sys.argv[1], 'a+b') as handle:\n"
      "    fcntl.flock(handle, fcntl.LOCK_EX)\n"
      "    pathlib.Path(sys.argv[2]).write_text('ready')\n"
      "    time.sleep(60)\n"
    )
    holder = subprocess.Popen(
      [sys.executable, "-B", "-c", script, str(lock), str(ready)],
      env=self.environment,
      stdout=subprocess.PIPE,
      stderr=subprocess.PIPE,
      text=True,
    )
    try:
      deadline = time.monotonic() + 3.0
      while (
        not ready.exists() and holder.poll() is None and time.monotonic() < deadline
      ):
        time.sleep(0.01)
      self.assertTrue(ready.exists(), "separate lock holder did not acquire cache lock")
      began = time.monotonic()
      with self.assertRaises(TimeoutError):
        owner.build(timeout_s=0.2)
      self.assertLess(time.monotonic() - began, 2.0)
      self.assertFalse(owner.probe()["cache_valid"])
      self.assertFalse(Path(evidence["library_path"]).exists())
      self.assertFalse(Path(evidence["manifest_path"]).exists())
    finally:
      holder.terminate()
      holder.communicate(timeout=3)
    owner.build(timeout_s=30.0)
    self.assertTrue(owner.probe()["cache_valid"])

  def test_explicit_build_prevents_implicit_rebuild_and_rejects_later_tamper(self):
    _, deploy, cache = self.fixture("explicit build boundary")
    owner = bridge.Bridge(deploy, cache_dir=cache)
    for exhausted in (0.0, -1.0, np.nan, np.inf):
      with self.subTest(invalid_budget=exhausted), self.assertRaises(TimeoutError):
        owner.build(timeout_s=exhausted)
    self.assertFalse(cache.exists())
    owner.build(timeout_s=30.0)
    evidence = owner.probe()
    manifest = Path(evidence["manifest_path"])
    original = manifest.read_bytes()
    with mock.patch.object(
      owner, "build", side_effect=AssertionError("implicit build")
    ) as build:
      self.assert_float_bits(
        owner.compose_board_aware_target(ZERO, HOME, LOWER, UPPER),
        HOME.astype(np.float32),
      )
      with owner.create_control(
        HOME, LOWER, UPPER, RIDER_DEFAULT, RIDER_SCALE
      ) as control:
        control.activate(0.0, HOME.astype(np.float32), sample(0.0))
        self.assertEqual(control.prepare(0.0, sample(0.0)), bridge.Policy.HOLD)
        self.assert_float_bits(control.complete(ZERO), HOME.astype(np.float32))
        control.commit_applied()
      manifest.write_text("{}\n")
      with self.assertRaises(bridge.BoardBridgeError):
        owner.compose_board_aware_target(ZERO, HOME, LOWER, UPPER)
      manifest.write_bytes(original)
      # A matching manifest hash cannot authorize replacing an artifact
      # after explicit setup. Replace atomically to preserve loaded pages.
      library = Path(evidence["library_path"])
      original_library = library.read_bytes()
      replacement = library.with_name("replacement" + library.suffix)
      replacement.write_bytes(original_library + b"\nself-consistent cache tamper\n")
      replacement.replace(library)
      altered_manifest = json.loads(original)
      altered_manifest["library_sha256"] = sha256(library)
      manifest.write_text(json.dumps(altered_manifest))
      self.assertTrue(owner.probe()["cache_valid"])
      with self.assertRaises(bridge.BoardBridgeError):
        owner.compose_board_aware_target(ZERO, HOME, LOWER, UPPER)
      replacement.write_bytes(original_library)
      replacement.replace(library)
      manifest.write_bytes(original)
      header = deploy / "src/mount_board_aware.hpp"
      header.write_text(header.read_text() + "\n// Changed after explicit build.\n")
      with self.assertRaises(bridge.BoardBridgeError):
        owner.compose_board_aware_target(ZERO, HOME, LOWER, UPPER)
      build.assert_not_called()

  def test_pure_helpers_are_bitwise_equal_to_frozen_cpp_and_independent_float32(self):
    if self.frozen is None:
      self.skipTest("set BOARD_HANDOFF_FROZEN_BRIDGE for frozen-C++ parity tests")
    raw = np.asarray(
      [7.0, -7.0, 0.1234567, -0.2345678, 0.33333334, -0.22222222] * 2, np.float32
    )
    expected_target = np.clip(
      np.add(
        HOME.astype(np.float32),
        np.multiply(np.float32(0.75), raw, dtype=np.float32),
        dtype=np.float32,
      ),
      LOWER.astype(np.float32),
      UPPER.astype(np.float32),
    )
    target = self.owner.compose_board_aware_target(raw, HOME, LOWER, UPPER)
    self.assert_float_bits(target, expected_target)
    self.assert_float_bits(
      target, self.frozen.compose_board_aware_target(raw, HOME, LOWER, UPPER)
    )
    issued = (0.7 * HOME + 0.3 * target.astype(np.float64)).astype(np.float32)
    previous = self.owner.board_aware_effective_action(issued, HOME)
    expected_previous = np.divide(
      np.subtract(issued, HOME.astype(np.float32), dtype=np.float32),
      np.float32(0.75),
      dtype=np.float32,
    )
    self.assert_float_bits(previous, expected_previous)
    self.assert_float_bits(
      previous, self.frozen.board_aware_effective_action(issued, HOME)
    )
    value = sample(
      0.0,
      19,
      joint_position_relative_home=np.full(12, 150.0, np.float32),
      foot_positions_body=np.full(12, -150.0, np.float32),
      support_flags=np.asarray([1.0, 0.0, 0.0, 1.0], np.float32),
    )
    expected_frame = np.clip(
      np.concatenate(
        (
          np.multiply(value.angular_velocity_body, np.float32(0.25), dtype=np.float32),
          value.projected_gravity_body,
          value.joint_position_relative_home,
          np.multiply(value.joint_velocity, np.float32(0.05), dtype=np.float32),
          previous,
          value.deck_position_body,
          value.deck_rotation_columns,
          value.foot_positions_body,
          value.support_flags,
        )
      ).astype(np.float32),
      -100.0,
      100.0,
    )
    frame = self.owner.make_board_aware_frame(value, previous)
    self.assert_float_bits(frame, expected_frame)
    self.assert_float_bits(
      frame,
      self.frozen.make_board_aware_frame(
        self.frozen.BoardAwareInput(**vars(value)), previous
      ),
    )
    for invalid in (np.nan, np.inf, -np.inf):
      bad = ZERO.copy()
      bad[7] = invalid
      for owner, error in (
        (self.owner, bridge.BoardBridgeError),
        (self.frozen, self.frozen.BoardBridgeError),
      ):
        with self.subTest(invalid=invalid, owner=type(owner).__name__):
          with self.assertRaises(error):
            owner.compose_board_aware_target(bad, HOME, LOWER, UPPER)
          with self.assertRaises(error):
            owner.board_aware_effective_action(bad, HOME)

  def test_default_startup_and_neutral_handoff_match_frozen_each_tick(self):
    pair = self.pair(hold_s=2.0, fade_s=2.0)
    seen = set()
    confirm = False
    for tick in range(310):
      raw = np.asarray([0.03, -0.02, 0.01] * 4, np.float32)
      _, _, state = self.paired_tick(pair, tick, raw=raw, confirm_button=confirm)
      seen.add(state["stage"])
      confirm = state["stage"] == bridge.Stage.READY
    self.assertEqual(pair[0].snapshot()["first_inference_time"], 2.0)
    self.assertTrue(pair[0].snapshot()["commands_armed"])
    self.assertTrue(
      {
        bridge.Stage.MOUNTING,
        bridge.Stage.READY,
        bridge.Stage.BLENDING,
        bridge.Stage.RIDING,
      }.issubset(seen)
    )

  def test_actual_v6_v13_remap_all_shadow_frames_and_continuous_handoff(self):
    if self.frozen is None:
      self.skipTest("set BOARD_HANDOFF_FROZEN_BRIDGE for frozen-C++ parity tests")
    for version in (6, 13):
      with self.subTest(rider=version):
        path = POLICIES / f"split_steer_v{version}_max0.3_policy.json"
        rider = json.loads(path.read_text())
        scale = np.broadcast_to(np.asarray(rider["action_scale"], np.float64), (12,))
        mapping = (
          HOME,
          rider["joint_lower_limits"],
          rider["joint_upper_limits"],
          rider["default_joint_pos"],
          scale,
        )
        pair = self.pair(mapping=mapping)
        confirm, switched = False, False
        for tick in range(110):
          prior = pair[0].snapshot()["applied_target"].copy()
          _, target, state = self.paired_tick(
            pair, tick, raw=np.full(12, 0.15, np.float32), confirm_button=confirm
          )
          confirm = state["stage"] == bridge.Stage.READY
          if state["switched_this_step"]:
            switched = True
            self.assert_float_bits(target, prior)
            history = pair[0].rider_history()
            np.testing.assert_array_equal(history[:, 36:48], 0.0)
            np.testing.assert_array_equal(history[:, 6:9], 0.0)
            self.assertFalse(np.array_equal(history[0], history[-1]))
        self.assertTrue(switched)
        self.assertTrue(pair[0].snapshot()["commands_armed"])

  def test_freshness_nonfinite_and_skipped_clock_faults_match_frozen(self):
    for changes in (
      {"board_stamp_s": -0.100001},
      {"contact_stamp_s": 0.000001},
      {"imu_age_s": 0.100001},
      {"joy_age_s": 0.250001},
      {"requested_commands": [0.0, 0.01, 0.0]},
      {"angular_velocity_body": [np.nan, 0.0, 0.0]},
    ):
      with self.subTest(changes=changes):
        self.paired_fault(self.pair(), 0, **changes)
    pair = self.pair()
    self.paired_tick(pair, 0)
    self.paired_fault(pair, 2)

  def test_support_dwell_fresh_confirmation_and_blend_fault_match_frozen(self):
    pair = self.pair()
    for tick in range(54):
      self.paired_tick(pair, tick, confirm_button=True)
    _, _, state = self.paired_tick(
      pair,
      54,
      value=sample(1.08, 54, support_flags=[1.0, 0.0, 1.0, 1.0]),
      confirm_button=True,
    )
    self.assertEqual(state["stage"], bridge.Stage.MOUNTING)
    for tick in range(55, 107):
      _, _, state = self.paired_tick(pair, tick, confirm_button=True)
    self.assertEqual(state["stage"], bridge.Stage.READY)
    self.paired_tick(pair, 107, confirm_button=False)
    _, _, state = self.paired_tick(pair, 108, confirm_button=True)
    self.assertEqual(state["stage"], bridge.Stage.BLENDING)
    self.paired_fault(pair, 109, support_flags=[1.0, 1.0, 0.0, 1.0])


if __name__ == "__main__":
  unittest.main(verbosity=2)
