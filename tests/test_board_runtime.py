"""Pure runtime/attempt tests; never import or construct the simulator.

Execute tests stub both the bridge builder and the physical loop. AST checks
pin the frozen harness's actual sensor reads and physical goal predicates,
without importing that harness or depending on its scratch filesystem path.
"""

from __future__ import annotations

import ast
import builtins
import hashlib
import importlib
import json
import math
import os
import sys
import tempfile
import unittest
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, patch

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
TOOLS_ROOT = PACKAGE_ROOT / "skateboard/tools"
if str(TOOLS_ROOT) not in sys.path:
  sys.path.insert(0, str(TOOLS_ROOT))
_before_import = set(sys.modules)
runtime = importlib.import_module("board_handoff.runtime")
_added_on_import = set(sys.modules) - _before_import

# Source provenance of the reviewed frozen loop. No dependency on that path or
# executable imports from it is introduced into the portable test suite.
# Historical v1 source: 49bdea11b9e1da802ef19fb00cf3a40ceb48ff51c71cb311b2aa077acf0cc63b
# Historical physical_state AST: 94b5488a17b8666255ea3679b845037901d29af294ca68c20811f86a170f784b
# Corrected v2 changes only the initial failure-buffer read in physical_state.
FROZEN_SOURCE_SHA256 = (
  "d917f77cbe10ff6d3151664ac3d0cf9d06fb6ddf2f0857892010bf11f5cddf3b"
)
FROZEN_FUNCTION_AST_SHA256 = {
  "physical_state": "1634de447ff6965093c48fe2db40fa4260c752f49b77dba09a0c2d630df65d72",
  "guard_inputs": "a98ab77b6c3fcdae7732984da4e932794dbdb4aac1334680e3e9d36b37c49833",
}
PROTOCOL_CONSTANTS = {
  "DT": 0.02,
  "PHYSICS_DT": 0.004,
  "HOME_SETTLE_S": 1.0,
  "HOLD_S": 2.0,
  "FADE_S": 2.0,
  "DEADLINE_S": 15.0,
  "GOAL_DWELL_S": 1.5,
  "RETENTION_S": 10.0,
  "NEUTRAL_S": 0.3,
}


def frozen_ast_digest(node):
  """Ignore locations and Python 3.12's added *empty* generic parameter slot."""
  for child in ast.walk(node):
    if "type_params" in child._fields and getattr(child, "type_params") == []:  # noqa: B009
      cast(Any, child)._fields = tuple(
        field for field in child._fields if field != "type_params"
      )
  text = ast.dump(node, annotate_fields=True, include_attributes=False)
  return hashlib.sha256(text.encode()).hexdigest()


class FrozenProtocolTests(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    module_file = runtime.__file__
    assert module_file is not None
    cls.tree = ast.parse(Path(module_file).read_text())

  def test_runtime_import_does_not_load_physics_or_controller_modules(self):
    forbidden = {
      "numpy",
      "torch",
      "mjlab",
      "mount_audit",
      "mujoco",
      "warp",
      "board_handoff_actor",
      "board_measurements",
      "exact_target_transport",
      "cpp_bridge",
      "board_bridge",
    }
    self.assertFalse({name.split(".")[0] for name in _added_on_import} & forbidden)
    self.assertFalse(
      {
        "board_handoff.bridge",
        "board_handoff.actor",
        "board_handoff.measurements",
        "board_handoff.transport",
        "board_handoff.target_transport",
      }
      & _added_on_import
    )

  def test_physical_metrics_and_predicates_match_frozen_ast(self):
    nodes = [
      node
      for node in ast.walk(self.tree)
      if isinstance(node, ast.FunctionDef) and node.name == "physical_state"
    ]
    self.assertEqual(len(nodes), 1)
    self.assertEqual(
      frozen_ast_digest(nodes[0]), FROZEN_FUNCTION_AST_SHA256["physical_state"]
    )

  def test_guard_sensor_reads_match_frozen_ast(self):
    nodes = [
      node
      for node in ast.walk(self.tree)
      if isinstance(node, ast.FunctionDef) and node.name == "guard_inputs"
    ]
    self.assertEqual(len(nodes), 1)
    self.assertEqual(
      frozen_ast_digest(nodes[0]), FROZEN_FUNCTION_AST_SHA256["guard_inputs"]
    )

  def test_failure_metric_reads_native_buffer_until_post_step_alias_exists(self):
    physical_state = next(
      node
      for node in ast.walk(self.tree)
      if isinstance(node, ast.FunctionDef) and node.name == "physical_state"
    )
    returned = next(
      node.value
      for node in physical_state.body
      if isinstance(node, ast.Return) and isinstance(node.value, ast.Dict)
    )
    expression = next(
      value
      for key, value in zip(returned.keys, returned.values, strict=True)
      if isinstance(key, ast.Constant) and key.value == "failure"
    )
    evaluate = compile(ast.Expression(expression), "<actual failure metric>", "eval")
    for initial, native, alias, expected in (
      (True, False, None, False),
      (True, True, None, True),
      (False, True, False, False),
      (False, False, True, True),
    ):
      with self.subTest(initial=initial, native=native, alias=alias):
        compute = Mock(
          side_effect=AssertionError("metric must not compute terminations")
        )
        reset = Mock(
          side_effect=AssertionError("metric must not reset the environment")
        )
        raw = SimpleNamespace(
          termination_manager=SimpleNamespace(terminated=[native], compute=compute),
          reset=reset,
        )
        if not initial:
          raw.reset_terminated = [alias]
        self.assertIs(eval(evaluate, {}, {"raw": raw}), expected)
        compute.assert_not_called()
        reset.assert_not_called()

  def test_protocol_numeric_constants_match_frozen_literals(self):
    found = {}
    for node in self.tree.body:
      if not isinstance(node, ast.Assign) or len(node.targets) != 1:
        continue
      target = node.targets[0]
      names = (
        [target.id]
        if isinstance(target, ast.Name)
        else [cast(ast.Name, item).id for item in target.elts]
        if isinstance(target, ast.Tuple)
        and all(isinstance(item, ast.Name) for item in target.elts)
        else []
      )
      if not set(names) & PROTOCOL_CONSTANTS.keys():
        continue
      literal = ast.literal_eval(node.value)
      values = (literal,) if isinstance(target, ast.Name) else literal
      for name, value in zip(names, values, strict=True):
        if name in PROTOCOL_CONSTANTS:
          self.assertNotIn(name, found, f"duplicate protocol assignment: {name}")
          self.assertIs(type(value), float)
          found[name] = value
    self.assertEqual(found, PROTOCOL_CONSTANTS)
    self.assertEqual(
      {name: getattr(runtime, name) for name in PROTOCOL_CONSTANTS}, PROTOCOL_CONSTANTS
    )

  def test_early_riding_retains_original_audit_plus_one_plant_step(self):
    for riding_at in (0.0, 1.0, 4.0, 4.98, 5.0):
      with self.subTest(riding_at=riding_at):
        self.assertAlmostEqual(
          runtime.rider_observation_horizon(riding_at), 15.02, places=12
        )

  def test_late_riding_retains_ten_seconds_plus_one_plant_step(self):
    for riding_at, expected in ((5.02, 15.04), (10.0, 20.02), (14.98, 25.0)):
      with self.subTest(riding_at=riding_at):
        self.assertAlmostEqual(
          runtime.rider_observation_horizon(riding_at), expected, places=12
        )
    self.assertEqual(runtime.DEADLINE_S, 15.0)


class BudgetTests(unittest.TestCase):
  def setUp(self):
    self.now = 100.0
    self.budget = runtime.Budget(
      {"max_control_steps": 2, "max_physics_steps": 3, "max_wall_seconds": 5.0},
      clock=lambda: self.now,
    )

  def test_control_attempt_limit_is_exact(self):
    self.budget.control()
    self.budget.control()
    with self.assertRaisesRegex(RuntimeError, "control-step"):
      self.budget.control()
    self.assertEqual(self.budget.control_steps, 2)
    self.assertEqual(self.budget.physics_steps, 0)

  def test_physics_attempt_limit_is_exact(self):
    for _ in range(3):
      self.budget.physics()
    with self.assertRaisesRegex(RuntimeError, "physics-step"):
      self.budget.physics()
    self.assertEqual(self.budget.physics_steps, 3)

  def test_wall_budget_checked_before_every_counter_increment(self):
    self.budget.control()
    self.budget.physics()
    self.now = 105.0
    for call in (self.budget.check, self.budget.control, self.budget.physics):
      with self.subTest(call=call.__name__):
        with self.assertRaises(TimeoutError):
          call()
    self.assertEqual(self.budget.control_steps, 1)
    self.assertEqual(self.budget.physics_steps, 1)

  def test_signal_interrupt_blocks_each_step(self):
    self.budget.interrupted = "signal 2"
    for call in (self.budget.check, self.budget.control, self.budget.physics):
      with self.subTest(call=call.__name__):
        with self.assertRaisesRegex(InterruptedError, "signal 2"):
          call()
    self.assertEqual(self.budget.control_steps, 0)
    self.assertEqual(self.budget.physics_steps, 0)

  def test_sentinel_interrupt_blocks_physics(self):
    with tempfile.TemporaryDirectory(prefix="portable-handoff-stop-test-") as directory:
      sentinel = Path(directory) / "STOP"
      self.budget.interrupt_file = sentinel
      self.budget.physics()
      sentinel.touch()
      with self.assertRaisesRegex(InterruptedError, "sentinel"):
        self.budget.physics()
    self.assertEqual(self.budget.physics_steps, 1)

  def test_remaining_wall_time_is_forwardable_and_expires(self):
    self.assertEqual(self.budget.remaining(), 5.0)
    self.now = 101.25
    remaining = self.budget.remaining()
    self.assertTrue(math.isfinite(remaining))
    self.assertEqual(remaining, 3.75)
    self.assertEqual(self.budget.control_steps, 0)
    self.assertEqual(self.budget.physics_steps, 0)
    self.now = 105.0
    with self.assertRaises(TimeoutError):
      self.budget.remaining()

  def test_remaining_wall_time_honors_interrupt(self):
    self.budget.interrupted = "fixture setup interruption"
    with self.assertRaisesRegex(InterruptedError, "fixture setup interruption"):
      self.budget.remaining()


class ButtonEventTests(unittest.TestCase):
  def test_held_l1_has_only_one_rising_edge(self):
    buttons = runtime.ButtonEvents(
      (
        {"tick": 2, "button": "l1", "pressed": True},
        {"tick": 5, "button": "l1", "pressed": True},
        {"tick": 8, "button": "l1", "pressed": False},
        {"tick": 9, "button": "l1", "pressed": True},
      )
    )
    self.assertFalse(buttons.advance(0)["l1"])
    first = buttons.advance(2)
    self.assertTrue(first["l1"])
    self.assertEqual(first["rises"], ["l1"])
    self.assertEqual(buttons.advance(2)["changes"], [])
    self.assertEqual(buttons.advance(3)["rises"], [])
    repeated = buttons.advance(5)
    self.assertTrue(repeated["l1"])
    self.assertEqual(repeated["rises"], [])
    self.assertFalse(buttons.advance(8)["l1"])
    self.assertEqual(buttons.advance(9)["rises"], ["l1"])

  def test_square_and_l1_on_same_tick_are_independent(self):
    events = (
      {"tick": 3, "button": "square", "pressed": True},
      {"tick": 3, "button": "l1", "pressed": True},
      {"tick": 4, "button": "square", "pressed": False},
    )
    buttons = runtime.ButtonEvents(events)
    observed = buttons.advance(3)
    self.assertTrue(observed["square"])
    self.assertTrue(observed["l1"])
    self.assertEqual(observed["rises"], ["square", "l1"])
    self.assertEqual(observed["changes"], list(events[:2]))
    self.assertFalse(buttons.advance(4)["square"])
    self.assertTrue(buttons.advance(4)["l1"])

  def test_estop_level_is_held_until_explicit_release(self):
    buttons = runtime.ButtonEvents(
      (
        {"tick": 0, "button": "estop", "pressed": True},
        {"tick": 5, "button": "estop", "pressed": False},
      )
    )
    first = buttons.advance(0)
    self.assertTrue(first["estop"])
    self.assertEqual(first["rises"], ["estop"])
    held = buttons.advance(4)
    self.assertTrue(held["estop"])
    self.assertEqual(held["rises"], [])
    released = buttons.advance(5)
    self.assertFalse(released["estop"])
    self.assertEqual(released["rises"], [])

  def test_event_stream_copies_input_and_returned_changes(self):
    event = {"tick": 1, "button": "square", "pressed": True}
    buttons = runtime.ButtonEvents((event,))
    event["pressed"] = False
    observed = buttons.advance(1)
    self.assertTrue(observed["square"])
    observed["changes"][0]["pressed"] = False
    self.assertTrue(buttons.events[0]["pressed"])
    self.assertTrue(buttons.advance(2)["square"])

  def test_invalid_events_are_rejected(self):
    invalid = (
      ({"tick": -1, "button": "square", "pressed": True},),
      ({"tick": 1.0, "button": "square", "pressed": True},),
      ({"tick": True, "button": "square", "pressed": True},),
      ({"tick": 1, "button": "triangle", "pressed": True},),
      ({"tick": 1, "button": "square", "pressed": 1},),
      ({"tick": 1, "button": "square", "pressed": None},),
      ({"tick": 1, "button": "square"},),
      (
        {"tick": 2, "button": "square", "pressed": True},
        {"tick": 1, "button": "l1", "pressed": True},
      ),
      (
        {"tick": 2, "button": "square", "pressed": True},
        {"tick": 2, "button": "square", "pressed": False},
      ),
    )
    for events in invalid:
      with self.subTest(events=events), self.assertRaises(ValueError):
        runtime.ButtonEvents(events)

  def test_clock_rejects_backwards_or_noninteger_ticks(self):
    buttons = runtime.ButtonEvents(())
    buttons.advance(4)
    for tick in (3, -1, 4.0, True):
      with self.subTest(tick=tick), self.assertRaises(ValueError):
        buttons.advance(tick)


class AttemptTests(unittest.TestCase):
  def setUp(self):
    temp = tempfile.TemporaryDirectory(prefix="portable-handoff-attempt-test-")
    self.addCleanup(temp.cleanup)
    self.root = Path(temp.name)
    self.source = self.root / "source.py"
    self.source.write_text("# inert registered source fixture\n")
    self.config = SimpleNamespace(
      sim_repo=self.root / "sim",
      deploy_repo=self.root / "deploy",
      mount_path=self.root / "mount.json",
      rider_path=self.root / "rider.json",
      output_dir=self.root / "attempt",
      cache_dir=self.root / "cache",
      compiler="compiler-must-never-run",
      seed=10,
      button_mode="auto",
      startup_profile="standard_2s_v1",
      prepared_walking_entry=False,
      mount_fade_s=2.0,
      rider_control_profile="nominal_neutral",
      board_relative_yaw_hold=False,
      events=(),
      events_path=None,
      max_wall_seconds=300.0,
      max_control_steps=1400,
      max_physics_steps=7000,
    )
    self.data = {
      "mount": {},
      "rider": {},
      "rider_label": "v6",
      "tracked": {self.source: runtime.sha(self.source)},
      "bridge_probe": {},
      "manifest": {
        "protocol": runtime.PROTOCOL,
        "source_hashes": {str(self.source): runtime.sha(self.source)},
        "scope": "pure fixture, no physical qualification",
      },
    }
    self.fake_bridge = object()

  def mocks(self, trial=None, build=None):
    stack = ExitStack()
    self.build_mock = stack.enter_context(
      patch.object(
        runtime, "_build_bridge", side_effect=build, return_value=self.fake_bridge
      )
    )
    self.trial_mock = stack.enter_context(
      patch.object(runtime, "run_trial", side_effect=trial or self.success)
    )
    return stack

  @staticmethod
  def success(config, data, budget, report, bridge, buttons):
    report.update(status="completed", passed=True)

  def report(self):
    return json.loads((self.config.output_dir / "report.json").read_text())

  def test_feedback_profile_is_reported_as_its_own_protocol(self):
    self.config.rider_control_profile = "board_relative_yaw_hold_v1"
    self.config.board_relative_yaw_hold = True
    self.data["manifest"].update(
      protocol="board_aware_cpp_board_relative_yaw_hold_v1",
      scope="neutral operator input with explicit yaw feedback; separate qualification",
      yaw_hold={"enabled": True, "filter_tau_s": 0.1},
    )
    with self.mocks():
      self.assertEqual(runtime.execute(self.config, self.data), 0)
    report = self.report()
    self.assertEqual(report["protocol"], self.data["manifest"]["protocol"])
    self.assertEqual(report["rider_control_profile"], self.config.rider_control_profile)
    self.assertTrue(report["board_relative_yaw_hold"])
    self.assertEqual(report["scope"], self.data["manifest"]["scope"])
    self.assertEqual(report["yaw_hold"], self.data["manifest"]["yaw_hold"])

  def test_existing_output_directory_is_refused_without_writes(self):
    self.config.output_dir.mkdir()
    original = self.config.output_dir / "original.txt"
    original.write_text("keep this\n")
    with self.mocks():
      with self.assertRaises(FileExistsError):
        runtime.execute(self.config, self.data)
      self.build_mock.assert_not_called()
      self.trial_mock.assert_not_called()
    self.assertEqual(list(self.config.output_dir.iterdir()), [original])
    self.assertEqual(original.read_text(), "keep this\n")

  def test_manifest_and_attempt_exist_before_any_build_or_runtime(self):
    calls = []

    def build(config, report, budget):
      calls.append("build")
      self.assertGreater(budget.remaining(), 0.0)
      attempt = json.loads((config.output_dir / "attempt.json").read_text())
      manifest = json.loads((config.output_dir / "manifest.json").read_text())
      self.assertTrue(attempt["attempt_consumed"])
      self.assertTrue(attempt["no_automatic_retry"])
      self.assertEqual(manifest, self.data["manifest"])
      self.assertEqual(
        attempt["manifest_sha256"], runtime.sha(config.output_dir / "manifest.json")
      )
      return self.fake_bridge

    def trial(config, data, budget, report, bridge, buttons):
      calls.append("trial")
      self.assertIs(bridge, self.fake_bridge)
      self.assertEqual(budget.control_steps, 0)
      self.assertEqual(budget.physics_steps, 0)
      self.success(config, data, budget, report, bridge, buttons)

    with self.mocks(trial, build):
      self.assertEqual(runtime.execute(self.config, self.data), 0)
    self.assertEqual(calls, ["build", "trial"])
    report = self.report()
    self.assertTrue(report["passed"])
    self.assertTrue(report["source_hashes_unchanged"])
    self.assertEqual(
      report["manifest_sha256"], runtime.sha(self.config.output_dir / "manifest.json")
    )
    self.assertEqual(report["physics_steps_attempted"], 0)

  def test_source_changed_after_preflight_consumes_attempt_before_build(self):
    self.source.write_text("# changed after preflight\n")
    with self.mocks():
      self.assertEqual(runtime.execute(self.config, self.data), 1)
      self.build_mock.assert_not_called()
      self.trial_mock.assert_not_called()
    report = self.report()
    self.assertEqual(report["status"], "setup_failed")
    self.assertIn("source changed since preflight", report["error"])
    self.assertFalse(report["source_hashes_unchanged"])
    self.assertTrue(report["attempt_consumed"])
    self.assertTrue((self.config.output_dir / "manifest.json").exists())

  def test_missing_source_consumes_attempt_and_preserves_failure_report(self):
    self.source.unlink()
    with self.mocks():
      self.assertEqual(runtime.execute(self.config, self.data), 1)
      self.build_mock.assert_not_called()
      self.trial_mock.assert_not_called()
    report = self.report()
    self.assertEqual(report["status"], "setup_failed")
    self.assertFalse(report["passed"])
    self.assertFalse(report["source_hashes_unchanged"])
    self.assertIn("FileNotFoundError", report["error"])

  def test_build_failure_consumes_attempt_and_cannot_retry(self):
    with self.mocks(build=RuntimeError("fixture build failure")):
      self.assertEqual(runtime.execute(self.config, self.data), 1)
      self.build_mock.assert_called_once()
      self.trial_mock.assert_not_called()
    report = self.report()
    self.assertEqual(report["status"], "setup_failed")
    self.assertIn("fixture build failure", report["error"])
    self.assertTrue(report["attempt_consumed"])
    self.assertEqual(report["physics_steps_attempted"], 0)
    old_report = (self.config.output_dir / "report.json").read_bytes()
    with self.mocks():
      with self.assertRaises(FileExistsError):
        runtime.execute(self.config, self.data)
      self.build_mock.assert_not_called()
      self.trial_mock.assert_not_called()
    self.assertEqual((self.config.output_dir / "report.json").read_bytes(), old_report)

  def test_runtime_failure_records_attempted_counters(self):
    def fail(config, data, budget, report, bridge, buttons):
      report["status"] = "running"
      budget.control()
      budget.physics()
      raise RuntimeError("fixture runtime failure")

    with self.mocks(trial=fail):
      self.assertEqual(runtime.execute(self.config, self.data), 1)
    report = self.report()
    self.assertEqual(report["status"], "failed")
    self.assertEqual(report["control_steps_attempted"], 1)
    self.assertEqual(report["physics_steps_attempted"], 1)
    self.assertIn("fixture runtime failure", report["error"])
    self.assertFalse(report["passed"])

  def test_runtime_interrupt_preserves_failure_report(self):
    def interrupt(config, data, budget, report, bridge, buttons):
      report["status"] = "running"
      raise InterruptedError("fixture interrupt")

    with self.mocks(trial=interrupt):
      self.assertEqual(runtime.execute(self.config, self.data), 1)
    self.assertEqual(self.report()["status"], "interrupted")
    self.assertFalse(self.report()["passed"])

  def test_postrun_source_change_fails_pass_gate(self):
    def change(config, data, budget, report, bridge, buttons):
      self.source.write_text("# changed during run\n")
      self.success(config, data, budget, report, bridge, buttons)

    with self.mocks(trial=change):
      self.assertEqual(runtime.execute(self.config, self.data), 1)
    self.assertFalse(self.report()["source_hashes_unchanged"])
    self.assertFalse(self.report()["passed"])

  def test_postrun_manifest_change_fails_pass_gate(self):
    def change(config, data, budget, report, bridge, buttons):
      (config.output_dir / "manifest.json").write_text("{}\n")
      self.success(config, data, budget, report, bridge, buttons)

    with self.mocks(trial=change):
      self.assertEqual(runtime.execute(self.config, self.data), 1)
    self.assertFalse(self.report()["source_hashes_unchanged"])
    self.assertFalse(self.report()["passed"])

  def test_postrun_manifest_removal_fails_pass_gate(self):
    def remove(config, data, budget, report, bridge, buttons):
      (config.output_dir / "manifest.json").unlink()
      self.success(config, data, budget, report, bridge, buttons)

    with self.mocks(trial=remove):
      self.assertEqual(runtime.execute(self.config, self.data), 1)
    self.assertFalse(self.report()["source_hashes_unchanged"])
    self.assertFalse(self.report()["passed"])

  def test_invalid_event_stream_consumes_attempt_without_build(self):
    self.config.button_mode = "events"
    self.config.events = ({"tick": 1, "button": "triangle", "pressed": True},)
    with self.mocks():
      self.assertEqual(runtime.execute(self.config, self.data), 1)
      self.build_mock.assert_not_called()
      self.trial_mock.assert_not_called()
    self.assertEqual(self.report()["status"], "setup_failed")
    self.assertFalse(self.report()["passed"])

  def test_auto_mode_generates_only_default_square_events(self):
    def inspect(config, data, budget, report, bridge, buttons):
      self.assertFalse(buttons.advance(49)["square"])
      rising = buttons.advance(50)
      self.assertTrue(rising["square"])
      self.assertFalse(rising["l1"])
      self.assertEqual(rising["rises"], ["square"])
      self.assertFalse(buttons.advance(51)["square"])
      self.assertFalse(buttons.advance(700)["l1"])
      self.success(config, data, budget, report, bridge, buttons)

    with self.mocks(trial=inspect):
      self.assertEqual(runtime.execute(self.config, self.data), 0)

  def test_events_mode_preserves_explicit_square_and_l1_stream(self):
    self.config.button_mode = "events"
    self.config.events = (
      {"tick": 80, "button": "square", "pressed": True},
      {"tick": 100, "button": "l1", "pressed": True},
    )

    def inspect(config, data, budget, report, bridge, buttons):
      self.assertFalse(buttons.advance(50)["square"])
      self.assertEqual(buttons.advance(80)["rises"], ["square"])
      self.assertEqual(buttons.advance(100)["rises"], ["l1"])
      self.success(config, data, budget, report, bridge, buttons)

    with self.mocks(trial=inspect):
      self.assertEqual(runtime.execute(self.config, self.data), 0)


class BridgeSetupTests(unittest.TestCase):
  """Fake the entire bridge module, including its constructor/build/probe."""

  def setUp(self):
    temporary = tempfile.TemporaryDirectory(prefix="portable-handoff-fake-bridge-")
    self.addCleanup(temporary.cleanup)
    self.root = Path(temporary.name)
    self.library = self.root / "inert-library.fixture"
    self.library.write_bytes(b"inert bytes; never load as a library")
    self.manifest = self.root / "build-manifest.json"
    self.manifest.write_text('{"fixture": true}\n')
    self.probe = {
      "cache_valid": True,
      "library_sha256": runtime.sha(self.library),
      "library_path": str(self.library),
      "manifest_path": str(self.manifest),
    }
    self.bridge = SimpleNamespace(build=Mock(), probe=Mock(return_value=self.probe))
    self.module = cast(Any, ModuleType("board_handoff.bridge"))
    self.module.Bridge = Mock(return_value=self.bridge)
    self.config = SimpleNamespace(
      deploy_repo=self.root / "deploy",
      cache_dir=self.root / "cache",
      compiler="must-never-run",
    )
    self.now = 100.0
    self.budget = runtime.Budget(
      {"max_control_steps": 2, "max_physics_steps": 3, "max_wall_seconds": 10.0},
      clock=lambda: self.now,
    )
    self.report: dict[str, Any] = {"source_hashes": {}}
    self.original_handlers = {
      runtime.signal.SIGINT: object(),
      runtime.signal.SIGTERM: object(),
    }
    self.handlers = self.original_handlers.copy()

  def fake_signal(self, signum, handler):
    previous = self.handlers[signum]
    self.handlers[signum] = handler
    return previous

  def fake_module_and_signals(self):
    stack = ExitStack()
    stack.enter_context(patch.dict(sys.modules, {"board_handoff.bridge": self.module}))
    stack.enter_context(
      patch.object(runtime.signal, "signal", side_effect=self.fake_signal)
    )
    return stack

  def test_build_receives_remaining_timeout_and_records_probe_hashes(self):
    self.now = 102.5
    with self.fake_module_and_signals():
      returned = runtime._build_bridge(self.config, self.report, self.budget)
    self.assertIs(returned, self.bridge)
    self.module.Bridge.assert_called_once_with(
      self.config.deploy_repo, self.config.cache_dir, compiler=self.config.compiler
    )
    self.bridge.build.assert_called_once_with(timeout_s=7.5)
    self.bridge.probe.assert_called_once_with()
    self.assertEqual(self.report["bridge_build"], self.probe)
    self.assertEqual(
      self.report["source_hashes"],
      {
        self.library: runtime.sha(self.library),
        self.manifest: runtime.sha(self.manifest),
      },
    )
    self.assertEqual(self.handlers, self.original_handlers)

  def test_build_sigint_handler_latches_interrupt_raises_and_restores_handlers(self):
    def interrupted_build(*, timeout_s):
      self.assertEqual(timeout_s, 10.0)
      handler = self.handlers[runtime.signal.SIGINT]
      assert callable(handler)
      cast(Callable[[int, Any], None], handler)(runtime.signal.SIGINT, None)

    self.bridge.build.side_effect = interrupted_build
    with self.fake_module_and_signals():
      with self.assertRaisesRegex(InterruptedError, "during bridge build"):
        runtime._build_bridge(self.config, self.report, self.budget)
    self.assertEqual(
      self.budget.interrupted, f"signal {runtime.signal.SIGINT} during bridge build"
    )
    self.assertEqual(self.handlers, self.original_handlers)
    self.bridge.probe.assert_not_called()
    self.assertEqual(self.budget.physics_steps, 0)

  def test_conflicting_tracked_artifact_digest_is_rejected_without_overwrite(self):
    for path in (self.library, self.manifest):
      with self.subTest(path=path.name):
        report = {"source_hashes": {path: "0" * 64}}
        with self.fake_module_and_signals():
          with self.assertRaisesRegex(ValueError, "collides"):
            runtime._build_bridge(self.config, report, self.budget)
        self.assertEqual(report["source_hashes"][path], "0" * 64)
        self.assertEqual(self.handlers, self.original_handlers)

  def test_expired_budget_prevents_fake_build_and_restores_handlers(self):
    self.now = 110.0
    with self.fake_module_and_signals():
      with self.assertRaises(TimeoutError):
        runtime._build_bridge(self.config, self.report, self.budget)
    self.bridge.build.assert_not_called()
    self.bridge.probe.assert_not_called()
    self.assertEqual(self.handlers, self.original_handlers)


class RuntimeSourceGuardTests(unittest.TestCase):
  def test_cpu_route_is_set_before_first_numpy_import(self):
    class ImportBoundary(RuntimeError):
      pass

    with tempfile.TemporaryDirectory(
      prefix="portable-handoff-cpu-route-test-"
    ) as directory:
      root = Path(directory)
      config = SimpleNamespace(sim_repo=root / "sim", deploy_repo=root / "deploy")
      budget = runtime.Budget(
        {"max_control_steps": 1, "max_physics_steps": 1, "max_wall_seconds": 5.0}
      )
      before_path, before_cpu = sys.path.copy(), os.environ.get("FORCE_CPU")
      before_modules = set(sys.modules)
      real_import = builtins.__import__
      runtime_imports = []
      forbidden = {"numpy", "torch", "mjlab", "mount_audit", "mujoco", "warp"}

      def stop_at_runtime_import(name, *args, **kwargs):
        if name.split(".")[0] in forbidden:
          runtime_imports.append(name)
          self.assertEqual(name, "numpy", "unexpected first runtime import")
          self.assertEqual(os.environ.get("FORCE_CPU"), "1")
          raise ImportBoundary("stopped before loading NumPy")
        return real_import(name, *args, **kwargs)

      try:
        with patch.dict(os.environ, {"FORCE_CPU": "0"}), patch.dict(sys.modules):
          # Keep this test independent of another test's imported
          # simulator; this path must reach its first lazy import.
          for name in tuple(sys.modules):
            if name == "mjlab" or name.startswith("mjlab."):
              sys.modules.pop(name)
          with patch.object(builtins, "__import__", side_effect=stop_at_runtime_import):
            with self.assertRaisesRegex(ImportBoundary, "before loading NumPy"):
              runtime.run_trial(config, {}, budget, {}, object(), object())
      finally:
        sys.path[:] = before_path

      self.assertEqual(runtime_imports, ["numpy"])
      self.assertEqual(sys.path, before_path)
      self.assertEqual(os.environ.get("FORCE_CPU"), before_cpu)
      self.assertFalse(
        {name.split(".")[0] for name in set(sys.modules) - before_modules} & forbidden
      )
      self.assertEqual(budget.control_steps, 0)
      self.assertEqual(budget.physics_steps, 0)

  def test_wrong_preloaded_mjlab_is_rejected_before_lazy_runtime_imports(self):
    with tempfile.TemporaryDirectory(
      prefix="portable-handoff-preload-test-"
    ) as directory:
      root = Path(directory)
      config = SimpleNamespace(
        sim_repo=root / "expected-sim", deploy_repo=root / "deploy"
      )
      fake_mjlab = ModuleType("mjlab")
      fake_mjlab.__file__ = str(root / "wrong-sim/src/mjlab/__init__.py")
      budget = runtime.Budget(
        {"max_control_steps": 1, "max_physics_steps": 1, "max_wall_seconds": 5.0}
      )
      before_path, before_cpu = sys.path.copy(), os.environ.get("FORCE_CPU")
      real_import = builtins.__import__
      forbidden = {"numpy", "torch", "mjlab", "mount_audit", "mujoco", "warp"}
      forbidden_calls = []

      def guard_import(name, *args, **kwargs):
        if name.split(".")[0] in forbidden:
          forbidden_calls.append(name)
          raise AssertionError(f"unexpected runtime import: {name}")
        return real_import(name, *args, **kwargs)

      with (
        patch.dict(sys.modules, {"mjlab": fake_mjlab}),
        patch.object(builtins, "__import__", side_effect=guard_import),
        patch.object(
          runtime, "_build_bridge", side_effect=AssertionError("build forbidden")
        ) as build,
      ):
        with self.assertRaisesRegex(
          ValueError, "preloaded mjlab comes from another simulator tree"
        ):
          runtime.run_trial(config, {}, budget, {}, object(), object())
        build.assert_not_called()
      self.assertEqual(forbidden_calls, [])
      self.assertEqual(sys.path, before_path)
      self.assertEqual(os.environ.get("FORCE_CPU"), before_cpu)
      self.assertEqual(budget.control_steps, 0)
      self.assertEqual(budget.physics_steps, 0)


if __name__ == "__main__":
  unittest.main()
