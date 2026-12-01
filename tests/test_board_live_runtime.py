"""Pure live-mode orchestration checks; no native imports, windows or physics.

These tests exercise actual CLI/preflight and selected runtime AST fragments
with inert inputs. Device tracking and display internals have separate tests.
"""

from __future__ import annotations

import ast
import builtins
import hashlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "skateboard/tools"))

from board_handoff import bridge, cli, runtime  # noqa: E402
from board_handoff.live_session import LiveSession  # noqa: E402
from board_handoff.settings import RunConfig  # noqa: E402


def sha(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ast_digest(node):
  for child in ast.walk(node):
    if "type_params" in child._fields and getattr(child, "type_params") == []:  # noqa: B009
      cast(Any, child)._fields = tuple(
        field for field in child._fields if field != "type_params"
      )
  return hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()


def runtime_function(name):
  assert runtime.__file__ is not None
  nodes = [
    node
    for node in ast.walk(ast.parse(Path(runtime.__file__).read_text()))
    if isinstance(node, ast.FunctionDef) and node.name == name
  ]
  if len(nodes) != 1:
    raise AssertionError(f"expected exactly one actual runtime function: {name}")
  return nodes[0]


class LiveCliTests(unittest.TestCase):
  def setUp(self):
    self.temporary = tempfile.TemporaryDirectory(prefix="board live host ")
    self.addCleanup(self.temporary.cleanup)
    self.root = Path(self.temporary.name)
    self.sim, self.deploy = self.root / "sim", self.root / "deploy"
    for relative in (
      "src/mjlab/tasks/pupper_skate/mdp/mount_board_aware.py",
      "skateboard/tools/mount_audit.py",
      "pyproject.toml",
      "uv.lock",
    ):
      path = self.sim / relative
      path.parent.mkdir(parents=True, exist_ok=True)
      path.write_text("# inert source fixture\n")
    (self.deploy / "src").mkdir(parents=True)
    validator = self.deploy / "mount_policy_validation.py"
    validator.write_text(
      "def validate_mount_pair(mount, rider, names):\n    return None\n"
    )
    header = self.deploy / "src/mount_board_aware.hpp"
    header.write_text("// inert header, never compiled\n")
    self.mount, self.rider = self.root / "mount.json", self.root / "rider.json"
    self.mount.write_text(
      json.dumps({"contract_version": 4, "board_aware_mount": {"joint_names": []}})
    )
    self.rider.write_text(json.dumps({"fixture": "v6"}))
    self.contract = {
      "files": {
        "mount_policy_validation.py": sha(validator),
        "src/mount_board_aware.hpp": sha(header),
      },
      "rider_sha256": {"v6": sha(self.rider)},
      "controller": "inert host fixture",
    }
    self.output, self.cache = self.root / "new output", self.root / "new cache"
    self.args = [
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
    self.events = self.root / "events.json"
    self.events.write_text(
      json.dumps(
        {
          "version": 1,
          "events": [
            {"time_s": 1.0, "button": "square", "pressed": True},
            {"time_s": 1.02, "button": "square", "pressed": False},
          ],
        }
      )
    )

  def test_live_requires_explicit_device_and_gamepad_selection(self):
    for extra, expected in (
      (["--buttons", "live", "--device", "keyboard"], ("keyboard", None)),
      (
        ["--buttons", "live", "--device", "gamepad", "--gamepad-id", "0"],
        ("gamepad", 0),
      ),
      (
        ["--buttons", "live", "--device", "gamepad", "--gamepad-id", "15"],
        ("gamepad", 15),
      ),
    ):
      with self.subTest(extra=extra):
        config, checking = cli.parse_config([*self.args, *extra])
        self.assertFalse(checking)
        self.assertEqual(config.button_mode, "live")
        self.assertEqual((config.live_device, config.gamepad_id), expected)
        self.assertFalse(config.record_replay)
        self.assertEqual(config.events, ())
    for extra in (
      ["--buttons", "live"],
      ["--buttons", "live", "--device", "gamepad"],
      ["--buttons", "live", "--device", "keyboard", "--gamepad-id", "0"],
      ["--buttons", "live", "--device", "gamepad", "--gamepad-id", "-1"],
      ["--buttons", "live", "--device", "gamepad", "--gamepad-id", "16"],
      ["--buttons", "auto", "--device", "keyboard"],
      ["--check", "--device", "keyboard"],
      ["--buttons", "auto", "--gamepad-id", "0"],
      ["--buttons", "live", "--device", "keyboard", "--events", str(self.events)],
      ["--buttons", "events", "--events", str(self.events), "--device", "keyboard"],
    ):
      with self.subTest(invalid=extra), redirect_stderr(io.StringIO()):
        with self.assertRaises((ValueError, SystemExit)):
          cli.parse_config([*self.args, *extra])

  def test_default_auto_and_event_configuration_remain_unchanged(self):
    config, checking = cli.parse_config([*self.args, "--check"])
    self.assertTrue(checking)
    self.assertEqual(config.button_mode, "auto")
    self.assertIsNone(config.live_device)
    self.assertIsNone(config.gamepad_id)
    self.assertEqual((config.max_control_steps, config.max_physics_steps), (1400, 7000))
    self.assertEqual(config.max_wall_seconds, 300.0)
    events, _ = cli.parse_config(
      [*self.args, "--buttons", "events", "--events", str(self.events)]
    )
    self.assertIsNone(events.live_device)
    self.assertIsNone(events.gamepad_id)
    self.assertEqual([row["tick"] for row in events.events], [50, 51])
    with self.assertRaises(ValueError):
      cli.parse_config(self.args)

  def test_live_check_uses_real_preflight_without_native_import_build_or_write(self):
    before = {
      str(p.relative_to(self.root)): p.read_bytes()
      for p in self.root.rglob("*")
      if p.is_file()
    }
    original_import = builtins.__import__

    def guarded(name, *args, **kwargs):
      if name.split(".")[0] in {"glfw", "mujoco", "torch", "numpy", "warp", "mjlab"}:
        self.fail(f"read-only check imported native module {name}")
      if any(part.startswith("live_") for part in name.split(".")):
        self.fail(f"read-only check imported live frontend {name}")
      return original_import(name, *args, **kwargs)

    stream = io.StringIO()
    with ExitStack() as stack:
      stack.enter_context(
        patch.object(cli, "load_controller_contract", return_value=self.contract)
      )
      stack.enter_context(
        patch.object(
          bridge.Bridge,
          "probe",
          return_value={"compiler_available": True, "cache_valid": False},
        )
      )
      build = stack.enter_context(
        patch.object(
          bridge.Bridge, "build", side_effect=AssertionError("check built bridge")
        )
      )
      execute = stack.enter_context(
        patch.object(
          runtime, "execute", side_effect=AssertionError("check executed trial")
        )
      )
      stack.enter_context(patch("builtins.__import__", side_effect=guarded))
      for method in ("write_text", "write_bytes", "mkdir", "touch"):
        stack.enter_context(
          patch.object(Path, method, side_effect=AssertionError("check wrote to disk"))
        )
      stack.enter_context(redirect_stdout(stream))
      result = cli.main(
        [
          *self.args,
          "--buttons",
          "live",
          "--device",
          "keyboard",
          "--record-replay",
          "--check",
        ]
      )
    self.assertEqual(result, 0)
    data = json.loads(stream.getvalue())
    self.assertTrue(data["interface_check_passed"])
    self.assertEqual(
      (data["physics_steps"], data["writes"], data["button_mode"]), (0, 0, "live")
    )
    self.assertTrue(data["record_replay"])
    build.assert_not_called()
    execute.assert_not_called()
    self.assertFalse(self.output.exists())
    self.assertFalse(self.cache.exists())
    after = {
      str(p.relative_to(self.root)): p.read_bytes()
      for p in self.root.rglob("*")
      if p.is_file()
    }
    self.assertEqual(before, after)

  def test_live_cli_result_is_distinct_from_deterministic_pass(self):
    for status, result in ((0, "INTERACTIVE_CRITERIA_MET"), (1, "INTERACTIVE_NOT_MET")):
      with (
        self.subTest(status=status),
        patch.object(
          cli, "preflight", return_value={"manifest": {"scope": "interactive"}}
        ),
        patch.object(runtime, "execute", return_value=status),
      ):
        stream = io.StringIO()
        with redirect_stdout(stream):
          code = cli.main([*self.args, "--buttons", "live", "--device", "keyboard"])
        self.assertEqual(code, status)
        self.assertEqual(json.loads(stream.getvalue())["result"], result)
    for mode in ("auto", "events"):
      extra = ["--events", str(self.events)] if mode == "events" else []
      with (
        self.subTest(mode=mode),
        patch.object(
          cli, "preflight", return_value={"manifest": {"scope": "diagnostic"}}
        ),
        patch.object(runtime, "execute", return_value=0),
      ):
        stream = io.StringIO()
        with redirect_stdout(stream):
          self.assertEqual(cli.main([*self.args, "--buttons", mode, *extra]), 0)
        self.assertEqual(json.loads(stream.getvalue())["result"], "PASS")


class LiveRuntimeTests(unittest.TestCase):
  def test_physical_sensor_and_predicate_functions_remain_frozen(self):
    for name, expected in {
      "physical_state": "1634de447ff6965093c48fe2db40fa4260c752f49b77dba09a0c2d630df65d72",
      "guard_inputs": "a98ab77b6c3fcdae7732984da4e932794dbdb4aac1334680e3e9d36b37c49833",
    }.items():
      with self.subTest(name=name):
        self.assertEqual(ast_digest(runtime_function(name)), expected)
    self.assertEqual((runtime.DT, runtime.PHYSICS_DT), (0.02, 0.004))
    self.assertEqual(
      (runtime.HOME_SETTLE_S, runtime.HOLD_S, runtime.FADE_S), (1.0, 2.0, 2.0)
    )
    self.assertEqual(
      (
        runtime.DEADLINE_S,
        runtime.GOAL_DWELL_S,
        runtime.RETENTION_S,
        runtime.NEUTRAL_S,
      ),
      (15.0, 1.5, 10.0, 0.3),
    )

  def execute_fixture(self, mode, *, unchanged=True):
    temporary = tempfile.TemporaryDirectory(prefix="board live execute host ")
    self.addCleanup(temporary.cleanup)
    root = Path(temporary.name)
    source = root / "source.txt"
    source.write_text("immutable input")
    config = RunConfig(
      root / "sim",
      root / "deploy",
      root / "mount",
      root / "rider",
      root / "run",
      root / "cache",
      button_mode=mode,
    )
    if mode == "live":
      config = replace(config, live_device="keyboard")
    data = {
      "manifest": {
        "fixture": True,
        "protocol": "board_aware_cpp_live_neutral_handoff_v1"
        if mode == "live"
        else runtime.PROTOCOL,
        "scope": "interactive host fixture",
      },
      "tracked": {source: sha(source)},
      "rider_label": "v6",
    }

    def trial(config, loaded, budget, report, built, buttons):
      self.assertEqual((budget.control_steps, budget.physics_steps), (0, 0))
      if mode == "live":
        self.assertIsInstance(buttons, runtime.ButtonEvents)
        self.assertEqual(buttons.events, ())
        report.update(status="completed", passed=False, interactive_criteria_met=True)
      else:
        self.assertIsInstance(buttons, runtime.ButtonEvents)
        report.update(status="completed", passed=True)
      if not unchanged:
        source.write_text("changed after setup")

    with (
      patch.object(runtime, "_build_bridge", return_value=object()) as build,
      patch.object(runtime, "run_trial", side_effect=trial) as run,
    ):
      status = runtime.execute(config, data)
    self.assertEqual(build.call_count, 1)
    self.assertEqual(run.call_count, 1)
    return status, json.loads((config.output_dir / "report.json").read_text())

  def test_live_execute_returns_interactive_success_without_qualification_pass(self):
    status, report = self.execute_fixture("live")
    self.assertEqual(status, 0)
    self.assertFalse(report["passed"])
    self.assertTrue(report["interactive_criteria_met"])
    self.assertEqual(report["protocol"], "board_aware_cpp_live_neutral_handoff_v1")
    self.assertEqual(
      (report["control_steps_attempted"], report["physics_steps_attempted"]), (0, 0)
    )
    status, report = self.execute_fixture("live", unchanged=False)
    self.assertEqual(status, 1)
    self.assertFalse(report["passed"])
    self.assertFalse(report["interactive_criteria_met"])

  def test_auto_and_events_execute_still_return_their_original_pass_result(self):
    for mode in ("auto", "events"):
      with self.subTest(mode=mode):
        status, report = self.execute_fixture(mode)
        self.assertEqual(status, 0)
        self.assertTrue(report["passed"])
        self.assertNotIn("interactive_criteria_met", report)
        self.assertEqual(report["protocol"], runtime.PROTOCOL)

  def test_disabled_frontend_preserves_guard_and_does_not_import_session(self):
    original_import = builtins.__import__

    def guarded(name, *args, **kwargs):
      if "live_" in name:
        self.fail(f"disabled frontend imported {name}")
      return original_import(name, *args, **kwargs)

    original = {"joy_age_s": 0.0, "imu_age_s": 0.1, "tilt_rad": 0.02}
    with patch("builtins.__import__", side_effect=guarded):
      for mode in ("auto", "events"):
        self.assertIsNone(
          runtime._start_live(SimpleNamespace(button_mode=mode), None, None, {}, {})
        )
    self.assertIs(runtime._live_guard(original, None), original)
    actor = Mock()
    runtime._fault_live_actor(None, actor)
    runtime._fault_live_actor(SimpleNamespace(stop_reason=None), actor)
    actor.fail.assert_not_called()
    runtime._fault_live_actor(SimpleNamespace(stop_reason="stale_input"), actor)
    actor.fail.assert_called_once_with("stale_input")

  def test_actual_step_calls_private_frame_only_after_completed_native_step(self):
    node = runtime_function("step")
    for enabled in (False, True):
      for failed in (False, True):
        with self.subTest(enabled=enabled, failed=failed):
          calls = []
          raw = SimpleNamespace(device="inert")
          budget = SimpleNamespace(
            control=lambda calls=calls: calls.append("control"),
            control_steps=4,
            physics_steps=20,
          )

          def native(action, *, calls=calls, failed=failed):
            calls.append("native")
            if failed:
              raise RuntimeError("synthetic native error")
            return (action, "completed")

          def capture(control, physics, *, calls=calls):
            self.assertEqual((control, physics), (4, 20))
            calls.append("capture")

          def frame(value, *, raw=raw, calls=calls):
            self.assertIs(value, raw)
            calls.append("frame")

          scope: dict[str, Any] = {
            "budget": budget,
            "raw": raw,
            "env": SimpleNamespace(step=native),
            "torch": SimpleNamespace(
              float32="float32", as_tensor=lambda action, **kwargs: action
            ),
            "replay_recorder": SimpleNamespace(capture=capture),
            "live_session": SimpleNamespace(frame=frame) if enabled else None,
          }
          exec(
            compile(ast.Module(body=[node], type_ignores=[]), "runtime", "exec"), scope
          )
          if failed:
            with self.assertRaisesRegex(RuntimeError, "synthetic native"):
              scope["step"]("target")
            self.assertEqual(calls, ["control", "native"])
          else:
            self.assertEqual(scope["step"]("target"), ("target", "completed"))
            self.assertEqual(
              calls, ["control", "native", "capture"] + (["frame"] if enabled else [])
            )

  def test_health_poll_cannot_cross_wall_or_interrupt_boundary_before_physics(self):
    for interrupted in (False, True):
      with self.subTest(interrupted=interrupted):
        clock = FakeClock()
        budget = runtime.Budget(
          {"max_wall_seconds": 1.0, "max_control_steps": 10, "max_physics_steps": 50},
          clock=clock,
        )
        clock.now += 0.95

        def health(*, interrupted=interrupted, budget=budget, clock=clock):
          if interrupted:
            cast(Any, budget).interrupted = "synthetic stop during poll"
          else:
            clock.now += 0.1

        cast(Any, budget).health_check = health
        with self.assertRaises(InterruptedError if interrupted else TimeoutError):
          budget.physics()
        self.assertEqual(budget.physics_steps, 0)


class FakeClock:
  def __init__(self):
    self.now = 100.0
    self.sleeps = []

  def __call__(self):
    return self.now

  def sleep(self, duration):
    if duration < 0:
      raise AssertionError("negative pacing duration")
    self.sleeps.append(duration)
    self.now += duration


class FakeDisplay:
  """An inert event pump: no simulator, observation, policy or native access."""

  def __init__(self, raw, *, device, gamepad_id, clock):
    self.raw, self.device, self.gamepad_id, self.clock = raw, device, gamepad_id, clock
    self.updates, self.redraws, self.polls, self.closes = [], [], 0, 0
    self.script = lambda now: {}

  def poll(self):
    self.polls += 1
    packet = {
      "levels": {"square": False, "l1": False, "estop": False},
      "axes": [0.0, 0.0, 0.0],
      "connected": True,
      "focused": True,
      "now": self.clock(),
    }
    packet.update(self.script(self.clock()))
    return {"updates": [packet]}

  def update(self, raw, status):
    if raw is not self.raw:
      raise AssertionError("unexpected selected world")
    self.updates.append(dict(status))

  def redraw(self, status):
    self.redraws.append(dict(status))

  def close(self):
    self.closes += 1


class LiveSessionTests(unittest.TestCase):
  def session(self, *, max_wall_seconds=300.0):
    temporary = tempfile.TemporaryDirectory(prefix="board live fake session ")
    self.addCleanup(temporary.cleanup)
    self.clock = FakeClock()
    self.budget = runtime.Budget(
      {
        "max_wall_seconds": max_wall_seconds,
        "max_control_steps": 1400,
        "max_physics_steps": 7000,
      },
      clock=self.clock,
    )
    self.previous_health = Mock()
    cast(Any, self.budget).health_check = self.previous_health
    self.raw = object()
    self.report: dict[str, Any] = {"rider_label": "v6"}
    original_import = builtins.__import__

    def guarded(name, *args, **kwargs):
      if name.split(".")[0] in {"glfw", "mujoco", "torch", "numpy", "warp", "mjlab"}:
        self.fail(f"fake session imported native module {name}")
      if "live_display" in name:
        self.fail("injected display still imported native frontend")
      return original_import(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=guarded):
      session = LiveSession(
        self.raw,
        SimpleNamespace(
          output_dir=Path(temporary.name), live_device="keyboard", gamepad_id=None
        ),
        self.budget,
        self.report,
        {"board_aware_training_state": {"actor_updates_completed": 0}},
        clock=self.clock,
        sleep=self.clock.sleep,
        display_factory=FakeDisplay,
      )
    self.addCleanup(session.close)
    self.display = cast(FakeDisplay, session.display)
    return session

  def home(self, session):
    # These counters model the already completed HOME phase without any physics.
    for tick in range(50):
      session.advance(tick)
      self.budget.control()
      for _ in range(5):
        self.budget.physics()
    self.assertEqual((self.budget.control_steps, self.budget.physics_steps), (50, 250))

  def test_session_uses_injected_display_and_restores_health_callback(self):
    session = self.session()
    self.assertEqual(len(self.display.updates), 1)
    self.assertEqual(self.display.updates[0]["training_status"], "Untrained policy")
    self.assertEqual(self.display.updates[0]["policy"], "Mount to v6")
    self.assertEqual(self.display.updates[0]["result"], "Interactive simulation only")
    self.assertEqual((self.display.device, self.display.gamepad_id), ("keyboard", None))
    self.budget.check()
    self.previous_health.assert_not_called()
    session.close()
    session.close()
    self.assertEqual(self.display.closes, 1)
    self.assertIs(self.budget.health_check, self.previous_health)
    metadata = self.report["live_input"]
    self.assertEqual(metadata["sha256"], sha(session.path))
    self.assertEqual(metadata["control_samples"], 0)
    self.assertIn("not a device hardware timestamp", metadata["freshness"])

  def test_advance_paces_without_skipping_or_catchup(self):
    session = self.session()
    session.advance(0)
    start = self.clock()
    session.advance(1)
    self.assertAlmostEqual(self.clock() - start, 0.02)
    self.clock.now += 0.1  # Slower host compute; still within stale threshold.
    before = len(self.clock.sleeps)
    session.advance(2)
    self.assertEqual(len(self.clock.sleeps), before)
    delayed = self.clock()
    session.advance(3)
    self.assertAlmostEqual(self.clock() - delayed, 0.02)
    repeated = session.advance(3)
    self.assertEqual((repeated["rises"], repeated["changes"]), ([], []))
    with self.assertRaisesRegex(ValueError, "contiguous"):
      session.advance(5)
    self.assertEqual((self.budget.control_steps, self.budget.physics_steps), (0, 0))

  def test_wait_discards_held_startup_square_and_does_not_advance_world(self):
    session = self.session()
    self.home(session)
    # Hold an early Square before entering wait: only release + fresh rise counts.
    self.display.script = lambda now: {
      "levels": {"square": True, "l1": False, "estop": False}
    }
    self.budget.check()
    began = self.clock()
    self.display.script = lambda now: {
      "levels": {
        "square": now - began < 0.1 or now - began >= 0.14,
        "l1": False,
        "estop": False,
      }
    }
    counters = (self.budget.control_steps, self.budget.physics_steps)
    updates = len(self.display.updates)
    state = session.wait_square(50)
    self.assertGreaterEqual(self.clock() - began, 0.14)
    self.assertEqual(
      (state["tick"], state["square"], state["rises"]), (50, True, ["square"])
    )
    self.assertEqual((self.budget.control_steps, self.budget.physics_steps), counters)
    self.assertEqual(len(self.display.updates), updates)
    self.assertGreater(len(self.display.redraws), 1)
    repeated = session.advance(50)
    self.assertEqual((repeated["rises"], repeated["changes"]), ([], []))
    session.close()
    self.assertGreaterEqual(self.report["live_input"]["paused_wait_wall_seconds"], 0.14)

  def test_wait_budget_exhaustion_keeps_control_and_physics_counters_fixed(self):
    session = self.session(max_wall_seconds=1.08)
    self.home(session)
    with self.assertRaisesRegex(TimeoutError, "wall budget"):
      session.wait_square(50)
    self.assertEqual((self.budget.control_steps, self.budget.physics_steps), (50, 250))

  def test_wait_drains_unpolled_startup_press_before_arming_square(self):
    session = self.session(max_wall_seconds=1.08)
    self.home(session)
    # This arrives after the final HOME input poll, during its hypothetical draw.
    # No released/new press follows it, so it must never become a mount request.
    self.display.script = lambda now: {
      "levels": {"square": True, "l1": False, "estop": False}
    }
    with self.assertRaisesRegex(TimeoutError, "wall budget"):
      session.wait_square(50)
    self.assertFalse(session.input.mount_requested)
    self.assertEqual((self.budget.control_steps, self.budget.physics_steps), (50, 250))

  def test_private_last_frame_stall_latches_before_returning_success(self):
    session = self.session()
    original_update = self.display.update

    def stalled_update(raw, status):
      original_update(raw, status)
      self.clock.now += 0.251

    with patch.object(self.display, "update", side_effect=stalled_update):
      with self.assertRaisesRegex(InterruptedError, "stale_input"):
        session.frame(self.raw)
    self.assertEqual(session.stop_reason, "stale_input")
    self.assertEqual((self.budget.control_steps, self.budget.physics_steps), (0, 0))

  def test_wait_stop_focus_and_disconnect_latch_before_any_more_steps(self):
    for changes, expected in (
      ({"focused": False}, "focus_lost"),
      ({"connected": False}, "disconnected"),
      ({"levels": {"square": False, "l1": False, "estop": True}}, "emergency_stop"),
    ):
      with self.subTest(expected=expected):
        session = self.session()
        self.home(session)
        began = self.clock()
        self.display.script = (
          lambda now, changes=changes, began=began: changes
          if now - began >= 0.03
          else {}
        )
        with self.assertRaisesRegex(InterruptedError, expected):
          session.wait_square(50)
        self.assertEqual(
          (self.budget.control_steps, self.budget.physics_steps), (50, 250)
        )
        self.display.script = lambda now: {}
        with self.assertRaisesRegex(InterruptedError, expected):
          self.budget.physics()
        self.assertEqual(self.budget.physics_steps, 250)
        session.close()

  def test_stale_pump_cannot_be_healed_by_accepting_a_fresh_poll(self):
    session = self.session()
    polls = self.display.polls
    self.clock.now += 0.251
    with self.assertRaisesRegex(InterruptedError, "stale_input"):
      self.budget.physics()
    self.assertEqual(self.display.polls, polls)
    self.assertEqual(self.budget.physics_steps, 0)
    self.assertEqual(session.stop_reason, "stale_input")
    with self.assertRaisesRegex(InterruptedError, "stale_input"):
      session.advance(0)

  def test_live_guard_changes_only_joystick_age_without_mutation(self):
    session = self.session()
    original = {
      "joy_age_s": 0.0,
      "imu_age_s": 0.03,
      "tilt_rad": 0.04,
      "angular_speed_rad_s": 0.05,
      "max_joint_speed_rad_s": 0.06,
      "max_pose_error_rad": 0.07,
    }
    self.clock.now += 0.1
    actual = runtime._live_guard(original, session)
    self.assertIsNot(actual, original)
    self.assertAlmostEqual(actual["joy_age_s"], 0.1)
    self.assertEqual(original["joy_age_s"], 0.0)
    self.assertEqual({**actual, "joy_age_s": 0.0}, original)

  def test_early_or_held_confirmation_requires_release_then_new_eligible_rise(self):
    session = self.session()

    def sample(tick, l1, rise=False):
      return {"tick": tick, "l1": l1, "rises": ["l1"] if rise else []}

    self.assertFalse(session.confirm_button(sample(51, True, True), False))
    self.assertFalse(session.confirm_button(sample(52, True), True))
    self.assertFalse(session.confirm_button(sample(53, False), True))
    self.assertTrue(session.confirm_button(sample(54, True, True), True))
    self.assertTrue(session.confirm_button(sample(55, True), True))
    self.assertFalse(session.confirm_button(sample(56, False), True))
    self.assertFalse(session.confirm_button(sample(57, True), True))
    self.assertFalse(session.confirm_button(sample(58, False), True))
    self.assertTrue(session.confirm_button(sample(59, True, True), True))
    session.close()
    rows = [json.loads(line) for line in session.path.read_text().splitlines()]
    requests = [row for row in rows if row["kind"] == "confirmation_request"]
    self.assertEqual([row["forwarded"] for row in requests], [False, True, True])


if __name__ == "__main__":
  unittest.main(verbosity=2)
