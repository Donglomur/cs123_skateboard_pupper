"""Pure opt-in wiring checks; no native environment or renderer is constructed."""

from __future__ import annotations

import ast
import builtins
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, patch

TOOLS = Path(__file__).resolve().parents[1] / "skateboard/tools"
sys.path.insert(0, str(TOOLS))

from board_handoff import cli, runtime  # noqa: E402


class ReplayRuntimeTests(unittest.TestCase):
  def config(self, enabled=False):
    return SimpleNamespace(
      record_replay=enabled,
      output_dir=Path("/unused-run"),
      max_control_steps=1400,
      seed=10,
    )

  def test_cli_capture_defaults_off_and_check_can_request_it_without_writes(self):
    args = [
      "--deploy-repo",
      "/unused-deploy",
      "--mount",
      "/unused-mount.json",
      "--rider",
      "/unused-rider.json",
      "--output",
      "/unused-run",
      "--check",
    ]
    plain, checking = cli.parse_config(args)
    enabled, recording_check = cli.parse_config([*args, "--record-replay"])
    self.assertTrue(checking and recording_check)
    self.assertFalse(plain.record_replay)
    self.assertTrue(enabled.record_replay)

  def test_disabled_start_never_imports_or_reads_runtime_inputs(self):
    original = builtins.__import__

    def guarded(name, *args, **kwargs):
      if "replay_capture" in name:
        self.fail("default-off path imported recording code")
      return original(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=guarded):
      self.assertIsNone(runtime._start_replay(self.config(), None, None, None, None))
    report = {"status": "completed", "passed": True}
    self.assertTrue(runtime._finish_replay(None, None, report))
    self.assertEqual(report, {"status": "completed", "passed": True})

  def test_enabled_start_records_initial_state_and_frozen_input_provenance(self):
    module = cast(Any, ModuleType("board_handoff.replay_capture"))
    recorder = Mock()
    factory = Mock(return_value=recorder)
    module.ReplayCapture = factory
    loaded = {
      "manifest": {"mount": {"sha256": "mount"}, "rider": {"label": "v6"}},
      "mount": {
        "board_aware_training_state": {"actor_updates_completed": 0},
        "mount_skill": {"stage": "floor_free"},
      },
    }
    raw = object()
    with patch.dict(sys.modules, {module.__name__: module}):
      actual = runtime._start_replay(
        self.config(True),
        loaded,
        {"runtime": {"mujoco": "fixture"}},
        raw,
        SimpleNamespace(control_steps=0, physics_steps=0),
      )
    self.assertIs(actual, recorder)
    recorder.capture.assert_called_once_with(0, 0)
    self.assertIs(factory.call_args.args[0], raw)
    self.assertEqual(factory.call_args.args[1], Path("/unused-run/replay"))
    provenance = factory.call_args.kwargs["provenance"]
    self.assertEqual(provenance["mount_training_state"], {"actor_updates_completed": 0})
    self.assertEqual(provenance["rider"], {"label": "v6"})

  def actual_step(self, recorder, *, fail=False):
    tree = ast.parse(Path(runtime.__file__).read_text())
    node = next(
      n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "step"
    )
    events = []
    budget = SimpleNamespace(control_steps=0, physics_steps=0)

    def control():
      budget.control_steps += 1
      events.append("control")

    result = object()

    def native_step(action):
      events.append(("native", action))
      if fail:
        raise ValueError("native step failed")
      budget.physics_steps += 5
      return result

    scope = {
      "budget": SimpleNamespace(control=control),
      "env": SimpleNamespace(step=native_step),
      "torch": SimpleNamespace(float32="f32", as_tensor=lambda value, **_: value),
      "raw": SimpleNamespace(device="cpu"),
      "replay_recorder": recorder,
      "live_session": None,
    }
    scope["budget"] = cast(Any, budget)
    cast(Any, budget).control = control
    exec(
      compile(ast.Module(body=[node], type_ignores=[]), "actual_runtime_step", "exec"),
      scope,
    )
    return scope["step"], events, result

  def test_actual_step_keeps_return_and_counter_order_with_capture_off(self):
    step, events, result = self.actual_step(None)
    self.assertIs(step("target"), result)
    self.assertEqual(events, ["control", ("native", "target")])

  def test_actual_step_captures_only_after_completed_native_step(self):
    recorder = Mock()
    step, events, result = self.actual_step(recorder)
    self.assertIs(step("target"), result)
    self.assertEqual(events, ["control", ("native", "target")])
    recorder.capture.assert_called_once_with(1, 5)

  def test_actual_step_exception_has_no_fabricated_frame(self):
    recorder = Mock()
    step, _, _ = self.actual_step(recorder, fail=True)
    with self.assertRaisesRegex(ValueError, "native step failed"):
      step("target")
    recorder.capture.assert_not_called()

  def test_finish_binds_complete_recording(self):
    binding = {"enabled": True, "capture_complete": True, "metadata_sha256": "hash"}
    recorder = Mock(finish=Mock(return_value=binding))
    report: dict[str, Any] = {"status": "completed"}
    self.assertTrue(runtime._finish_replay(recorder, self.config(True), report))
    recorder.finish.assert_called_once_with(
      Path("/unused-run/trace.jsonl"), Path("/unused-run/manifest.json")
    )
    self.assertEqual(report["replay"], binding)
    self.assertEqual(report["status"], "completed")

  def test_finish_failure_is_explicit_without_masking_prior_native_error(self):
    for status in ("completed", "failed"):
      with self.subTest(status=status):
        report: dict[str, Any] = {"status": status, "error": "native failure"}
        recorder = Mock(finish=Mock(side_effect=OSError("disk full")))
        self.assertFalse(runtime._finish_replay(recorder, self.config(True), report))
        self.assertFalse(report["replay"]["capture_complete"])
        self.assertIn("disk full", report["replay"]["error"])
        self.assertEqual(report["status"], "failed")
        if status == "failed":
          self.assertEqual(report["error"], "native failure")


if __name__ == "__main__":
  unittest.main()
