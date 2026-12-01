"""Fake-clock input checks; no device, native library, or simulation is opened."""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path
from typing import Any

TOOLS = Path(__file__).resolve().parents[1] / "skateboard/tools"
sys.path.insert(0, str(TOOLS))

from board_handoff.live_input import LiveInput  # noqa: E402


def packet(
  now, *, square=False, l1=False, estop=False, axes=(0.0, 0.0, 0.0)
) -> dict[str, Any]:
  return {
    "levels": {"square": square, "l1": l1, "estop": estop},
    "axes": axes,
    "connected": True,
    "focused": True,
    "now": now,
  }


def ready():
  state = LiveInput()
  state.update(**packet(0.0))
  state.begin_mount_wait()
  return state


class LiveInputTests(unittest.TestCase):
  def assert_stopped(self, state, tick, now, reason):
    result = state.consume(tick, now)
    self.assertEqual(result["stop_reason"], reason)
    self.assertTrue(result["estop"])
    self.assertFalse(result["square"] or result["l1"] or result["sticks_neutral"])
    self.assertEqual(result["rises"], [])
    self.assertFalse(state.mount_requested)
    return result

  def test_module_imports_only_standard_library(self):
    path = TOOLS / "board_handoff/live_input.py"
    tree = ast.parse(path.read_text())
    imports = {
      node.module.split(".")[0]
      for node in ast.walk(tree)
      if isinstance(node, ast.ImportFrom) and node.module
    } | {
      alias.name.split(".")[0]
      for node in ast.walk(tree)
      if isinstance(node, ast.Import)
      for alias in node.names
    }
    self.assertLessEqual(
      imports, {"__future__", "copy", "math", "collections", "typing"}
    )

  def test_constructor_rejects_invalid_configuration(self):
    for kwargs in (
      {"stale_after_s": 0},
      {"stale_after_s": float("nan")},
      {"stale_after_s": True},
      {"neutral_threshold": -0.01},
      {"neutral_threshold": 1.01},
    ):
      with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
        LiveInput(**kwargs)

  def test_uninitialized_input_fails_closed(self):
    state = LiveInput()
    self.assert_stopped(state, 0, 0.0, "input_not_initialized")
    state.update(**packet(0.01))
    self.assert_stopped(state, 1, 0.01, "input_not_initialized")

  def test_initial_held_buttons_require_released_neutral_baseline(self):
    state = LiveInput()
    state.begin_mount_wait()
    state.update(**packet(0.0, square=True, l1=True))
    first = state.consume(0, 0.0)
    self.assertFalse(first["input"]["baseline_ready"])
    self.assertFalse(first["square"] or first["l1"] or state.mount_requested)
    state.update(**packet(0.01, axes=(0.1, 0.0, 0.0)))
    self.assertFalse(state.consume(1, 0.01)["input"]["baseline_ready"])
    state.update(**packet(0.02, axes=(0.05, -0.05, 0.05)))
    self.assertTrue(state.consume(2, 0.02)["input"]["baseline_ready"])
    state.update(**packet(0.03, square=True, l1=True))
    result = state.consume(3, 0.03)
    self.assertEqual(result["rises"], ["square", "l1"])
    self.assertTrue(state.mount_requested)

  def test_square_disabled_until_mount_wait(self):
    state = LiveInput()
    state.update(**packet(0.0))
    state.update(**packet(0.01, square=True))
    self.assertFalse(state.consume(0, 0.01)["square"])
    self.assertFalse(state.mount_requested)
    state.begin_mount_wait()
    state.update(**packet(0.02, square=True))
    self.assertFalse(state.consume(1, 0.02)["square"])
    state.update(**packet(0.03))
    self.assertFalse(state.consume(2, 0.03)["square"])
    state.update(**packet(0.04, square=True))
    self.assertEqual(state.consume(3, 0.04)["rises"], ["square"])

  def test_mount_wait_discards_queued_startup_tap(self):
    state = LiveInput()
    state.update(**packet(0.0))
    state.update(**packet(0.01, square=True))
    state.update(**packet(0.02))
    state.begin_mount_wait()
    result = state.consume(50, 0.02)
    self.assertFalse(result["square"] or state.mount_requested)
    self.assertEqual(result["rises"], [])
    self.assertEqual(len(result["changes"]), 2)
    self.assertTrue(all(not event["eligible"] for event in result["changes"]))

  def test_mount_request_survives_pause_health_polls_without_consuming_tap(self):
    state = ready()
    state.update(**packet(0.01, square=True))
    state.update(**packet(0.02))
    self.assertTrue(state.mount_requested)
    for now in (0.03, 0.04, 0.05):
      self.assertIsNone(state.check_health(now))
      self.assertTrue(state.mount_requested)
    result = state.consume(50, 0.05)
    self.assertEqual(result["rises"], ["square"])
    self.assertTrue(result["square"])
    self.assertFalse(state.consume(51, 0.06)["square"])
    state.begin_mount_wait()
    self.assertFalse(state.mount_requested)

  def test_quick_tap_preserves_transition_order_and_pulses_once(self):
    state = ready()
    state.update(**packet(0.003, l1=True))
    state.update(**packet(0.004))
    result = state.consume(1, 0.02)
    self.assertTrue(result["l1"])
    self.assertEqual(result["rises"], ["l1"])
    self.assertEqual([event["pressed"] for event in result["changes"]], [True, False])
    self.assertEqual(
      [event["monotonic_s"] for event in result["changes"]], [0.003, 0.004]
    )
    self.assertEqual([event["sequence"] for event in result["changes"]], [2, 3])
    self.assertEqual([event["tick"] for event in result["changes"]], [1, 1])
    self.assertFalse(state.consume(2, 0.04)["l1"])

  def test_multiple_taps_in_one_tick_coalesce_without_later_confirmation(self):
    state = ready()
    for index in range(1, 9):
      state.update(**packet(index * 0.001, l1=bool(index % 2)))
    result = state.consume(0, 0.02)
    self.assertEqual(len(result["changes"]), 8)
    self.assertEqual(result["rises"], ["l1"])
    for tick in range(1, 7):
      result = state.consume(tick, 0.02 + tick * 0.02)
      self.assertFalse(result["l1"])
      self.assertEqual(result["rises"], [])

  def test_adjacent_quick_taps_require_a_consumed_release(self):
    state = ready()
    state.update(**packet(0.001, l1=True))
    state.update(**packet(0.002))
    self.assertTrue(state.consume(0, 0.02)["l1"])
    state.update(**packet(0.021, l1=True))
    state.update(**packet(0.022))
    result = state.consume(1, 0.04)
    self.assertFalse(result["l1"])
    self.assertEqual(result["rises"], [])
    self.assertFalse(state.consume(2, 0.06)["l1"])
    state.update(**packet(0.061, l1=True))
    self.assertEqual(state.consume(3, 0.08)["rises"], ["l1"])

  def test_held_level_and_repeated_heartbeats_do_not_repeat_edge(self):
    state = ready()
    for tick in range(10):
      now = tick * 0.02
      state.update(**packet(now, l1=True))
      result = state.consume(tick, now)
      self.assertTrue(result["l1"])
      self.assertEqual(result["rises"], ["l1"] if tick == 0 else [])

  def test_release_repress_between_ticks_is_not_delayed_until_later_ready(self):
    state = ready()
    state.update(**packet(0.01, l1=True))
    self.assertTrue(state.consume(0, 0.02)["l1"])
    state.update(**packet(0.021))
    state.update(**packet(0.022, l1=True))
    for tick in range(1, 5):
      result = state.consume(tick, 0.02 + tick * 0.02)
      self.assertFalse(result["l1"])
      self.assertEqual(result["rises"], [])
    state.update(**packet(0.11))
    self.assertFalse(state.consume(5, 0.12)["l1"])
    state.update(**packet(0.13, l1=True))
    self.assertEqual(state.consume(6, 0.14)["rises"], ["l1"])

  def test_same_tick_does_not_replay_edges_or_consume_new_events(self):
    state = ready()
    self.assertEqual(state.consume(50, 0.0)["rises"], [])
    state.update(**packet(0.001, l1=True))
    state.update(**packet(0.002))
    repeated = state.consume(50, 0.003)
    self.assertFalse(repeated["l1"])
    self.assertEqual(repeated["changes"], [])
    result = state.consume(51, 0.02)
    self.assertEqual(result["rises"], ["l1"])
    self.assertEqual(len(result["changes"]), 2)
    self.assertEqual(state.consume(51, 0.021)["rises"], [])

  def test_same_tick_new_stop_has_precedence_over_cached_press(self):
    state = ready()
    state.update(**packet(0.001, square=True))
    self.assertTrue(state.consume(0, 0.002)["square"])
    state.update(**{**packet(0.003), "connected": False})
    self.assert_stopped(state, 0, 0.004, "disconnected")

  def test_same_tick_refreshes_health_and_axes_without_consuming_buttons(self):
    state = ready()
    self.assertTrue(state.consume(50, 0.0)["sticks_neutral"])
    state.update(**packet(0.01, l1=True, axes=(1.0, 0.0, 0.0)))
    result = state.consume(50, 0.01)
    self.assertFalse(result["sticks_neutral"])
    self.assertFalse(result["l1"])
    self.assertEqual(result["rises"], [])
    self.assertEqual(result["changes"], [])
    self.assertEqual(result["joy_age_s"], 0.0)
    self.assertEqual(result["input"]["axes"], [1.0, 0.0, 0.0])
    self.assertEqual(result["input"]["last_update_monotonic_s"], 0.01)
    self.assertEqual(result["input"]["sequence"], 2)
    self.assertTrue(result["input"]["levels"]["l1"])
    self.assertEqual(state.consume(51, 0.02)["rises"], ["l1"])

  def test_stale_gap_is_checked_before_fresh_update_can_overwrite_timestamp(self):
    state = ready()
    state.update(**packet(0.251, square=True))
    result = self.assert_stopped(state, 0, 0.251, "stale_input")
    self.assertEqual(result["input"]["last_update_monotonic_s"], 0.0)
    state.update(**packet(0.252))
    self.assert_stopped(state, 1, 0.252, "stale_input")

  def test_staleness_at_consumption_and_exact_health_boundary(self):
    state = ready()
    self.assertIsNone(state.check_health(0.25))
    self.assertAlmostEqual(state.age(0.25), 0.25)
    self.assert_stopped(state, 0, 0.25001, "stale_input")

  def test_poll_rates_do_not_change_control_edge_count(self):
    for poll_count in (1, 2, 10, 100):
      with self.subTest(poll_count=poll_count):
        state = ready()
        for tick in range(1, 6):
          for poll in range(1, poll_count + 1):
            now = ((tick - 1) + poll / poll_count) * 0.02
            state.update(**packet(now, l1=True))
          result = state.consume(tick, tick * 0.02)
          self.assertEqual(result["rises"], ["l1"] if tick == 1 else [])

  def test_backwards_clock_checks_prior_consume_and_health_calls(self):
    for observer in ("consume", "check_health", "age"):
      with self.subTest(observer=observer):
        state = ready()
        if observer == "consume":
          state.consume(0, 0.2)
        else:
          getattr(state, observer)(0.2)
        state.update(**packet(0.1))
        self.assert_stopped(state, 1, 0.21, "backwards_clock")

  def test_invalid_clocks_stop_without_exceptions(self):
    for now in (None, True, "0", -1.0, float("nan"), float("inf"), 10**1000):
      with self.subTest(now=repr(now)):
        state = ready()
        state.update(**packet(now))
        self.assert_stopped(state, 0, 0.01, "invalid_clock")

  def test_invalid_ticks_and_backwards_ticks_latch_stop(self):
    for tick in (True, -1, 1.0, "1", None, 0):
      with self.subTest(tick=tick):
        state = ready()
        state.consume(1, 0.0)
        self.assert_stopped(state, tick, 0.01, "invalid_tick")

  def test_all_health_loss_faults_latch_without_automatic_reconnect(self):
    for change, reason in (
      ({"connected": False}, "disconnected"),
      ({"focused": False}, "focus_lost"),
      ({"connected": 1}, "invalid_health_flags"),
      ({"focused": None}, "invalid_health_flags"),
    ):
      with self.subTest(change=change):
        state = ready()
        state.update(**{**packet(0.01), **change})
        state.update(**packet(0.02, square=True))
        self.assert_stopped(state, 0, 0.02, reason)

  def test_invalid_button_levels_and_axes_fail_closed(self):
    cases = (
      ({"levels": {"square": True, "l1": False}}, "invalid_levels"),
      ({"levels": {"square": 1, "l1": False, "estop": False}}, "invalid_levels"),
      ({"levels": None}, "invalid_levels"),
      ({"axes": (0, 0)}, "invalid_axes"),
      ({"axes": (0, 0, 0, 0)}, "invalid_axes"),
      ({"axes": (0, 0, 1.01)}, "invalid_axes"),
      ({"axes": (0, False, 0)}, "invalid_axes"),
      ({"axes": (0, float("nan"), 0)}, "invalid_axes"),
      ({"axes": (0, float("inf"), 0)}, "invalid_axes"),
      ({"axes": "000"}, "invalid_axes"),
    )
    for change, reason in cases:
      with self.subTest(change=change):
        state = ready()
        state.update(**{**packet(0.01), **change})
        self.assert_stopped(state, 0, 0.01, reason)

  def test_estop_beats_simultaneous_square_and_l1(self):
    state = ready()
    state.update(**packet(0.01, square=True, l1=True, estop=True))
    result = self.assert_stopped(state, 0, 0.01, "emergency_stop")
    self.assertEqual(len(result["changes"]), 3)
    state.update(**packet(0.02))
    self.assert_stopped(state, 1, 0.02, "emergency_stop")

  def test_non_neutral_axes_are_reported_and_do_not_reset_initial_baseline(self):
    state = ready()
    state.update(**packet(0.01, axes=(0.0, 0.0, 0.051)))
    result = state.consume(0, 0.01)
    self.assertFalse(result["sticks_neutral"])
    self.assertTrue(result["input"]["baseline_ready"])
    self.assertEqual(result["input"]["axes"], [0.0, 0.0, 0.051])

  def test_packets_and_returned_snapshots_are_not_aliased(self):
    state = ready()
    incoming = packet(0.01, l1=True, axes=[0.0, 0.0, 0.0])
    state.update(**incoming)
    incoming["levels"]["l1"] = False
    incoming["axes"][0] = 1.0
    result = state.consume(0, 0.01)
    self.assertTrue(result["l1"])
    result["input"]["axes"][0] = 1.0
    result["changes"].clear()
    result["l1"] = False
    repeated = state.consume(0, 0.02)
    self.assertTrue(repeated["l1"])
    self.assertEqual(repeated["input"]["axes"], [0.0, 0.0, 0.0])


if __name__ == "__main__":
  unittest.main()
