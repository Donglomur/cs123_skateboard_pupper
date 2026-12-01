"""Walking frontend tests with fake clocks/devices; no native calls or physics."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "skateboard/tools")]

from board_handoff.live_display import LiveDisplay  # noqa: E402
from board_handoff.live_input import LiveInput  # noqa: E402
from board_handoff.live_session import LiveSession  # noqa: E402
from board_handoff.runtime import Budget  # noqa: E402
from skateboard.tools.teleop_mount.coordinator import OperatorInput  # noqa: E402
from test_board_live_display import FakeGlfw, FakeMujoco, fake_raw  # noqa: E402
from test_board_live_runtime import FakeClock  # noqa: E402


def packet(now, *, enable=False, square=False, l1=False, axes=(0.0, 0.0, 0.0)):
  return {
    "levels": {"square": square, "l1": l1, "estop": False, "walk_enable": enable},
    "axes": axes,
    "connected": True,
    "focused": True,
    "now": now,
  }


class WalkingInputTests(unittest.TestCase):
  def test_extra_enable_field_is_strictly_opt_in(self):
    nominal = LiveInput()
    nominal.update(**packet(0.0))
    self.assertEqual(nominal.stop_reason, "invalid_levels")
    walking = LiveInput(walking=True)
    invalid = packet(0.0)
    del invalid["levels"]["walk_enable"]
    walking.update(**invalid)
    self.assertEqual(walking.stop_reason, "invalid_levels")
    for invalid_enable in (1, None, "true"):
      walking = LiveInput(walking=True)
      invalid = packet(0.0)
      invalid["levels"]["walk_enable"] = invalid_enable
      walking.update(**invalid)
      self.assertEqual(walking.stop_reason, "invalid_levels")

  def test_enable_is_level_not_a_queued_tap_and_release_preserves_raw_axes(self):
    state = LiveInput(walking=True)
    state.update(**packet(0.0))
    state.update(**packet(0.01, enable=True, axes=(0.2, -0.4, 0.6)))
    active = state.consume(0, 0.01)
    self.assertTrue(active["walk_enable"])
    self.assertEqual(active["input"]["axes"], [0.2, -0.4, 0.6])
    state.update(**packet(0.02, axes=(0.2, -0.4, 0.6)))
    released = state.consume(1, 0.02)
    self.assertFalse(released["walk_enable"])
    self.assertEqual(released["input"]["axes"], [0.2, -0.4, 0.6])
    state.update(**packet(0.03, enable=True))
    state.update(**packet(0.04))
    self.assertFalse(state.consume(2, 0.04)["walk_enable"])

  def test_initial_enable_requires_a_released_neutral_baseline(self):
    state = LiveInput(walking=True)
    state.update(**packet(0.0, enable=True))
    self.assertFalse(state.consume(0, 0.0)["walk_enable"])
    state.update(**packet(0.02))
    state.consume(1, 0.02)
    state.update(**packet(0.04, enable=True))
    self.assertTrue(state.consume(2, 0.04)["walk_enable"])

  def test_health_fault_cancels_enable_and_latches(self):
    for change, reason in (
      ({"focused": False}, "focus_lost"),
      ({"connected": False}, "disconnected"),
    ):
      with self.subTest(reason=reason):
        state = LiveInput(walking=True)
        state.update(**packet(0.0))
        state.update(**packet(0.02, enable=True))
        self.assertTrue(state.consume(0, 0.02)["walk_enable"])
        state.update(**{**packet(0.03, enable=True), **change})
        stopped = state.consume(1, 0.03)
        self.assertTrue(stopped["estop"])
        self.assertFalse(stopped["walk_enable"])
        self.assertEqual(stopped["stop_reason"], reason)
        state.update(**packet(0.04, enable=True))
        self.assertFalse(state.consume(2, 0.04)["walk_enable"])
    stale = LiveInput(walking=True)
    stale.update(**packet(0.0))
    stale.update(**packet(0.01, enable=True))
    self.assertTrue(stale.consume(0, 0.01)["walk_enable"])
    self.assertFalse(stale.consume(1, 0.261)["walk_enable"])
    self.assertEqual(stale.stop_reason, "stale_input")


class WalkingDisplayTests(unittest.TestCase):
  def setUp(self):
    log = []
    self.glfw, self.mj = FakeGlfw(log), FakeMujoco(log)
    for name, value in {
      "KEY_W": 87,
      "KEY_S": 83,
      "KEY_A": 65,
      "KEY_D": 68,
      "KEY_Q": 81,
      "KEY_E": 69,
      "KEY_SPACE": 32,
      "GAMEPAD_BUTTON_RIGHT_BUMPER": 5,
    }.items():
      setattr(self.glfw, name, value)
    self.modules = patch.dict(sys.modules, {"glfw": self.glfw, "mujoco": self.mj})
    self.modules.start()
    self.addCleanup(self.modules.stop)
    self.display = None

  def create(self, **kwargs):
    self.display = LiveDisplay(fake_raw(), walking=True, clock=lambda: 1.0, **kwargs)
    self.addCleanup(self.display.close)
    return self.display

  def key(self, name, pressed):
    self.glfw.callbacks["key"](
      None,
      getattr(self.glfw, name),
      0,
      self.glfw.PRESS if pressed else self.glfw.RELEASE,
      0,
    )

  def test_keyboard_combines_axes_and_opposite_keys_without_sticking(self):
    display = self.create()
    for name in ("KEY_W", "KEY_A", "KEY_Q", "KEY_SPACE", "KEY_M", "KEY_C"):
      self.key(name, True)
    sample = display.poll()
    self.assertEqual(sample["axes"], [-1.0, -1.0, -1.0])
    self.assertTrue(sample["levels"]["walk_enable"])
    self.assertTrue(sample["levels"]["square"] and sample["levels"]["l1"])
    for name in ("KEY_S", "KEY_D", "KEY_E"):
      self.key(name, True)
    self.assertEqual(display.poll()["axes"], [0.0, 0.0, 0.0])
    for name in ("KEY_S", "KEY_D", "KEY_E"):
      self.key(name, False)
    self.assertEqual(display.poll()["axes"], [-1.0, -1.0, -1.0])
    self.key("KEY_SPACE", False)
    self.assertFalse(display.poll()["levels"]["walk_enable"])
    self.assertIn("Hold Space", display._text())

  def test_focus_clears_motion_keys_and_enable(self):
    display = self.create()
    self.key("KEY_W", True)
    self.key("KEY_SPACE", True)
    self.glfw.callbacks["focus"](None, False)
    self.glfw.callbacks["focus"](None, True)
    self.key("KEY_A", True)
    sample = display.poll()
    self.assertEqual(sample["axes"], [-1.0, 0.0, 0.0])
    self.assertFalse(sample["levels"]["walk_enable"])

  def test_gamepad_retains_raw_axes_and_existing_buttons_plus_rb(self):
    display = self.create(device="gamepad", gamepad_id=3)
    self.glfw.state.axes = [0.2, -0.4, 0.6, 0.9, 0.0, 0.0]
    for index in (2, 4, 5, 10):
      self.glfw.state.buttons[index] = self.glfw.PRESS
    sample = display.poll()
    self.assertEqual(sample["axes"], [0.2, -0.4, 0.6])
    self.assertTrue(all(sample["levels"].values()))
    self.assertIn("Hold RB", display._text())


class WalkingFakeDisplay:
  def __init__(self, raw, *, device, gamepad_id, clock, walking):
    if walking is not True:
      raise AssertionError("walking display was not explicitly selected")
    self.clock = clock
    self.current = packet(clock())
    self.polls = self.updates = 0

  def poll(self):
    self.polls += 1
    return {"updates": [{**self.current, "now": self.clock()}]}

  def update(self, *_args):
    self.updates += 1

  def close(self):
    pass


class WalkingSessionTests(unittest.TestCase):
  def session(self):
    temporary = tempfile.TemporaryDirectory()
    self.addCleanup(temporary.cleanup)
    self.clock = FakeClock()
    self.budget = Budget(
      {"max_wall_seconds": 300.0, "max_control_steps": 650, "max_physics_steps": 3250},
      clock=self.clock,
    )
    self.report = {"rider_label": "v6"}
    session = LiveSession(
      object(),
      SimpleNamespace(
        entry_mode="walking-preparation",
        output_dir=Path(temporary.name),
        live_device="keyboard",
        gamepad_id=None,
      ),
      self.budget,
      self.report,
      None,
      clock=self.clock,
      sleep=self.clock.sleep,
      display_factory=WalkingFakeDisplay,
    )
    self.addCleanup(session.close)
    self.display = session.display
    return session

  def test_operator_mapping_is_exact_consumed_sample_without_poll_or_clock(self):
    session = self.session()
    session.advance(0, mount_ready=False)
    self.display.current = packet(0.0, enable=True, axes=(0.2, -0.4, 0.6), l1=True)
    sample = session.advance(1, mount_ready=False)
    polls = self.display.polls
    with patch.object(session, "clock", side_effect=AssertionError("extra clock read")):
      operator = session.operator_input(sample)
    self.assertIsInstance(operator, OperatorInput)
    self.assertEqual(operator.sticks, (0.4, -0.2, -0.6))
    self.assertTrue(operator.walk_enable and operator.confirm)
    self.assertEqual(operator.time_s, sample["input"]["last_update_monotonic_s"])
    self.assertEqual(self.display.polls, polls)
    self.assertEqual((self.budget.control_steps, self.budget.physics_steps), (0, 0))
    session.close()
    self.assertEqual(self.report["live_input"]["paused_wait_wall_seconds"], 0.0)
    self.assertIn("walking_mapping", self.report["live_input"])

  def test_startup_mount_is_discarded_without_pausing_then_fresh_edge_accepted(self):
    session = self.session()
    session.advance(0, mount_ready=False)
    self.display.current = packet(0.0, square=True)
    self.assertFalse(session.advance(1, mount_ready=False)["square"])
    self.assertFalse(session.advance(2, mount_ready=True)["square"])
    self.assertFalse(session.advance(3, mount_ready=True)["square"])
    self.display.current = packet(0.0)
    self.assertFalse(session.advance(4, mount_ready=True)["square"])
    self.display.current = packet(0.0, square=True)
    fresh = session.advance(5, mount_ready=True)
    self.assertTrue(session.operator_input(fresh).mount)
    self.assertEqual(fresh["rises"], ["square"])
    self.assertEqual(session._waiting_wall_s, 0.0)
    self.assertEqual((self.budget.control_steps, self.budget.physics_steps), (0, 0))
    with self.assertRaisesRegex(ValueError, "must not pause"):
      session.wait_square(6)

  def test_walking_requires_explicit_monotonic_startup_readiness(self):
    session = self.session()
    with self.assertRaisesRegex(ValueError, "startup-complete"):
      session.advance(0)
    session.advance(0, mount_ready=True)
    with self.assertRaisesRegex(ValueError, "cannot be revoked"):
      session.advance(1, mount_ready=False)

  def test_operator_rejects_previous_tick_and_stalled_pump_stops_before_poll(self):
    session = self.session()
    old = session.advance(0, mount_ready=False)
    session.advance(1, mount_ready=False)
    with self.assertRaisesRegex(ValueError, "current consumed"):
      session.operator_input(old)
    polls = self.display.polls
    self.clock.now += 0.251
    with self.assertRaisesRegex(InterruptedError, "stale_input"):
      session.advance(2, mount_ready=False)
    self.assertEqual(self.display.polls, polls)


if __name__ == "__main__":
  unittest.main()
