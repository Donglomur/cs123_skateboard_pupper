"""Fake GLFW/MuJoCo backend tests: no native imports, window, or simulation."""

from __future__ import annotations

import builtins
import importlib
import importlib.util
import sys
import threading
import types
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

TOOLS = Path(__file__).resolve().parents[1] / "skateboard/tools"
sys.path.insert(0, str(TOOLS))
module = importlib.import_module("board_handoff.live_display")


def forbidden(*_args, **_kwargs):
  raise AssertionError("display attempted simulator or physics operation")


class FakeRaw(types.SimpleNamespace):
  def __getattribute__(self, name):
    if name not in ("__dict__", "__class__", "blocked") and self.__dict__.get(
      "blocked", False
    ):
      raise AssertionError(f"live simulator read while paused: {name}")
    return super().__getattribute__(name)


class PoisonedMocapData(types.SimpleNamespace):
  def __getattribute__(self, name):
    if name in ("mocap_pos", "mocap_quat"):
      raise AssertionError(f"mocap property was accessed: {name}")
    return super().__getattribute__(name)


def fake_raw():
  model = types.SimpleNamespace(
    nq=33,
    nv=31,
    na=2,
    nmocap=1,
    body_sameframe=np.ones(4, np.int32),
    geom_sameframe=np.ones(4, np.int32),
    site_sameframe=np.ones(4, np.int32),
    body_simple=np.ones(4, np.int32),
    jnt_type=np.asarray([0, *([3] * 12), 0, *([3] * 7)], np.int32),
    jnt_qposadr=np.asarray([0, *range(7, 19), 19, *range(26, 33)], np.int32),
    actuator_gainprm=np.zeros((12, 10)),
    geom_friction=np.ones((4, 3)),
    stat=types.SimpleNamespace(extent=15.0),
  )
  data = types.SimpleNamespace(
    qpos=np.arange(33, dtype=np.float32)[None] * 0.001,
    qvel=np.arange(31, dtype=np.float32)[None] * -0.003,
    act=np.asarray([[0.3, 0.7]], np.float32),
    mocap_pos=np.asarray([[[0.1, 0.2, 0.3]]], np.float32),
    mocap_quat=np.asarray([[[1.0, 0.0, 0.0, 0.0]]], np.float32),
    time=np.asarray([0.123], np.float32),
  )
  live = types.SimpleNamespace(
    actuator_gainprm=np.full((1, 12, 10), 3, np.float32),
    geom_friction=np.full((1, 4, 3), 0.8, np.float32),
  )
  sim = types.SimpleNamespace(
    mj_model=model,
    data=data,
    model=live,
    expanded_fields={"actuator_gainprm", "geom_friction"},
    step=forbidden,
    forward=forbidden,
    reset=forbidden,
    sense=forbidden,
  )
  return FakeRaw(
    sim=sim,
    step=forbidden,
    reset=forbidden,
    get_observations=forbidden,
    observation_manager=types.SimpleNamespace(compute=forbidden),
  )


class FakeGlfw:
  PRESS, RELEASE, REPEAT = 1, 0, 2
  KEY_M, KEY_C, KEY_ESCAPE = 77, 67, 256
  GAMEPAD_AXIS_LEFT_X, GAMEPAD_AXIS_LEFT_Y, GAMEPAD_AXIS_RIGHT_X = 0, 1, 2
  GAMEPAD_BUTTON_X, GAMEPAD_BUTTON_LEFT_BUMPER, GAMEPAD_BUTTON_RIGHT_THUMB = 2, 4, 10
  DISCONNECTED, CONNECTED, FOCUSED, VISIBLE = 0x40002, 0x40001, 0x20001, 0x20004

  def __init__(self, log):
    self.log = log
    self.events = []
    self.callbacks: dict[str, Any] = {}
    self.focused, self.should_close = True, False
    self.present, self.mapped, self.guid = True, True, "selected-device"
    self.state: Any = types.SimpleNamespace(buttons=[0] * 15, axes=[0.0] * 6)
    self.framebuffer: tuple[int, int] = (1920, 1440)
    self.init_result, self.window_result = True, object()
    self.read_ids = []

  def init(self):
    self.log.append("init")
    return self.init_result

  def default_window_hints(self):
    self.log.append("default_hints")

  def window_hint(self, key, value):
    self.log.append(("hint", key, value))

  def create_window(self, *_args):
    self.log.append("create_window")
    return self.window_result

  def make_context_current(self, window):
    self.log.append("current" if window is not None else "detach")

  def swap_interval(self, interval):
    self.log.append(("swap_interval", interval))

  def get_window_attrib(self, _window, _attribute):
    return self.focused

  def set_key_callback(self, _window, callback):
    self.callbacks["key"] = callback

  def set_window_focus_callback(self, _window, callback):
    self.callbacks["focus"] = callback

  def set_window_close_callback(self, _window, callback):
    self.callbacks["close"] = callback

  def set_joystick_callback(self, callback):
    self.callbacks["joystick"] = callback
    return forbidden  # Installed wrapper's returned previous callback is unusable.

  def poll_events(self):
    events, self.events = self.events, []
    for callback in events:
      callback()

  def window_should_close(self, _window):
    return self.should_close

  def joystick_present(self, identifier):
    self.read_ids.append(identifier)
    return self.present

  def joystick_is_gamepad(self, identifier):
    self.read_ids.append(identifier)
    return self.mapped

  def get_joystick_guid(self, identifier):
    self.read_ids.append(identifier)
    return self.guid

  def get_gamepad_state(self, identifier):
    self.read_ids.append(identifier)
    return self.state

  def get_framebuffer_size(self, _window):
    return self.framebuffer

  def swap_buffers(self, _window):
    self.log.append("swap")

  def destroy_window(self, _window):
    self.log.append("destroy")

  def terminate(self):
    self.log.append("terminate")


class FakeMujoco:
  def __init__(self, log):
    self.log = log
    self.mjtCamera = types.SimpleNamespace(mjCAMERA_FREE=0)
    self.mjtJoint = types.SimpleNamespace(mjJNT_FREE=0)
    self.mjtFontScale = types.SimpleNamespace(mjFONTSCALE_150=150)
    self.mjtFont = types.SimpleNamespace(mjFONT_NORMAL=0)
    self.mjtFramebuffer = types.SimpleNamespace(mjFB_WINDOW=0)
    self.mjtCatBit = types.SimpleNamespace(mjCAT_ALL=7)
    self.mjtGridPos = types.SimpleNamespace(mjGRID_TOPLEFT=0)
    self.mj_step = self.mj_resetData = forbidden
    self.forward_count = 0
    self.overlays = []
    self.viewports = []

  def MjData(self, model):
    return types.SimpleNamespace(
      qpos=np.zeros(model.nq),
      qvel=np.zeros(model.nv),
      act=np.zeros(model.na),
      mocap_pos=np.zeros((model.nmocap, 3)),
      mocap_quat=np.zeros((model.nmocap, 4)),
      time=0.0,
    )

  def MjvCamera(self):
    return types.SimpleNamespace(lookat=np.zeros(3))

  def mjv_defaultFreeCamera(self, *_args):
    pass

  def MjvOption(self):
    return object()

  def MjvScene(self, model, maxgeom):
    return object()  # No invented .free() API.

  def MjrContext(self, model, scale):
    self.log.append(("context", scale))
    return types.SimpleNamespace(free=lambda: self.log.append("context_free"))

  def mjr_setBuffer(self, buffer, _context):
    self.log.append(("buffer", buffer))

  def mj_forward(self, model, data):
    self.forward_count += 1
    self.log.append("private_forward")

  def mjv_updateScene(self, *_args):
    self.log.append("scene_update")

  def MjrRect(self, x, y, width, height):
    self.viewports.append((x, y, width, height))
    return self.viewports[-1]

  def mjr_render(self, *_args):
    self.log.append("render")

  def mjr_overlay(self, _font, _position, _viewport, text, _text2, _context):
    self.overlays.append(text)


class LiveDisplayTests(unittest.TestCase):
  def setUp(self):
    self.log = []
    self.glfw, self.mj = FakeGlfw(self.log), FakeMujoco(self.log)
    self.module_patch = patch.dict(sys.modules, {"glfw": self.glfw, "mujoco": self.mj})
    self.module_patch.start()
    self.addCleanup(self.module_patch.stop)
    self.raw = fake_raw()
    self.now = 1.0
    self.display = None

  def tearDown(self):
    if self.display is not None:
      self.display.close()

  def create(self, **kwargs):
    self.display = module.LiveDisplay(self.raw, clock=lambda: self.now, **kwargs)
    return self.display

  def key(self, key, action):
    self.glfw.callbacks["key"](self.glfw.window_result, key, 0, action, 0)

  def test_import_has_no_native_dependencies(self):
    original = builtins.__import__

    def guarded(name, *args, **kwargs):
      if name.split(".")[0] in {"mujoco", "glfw", "numpy", "mjlab", "torch"}:
        raise AssertionError("native import during module load")
      return original(name, *args, **kwargs)

    spec = importlib.util.spec_from_file_location(
      "lazy_live_display", TOOLS / "board_handoff/live_display.py"
    )
    assert spec is not None and spec.loader is not None
    loaded = importlib.util.module_from_spec(spec)
    with patch.object(builtins, "__import__", guarded):
      spec.loader.exec_module(loaded)

  def test_private_copies_full_state_and_all_expanded_fields(self):
    display = self.create()
    self.assertIsNot(display._model, self.raw.sim.mj_model)
    for name in ("qpos", "qvel", "act", "mocap_pos", "mocap_quat"):
      np.testing.assert_array_equal(
        getattr(display._data, name), getattr(self.raw.sim.data, name)[0]
      )
      self.assertFalse(
        np.shares_memory(getattr(display._data, name), getattr(self.raw.sim.data, name))
      )
    self.assertEqual(display._data.time, float(self.raw.sim.data.time[0]))
    np.testing.assert_array_equal(
      display._model.actuator_gainprm, self.raw.sim.model.actuator_gainprm[0]
    )
    self.assertTrue(np.all(self.raw.sim.mj_model.actuator_gainprm == 0))
    self.assertTrue(np.all(self.raw.sim.mj_model.body_sameframe == 1))
    self.assertEqual(self.raw.sim.mj_model.stat.extent, 15.0)
    self.raw.sim.data.qpos[0, -1] = 99
    self.assertNotEqual(display._data.qpos[-1], 99)

  def test_update_copies_new_state_and_redraw_never_reads_live_raw(self):
    display = self.create()
    self.raw.sim.data.qpos[0, -1] = 2
    self.raw.sim.model.actuator_gainprm[:] = 4
    display.update(self.raw, {"phase": "Mounting", "training_status": "untrained"})
    self.assertEqual(display._data.qpos[-1], 2)
    self.assertTrue(np.all(display._model.actuator_gainprm == 4))
    self.raw.blocked = True
    display.redraw({"phase": "Waiting for mount"})
    display.poll()
    self.assertEqual(self.mj.forward_count, 1)
    self.assertEqual(self.mj.viewports[-1], (0, 0, 1920, 1440))
    self.assertIn("Waiting for mount", self.mj.overlays[-1])

  def test_zero_mocap_never_touches_poisoned_properties(self):
    self.raw.sim.mj_model.nmocap = 0
    self.raw.sim.data = PoisonedMocapData(**vars(self.raw.sim.data))
    before = {name: value.copy() for name, value in vars(self.raw.sim.data).items()}
    display = self.create()
    display.update(self.raw, {"phase": "Waiting"})
    self.assertEqual(display._data.mocap_pos.shape, (0, 3))
    self.assertEqual(display._data.mocap_quat.shape, (0, 4))
    for name in ("mocap_pos", "mocap_quat"):
      self.assertEqual(display._state[name].dtype, self.raw.sim.data.qpos.dtype)
    for name, previous in before.items():
      np.testing.assert_array_equal(vars(self.raw.sim.data)[name], previous)
    np.testing.assert_array_equal(display._data.qpos, before["qpos"][0])

  def test_positive_mocap_copies_actual_updated_values_without_source_writes(self):
    display = self.create()
    self.raw.sim.data.mocap_pos[0, 0] = [0.7, -0.2, 0.5]
    self.raw.sim.data.mocap_quat[0, 0] = [0.0, 1.0, 0.0, 0.0]
    before = {name: value.copy() for name, value in vars(self.raw.sim.data).items()}
    display.update(self.raw, {"phase": "Waiting"})
    for name in ("mocap_pos", "mocap_quat"):
      np.testing.assert_array_equal(getattr(display._data, name), before[name][0])
      self.assertFalse(
        np.shares_memory(display._state[name], vars(self.raw.sim.data)[name])
      )
    for name, previous in before.items():
      np.testing.assert_array_equal(vars(self.raw.sim.data)[name], previous)

  def test_positive_mocap_does_not_bypass_unreadable_properties(self):
    self.raw.sim.data = PoisonedMocapData(**vars(self.raw.sim.data))
    with self.assertRaisesRegex(AssertionError, "mocap property was accessed"):
      self.create()

  def test_positive_mocap_rejects_missing_coordinates_or_nonfinite_values(self):
    for name, invalid in (
      ("mocap_pos", np.empty((1, 0), np.float32)),
      ("mocap_quat", np.empty((1, 0, 4), np.float32)),
      ("mocap_pos", np.full((1, 1, 3), np.nan, np.float32)),
      ("mocap_quat", np.full((1, 1, 4), np.inf, np.float32)),
    ):
      with self.subTest(name=name, shape=invalid.shape):
        self.raw = fake_raw()
        setattr(self.raw.sim.data, name, invalid)
        before = {key: value.copy() for key, value in vars(self.raw.sim.data).items()}
        with self.assertRaisesRegex(ValueError, "incomplete display state|finite"):
          self.create()
        for key, previous in before.items():
          np.testing.assert_array_equal(vars(self.raw.sim.data)[key], previous)

  def test_quick_keyboard_tap_keeps_both_edges_and_final_heartbeat(self):
    display = self.create()
    self.glfw.events = [
      lambda: self.key(self.glfw.KEY_M, self.glfw.PRESS),
      lambda: self.key(self.glfw.KEY_M, self.glfw.REPEAT),
      lambda: self.key(self.glfw.KEY_M, self.glfw.RELEASE),
    ]
    packet = display.poll()
    self.assertEqual(
      [item["levels"]["square"] for item in packet["updates"]], [True, False, False]
    )
    self.assertEqual(packet["axes"], [0.0, 0.0, 0.0])
    self.assertTrue(
      all(
        set(item) == {"levels", "axes", "connected", "focused", "now"}
        for item in packet["updates"]
      )
    )
    self.assertEqual(len(display.poll()["updates"]), 1)

  def test_packets_integrate_with_live_input_without_losing_a_tap(self):
    core_module = importlib.import_module("board_handoff.live_input")
    core = core_module.LiveInput()
    display = self.create()
    for packet in display.poll()["updates"]:
      core.update(**packet)
    core.begin_mount_wait()
    self.now = 1.02
    self.key(self.glfw.KEY_M, self.glfw.PRESS)
    self.key(self.glfw.KEY_M, self.glfw.RELEASE)
    for packet in display.poll()["updates"]:
      core.update(**packet)
    self.assertTrue(core.mount_requested)
    result = core.consume(0, self.now)
    self.assertTrue(result["square"])
    self.assertEqual(result["rises"], ["square"])
    self.assertFalse(core.consume(1, self.now)["square"])
    self.glfw.callbacks["focus"](None, False)
    self.glfw.callbacks["focus"](None, True)
    for packet in display.poll()["updates"]:
      core.update(**packet)
    stopped = core.consume(2, self.now)
    self.assertTrue(stopped["estop"])
    self.assertEqual(stopped["stop_reason"], "focus_lost")

  def test_confirm_and_estop_are_levels_not_repeat_events(self):
    display = self.create()
    self.key(self.glfw.KEY_C, self.glfw.PRESS)
    self.key(self.glfw.KEY_ESCAPE, self.glfw.PRESS)
    packet = display.poll()
    self.assertTrue(packet["levels"]["l1"])
    self.assertTrue(packet["levels"]["estop"])
    self.key(self.glfw.KEY_ESCAPE, self.glfw.RELEASE)
    self.assertFalse(display.poll()["levels"]["estop"])

  def test_focus_loss_then_regain_before_poll_remains_fault_packet(self):
    display = self.create()
    self.glfw.events = [
      lambda: self.glfw.callbacks["focus"](None, False),
      lambda: self.glfw.callbacks["focus"](None, True),
    ]
    packets = display.poll()["updates"]
    self.assertEqual([item["focused"] for item in packets], [False, True, True])
    self.assertTrue(packets[0]["connected"])

  def test_window_close_is_reported_without_further_render(self):
    display = self.create()
    self.glfw.events = [lambda: self.glfw.callbacks["close"](None)]
    packet = display.poll()
    self.assertFalse(packet["connected"])
    display.redraw()
    self.assertNotIn("render", self.log)

  def test_gamepad_mapping_axes_buttons_and_explicit_selection(self):
    display = self.create(device="gamepad", gamepad_id=4)
    self.glfw.state.axes = [0.2, -0.4, 0.7, -0.9, 0.0, 0.0]
    for index in (2, 4, 10):
      self.glfw.state.buttons[index] = self.glfw.PRESS
    packet = display.poll()
    self.assertEqual(packet["axes"], [0.2, -0.4, 0.7])
    self.assertTrue(all(packet["levels"].values()))
    self.assertEqual(set(self.glfw.read_ids), {4})

  def test_gamepad_disconnect_then_reconnect_is_not_adopted(self):
    display = self.create(device="gamepad", gamepad_id=3)
    self.glfw.events = [
      lambda: self.glfw.callbacks["joystick"](3, self.glfw.DISCONNECTED),
      lambda: self.glfw.callbacks["joystick"](3, self.glfw.CONNECTED),
    ]
    self.assertFalse(display.poll()["connected"])
    self.assertFalse(display.poll()["connected"])
    self.assertEqual(display.poll()["axes"], [0.0, 0.0, 0.0])

  def test_none_unmapped_guid_change_and_nonfinite_gamepad_poll_fault(self):
    for mutation in ("none", "mapping", "guid", "nan"):
      with self.subTest(mutation=mutation):
        self.glfw.mapped, self.glfw.guid = True, "selected-device"
        self.glfw.state = types.SimpleNamespace(buttons=[0] * 15, axes=[0.0] * 6)
        display = self.create(device="gamepad", gamepad_id=2)
        if mutation == "none":
          self.glfw.state = None
        elif mutation == "mapping":
          self.glfw.mapped = False
        elif mutation == "guid":
          self.glfw.guid = "different-device"
        else:
          self.glfw.state.axes[0] = float("nan")
        self.assertFalse(display.poll()["connected"])
        display.close()

  def test_absent_or_unmapped_gamepad_fails_before_window_creation(self):
    self.glfw.mapped = False
    with self.assertRaisesRegex(ValueError, "absent or has no"):
      self.create(device="gamepad", gamepad_id=1)
    self.assertNotIn("create_window", self.log)
    self.assertIn("terminate", self.log)

  def test_invalid_selection_and_nonmain_thread_make_no_native_calls(self):
    for kwargs in (
      {"device": "gamepad"},
      {"device": "gamepad", "gamepad_id": True},
      {"device": "keyboard", "gamepad_id": 0},
    ):
      with self.assertRaises(ValueError):
        self.create(**kwargs)
    errors = []

    def attempt():
      try:
        self.create()
      except RuntimeError as error:
        errors.append(str(error))

    thread = threading.Thread(target=attempt)
    thread.start()
    thread.join()
    self.assertEqual(len(errors), 1)
    self.assertEqual(self.log, [])

  def test_minimized_window_does_not_forward_or_render(self):
    display = self.create()
    self.glfw.framebuffer = (0, 0)
    display.redraw()
    self.assertEqual(self.mj.forward_count, 0)
    self.assertNotIn("render", self.log)

  def test_cleanup_order_is_idempotent_and_does_not_free_scene(self):
    display = self.create()
    display.close()
    tail = self.log[-5:]
    self.assertEqual(
      tail, ["current", "context_free", "detach", "destroy", "terminate"]
    )
    display.close()
    self.assertEqual(self.log[-5:], tail)
    self.assertFalse(display.poll()["connected"])

  def test_partial_initialization_failure_releases_glfw(self):
    self.glfw.window_result = None
    with self.assertRaisesRegex(RuntimeError, "could not create"):
      self.create()
    self.assertEqual(self.log[-1], "terminate")
    self.assertFalse(module.LiveDisplay._active)

  def test_second_window_is_refused(self):
    self.create()
    with self.assertRaisesRegex(RuntimeError, "only one"):
      module.LiveDisplay(self.raw)

  def test_callback_clock_error_is_not_silently_swallowed(self):
    display = self.create()
    display.poll()
    self.now = 0.5
    self.key(self.glfw.KEY_M, self.glfw.PRESS)
    with self.assertRaisesRegex(RuntimeError, "callback failed"):
      display.poll()

  def test_bad_state_rejects_before_any_live_write_or_partial_private_copy(self):
    display = self.create()
    before = display._data.qpos.copy()
    self.raw.sim.data.qpos[:] = 0.9
    self.raw.sim.model.geom_friction[0, 0, 0] = np.nan
    with self.assertRaisesRegex(ValueError, "finite"):
      display.update(self.raw, {})
    np.testing.assert_array_equal(display._data.qpos, before)
    self.assertTrue(np.all(self.raw.sim.data.qpos == np.float32(0.9)))


if __name__ == "__main__":
  unittest.main()
