"""A standalone, main-thread GLFW window over copied simulator state.

Importing this module has no native side effects. The constructor owns GLFW's
lifetime; this backend must not share a process with another GLFW viewer.
Input packets report observations only: the session and LiveInput own control,
timing, safety latches, and history. No simulator method is called here.
"""

from __future__ import annotations

import copy
import math
import threading
import time
from typing import Any, Callable


class LiveDisplay:
  """One private render model and one explicitly selected input device."""

  _active = False

  def __init__(
    self,
    raw: Any,
    *,
    device: str = "keyboard",
    gamepad_id: int | None = None,
    width: int = 960,
    height: int = 720,
    clock: Callable[[], float] = time.monotonic,
    walking: bool = False,
  ) -> None:
    self._main_thread()
    if LiveDisplay._active:
      raise RuntimeError("only one standalone live display may own GLFW")
    if device not in ("keyboard", "gamepad"):
      raise ValueError("device must be keyboard or gamepad")
    if device == "gamepad" and (
      type(gamepad_id) is not int or not 0 <= gamepad_id <= 15
    ):
      raise ValueError("gamepad mode requires an explicit GLFW gamepad id in 0..15")
    if device == "keyboard" and gamepad_id is not None:
      raise ValueError("keyboard mode does not accept a gamepad id")
    if type(width) is not int or type(height) is not int or width < 320 or height < 240:
      raise ValueError("window must be at least 320 by 240 pixels")
    if not callable(clock):
      raise ValueError("clock must be a session-provided callable")
    if type(walking) is not bool:
      raise ValueError("walking input must be explicitly enabled")

    # Native imports occur only when an explicitly requested live session starts.
    import glfw
    import mujoco
    import numpy as np

    self._glfw, self._mj, self._np = glfw, mujoco, np
    self._device, self._gamepad_id, self._clock = device, gamepad_id, clock
    self._walking = walking
    self._window = self._context = self._scene = None
    self._initialized = self._closed = False
    self._connected, self._focused = True, True
    self._window_closed = self._device_lost = False
    self._levels = {"square": False, "l1": False, "estop": False}
    if walking:
      self._levels["walk_enable"] = False
    self._motion_keys: set[int] = set()
    self._escape = False
    self._axes = [0.0, 0.0, 0.0]
    self._updates: list[dict[str, Any]] = []
    self._last_now: float | None = None
    self._callback_error: Exception | None = None
    self._status: dict[str, Any] = {}
    self._guid = None
    self._state: dict[str, Any] = {}
    self._dirty = False
    self._gamepad_api: dict[str, Any] = {}
    LiveDisplay._active = True
    try:
      if device == "gamepad":
        for name in (
          "joystick_is_gamepad",
          "get_joystick_guid",
          "get_gamepad_state",
          "set_joystick_callback",
        ):
          function = getattr(glfw, name, None)
          if not callable(function):
            raise RuntimeError(f"GLFW lacks required gamepad API: {name}")
          self._gamepad_api[name] = function
      self._model = copy.deepcopy(raw.sim.mj_model)
      if self._model is raw.sim.mj_model:
        raise ValueError("display model must be an independent copy")
      self._data = mujoco.MjData(self._model)
      self._copy_state(raw)
      # Match Warp's full transform path without changing the live model.
      for name in ("body_sameframe", "geom_sameframe", "site_sameframe", "body_simple"):
        getattr(self._model, name)[:] = 0
      self._model.stat.extent = 4.0
      self._camera = mujoco.MjvCamera()
      mujoco.mjv_defaultFreeCamera(self._model, self._camera)
      self._camera.type = mujoco.mjtCamera.mjCAMERA_FREE
      self._camera.fixedcamid = self._camera.trackbodyid = -1
      free = np.flatnonzero(self._model.jnt_type == int(mujoco.mjtJoint.mjJNT_FREE))
      if len(free):
        positions = [
          self._state["qpos"][
            int(self._model.jnt_qposadr[j]) : int(self._model.jnt_qposadr[j]) + 3
          ]
          for j in free
        ]
        self._camera.lookat[:] = np.mean(positions, axis=0)
      self._camera.lookat[2] = max(float(self._camera.lookat[2]), 0.12)
      self._camera.azimuth, self._camera.elevation, self._camera.distance = (
        45.0,
        -27.0,
        1.2,
      )
      self._option = mujoco.MjvOption()
      if not glfw.init():
        raise RuntimeError("GLFW initialization failed")
      self._initialized = True
      if device == "gamepad":
        if not glfw.joystick_present(gamepad_id) or not self._gamepad_api[
          "joystick_is_gamepad"
        ](gamepad_id):
          raise ValueError("selected gamepad is absent or has no standard GLFW mapping")
        self._guid = self._gamepad_api["get_joystick_guid"](gamepad_id)
        if not self._guid:
          raise ValueError("selected gamepad has no device identity")
      # Classic MuJoCo rendering requires the default/legacy OpenGL context.
      glfw.default_window_hints()
      glfw.window_hint(glfw.VISIBLE, True)
      self._window = glfw.create_window(
        width, height, "Pupper skateboard — simulation", None, None
      )
      if not self._window:
        raise RuntimeError("GLFW could not create the simulator window")
      glfw.make_context_current(self._window)
      # Session pacing owns the control clock; do not block it on display vsync.
      glfw.swap_interval(0)
      self._scene = mujoco.MjvScene(self._model, maxgeom=10000)
      self._context = mujoco.MjrContext(
        self._model, mujoco.mjtFontScale.mjFONTSCALE_150
      )
      mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_WINDOW, self._context)
      self._focused = bool(glfw.get_window_attrib(self._window, glfw.FOCUSED))
      glfw.set_key_callback(self._window, self._on_key)
      glfw.set_window_focus_callback(self._window, self._on_focus)
      glfw.set_window_close_callback(self._window, self._on_close)
      if device == "gamepad":
        # Do not restore this wrapper's returned previous callback (GLFW's
        # installed Python wrapper has a faulty return value for this setter).
        self._gamepad_api["set_joystick_callback"](self._on_joystick)
    except BaseException:
      self.close()
      raise

  @staticmethod
  def _main_thread():
    if threading.current_thread() is not threading.main_thread():
      raise RuntimeError("live display operations require the main thread")

  def _copy(self, value):
    for method in ("detach", "cpu", "numpy"):
      if hasattr(value, method):
        value = getattr(value, method)()
    result = self._np.array(value, copy=True)
    if result.dtype.kind not in "biuf" or not self._np.isfinite(result).all():
      raise ValueError("display state and model fields must be finite numeric arrays")
    return result

  def _copy_state(self, raw):
    np = self._np
    shapes = {
      "qpos": (self._model.nq,),
      "qvel": (self._model.nv,),
      "act": (self._model.na,),
      "mocap_pos": (self._model.nmocap, 3),
      "mocap_quat": (self._model.nmocap, 4),
    }
    state = {}
    for name, shape in shapes.items():
      if self._model.nmocap == 0 and name in ("mocap_pos", "mocap_quat"):
        # Empty Warp vector arrays may fail in the CPU tensor bridge even on
        # property access. No mocap coordinates exist to read in this model.
        value = np.empty(shape, dtype=state["qpos"].dtype)
      else:
        value = self._copy(getattr(raw.sim.data, name)[0])
      if value.shape != shape:
        raise ValueError(f"incomplete display state: {name}")
      state[name] = value
    now = self._copy(raw.sim.data.time[0])
    if now.shape != ():
      raise ValueError("display time must be a scalar")
    state["time"] = float(now)
    fields = {}
    for name in sorted(raw.sim.expanded_fields):
      if not isinstance(name, str) or not name.isidentifier() or name.startswith("_"):
        raise ValueError("invalid expanded model field name")
      target = getattr(self._model, name, None)
      value = self._copy(getattr(raw.sim.model, name)[0])
      if target is None:
        raise ValueError(f"expanded field is missing from display model: {name}")
      if (
        not isinstance(target, np.ndarray)
        or target.shape != value.shape
        or not np.can_cast(value.dtype, target.dtype, casting="safe")
      ):
        raise ValueError(f"expanded model field cannot be copied: {name}")
      fields[name] = value
    # No partial private update if a source read failed; never write into raw.
    for name, value in fields.items():
      getattr(self._model, name)[:] = value
    for name in shapes:
      getattr(self._data, name)[:] = state[name]
    self._data.time = state["time"]
    self._state = state
    self._dirty = True

  def _snapshot(self):
    now = float(self._clock())
    if not math.isfinite(now) or (self._last_now is not None and now < self._last_now):
      raise ValueError("session clock must be finite and nondecreasing")
    self._last_now = now
    connected = self._connected and not self._window_closed and not self._closed
    return {
      "levels": dict(self._levels),
      "axes": list(self._axes),
      "connected": bool(connected),
      "focused": bool(self._focused),
      "now": now,
    }

  def _queue(self):
    # Exceptions raised inside ctypes callbacks can otherwise be printed and
    # swallowed. Surface them to the session at the next explicit poll.
    try:
      self._updates.append(self._snapshot())
    except Exception as error:
      self._callback_error = error

  def _on_key(self, _window, key, _scancode, action, _mods):
    glfw = self._glfw
    if action not in (glfw.PRESS, glfw.RELEASE) or not self._focused:
      return
    if self._walking and self._device == "keyboard":
      motion = (glfw.KEY_W, glfw.KEY_S, glfw.KEY_A, glfw.KEY_D, glfw.KEY_Q, glfw.KEY_E)
      if key in motion:
        if action == glfw.PRESS:
          self._motion_keys.add(key)
        else:
          self._motion_keys.discard(key)
        held = self._motion_keys
        # Same raw left_x/left_y/right_x convention as a GLFW gamepad.
        self._axes = [
          float((glfw.KEY_D in held) - (glfw.KEY_A in held)),
          float((glfw.KEY_S in held) - (glfw.KEY_W in held)),
          float((glfw.KEY_E in held) - (glfw.KEY_Q in held)),
        ]
        self._queue()
        return
      if key == glfw.KEY_SPACE:
        self._levels["walk_enable"] = action == glfw.PRESS
        self._queue()
        return
    name = {glfw.KEY_M: "square", glfw.KEY_C: "l1", glfw.KEY_ESCAPE: "estop"}.get(key)
    if name is None or (self._device == "gamepad" and name != "estop"):
      return
    pressed = action == glfw.PRESS
    if name == "estop":
      self._escape = pressed
    if self._levels[name] != pressed:
      self._levels[name] = pressed
      self._queue()

  def _on_focus(self, _window, focused):
    focused = bool(focused)
    if focused != self._focused:
      self._focused = focused
      if not focused:
        self._levels = {name: False for name in self._levels}
        self._escape = False
        self._axes = [0.0, 0.0, 0.0]
        self._motion_keys.clear()
      self._queue()

  def _on_close(self, _window):
    if not self._window_closed:
      self._window_closed = True
      self._axes = [0.0, 0.0, 0.0]
      self._queue()

  def _on_joystick(self, identifier, event):
    if identifier == self._gamepad_id and event == self._glfw.DISCONNECTED:
      self._lose_device()

  def _lose_device(self):
    if not self._device_lost:
      self._device_lost = True
      self._connected = False
      self._axes = [0.0, 0.0, 0.0]
      self._levels = {name: False for name in self._levels}
      self._queue()

  def _gamepad(self):
    glfw, identifier = self._glfw, self._gamepad_id
    if self._device_lost:
      return
    if (
      not glfw.joystick_present(identifier)
      or not self._gamepad_api["joystick_is_gamepad"](identifier)
      or self._gamepad_api["get_joystick_guid"](identifier) != self._guid
    ):
      self._lose_device()
      return
    state = self._gamepad_api["get_gamepad_state"](identifier)
    if state is None:
      self._lose_device()
      return
    try:
      axes = [
        float(state.axes[index])
        for index in (
          glfw.GAMEPAD_AXIS_LEFT_X,
          glfw.GAMEPAD_AXIS_LEFT_Y,
          glfw.GAMEPAD_AXIS_RIGHT_X,
        )
      ]
      if any(not math.isfinite(value) or abs(value) > 1 for value in axes):
        raise ValueError("invalid gamepad axes")
      levels = {
        "square": state.buttons[glfw.GAMEPAD_BUTTON_X] == glfw.PRESS,
        "l1": state.buttons[glfw.GAMEPAD_BUTTON_LEFT_BUMPER] == glfw.PRESS,
        "estop": self._escape
        or state.buttons[glfw.GAMEPAD_BUTTON_RIGHT_THUMB] == glfw.PRESS,
      }
      if self._walking:
        levels["walk_enable"] = (
          state.buttons[glfw.GAMEPAD_BUTTON_RIGHT_BUMPER] == glfw.PRESS
        )
    except (AttributeError, IndexError, TypeError, ValueError):
      self._lose_device()
      return
    self._axes, self._levels = axes, levels

  def poll(self):
    """Return ordered edge snapshots followed by exactly one final heartbeat.

    The session feeds only ``updates`` to LiveInput; top-level fields mirror the
    last snapshot for display/convenience and must not be submitted twice.
    """
    self._main_thread()
    if not self._closed:
      self._glfw.poll_events()
      if self._glfw.window_should_close(self._window):
        self._on_close(self._window)
      self._on_focus(
        self._window, self._glfw.get_window_attrib(self._window, self._glfw.FOCUSED)
      )
      if self._device == "gamepad" and not self._window_closed:
        self._gamepad()
    if self._callback_error is not None:
      raise RuntimeError("live input callback failed") from self._callback_error
    final = self._snapshot()
    updates, self._updates = [*self._updates, final], []
    return {**final, "updates": updates}

  def update(self, raw, status):
    """Copy an initial or completed physical state, then redraw privately."""
    self._main_thread()
    if self._closed:
      raise RuntimeError("live display is closed")
    self._copy_state(raw)
    self.redraw(status)

  def _text(self):
    controls = (
      "M: mount   C: confirm   Esc: stop"
      if self._device == "keyboard"
      else "X / Square: mount   LB / L1: confirm   Right stick click / Esc: stop"
    )
    lines = [
      "SIMULATION ONLY - not hardware qualified",
      controls,
      f"Phase: {self._status.get('phase', 'Waiting')}",
    ]
    if self._walking:
      lines.append(
        "Hold Space: walk   W/S: forward/back   A/D: left/right   Q/E: turn"
        if self._device == "keyboard"
        else "Hold RB: walk   Left stick: move   Right stick: turn"
      )
      lines.append("Release walking enable: zero command; stabilization continues")
    elif self._device == "keyboard":
      lines.append("Keyboard motion stays neutral")
    for name, label in (
      ("policy", "Policy"),
      ("training_status", "Mount"),
      ("result", "Result"),
    ):
      if name in self._status:
        lines.append(f"{label}: {self._status[name]}")
    return "\n".join(lines)

  def redraw(self, status=None):
    """Redraw the last private copy; never read the simulator while paused."""
    self._main_thread()
    if self._closed or self._window_closed:
      return
    if status is not None:
      self._status = copy.deepcopy(status)
    scene, context = self._scene, self._context
    if scene is None or context is None:
      raise RuntimeError("live display graphics context is not initialized")
    glfw, mujoco = self._glfw, self._mj
    glfw.make_context_current(self._window)
    width, height = glfw.get_framebuffer_size(self._window)
    if width <= 0 or height <= 0:
      return
    if self._dirty:
      mujoco.mj_forward(self._model, self._data)
      for name, expected in self._state.items():
        if not self._np.array_equal(getattr(self._data, name), expected):
          raise RuntimeError(f"private forward changed copied state: {name}")
      self._dirty = False
    mujoco.mjv_updateScene(
      self._model,
      self._data,
      self._option,
      None,
      self._camera,
      mujoco.mjtCatBit.mjCAT_ALL,
      scene,
    )
    viewport = mujoco.MjrRect(0, 0, width, height)
    mujoco.mjr_render(viewport, scene, context)
    mujoco.mjr_overlay(
      mujoco.mjtFont.mjFONT_NORMAL,
      mujoco.mjtGridPos.mjGRID_TOPLEFT,
      viewport,
      self._text(),
      "",
      context,
    )
    glfw.swap_buffers(self._window)

  def close(self):
    self._main_thread()
    if self._closed:
      return
    self._closed = True
    try:
      if self._window:
        self._glfw.make_context_current(self._window)
      if self._context is not None:
        self._context.free()
        self._context = None
      self._scene = None
    finally:
      try:
        if self._window:
          self._glfw.make_context_current(None)
          self._glfw.destroy_window(self._window)
          self._window = None
      finally:
        try:
          if self._initialized:
            self._glfw.terminate()
        finally:
          self._initialized = False
          LiveDisplay._active = False

  def __enter__(self):
    return self

  def __exit__(self, *_exc):
    self.close()
