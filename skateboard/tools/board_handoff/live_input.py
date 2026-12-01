"""Pure live-button sampling; no device, clock, controller, or simulator access.

The caller supplies ordered device packets on one thread and consumes exactly
once per control tick. Axes are [left_x, left_y, right_x], excluding triggers.
Device poll timestamps establish adapter health, not fresh HID packet arrival.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from typing import Any, cast

_BUTTONS = ("square", "l1", "estop")


def _number(value: object) -> float | None:
  if isinstance(value, bool) or not isinstance(value, (int, float)):
    return None
  try:
    result = float(value)
  except OverflowError:
    return None
  return result if math.isfinite(result) else None


class LiveInput:
  """Latch input faults and expose levels suitable for the C++ edge detector.

  A quick press/release yields one tick of pressed level. Taps without an
  intervening consumed release are coalesced, never queued for a later READY
  state. Raw transitions remain in ``changes``, with their original timestamps.
  A release/repress of a held output between ticks is suppressed until another
  observed release, because the controller did not observe that release.
  """

  def __init__(
    self,
    *,
    stale_after_s: float = 0.25,
    neutral_threshold: float = 0.05,
    walking: bool = False,
  ) -> None:
    stale, neutral = _number(stale_after_s), _number(neutral_threshold)
    if stale is None or stale <= 0 or neutral is None or not 0 <= neutral <= 1:
      raise ValueError("invalid live-input freshness or neutral threshold")
    if type(walking) is not bool:
      raise ValueError("walking input must be explicitly enabled")
    self.walking = walking
    self._buttons = (*_BUTTONS, "walk_enable") if walking else _BUTTONS
    self.stale_after_s = stale
    self.neutral_threshold = neutral
    self.stop_reason: str | None = None
    self._last_clock: float | None = None
    self._last_update: float | None = None
    self._sequence = 0
    self._levels: dict[str, bool] = dict.fromkeys(self._buttons, False)
    self._axes = (0.0, 0.0, 0.0)
    self._connected = False
    self._focused = False
    self._baseline_ready = False
    self._mount_wait = False
    self._mount_requested = False
    self._square_armed = False
    self._pending: list[dict[str, Any]] = []
    self._suppressed = {"square": False, "l1": False}
    self._last_tick: int = -1
    self._last_snapshot: dict[str, Any] | None = None

  def _stop(self, reason: str) -> None:
    if self.stop_reason is None:
      self.stop_reason = reason

  def _clock(self, now: object) -> float | None:
    stamp = _number(now)
    if stamp is None or stamp < 0:
      self._stop("invalid_clock")
      return None
    if self._last_clock is not None and stamp < self._last_clock:
      self._stop("backwards_clock")
      return None
    self._last_clock = stamp
    return stamp

  def _fresh(self, now: float) -> bool:
    if self._last_update is not None and now - self._last_update > self.stale_after_s:
      self._stop("stale_input")
    return self.stop_reason is None

  def check_health(self, now: object) -> str | None:
    """Check health without consuming transitions, including while paused."""
    stamp = self._clock(now)
    if stamp is not None:
      self._fresh(stamp)
    if self._last_update is None:
      self._stop("input_not_initialized")
    return self.stop_reason

  def age(self, now: object) -> float:
    """Return adapter sample age; checking it also latches invalid health."""
    self.check_health(now)
    stamp = _number(now)
    return (
      max(0.0, stamp - self._last_update)
      if stamp is not None and self._last_update is not None
      else self.stale_after_s + 1.0
    )

  @property
  def mount_requested(self) -> bool:
    """An eligible Square edge is waiting; reading this never consumes it."""
    return self._mount_requested and self.stop_reason is None

  def update(
    self,
    levels: object,
    axes: object,
    connected: object,
    focused: object,
    now: object,
  ) -> None:
    """Accept one packet; invalid packets latch a stop instead of raising."""
    stamp = self._clock(now)
    if stamp is None or not self._fresh(stamp):
      return
    if type(connected) is not bool or type(focused) is not bool:
      self._stop("invalid_health_flags")
      return
    self._connected, self._focused = connected, focused
    if not connected:
      self._stop("disconnected")
      return
    if not focused:
      self._stop("focus_lost")
      return
    if not isinstance(levels, Mapping):
      self._stop("invalid_levels")
      return
    button_levels = cast(Mapping[str, object], levels)
    if set(button_levels) != set(self._buttons) or any(
      type(button_levels[name]) is not bool for name in self._buttons
    ):
      self._stop("invalid_levels")
      return
    if (
      not isinstance(axes, Sequence) or isinstance(axes, (str, bytes)) or len(axes) != 3
    ):
      self._stop("invalid_axes")
      return
    numbers = tuple(_number(value) for value in axes)
    if any(value is None or abs(value) > 1 for value in numbers):
      self._stop("invalid_axes")
      return
    values = tuple(float(value) for value in numbers if value is not None)
    self._axes = (values[0], values[1], values[2])
    self._sequence += 1
    self._last_update = stamp
    previous = self._levels
    self._levels = {name: bool(button_levels[name]) for name in self._buttons}
    if self._levels["estop"]:
      self._stop("emergency_stop")
    neutral = all(abs(value) <= self.neutral_threshold for value in self._axes)
    if not self._baseline_ready and not any(self._levels.values()) and neutral:
      self._baseline_ready = True
    if self._mount_wait and self._baseline_ready and not self._levels["square"]:
      self._square_armed = True
    for button in self._buttons:
      if previous[button] == self._levels[button]:
        continue
      eligible = self._baseline_ready and (button != "square" or self._square_armed)
      if button == "square" and self._levels[button] and eligible:
        self._mount_requested = True
      self._pending.append(
        {
          "button": button,
          "pressed": self._levels[button],
          "monotonic_s": stamp,
          "sequence": self._sequence,
          "eligible": bool(eligible and self.stop_reason is None),
        }
      )
      if button in self._suppressed and not self._levels[button]:
        self._suppressed[button] = False

  def begin_mount_wait(self) -> None:
    """Discard startup Square input; an already held Square must be released."""
    self._mount_wait = True
    self._mount_requested = False
    self._square_armed = self._baseline_ready and not self._levels["square"]
    # Retain timestamps for evidence while making old presses nonactionable.
    for event in self._pending:
      if event["button"] == "square":
        event["eligible"] = False
        event["discarded"] = "before_mount_wait"
    self._suppressed["square"] = self._levels["square"]

  def _metadata(self, now: float | None) -> dict[str, Any]:
    return {
      "sequence": self._sequence,
      "last_update_monotonic_s": self._last_update,
      "consumed_monotonic_s": now,
      "baseline_ready": self._baseline_ready,
      "mount_wait_ready": self._square_armed,
      "mount_requested": self.mount_requested,
      "axes": list(self._axes),
      "levels": dict(self._levels),
      "connected": self._connected,
      "focused": self._focused,
    }

  def consume(self, tick: object, now: object) -> dict[str, Any]:
    """Consume pending changes once; a repeated tick never emits another edge."""
    stamp = self._clock(now)
    if stamp is not None:
      self._fresh(stamp)
    valid_tick = type(tick) is int and tick >= 0 and tick >= self._last_tick
    if not valid_tick:
      self._stop("invalid_tick")
    if self._last_update is None:
      self._stop("input_not_initialized")
    age = (
      max(0.0, stamp - self._last_update)
      if stamp is not None and self._last_update is not None
      else self.stale_after_s + 1.0
    )
    same_tick = valid_tick and tick == self._last_tick
    if same_tick and self._last_snapshot is not None:
      result = copy.deepcopy(self._last_snapshot)
      result.update(changes=[], rises=[], joy_age_s=age, stop_reason=self.stop_reason)
      # Keep this tick's button outputs, but never describe new nonneutral input
      # as a fresh neutral sample. Pending button transitions stay untouched.
      result["sticks_neutral"] = all(
        abs(value) <= self.neutral_threshold for value in self._axes
      )
      result["input"] = self._metadata(stamp)
    else:
      previous = self._last_snapshot or {"square": False, "l1": False}
      changes = [{**event, "tick": tick} for event in self._pending]
      self._pending.clear()
      output: dict[str, bool] = {}
      rises = []
      for button in ("square", "l1"):
        events = [event for event in changes if event["button"] == button]
        eligible = self._baseline_ready and (button != "square" or self._square_armed)
        pressed = any(event["pressed"] and event["eligible"] for event in events)
        released = any(not event["pressed"] for event in events)
        if previous[button] and (released or not self._levels[button]):
          # Never manufacture a later edge from a repress the controller missed.
          self._suppressed[button] = self._levels[button]
          output[button] = False
        else:
          output[button] = bool(
            eligible
            and not self._suppressed[button]
            and (self._levels[button] or pressed)
          )
        if output[button] and not previous[button]:
          rises.append(button)
      result = {
        **output,
        "estop": False,
        "tick": tick,
        "changes": changes,
        "rises": rises,
        "joy_age_s": age,
        "sticks_neutral": all(
          abs(value) <= self.neutral_threshold for value in self._axes
        ),
        "stop_reason": self.stop_reason,
        "input": self._metadata(stamp),
      }
    if self.stop_reason is not None:
      result.update(square=False, l1=False, estop=True, rises=[], sticks_neutral=False)
      result["input"] = self._metadata(stamp)
    if self.walking:
      # Enable is a sampled level, never a queued or pulsed button event.
      result["walk_enable"] = bool(
        self._baseline_ready
        and self._levels["walk_enable"]
        and self.stop_reason is None
      )
    if valid_tick:
      self._last_tick = cast(int, tick)
      self._last_snapshot = copy.deepcopy(result)
    return result
