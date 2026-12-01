"""Live local buttons around the sole simulator loop; no simulator imports.

Input polling and private display work never call a policy, observation manager,
or physics step. Controller ticks come only from the caller. Wall pacing slows
fast simulations without dropping ticks or running catch-up bursts.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from .live_input import LiveInput


class LiveSession:
  def __init__(
    self,
    raw,
    config,
    budget,
    report,
    mount,
    *,
    clock=time.monotonic,
    sleep=time.sleep,
    display_factory=None,
  ):
    if display_factory is None:
      from .live_display import LiveDisplay

      display_factory = LiveDisplay
    self.clock, self.sleep, self.budget, self.report = clock, sleep, budget, report
    self.walking = getattr(config, "entry_mode", "nominal") != "nominal"
    self.input = LiveInput(walking=True) if self.walking else LiveInput()
    self._walking_mount_ready = False
    self.display = None
    self.log = None
    self._closed = False
    self._previous_health_check = budget.health_check
    self._last_tick = None
    self._last_tick_wall = None
    self._last_redraw = None
    self._packets = self._samples = 0
    self._waiting_wall_s = 0.0
    self._confirm_blocked = self._confirm_active = False
    training = (mount or {}).get("board_aware_training_state", {})
    updates = training.get("actor_updates_completed")
    self.status = {
      "phase": "Standing",
      "training_status": ("Untrained policy" if updates == 0 else "Training checkpoint")
      if type(updates) is int
      else "Training status unavailable",
      "policy": f"Mount to {report['rider_label']}",
      "result": "Interactive simulation only",
    }
    self.path = Path(config.output_dir) / "live_input.jsonl"
    try:
      display_options = {"walking": True} if self.walking else {}
      self.display = display_factory(
        raw,
        device=config.live_device,
        gamepad_id=config.gamepad_id,
        clock=clock,
        **display_options,
      )
      self.log = self.path.open("x")
      self.display.update(raw, self.status)
      self._poll_health()
      budget.health_check = self._poll_health
    except BaseException:
      self.close()
      raise

  @property
  def stop_reason(self):
    return self.input.stop_reason

  def _write(self, record):
    if self.log is not None:
      self.log.write(json.dumps(record, allow_nan=False) + "\n")

  def _poll_health(self):
    # Check BEFORE accepting a new heartbeat: a stalled event pump cannot make
    # an old input healthy merely by polling again after the stall.
    reason = self.input.check_health(self.clock()) if self._packets else None
    if reason:
      raise InterruptedError(reason)
    assert self.display is not None
    packet = self.display.poll()
    for update in packet["updates"]:
      self.input.update(**update)
      self._packets += 1
      self._write({"kind": "input", **update})
    reason = self.input.check_health(self.clock())
    if reason:
      raise InterruptedError(reason)

  def _consume(self, tick):
    result = self.input.consume(tick, self.clock())
    if result["stop_reason"]:
      raise InterruptedError(result["stop_reason"])
    self._samples += 1
    self._write({"kind": "control_sample", **result})
    return result

  def _redraw_wait(self):
    now = self.clock()
    if self._last_redraw is None or now - self._last_redraw >= 1 / 30:
      assert self.display is not None
      self.display.redraw(self.status)
      self._last_redraw = now

  def advance(self, tick, *, mount_ready=None):
    if type(tick) is not int or tick < 0:
      raise ValueError("live input tick must be a nonnegative integer")
    if self._last_tick is not None and tick not in (
      self._last_tick,
      self._last_tick + 1,
    ):
      raise ValueError("live control ticks must be contiguous")
    if self._last_tick is not None and tick > self._last_tick:
      assert self._last_tick_wall is not None
      due = self._last_tick_wall + 0.02
      while self.clock() < due:
        self.budget.check()
        self.sleep(min(0.005, max(0.0, due - self.clock())))
    self.budget.check()
    if self.walking:
      if type(mount_ready) is not bool:
        raise ValueError("walking input requires current startup-complete status")
      if self._walking_mount_ready and not mount_ready:
        raise ValueError("walking startup readiness cannot be revoked")
      if mount_ready and not self._walking_mount_ready:
        # Polling above drains all startup events. Arm without pausing physics;
        # a held or queued startup Mount cannot become an eligible later edge.
        self.input.begin_mount_wait()
        self._walking_mount_ready = True
    result = self._consume(tick)
    if tick != self._last_tick:
      self._last_tick, self._last_tick_wall = tick, self.clock()
    return result

  def operator_input(self, sample):
    """Map the exact consumed sample, without polling or advancing any clock."""
    if not self.walking:
      raise ValueError("walking operator input is unavailable in nominal mode")
    if sample.get("tick") != self._last_tick:
      raise ValueError("operator input requires the current consumed control sample")
    from skateboard.tools.teleop_mount.coordinator import OperatorInput

    metadata = sample["input"]
    left_x, left_y, right_x = metadata["axes"]
    return OperatorInput(
      time_s=metadata["last_update_monotonic_s"],
      sticks=(-left_y, -left_x, -right_x),
      walk_enable=sample["walk_enable"],
      mount=sample["square"],
      confirm=sample["l1"],
      stop=sample["estop"],
      connected=metadata["connected"],
      focused=metadata["focused"],
    )

  def wait_square(self, tick):
    if self.walking:
      raise ValueError("walking Mount input must not pause the physical loop")
    if self._last_tick != tick - 1:
      raise ValueError("mount wait must follow the last HOME control tick")
    # Drain presses accumulated during the last HOME step/render while they
    # still count as early. A held startup button must be released afterward.
    self.budget.check()
    self.input.begin_mount_wait()
    self.set_phase("Release buttons, then press Square or M")
    began = self.clock()
    while True:
      self.budget.check()
      self._redraw_wait()
      if self.input.mount_requested:
        break
      self.sleep(0.005)
    self._waiting_wall_s += self.clock() - began
    result = self._consume(tick)
    if not result["square"] or "square" not in result["rises"]:
      raise RuntimeError("mount request did not contain a fresh button edge")
    self._last_tick, self._last_tick_wall = tick, self.clock()
    self._write(
      {"kind": "mount_wait", "tick": tick, "wall_seconds": self._waiting_wall_s}
    )
    return result

  def guard(self, original):
    reason = self.input.check_health(self.clock())
    if reason:
      raise InterruptedError(reason)
    return {**original, "joy_age_s": self.input.age(self.clock())}

  def confirm_button(self, sample, eligible):
    """Discard early presses; a held key never turns into a later request."""
    if not sample["l1"]:
      self._confirm_blocked = self._confirm_active = False
    elif "l1" in sample["rises"]:
      self._confirm_active = bool(eligible and not self._confirm_blocked)
      self._confirm_blocked = not self._confirm_active
      self._write(
        {
          "kind": "confirmation_request",
          "tick": sample["tick"],
          "eligible": bool(eligible),
          "forwarded": self._confirm_active,
        }
      )
    elif not self._confirm_active:
      self._confirm_blocked = True
    return self._confirm_active

  def set_phase(self, phase):
    self.status = {**self.status, "phase": phase}

  def frame(self, raw):
    # The caller invokes this only after one completed native env.step. Drawing
    # uses a private model/data copy and never feeds state back into that env.
    assert self.display is not None
    self.display.update(raw, self.status)
    self.budget.check()

  def close(self):
    if self._closed:
      return
    self._closed = True
    self.budget.health_check = self._previous_health_check
    try:
      if self.display is not None:
        self.display.close()
    finally:
      if self.log is not None:
        self.log.close()
        self.report["live_input"] = {
          "file": self.path.name,
          "sha256": hashlib.sha256(self.path.read_bytes()).hexdigest(),
          "packets": self._packets,
          "control_samples": self._samples,
          "paused_wait_wall_seconds": self._waiting_wall_s,
          "stop_reason": self.stop_reason,
          "freshness": "local poll heartbeat, not a device hardware timestamp",
          "scope": (
            "interactive walking development; directional tracking, full mounting "
            "and hardware remain unqualified"
            if self.walking
            else "interactive; no walking, steering or deterministic qualification"
          ),
        }
        if self.walking:
          self.report["live_input"]["walking_mapping"] = {
            "profile": "nominal_walk_mount_development_v1",
            "raw_axes": ["left_x", "left_y", "right_x"],
            "body_axes": ["-left_y", "-left_x", "-right_x"],
            "walking_enable": "Space (keyboard) / RB (gamepad)",
            "keyboard": "W/S forward/back; A/D left/right; Q/E yaw",
            "caps_owner": "MountCoordinator DevelopmentProfile",
          }
