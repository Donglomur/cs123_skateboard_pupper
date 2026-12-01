"""Board-aware mount/rider adapter using the actual C++ host controller.

Import and construction perform no simulation. The caller owns physical entry,
gain changes, button evidence, plant writes, audits and the registered budget.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .bridge import BoardAwareInput, Policy, Stage
from .measurements import MeasuredBoardFrame


def vector12(value, dtype: Any = np.float64):
  return np.broadcast_to(np.asarray(value, dtype=dtype), (12,)).copy()


def control_sample(
  measured: MeasuredBoardFrame,
  *,
  board_stamp_s,
  contact_stamp_s,
  guard: dict,
  board_valid=True,
  contact_valid=True,
):
  fields: dict[str, Any] = {
    name: value
    for name, value in measured.features.items()
    if name != "previous_issued_action"
  }
  return BoardAwareInput(
    **fields,
    board_stamp_s=board_stamp_s,
    contact_stamp_s=contact_stamp_s,
    board_valid=board_valid,
    contact_valid=contact_valid,
    **guard,
  )


class BoardAwareHandoffActor:
  """C++ owns state/history/actions; ``forward`` owns actual JSON inference.

  A simulated operator may supply a fresh confirm_button only after its
  independent physical placement/dwell audit. This adapter never fabricates
  L1 from a timer or uses privileged goal predicates as network observations.
  ``prepare`` stages a target; commit only after the plant accepts all joints.
  """

  def __init__(
    self,
    mount: dict,
    rider: dict,
    forward,
    *,
    bridge,
    validator,
    fade_s=2.0,
    board_relative_yaw_hold=False,
  ):
    validator(mount, rider, mount["board_aware_mount"]["joint_names"])
    if mount.get("contract_version") != 4:
      raise ValueError("board-aware adapter requires contract 4")
    if type(board_relative_yaw_hold) is not bool:
      raise ValueError("board-relative yaw hold must be an explicit boolean")
    self.board_relative_yaw_hold = board_relative_yaw_hold
    self.mount, self.rider, self.forward = mount, rider, forward
    self.home = vector12(mount["default_joint_pos"], np.float32)
    self.control = bridge.create_control(
      mount["default_joint_pos"],
      mount["joint_lower_limits"],
      mount["joint_upper_limits"],
      rider["default_joint_pos"],
      vector12(rider["action_scale"]),
      hold_s=2.0,
      fade_s=fade_s,
      auto_handoff=False,
      board_relative_yaw_hold=board_relative_yaw_hold,
    )
    self.last_input = None
    self.latest = None
    self._last_sequence = None
    self._pending = False
    self.steps = 0

  def activate(self, now, measured_target, measured, **sensor_arguments):
    self.control.activate(
      now, measured_target, control_sample(measured, **sensor_arguments)
    )

  def activate_prepared(
    self, now, actual_measured_q, previous_issued_target, measured, **sensor_arguments
  ):
    """Explicit command continuity; the host owns prior-write provenance."""
    try:
      self.control.activate_prepared(
        now,
        actual_measured_q,
        previous_issued_target,
        control_sample(measured, **sensor_arguments),
      )
    except Exception as error:
      self.fail(str(error))
      raise

  def prepare(
    self,
    now,
    measured: MeasuredBoardFrame,
    *,
    confirm_button=False,
    sticks_neutral=True,
    emergency_stop=False,
    **sensor_arguments,
  ):
    try:
      if self._pending:
        raise RuntimeError("previous plant target has not been acknowledged")
      if self._last_sequence is not None and measured.sequence <= self._last_sequence:
        raise RuntimeError("reuse of a previous measured control frame")
      sample = control_sample(measured, **sensor_arguments)
      previous = self.control.snapshot()
      selected = self.control.prepare(
        now,
        sample,
        confirm_button=confirm_button,
        sticks_neutral=sticks_neutral,
        emergency_stop=emergency_stop,
      )
      if selected == Policy.HOLD:
        history = None
        output = np.zeros(12, np.float32)
      else:
        history = (
          self.control.mount_history()
          if selected == Policy.MOUNT
          else self.control.rider_history()
        )
        if selected == Policy.MOUNT:
          expected = measured.frame.copy()
          expected[30:42] = np.clip(
            (previous["applied_target"] - self.home) / np.float32(0.75), -100, 100
          )
          if not np.array_equal(history[-1], expected):
            raise RuntimeError("C++ frame differs from canonical sampled actor frame")
        elif self.board_relative_yaw_hold:
          self._check_yaw_hold_history(history, self.control.snapshot())
        elif np.any(history[:, 6:9]) or np.any(history[:, 36:48]):
          raise RuntimeError("neutral rider history has commands or reference offsets")
        policy = self.mount if selected == Policy.MOUNT else self.rider
        output = np.asarray(
          self.forward(policy, history.reshape(1, -1)), dtype=np.float32
        )
        if output.shape not in ((12,), (1, 12)) or not np.isfinite(output).all():
          raise ValueError("actor must return twelve finite values")
        output = output.reshape(12)
      target = self.control.complete(output)
      snapshot = self.control.snapshot()
      plant_action = (target - self.home) / np.float32(0.75)
      self.last_input = None if history is None else history.copy()
      self.latest = {
        "time_s": float(now),
        "measurement_sequence": measured.sequence,
        "policy": selected.name,
        "stage": snapshot["stage"].name,
        "previous_stage": previous["stage"].name,
        "confirm_button": bool(confirm_button),
        "requested_commands": [0.0, 0.0, 0.0],
        "network_output": output.tolist(),
        "issued_target": target.tolist(),
        "plant_action": plant_action.tolist(),
        "committed": False,
        "board_stamp_s": float(sample.board_stamp_s),
        "contact_stamp_s": float(sample.contact_stamp_s),
        "board_age_s": float(now - sample.board_stamp_s),
        "contact_age_s": float(now - sample.contact_stamp_s),
        "board_valid": bool(sample.board_valid),
        "contact_valid": bool(sample.contact_valid),
        "source": "canonical_simulator_actor_measurement",
        "snapshot": _json_snapshot(snapshot),
      }
      if self.board_relative_yaw_hold:
        # These are the actual current C++ history inputs, not requested sticks.
        effective = (
          history[0, 6:9].copy()
          if selected == Policy.RIDER
          else np.zeros(3, np.float32)
        )
        self.latest["effective_commands"] = effective.tolist()
        self.latest["yaw_hold"] = _yaw_diagnostics(snapshot)
      self._last_sequence = measured.sequence
      self._pending = True
      return plant_action, target, self.latest
    except Exception as error:
      self.fail(str(error))
      raise

  def _check_yaw_hold_history(self, history, snapshot):
    """Check transport without recomputing, replacing or clearing C++ commands."""
    if (
      history.shape != (20, 48)
      or not np.isfinite(history).all()
      or np.any(history[:, 6:8])
      or np.any(np.abs(history[:, 8]) > np.float32(0.08))
      or np.any(history[:, 36:48])
    ):
      raise RuntimeError("yaw-hold rider history violates its closed command profile")
    effective = np.asarray(snapshot.get("effective_commands"), dtype=np.float32)
    if effective.shape != (3,) or not np.array_equal(history[0, 6:9], effective):
      raise RuntimeError("rider input differs from the actual C++ yaw-hold command")
    if not snapshot.get("yaw_hold_enabled"):
      raise RuntimeError("selected yaw-hold profile is absent from native controller")
    if snapshot.get("yaw_hold_active"):
      if snapshot["stage"] != Stage.RIDING or not snapshot["commands_armed"]:
        raise RuntimeError("yaw feedback activated before rider neutral arming")
    elif np.any(effective):
      raise RuntimeError("inactive yaw feedback emitted a nonzero current command")

  def commit_applied(self):
    self.control.commit_applied()
    self._pending = False
    self.steps += 1
    if self.latest is not None:
      self.latest["committed"] = True
      if self.board_relative_yaw_hold:
        snapshot = self.control.snapshot()
        self.latest["yaw_hold"] = _yaw_diagnostics(snapshot)
        self.latest["snapshot"].update(
          {
            key: value
            for key, value in _json_snapshot(snapshot).items()
            if key.startswith("yaw_")
          }
        )

  def fail(self, reason):
    self.control.fail(reason)
    self._pending = False

  def close(self):
    self.control.close()

  def __enter__(self):
    return self

  def __exit__(self, *_):
    self.close()


def _json_snapshot(snapshot):
  return {
    key: (
      value.name
      if isinstance(value, (Policy, Stage))
      else value.tolist()
      if isinstance(value, np.ndarray)
      else value
    )
    for key, value in snapshot.items()
  }


def _yaw_diagnostics(snapshot):
  """Keep current-frame measurements and explicit acknowledgement state intact."""
  return {
    key: value
    for key, value in _json_snapshot(snapshot).items()
    if key.startswith("yaw_")
  }
