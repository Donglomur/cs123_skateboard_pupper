"""Legacy walking semantics at an explicitly chosen 50 Hz simulation cadence.

The caller supplies measurements/commands and owns input health, physical writes,
gains, stop/damping and any floor-entry gate. This module neither steps a plant
nor qualifies a mount entry. Only commit_applied() advances controller history.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray

from .contract import DT, FRAME_SIZE, HISTORY, HOME, LOWER, UPPER

INITIALIZE_SECONDS = FADE_SECONDS = 2.0
SAMPLE_TOLERANCE = 1e-6


class WalkControlError(RuntimeError):
  pass


class WalkPhase(str, Enum):
  INACTIVE = "inactive"
  INITIALIZING = "initializing"
  FADING = "fading"
  WALKING = "walking"
  RELEASED = "released_for_mount_capture"
  FAULT = "fault"


def _vector(value, size: int, name: str) -> NDArray[np.float64]:
  result = np.asarray(value, dtype=np.float64)
  if result.shape != (size,) or not np.isfinite(result).all():
    raise ValueError(f"{name} requires {size} finite values")
  return result.copy()


def _frozen(value, dtype=None) -> np.ndarray:
  """A detached array backed by immutable bytes, including its original shape."""
  array = np.asarray(value, dtype=dtype)
  return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _time(value: float) -> float:
  if isinstance(value, bool) or not math.isfinite(value) or value < 0:
    raise ValueError("time must be finite and nonnegative")
  return float(value)


@dataclass(frozen=True)
class WalkMeasurement:
  """Caller-sampled values, before any mounting observation scaling.

  joint_position is the encoder measurement as supplied to the original
  controller, not reconstructed from a scaled mounting observation. Velocities
  are captured for the boundary only; the walking network does not observe them.
  """

  sequence: int
  time_s: float
  angular_velocity_body: Sequence[float] | np.ndarray
  projected_gravity_body: Sequence[float] | np.ndarray
  joint_position: Sequence[float] | np.ndarray
  joint_velocity: Sequence[float] | np.ndarray

  def __post_init__(self):
    if type(self.sequence) is not int or self.sequence < 0:
      raise ValueError("measurement sequence must be a nonnegative integer")
    object.__setattr__(self, "time_s", _time(self.time_s))
    for name, size in (
      ("angular_velocity_body", 3),
      ("projected_gravity_body", 3),
      ("joint_position", 12),
      ("joint_velocity", 12),
    ):
      value = _vector(getattr(self, name), size, name)
      object.__setattr__(self, name, tuple(float(v) for v in value))


@dataclass(frozen=True)
class PlantSnapshot:
  """Opaque copied plant arrays; completeness is the future caller's obligation.

  qpos/qvel are mandatory and must cover the full robot/board plant. Include
  actuator delay queues, bias state and other required runtime buffers by name.
  This pure adapter cannot establish their completeness or their correspondence
  with an encoder reading; it never restores them or modifies the physical plant.
  """

  arrays: Mapping[str, np.ndarray]
  schema: str
  time_s: float

  def __post_init__(self):
    object.__setattr__(self, "time_s", _time(self.time_s))
    if not isinstance(self.schema, str) or not self.schema.strip():
      raise ValueError("plant snapshot requires a caller-declared schema")
    if not isinstance(self.arrays, Mapping) or not {"qpos", "qvel"} <= set(self.arrays):
      raise ValueError("plant snapshot requires full qpos and qvel")
    copied = {}
    for name, value in self.arrays.items():
      if not isinstance(name, str) or not name:
        raise ValueError("plant arrays require nonempty names")
      array = np.asarray(value)
      if array.dtype.kind not in "biuf" or not np.isfinite(array).all():
        raise ValueError(f"plant array {name} must be finite numeric data")
      if name in ("qpos", "qvel") and (array.ndim != 1 or not array.size):
        raise ValueError(f"{name} must be a nonempty full-state vector")
      copied[name] = _frozen(array)
    object.__setattr__(self, "arrays", MappingProxyType(copied))


@dataclass(frozen=True)
class WalkRequest:
  time_s: float
  sequence: int
  phase: WalkPhase
  fade: float
  observation: np.ndarray | None
  kp: float
  kd: float


@dataclass(frozen=True)
class WalkTarget:
  target: np.ndarray
  request: WalkRequest


@dataclass(frozen=True)
class MountEntryCapture:
  """Evidence and proposed measured hold target, not an approved mount entry."""

  measurement: WalkMeasurement
  plant: PlantSnapshot
  measured_hold_target: np.ndarray
  last_issued_walk_target: np.ndarray
  walking_history: np.ndarray
  previous_raw_action: np.ndarray
  walking_phase: WalkPhase
  walking_control_steps: int
  walking_inferences: int
  entry_gate_evaluated: bool = False
  mount_activated: bool = False


def legacy_frame(
  measured: WalkMeasurement, commands, previous_raw_action
) -> NDArray[np.float32]:
  """Exact unnormalized legacy frame, with identity desired-up in this profile."""
  command = _vector(commands, 3, "commands")
  previous = _vector(previous_raw_action, 12, "previous raw action")
  frame = np.zeros(FRAME_SIZE, dtype=np.float32)
  frame[:3] = measured.angular_velocity_body
  frame[3:6] = measured.projected_gravity_body
  frame[6:9] = command
  frame[11] = 1.0
  # C++ reads q into float, subtracts the double parameter and stores float.
  frame[12:24] = np.asarray(measured.joint_position, np.float32).astype(
    np.float64
  ) - np.asarray(HOME, np.float64)
  frame[24:36] = previous
  np.clip(frame, -100.0, 100.0, out=frame)
  if not np.isfinite(frame).all():
    raise ValueError("observation cannot be represented by finite float32 values")
  return frame


class LegacyWalkControl:
  """One lifecycle, explicit transactions and a separate walking-only history."""

  def __init__(self):
    self.phase = WalkPhase.INACTIVE
    self.fault_reason: str | None = None
    self.steps = self.inferences = 0
    self._history = np.zeros((HISTORY, FRAME_SIZE), np.float32)
    self._history[:, 5] = -1.0
    self._previous = np.zeros(12, np.float32)
    self._start: float | None = None
    self._last_time: float | None = None
    self._last_sequence: int | None = None
    self._initial: NDArray[np.float64] | None = None
    self._applied: NDArray[np.float64] | None = None
    self._request: WalkRequest | None = None
    self._staged_history: np.ndarray | None = None
    self._target: WalkTarget | None = None
    self._staged_previous: np.ndarray | None = None

  @property
  def history(self) -> np.ndarray:
    """Last committed actor input; bootstrap until the first inference."""
    return _frozen(self._history)

  @property
  def previous_raw_action(self) -> np.ndarray:
    return _frozen(self._previous)

  def fail(self, reason: str):
    if self.fault_reason is None:
      self.fault_reason = str(reason)
    self.phase = WalkPhase.FAULT
    self._request = self._target = None
    self._staged_history = self._staged_previous = None

  def _healthy(self):
    if self.phase in (WalkPhase.INACTIVE, WalkPhase.RELEASED, WalkPhase.FAULT):
      raise WalkControlError(self.fault_reason or self.phase.value)

  def _sample(self, now: float, measured: WalkMeasurement):
    now = _time(now)
    if not isinstance(measured, WalkMeasurement):
      raise ValueError("a validated walking measurement is required")
    if abs(measured.time_s - now) > SAMPLE_TOLERANCE:
      raise ValueError("measurement must belong to this control tick")
    expected = self._start if self._last_time is None else self._last_time + DT
    if expected is None or abs(now - expected) > SAMPLE_TOLERANCE:
      raise ValueError("walking simulation adapter requires continuous 50 Hz ticks")
    if self._last_sequence is not None and measured.sequence <= self._last_sequence:
      raise ValueError("measurement sequence must advance")

  def activate(self, now: float, measured: WalkMeasurement):
    try:
      if self.phase != WalkPhase.INACTIVE:
        raise WalkControlError("new control object required for another lifecycle")
      self._start = _time(now)
      self._sample(now, measured)
      initial = _vector(measured.joint_position, 12, "initial joint positions")
      if np.any(initial < LOWER) or np.any(initial > UPPER):
        raise ValueError("initial measured joint positions exceed hard limits")
      self._initial = initial
      self.phase = WalkPhase.INITIALIZING
    except Exception as error:
      self.fail(str(error))
      raise

  def prepare(self, now: float, measured: WalkMeasurement, commands) -> WalkRequest:
    try:
      self._healthy()
      if self._request is not None:
        raise WalkControlError("previous target has not been committed")
      self._sample(now, measured)
      _vector(commands, 3, "commands")
      assert self._start is not None
      elapsed = now - self._start
      if elapsed < INITIALIZE_SECONDS - SAMPLE_TOLERANCE:
        phase, fade, observation, kp = WalkPhase.INITIALIZING, 0.0, None, 7.5
      else:
        fade = float(
          np.float32(min(max((elapsed - INITIALIZE_SECONDS) / FADE_SECONDS, 0.0), 1.0))
        )
        phase = WalkPhase.FADING if fade < 1 else WalkPhase.WALKING
        staged = self._history.copy()
        if self.inferences:
          staged[1:] = self._history[:-1]
        staged[0] = legacy_frame(measured, commands, self._previous)
        self._staged_history = staged
        observation, kp = _frozen(staged.reshape(-1)), 5.0
      self._request = WalkRequest(
        float(now), measured.sequence, phase, fade, observation, kp, 0.25
      )
      return self._request
    except Exception as error:
      self.fail(str(error))
      raise

  def complete(self, network_output=None) -> WalkTarget:
    try:
      self._healthy()
      if self._request is None or self._target is not None:
        raise WalkControlError("complete requires one uncompleted request")
      request = self._request
      if request.phase == WalkPhase.INITIALIZING:
        if network_output is not None:
          raise ValueError("initialization does not run inference")
        assert self._start is not None and self._initial is not None
        alpha = (request.time_s - self._start) / INITIALIZE_SECONDS
        target = self._initial * (1.0 - alpha) + np.asarray(HOME) * alpha
      else:
        action = _vector(network_output, 12, "network output").astype(np.float32)
        if np.any(np.abs(action) > 1.0):
          raise ValueError("legacy tanh output must lie in [-1, 1]")
        previous = np.multiply(action, np.float32(request.fade), dtype=np.float32)
        self._staged_previous = previous
        unclipped = previous + np.asarray(HOME, np.float32)
        target = np.clip(
          unclipped, np.asarray(LOWER, np.float32), np.asarray(UPPER, np.float32)
        )
      self._target = WalkTarget(_frozen(target, np.float64), request)
      return self._target
    except Exception as error:
      self.fail(str(error))
      raise

  def commit_applied(self):
    """Call only after all twelve joint targets and gains were accepted."""
    try:
      self._healthy()
      if self._target is None or self._request is None:
        raise WalkControlError("commit requires a completed target")
      if self._request.observation is not None:
        assert self._staged_history is not None and self._staged_previous is not None
        self._history = self._staged_history
        self._previous = self._staged_previous
        self.inferences += 1
      self.phase = self._request.phase
      self._last_time = self._request.time_s
      self._last_sequence = self._request.sequence
      self._applied = self._target.target.copy()
      self.steps += 1
      self._request = self._target = None
      self._staged_history = self._staged_previous = None
    except Exception as error:
      self.fail(str(error))
      raise

  def release_for_mount(
    self, now: float, measured: WalkMeasurement, plant: PlantSnapshot
  ) -> MountEntryCapture:
    """Capture the next measured boundary and revoke walking command authority.

    No gate is evaluated and no mount controller is activated. The caller must
    preserve this plant, decide whether entry is admissible, and own any stop.
    """
    try:
      self._healthy()
      if self._request is not None or self._applied is None:
        raise WalkControlError(
          "capture requires a committed target and no pending write"
        )
      self._sample(now, measured)
      if not isinstance(plant, PlantSnapshot):
        raise ValueError("capture requires an explicit full plant snapshot")
      if abs(plant.time_s - now) > SAMPLE_TOLERANCE:
        raise ValueError("plant snapshot must belong to the captured control tick")
      q = _vector(measured.joint_position, 12, "measured hold target")
      if np.any(q < LOWER) or np.any(q > UPPER):
        raise ValueError("measured hold target exceeds hard limits")
      captured = MountEntryCapture(
        measured,
        plant,
        _frozen(q, np.float32),
        _frozen(self._applied),
        self.history,
        self.previous_raw_action,
        self.phase,
        self.steps,
        self.inferences,
      )
      self.phase = WalkPhase.RELEASED
      return captured
    except Exception as error:
      self.fail(str(error))
      raise
