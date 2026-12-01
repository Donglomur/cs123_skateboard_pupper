"""Instrumentation of the canonical actor's one sensor-sampling call.

This module does not construct an environment, step physics, draw sensor noise,
or invoke the actor observation provider. It preserves the existing provider's
pre-scale tensors so C++ receives the exact same measurements as the policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import wraps

import numpy as np

FEATURE_NAMES = (
  "angular_velocity_body",
  "projected_gravity_body",
  "joint_position_relative_home",
  "joint_velocity",
  "previous_issued_action",
  "deck_position_body",
  "deck_rotation_columns",
  "foot_positions_body",
  "support_flags",
)
FEATURE_SIZES = (3, 3, 12, 12, 12, 3, 6, 12, 4)


@dataclass(frozen=True)
class MeasuredBoardFrame:
  """One already sampled actor frame; timestamps are supplied by the plant."""

  sequence: int
  features: dict[str, np.ndarray]
  frame: np.ndarray


class CaptureBoardMeasurements:
  """Capture canonical assembly inputs without a second sensor/RNG update.

  Enter before constructing or resetting the environment; leave after its
  final observation computation. Only one capture may instrument a module at
  a time. The original tensor is returned unchanged, including its history
  manager ownership, device, dtype, shape, and numerical values.
  """

  def __init__(self, core_module, env_index: int = 0):
    if type(env_index) is not int or env_index < 0:
      raise ValueError("env_index must be a nonnegative integer")
    self.module = core_module
    self.env_index = env_index
    self.latest: MeasuredBoardFrame | None = None
    self.calls = 0
    self._original = self._wrapper = None

  def __enter__(self):
    if self._original is not None:
      raise RuntimeError("measurement capture is already active")
    original = self.module.assemble_board_aware_frame
    if getattr(original, "_board_measurement_capture", False):
      raise RuntimeError("the canonical assembler is already instrumented")

    @wraps(original)
    def capture(*args, **kwargs):
      if kwargs or len(args) != len(FEATURE_NAMES):
        raise ValueError("canonical board assembler signature changed")
      # Call the existing implementation exactly once before recording.
      result = original(*args)
      if result.ndim != 2 or result.shape[1] != 67:
        raise ValueError("canonical board frame must have width 67")
      if self.env_index >= result.shape[0]:
        raise ValueError("measurement environment index is unavailable")
      features = {}
      for name, size, tensor in zip(FEATURE_NAMES, FEATURE_SIZES, args, strict=True):
        if tensor.ndim != 2 or tensor.shape != (result.shape[0], size):
          raise ValueError(f"invalid canonical feature shape: {name}")
        features[name] = (
          tensor[self.env_index].detach().cpu().numpy().astype(np.float32, copy=True)
        )
      frame = (
        result[self.env_index].detach().cpu().numpy().astype(np.float32, copy=True)
      )
      if not np.isfinite(frame).all() or not all(
        np.isfinite(v).all() for v in features.values()
      ):
        raise ValueError("nonfinite sampled board features")
      self.calls += 1
      self.latest = MeasuredBoardFrame(self.calls, features, frame)
      return result

    # functools.wraps preserves the call signature, not this instrumentation tag.
    capture._board_measurement_capture = True  # ty: ignore[unresolved-attribute] # pyright: ignore[reportAttributeAccessIssue]
    self._original, self._wrapper = original, capture
    self.module.assemble_board_aware_frame = capture
    return self

  def require_latest(self, *, after_sequence: int | None = None) -> MeasuredBoardFrame:
    if self.latest is None:
      raise RuntimeError("no canonical board observation has been sampled")
    if after_sequence is not None and self.latest.sequence <= after_sequence:
      raise RuntimeError(
        "no new canonical board observation since the previous control tick"
      )
    return self.latest

  def __exit__(self, *_):
    if self.module.assemble_board_aware_frame is not self._wrapper:
      raise RuntimeError("canonical assembler changed while capture was active")
    self.module.assemble_board_aware_frame = self._original
    self._original = self._wrapper = None
