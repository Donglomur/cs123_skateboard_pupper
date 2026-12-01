"""Preserve the host's float32 target through the existing native actuator path.

The plant action manager normally reconstructs HOME + .75 * normalized action.
Normalizing an already blended target and reconstructing it can move a value by
one ULP. This adapter checks that round trip, then retains the exact
issued target before the unchanged encoder-bias and actuator-delay operations.
"""

from __future__ import annotations

import numpy as np
import torch


class ExactTargetTransport:
  def __init__(self, action_term, home, lower, upper):
    self.term = action_term
    self.home = torch.as_tensor(
      np.asarray(home, np.float32)[None], device=action_term.raw_action.device
    )
    self.lower = torch.as_tensor(
      np.asarray(lower, np.float32)[None], device=self.home.device
    )
    self.upper = torch.as_tensor(
      np.asarray(upper, np.float32)[None], device=self.home.device
    )
    if action_term.raw_action.shape != (1, 12):
      raise ValueError("registered transport supports exactly one 12-joint plant")
    if not hasattr(action_term, "total_action") or not hasattr(
      action_term, "previous_total_action"
    ):
      raise ValueError("transport requires BoardAwareMountAction effective feedback")
    if not torch.all(torch.as_tensor(action_term.scale) == 0.75):
      raise ValueError("plant action scale must be 0.75")
    if not torch.equal(
      torch.as_tensor(action_term.offset, device=self.home.device), self.home
    ):
      raise ValueError("plant action offset must be HOME")
    self._process = self._apply = None
    self._pending = None
    self._issued = self._processed = False
    self._commit = self._fail = None
    self._failed = None
    self.max_round_trip_error = 0.0

  def __enter__(self):
    if self._process is not None:
      raise RuntimeError("target transport already active")
    self._process, self._apply = self.term.process_actions, self.term.apply_actions

    def process(actions):
      try:
        self._require_healthy()
        if self._pending is None or self._processed:
          raise RuntimeError("plant step requires one newly prepared controller target")
        expected_action = (self._pending - self.home) / 0.75
        if not torch.equal(actions, expected_action):
          raise RuntimeError("plant action coordinates differ from the issued target")
        # __enter__ installs this native callback before exposing process().
        self._process(actions)  # ty: ignore[call-non-callable] # pyright: ignore[reportOptionalCall]
        error = float((self.term._processed_actions - self._pending).abs().max())
        self.max_round_trip_error = max(self.max_round_trip_error, error)
        reconstructed = torch.clamp(
          expected_action * 0.75 + self.home, min=self.lower, max=self.upper
        )
        if not np.isfinite(error) or not torch.equal(
          self.term._processed_actions, reconstructed
        ):
          raise RuntimeError(
            "native plant target processing differs from its frozen mapping"
          )
        self.term._processed_actions.copy_(self._pending)
        self.term.total_action.copy_((self._pending - self.home) / 0.75)
        self._processed = True
      except Exception as error:
        self._latch_failure(str(error))
        raise

    def apply():
      try:
        self._require_healthy()
        if not self._processed:
          raise RuntimeError("target must be processed before native actuator write")
        # Unchanged native implementation applies encoder bias and
        # sends the target to the existing actuator/delay queue.
        self._apply()  # ty: ignore[call-non-callable] # pyright: ignore[reportOptionalCall]
        if not self._issued:
          # A processed target requires a preceding arm() with this callback.
          self._commit()  # ty: ignore[call-non-callable] # pyright: ignore[reportOptionalCall]
          self._issued = True
      except Exception as error:
        self._latch_failure(str(error))
        raise

    self.term.process_actions, self.term.apply_actions = process, apply
    return self

  def arm(self, target, *, commit, fail):
    self._require_healthy()
    if self._pending is not None and not self._issued:
      raise RuntimeError("previous target was never issued")
    value = torch.as_tensor(
      np.asarray(target, np.float32)[None], device=self.home.device
    )
    if value.shape != (1, 12) or not torch.isfinite(value).all():
      raise ValueError("target must contain twelve finite values")
    if torch.any(value < self.lower) or torch.any(value > self.upper):
      raise ValueError("target is outside physical joint limits")
    self._pending = value.clone()
    self._processed = self._issued = False
    self._commit, self._fail = commit, fail

  def _require_healthy(self):
    if self._failed is not None:
      raise RuntimeError(f"target transport fault is latched: {self._failed}")

  def _latch_failure(self, reason):
    if self._failed is None:
      self._failed = reason
      self._processed = False
      self._pending = None
      if self._fail is not None:
        self._fail(reason)

  def __exit__(self, *_):
    self.term.process_actions, self.term.apply_actions = self._process, self._apply
    self._process = self._apply = None
