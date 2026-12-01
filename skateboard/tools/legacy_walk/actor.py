"""Injected inference adapter; imports no physics, GUI or neural backend."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from .contract import LegacyWalkPolicy
from .control import LegacyWalkControl, WalkMeasurement, WalkTarget


class LegacyWalkActor:
  """Reuse an existing JSON/RTNeural evaluator instead of duplicating inference.

  forward(document, batch) receives shape (1,720); it must return (1,12) or (12,).
  The caller must commit_applied after physical acceptance, or fail on error.
  """

  def __init__(
    self, policy: LegacyWalkPolicy, forward: Callable[[Any, np.ndarray], Any]
  ):
    if not isinstance(policy, LegacyWalkPolicy) or not callable(forward):
      raise TypeError("a pinned legacy policy and inference callable are required")
    self.policy, self.forward = policy, forward
    self.control = LegacyWalkControl()

  def prepare(self, now: float, measured: WalkMeasurement, commands) -> WalkTarget:
    try:
      request = self.control.prepare(now, measured, commands)
      if request.observation is None:
        return self.control.complete()
      output = np.asarray(
        self.forward(self.policy.document, request.observation.reshape(1, -1)),
        dtype=np.float32,
      )
      if output.shape not in ((12,), (1, 12)) or not np.isfinite(output).all():
        raise ValueError("walking inference requires twelve finite outputs")
      return self.control.complete(output.reshape(12))
    except Exception as error:
      self.control.fail(str(error))
      raise
