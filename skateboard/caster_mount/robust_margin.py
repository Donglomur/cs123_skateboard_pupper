"""Selected v2 anticipatory physical-margin reward and nominal replay selection.

The predictor is a training signal, not a safety guarantee or termination.
Its inputs are true physical joint positions/velocities, never encoder targets.
No actor observation, controller clamp, gain or qualification limit is changed.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

CONTRACT = "caster_anticipatory_joint_margin_v1"
REWARD_NAME = "anticipatory_joint_margin"
LOOKAHEAD_S = 0.06
MARGIN_RAD = 0.01
MAX_COST = 4.0
REWARD_WEIGHT = -5.0
CRITICAL_MARGIN_RAD = 0.02
PRECEDING_ROWS = 2


def margin_contract() -> dict[str, Any]:
  return {
    "contract": CONTRACT,
    "lookahead_s": LOOKAHEAD_S,
    "margin_rad": MARGIN_RAD,
    "maximum_cost": MAX_COST,
    "weight": REWARD_WEIGHT,
    "joint_coordinates": "physical joint_pos/joint_vel; encoder bias excluded",
    "predictor": "min(q-lower+tau*min(qd,0), upper-q-tau*max(qd,0))",
    "cost": "max_joint(relu(1-predicted_margin/margin)^2), capped at4",
    "substep_reduction": "maximum over all10 post-integration substeps of this control",
    "reward_dt_scaling": "reward manager applies control dt exactly once",
    "termination": "unchanged actual physical limits; prediction never terminates",
  }


def anticipatory_cost(
  q: torch.Tensor, qd: torch.Tensor, limits: torch.Tensor
) -> torch.Tensor:
  """One unweighted cost per world; no CPU/GPU synchronization or model call."""
  if q.ndim != 2 or q.shape[1] != 12 or qd.shape != q.shape:
    raise ValueError("physical joint positions and velocities must have shape(N,12)")
  if limits.shape not in ((12, 2), (q.shape[0], 12, 2)):
    raise ValueError("physical limits must have shape(12,2) or(N,12,2)")
  low = q - limits[..., 0] + LOOKAHEAD_S * qd.clamp(max=0.0)
  high = limits[..., 1] - q - LOOKAHEAD_S * qd.clamp(min=0.0)
  predicted_margin = torch.minimum(low, high)
  cost = (1.0 - predicted_margin / MARGIN_RAD).clamp(min=0.0).square().amax(dim=1)
  # Nonfinite physics already fails the independent strict monitor. Keep this
  # auxiliary reward finite and adverse instead of silently rewarding NaNs.
  return torch.nan_to_num(cost, nan=MAX_COST, posinf=MAX_COST).clamp(max=MAX_COST)


class PhysicsMarginAccumulator:
  """Reduce only the current control's post-integration physics measurements.

  ManagerBasedRlEnv increments common_step_counter AFTER its decimation loop.
  observe receives the pre-increment counter; value receives the completed
  control's counter. Scalar bookkeeping detects missing/extra substep calls
  without synchronizing a GPU tensor on every control.
  """

  def __init__(
    self,
    num_envs: int,
    device: str | torch.device,
    *,
    substeps_per_control: int = 10,
  ):
    if num_envs < 1 or substeps_per_control != 10:
      raise ValueError("v2 margin requires positive worlds and exactly10 substeps")
    self.substeps_per_control = substeps_per_control
    self.control_step: int | None = None
    self.substeps = 0
    with torch.inference_mode(False):
      self.cost = torch.zeros(num_envs, device=device)
      self.samples = torch.zeros(num_envs, dtype=torch.long, device=device)

  @torch.inference_mode()
  def observe(
    self,
    control_step: int,
    *,
    q: torch.Tensor,
    qd: torch.Tensor,
    limits: torch.Tensor,
  ) -> None:
    if self.control_step != control_step:
      if self.control_step is not None and self.substeps != self.substeps_per_control:
        raise RuntimeError("previous margin control missed physics substeps")
      if self.control_step is not None and control_step <= self.control_step:
        raise RuntimeError("margin control counter did not advance")
      self.control_step = control_step
      self.substeps = 0
      self.cost.zero_()
      self.samples.zero_()
    if self.substeps >= self.substeps_per_control:
      raise RuntimeError("margin control has extra physics substeps")
    value = anticipatory_cost(q, qd, limits)
    if value.shape != self.cost.shape:
      raise ValueError("physical margin world count changed")
    self.cost.copy_(torch.maximum(self.cost, value))
    self.samples.add_(1)
    self.substeps += 1

  def value(self, completed_control_step: int) -> torch.Tensor:
    if (
      self.control_step != completed_control_step
      or self.substeps != self.substeps_per_control
    ):
      raise RuntimeError("margin reward requires all10 current control substeps")
    return self.cost

  @torch.inference_mode()
  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self.cost[ids] = 0
    self.samples[ids] = 0
    if env_ids is None:
      self.control_step = None
      self.substeps = 0


def critical_nominal_mask(
  q: np.ndarray,
  qd: np.ndarray,
  limits: np.ndarray,
  *,
  source_indices: np.ndarray | None = None,
) -> np.ndarray:
  """Select risk rows and two preceding valid inference rows, without a model.

  Inputs contain only valid, ordered rows from ONE nominal episode. q is the
  physical position at observation time (before the action); qd is measured at
  that same instant. source_indices, when supplied, validates ordering in the
  original trace. Padding follows valid-row order even if trace indices have
  gaps; invalid/initialization rows must never be passed to this helper.
  """
  q, qd, limits = [np.asarray(x, dtype=np.float64) for x in (q, qd, limits)]
  if q.ndim != 2 or q.shape[1] != 12 or qd.shape != q.shape or not len(q):
    raise ValueError("nominal physical q/qd must have nonempty shape(N,12)")
  if limits.shape not in ((12, 2), (len(q), 12, 2)):
    raise ValueError("nominal physical limits must have shape(12,2) or(N,12,2)")
  if not all(np.isfinite(x).all() for x in (q, qd, limits)):
    raise ValueError("nominal margin source must be finite")
  if np.any(limits[..., 0] >= limits[..., 1]):
    raise ValueError("nominal physical limits must have positive width")
  if source_indices is not None:
    rows = np.asarray(source_indices)
    if (
      rows.shape != (len(q),)
      or rows.dtype.kind not in "iu"
      or np.any(rows < 0)
      or np.any(rows[1:] <= rows[:-1])
    ):
      raise ValueError(
        "source_indices must be strictly increasing nonnegative integers"
      )
  low = q - limits[..., 0] + LOOKAHEAD_S * np.minimum(qd, 0.0)
  high = limits[..., 1] - q - LOOKAHEAD_S * np.maximum(qd, 0.0)
  risk = np.minimum(low, high).min(axis=1) < CRITICAL_MARGIN_RAD
  selected = risk.copy()
  for preceding in range(1, PRECEDING_ROWS + 1):
    selected[:-preceding] |= risk[preceding:]
  return selected
