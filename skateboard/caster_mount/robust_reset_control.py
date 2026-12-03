"""One reset-only control write for strict recorded motor-state restoration.

This adapter is installed on one validated robot instance. An ordinary actuator
write calls the original method, including its normal history append. A marked
zero-time reset write uses the current lagged control without consuming a
substep, changing the delay state, or sampling RNG.
"""

from __future__ import annotations

from typing import Any

import torch

CONTRACT = "caster_strict_reset_control_write_v1"


class ResetControlWriteGate:
  """Consume one write after successful command resampling, on this group only."""

  def __init__(
    self,
    builtin: Any,
    *,
    num_envs: int,
    resampling_time_range: tuple[float, float],
  ):
    if tuple(resampling_time_range) != (1e9, 1e9):
      raise ValueError("Strict reset control gate requires episode-only resampling")
    if num_envs < 1 or builtin is None:
      raise ValueError("Strict reset control gate requires a robot actuator group")
    if hasattr(builtin, "_recorded_reset_control_gate"):
      raise ValueError("Strict reset control gate is already installed")
    self.builtin = builtin
    self.num_envs = num_envs
    self.pending_rows: torch.Tensor | None = None
    self.reset_writes = 0
    self.group = self._validate_group()
    self.original_apply_controls = builtin.apply_controls
    builtin._recorded_reset_control_gate = self
    builtin.apply_controls = self.apply_controls

  def _validate_group(self) -> Any:
    groups = self.builtin._delayed_groups
    if self.builtin._index_groups or len(groups) != 1:
      raise ValueError("Strict reset gate supports only one delayed actuator group")
    group = groups[0]
    delay = group.delay_buffer
    if (
      group.target_attr != "joint_pos_target"
      or group.min_lag != 8
      or group.max_lag != 8
      or delay is None
      or delay.min_lag != 8
      or delay.max_lag != 8
      or delay.batch_size != self.num_envs
      or group.target_ids.shape != (12,)
      or group.ctrl_ids.shape != (12,)
      or group.target_ids.dtype != torch.long
      or group.ctrl_ids.dtype != torch.long
      or len(torch.unique(group.target_ids)) != 12
      or len(torch.unique(group.ctrl_ids)) != 12
    ):
      raise ValueError("Strict reset gate requires fixed8 lag and twelve joint motors")
    return group

  def assert_unarmed(self) -> None:
    if self.pending_rows is not None:
      raise RuntimeError("A strict reset control write is already pending")

  def arm(self, env_ids: torch.Tensor) -> None:
    """Call only after a successful restore, never before a possibly failed one."""
    self.assert_unarmed()
    group = self._validate_group()
    if group is not self.group:
      raise ValueError("Strict reset actuator group was replaced")
    delay = group.delay_buffer
    if (
      env_ids.ndim != 1
      or env_ids.dtype != torch.long
      or not len(env_ids)
      or len(torch.unique(env_ids)) != len(env_ids)
      or (env_ids < 0).any()
      or (env_ids >= self.num_envs).any()
      or env_ids.device != group.target_ids.device
    ):
      raise ValueError("Invalid strict reset write rows")
    self._validate_history(delay)
    self.pending_rows = env_ids.clone()

  def _validate_history(self, delay: Any) -> None:
    ring = delay._buffer
    if (
      ring._buffer is None
      or ring._buffer.shape != (9, self.num_envs, 12)
      or ring._buffer.dtype != torch.float32
      or (ring.current_length != 9).any()
      or (delay._current_lags != 8).any()
      or not torch.isfinite(ring._buffer).all()
    ):
      raise ValueError(
        "Strict reset write requires complete finite fixed8 motor history"
      )

  def apply_controls(self, data: Any) -> None:
    if self.pending_rows is None:
      self.original_apply_controls(data)
      return
    group = self._validate_group()
    if group is not self.group:
      raise ValueError("Strict reset actuator group was replaced")
    delay = group.delay_buffer
    self._validate_history(delay)
    # Direct fixed-lag access neither appends nor invokes DelayBuffer.compute(),
    # whose lag-update path advances counters and samples even for fixed lag.
    data.write_ctrl(delay._buffer[8], group.ctrl_ids)
    self.pending_rows = None
    self.reset_writes += 1
