"""Versioned, discrete one-shot mounting reference and residual joint control.

The fixed 50 Hz table reproduces a frozen scripted teacher. Zero residual is
that script, not a learned skill. Phase advances on command application, never
on observation/export calls. This module does not implement controller startup
blending, board perception, or demonstration-state resets.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import JOINT_NAMES
from mjlab.envs.mdp.actions.actions import JointPositionAction, JointPositionActionCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.pupper.mdp.observations import (
  PupperObsNoise,
  _uniform,
  get_imu_latency_buffer,
  pupper_actor_obs,
)

if TYPE_CHECKING:
  from collections.abc import Sequence

  from mjlab.envs import ManagerBasedRlEnv

REFERENCE_SAMPLES = 751
REFERENCE_DT = 0.02
RESIDUAL_SCALE = 0.75
REFERENCE_PATH = Path(__file__).resolve().parents[1] / "data/mount_reference_v1.json"
REFERENCE_SOURCE_PATH = REFERENCE_PATH.with_name("mount_reference_v1_teacher.npz")
_DEFAULT_NOISE = PupperObsNoise()
_SCHEMA = {
  "version": 1,
  "clock": "policy_inference_ticks_from_activation",
  "sample_period_s": REFERENCE_DT,
  "activation_tick": 0,
  "end_behavior": "hold_last",
  "interpolation": "none",
  "target_units": "radians",
  "target_frame": "absolute_joint_position",
}


def validate_mount_reference(reference: dict[str, Any]) -> None:
  """Validate the first fixed-length format and its canonical float32 digest."""
  keys = set(_SCHEMA) | {
    "joint_names",
    "source_trajectory_sha256",
    "target_table_sha256",
    "joint_targets",
  }
  if not isinstance(reference, dict) or set(reference) != keys:
    raise ValueError("Mount reference has missing or unsupported fields")
  if any(
    type(reference[key]) is not type(value) or reference[key] != value
    for key, value in _SCHEMA.items()
  ):
    raise ValueError("Unsupported mount reference clock, sampling or version")
  if reference["joint_names"] != list(JOINT_NAMES):
    raise ValueError("Mount reference joint order differs from Pupper")
  for key in ("source_trajectory_sha256", "target_table_sha256"):
    if (
      not isinstance(reference[key], str)
      or re.fullmatch(r"[0-9a-f]{64}", reference[key]) is None
    ):
      raise ValueError(f"Invalid mount reference {key}")
  rows = reference["joint_targets"]
  if not isinstance(rows, list) or any(
    not isinstance(row, list) or any(type(value) not in (int, float) for value in row)
    for row in rows
  ):
    raise ValueError("Mount reference targets must be numeric JSON arrays")
  values = np.asarray(rows)
  if (
    values.shape != (REFERENCE_SAMPLES, len(JOINT_NAMES))
    or values.dtype.kind not in "if"
  ):
    raise ValueError("Mount reference needs exactly 751 x 12 numeric targets")
  table = np.asarray(values, dtype="<f4")
  if not np.isfinite(table).all():
    raise ValueError("Mount reference targets must be finite float32 radians")
  if (
    hashlib.sha256(table.tobytes(order="C")).hexdigest()
    != reference["target_table_sha256"]
  ):
    raise ValueError("Mount reference target table SHA-256 mismatch")


@lru_cache(maxsize=1)
def _frozen_reference() -> dict[str, Any]:
  reference = json.loads(REFERENCE_PATH.read_text())
  validate_mount_reference(reference)
  if (
    hashlib.sha256(REFERENCE_SOURCE_PATH.read_bytes()).hexdigest()
    != reference["source_trajectory_sha256"]
  ):
    raise ValueError("Packaged mount reference source SHA-256 mismatch")
  return reference


def load_mount_reference() -> dict[str, Any]:
  """Return an independent copy of the validated frozen deploy reference."""
  return copy.deepcopy(_frozen_reference())


@lru_cache(maxsize=8)
def _target_table(device: str) -> torch.Tensor:
  return torch.tensor(
    _frozen_reference()["joint_targets"], dtype=torch.float32, device=device
  )


def reference_targets(ticks: torch.Tensor) -> torch.Tensor:
  """Read integer policy ticks, holding the terminal row without wrapping."""
  if ticks.dtype not in (torch.int32, torch.int64) or bool((ticks < 0).any()):
    raise ValueError("Mount reference ticks must be nonnegative integers")
  return _target_table(str(ticks.device))[ticks.long().clamp(max=REFERENCE_SAMPLES - 1)]


class MountReferenceAction(JointPositionAction):
  """Compose a residual with the teacher before the existing affine action path.

  PPO/action-manager values remain residuals. ``total_action`` is the issued
  clipped joint target in HOME/0.75 coordinates, suitable for actor feedback;
  it does not expose the unobservable actuator-delay realization.
  """

  def __init__(self, cfg: MountReferenceActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    if tuple(self.target_names) != JOINT_NAMES:
      raise ValueError("Mount reference requires the canonical twelve-joint order")
    if not torch.all(torch.as_tensor(self.scale) == RESIDUAL_SCALE):
      raise ValueError("Mount reference v1 requires residual action scale 0.75")
    if abs(env.step_dt - REFERENCE_DT) > 1e-12:
      raise ValueError(
        "Mount reference v1 requires 50 Hz policy control; no resampling"
      )
    if cfg.clip is not None:
      raise ValueError("Mount reference applies the physical hard joint limits itself")
    self.reference_tick = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    self.reference_active = torch.ones(
      env.num_envs, dtype=torch.bool, device=env.device
    )
    self._advance_pending = torch.zeros_like(self.reference_active)
    self.total_action = torch.zeros_like(self._raw_actions)
    self.previous_total_action = torch.zeros_like(self.total_action)
    _target_table(env.device)

  @property
  def reference_target(self) -> torch.Tensor:
    # This owned counter is nonnegative by construction; avoid a GPU-to-host
    # validation synchronization on every action and observation.
    target = _target_table(self.device)[
      self.reference_tick.clamp(max=REFERENCE_SAMPLES - 1)
    ]
    home = self._entity.data.default_joint_pos[:, self._target_ids]
    return torch.where(self.reference_active[:, None], target, home)

  def pause_reference(self, env_ids: torch.Tensor | slice | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self.reference_active[ids] = False
    self._advance_pending[ids] = False

  def activate_reference(self, env_ids: torch.Tensor | slice | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self.reference_tick[ids] = 0
    self.reference_active[ids] = True
    self._advance_pending[ids] = False

  def process_actions(self, actions: torch.Tensor) -> None:
    home = self._entity.data.default_joint_pos[:, self._target_ids]
    # Preserve the teacher's float32 subtract/divide/multiply/add ordering.
    # Going directly from q_ref to targets can change float32 rounding.
    baseline = (self.reference_target - home) / RESIDUAL_SCALE
    residual = torch.where(self.reference_active[:, None], actions, 0.0)
    self.previous_total_action.copy_(self.total_action)
    super().process_actions(baseline + residual)
    limits = self._entity.data.joint_pos_limits[:, self._target_ids]
    self._processed_actions.clamp_(min=limits[..., 0], max=limits[..., 1])
    self.total_action.copy_((self._processed_actions - home) / RESIDUAL_SCALE)
    self._raw_actions.copy_(actions)  # Keep the action term's raw values residuals.
    self._advance_pending.copy_(self.reference_active)

  def apply_actions(self) -> None:
    super().apply_actions()  # Includes the existing encoder-bias compensation.
    # There are five physics substeps per action. Advance once after issuing
    # this command, while all substeps retain the same processed joint target.
    self.reference_tick += self._advance_pending.long()
    self._advance_pending.zero_()

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    ids = slice(None) if env_ids is None else env_ids
    self.reference_tick[ids] = 0
    self.reference_active[ids] = True
    self._advance_pending[ids] = False
    self.total_action[ids] = 0.0
    self.previous_total_action[ids] = 0.0


@dataclass(kw_only=True)
class MountReferenceActionCfg(JointPositionActionCfg):
  def build(self, env: ManagerBasedRlEnv) -> MountReferenceAction:
    return MountReferenceAction(self, env)


def mount_reference_metadata(env: ManagerBasedRlEnv) -> dict[str, Any]:
  if not isinstance(env.action_manager.get_term("joint_pos"), MountReferenceAction):
    raise ValueError("Mount reference export requires MountReferenceAction")
  return load_mount_reference()


def mount_reference_critic_state(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Noiseless reference, issued command, and finite-horizon time remaining."""
  action = env.action_manager.get_term("joint_pos")
  if not isinstance(action, MountReferenceAction):
    raise ValueError("Reference critic state requires MountReferenceAction")
  home = env.scene["robot"].data.default_joint_pos
  remaining = (REFERENCE_SAMPLES - 1 - action.reference_tick).clamp(
    min=0, max=REFERENCE_SAMPLES - 1
  ).float() / (REFERENCE_SAMPLES - 1)
  return torch.cat(
    (action.reference_target - home, action.total_action, remaining[:, None]), dim=-1
  )


def mount_reference_action_rate_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Penalize total command changes, including the moving reference itself.

  The generic reward reads raw policy actions, which are residuals in this task.
  Using issued clipped targets preserves the physical command-rate meaning;
  HOME/0.75 round-tripping can differ from old raw actions at float32 precision.
  """
  action = env.action_manager.get_term("joint_pos")
  if not isinstance(action, MountReferenceAction):
    raise ValueError("Reference action-rate reward requires MountReferenceAction")
  return (action.total_action - action.previous_total_action).square().sum(dim=-1)


def mount_reference_actor_obs(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  add_noise: bool = True,
  noise: PupperObsNoise = _DEFAULT_NOISE,
  asset_cfg: SceneEntityCfg | None = None,
  imu_latency_distribution: Sequence[float] | None = None,
  mount_reference: bool = True,
) -> torch.Tensor:
  """Canonical proprioception + total-command feedback + reference radians."""
  if not mount_reference:
    raise ValueError("The reference actor cannot silently use zero-reference semantics")
  action = env.action_manager.get_term("joint_pos")
  if not isinstance(action, MountReferenceAction):
    raise ValueError("The reference actor requires MountReferenceAction")
  # Build noiseless proprioception first so the command override happens before
  # noise/latency. Keep exactly the old assembler's draw order and IMU pipeline.
  base = pupper_actor_obs(
    env,
    command_name,
    add_noise=False,
    imu_latency_distribution=None,
    asset_cfg=asset_cfg if asset_cfg is not None else SceneEntityCfg("robot"),
  )
  base[:, 24:36] = action.total_action
  if add_noise:
    base[:, :3] += _uniform(base[:, :3].shape, noise.ang_vel, env.device)
    gravity = base[:, 3:6] + _uniform(base[:, 3:6].shape, noise.gravity, env.device)
    base[:, 3:6] = gravity / gravity.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    base[:, 12:24] += _uniform(base[:, 12:24].shape, noise.joint_pos, env.device)
    base[:, 24:36] += _uniform(base[:, 24:36].shape, noise.last_action, env.device)
  if imu_latency_distribution is not None and len(imu_latency_distribution) > 1:
    base[:, :6] = get_imu_latency_buffer(env, imu_latency_distribution).step(
      base[:, :6]
    )
  home = env.scene["robot"].data.default_joint_pos
  return torch.cat((base.clip(-100.0, 100.0), action.reference_target - home), dim=-1)
