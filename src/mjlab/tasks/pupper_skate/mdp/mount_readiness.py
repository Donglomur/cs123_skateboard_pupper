"""Opt-in training-only readiness objective; physical/audit predicates stay intact.

Read only existing true simulation buffers. No observation refresh, random draw,
history reset, forward, or physics step is performed here. Derived transforms at
the training termination point may be one physics substep old; audits and the
controller remain authoritative for qualification.
"""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING

import torch

from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import JOINT_NAMES
from mjlab.tasks.pupper_skate.board_aware_objective import (
  GUARD_DWELL_S,
  GUARD_LIMITS,
  PHYSICAL_DWELL_S,
  readiness_objective,
  validate_readiness_objective,
)
from mjlab.tasks.pupper_skate.mdp import mount

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
  from mjlab.managers.termination_manager import TerminationTermCfg


def guard_measurements(
  env: ManagerBasedRlEnv, metrics: dict
) -> dict[str, torch.Tensor]:
  robot = env.scene["robot"]
  joint_ids, _ = robot.find_joints(JOINT_NAMES, preserve_order=True)
  return {
    "body_tilt": torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1, 1)),
    "angular_speed": robot.data.root_link_ang_vel_b.norm(dim=1),
    "joint_speed": robot.data.joint_vel[:, joint_ids].abs().amax(dim=1),
    "rider_pose_error": metrics["joint_error"].abs().amax(dim=1),
  }


def guard_ready(env: ManagerBasedRlEnv, metrics: dict) -> torch.Tensor:
  values = guard_measurements(env, metrics)
  ready = metrics["deck_contacts"].all(dim=1) & metrics["ground_contacts"].all(dim=1)
  for name, limit in GUARD_LIMITS.items():
    ready = ready & torch.isfinite(values[name]) & (values[name].abs() <= limit)
  return ready


class mount_readiness_success:
  """Separate uninterrupted physical and guard dwell, with current failure veto."""

  def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRlEnv):
    del cfg
    self.stable_time = torch.zeros(env.num_envs, device=env.device)
    self.guard_time = torch.zeros_like(self.stable_time)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    selected = slice(None) if env_ids is None else env_ids
    self.stable_time[selected] = 0.0
    self.guard_time[selected] = 0.0

  def __call__(
    self, env: ManagerBasedRlEnv, dwell_s: float, guard_dwell_s: float
  ) -> torch.Tensor:
    if dwell_s != PHYSICAL_DWELL_S or guard_dwell_s != GUARD_DWELL_S:
      raise ValueError(
        "Readiness v1 requires unchanged 1.5s physical and 1s guard dwell"
      )
    metrics = mount.mount_metrics(env)
    safe = ~mount._failed(env)
    self.stable_time = torch.where(
      metrics["stable"] & safe, self.stable_time + env.step_dt, 0.0
    )
    self.guard_time = torch.where(
      guard_ready(env, metrics) & safe, self.guard_time + env.step_dt, 0.0
    )
    return (self.stable_time >= dwell_s - 1e-6) & (
      self.guard_time >= guard_dwell_s - 1e-6
    )


def near_goal_max_pose(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Bounded [0,1] shaping in the unchanged physical goal; λ is the term weight."""
  metrics = mount.mount_metrics(env)
  error = metrics["joint_error"].abs().amax(dim=1)
  value = torch.exp(-(error / GUARD_LIMITS["rider_pose_error"]).square())
  return torch.where(metrics["stable"] & torch.isfinite(error), value, 0.0)


def configure_readiness_objective(
  cfg: ManagerBasedRlEnvCfg, *, pose_lambda: float, gamma: float
) -> tuple[ManagerBasedRlEnvCfg, dict]:
  """Apply only after the existing hard-limit training adapter has validated cfg."""
  from mjlab.managers.reward_manager import RewardTermCfg
  from mjlab.managers.termination_manager import TerminationTermCfg

  recipe = readiness_objective(pose_lambda)
  names = list(cfg.terminations)
  success = cfg.terminations.get("mount_success")
  hard_limit = cfg.terminations.get("mount_joint_limit_violation")
  completion = cfg.rewards.get("mount_completion")
  if (
    names[-2:] != ["mount_joint_limit_violation", "mount_success"]
    or hard_limit is None
    or hard_limit.func is not mount.mount_joint_limit_violation
    or hard_limit.time_out
    or hard_limit.params
    or success is None
    or success.func is not mount.mount_success
    or success.time_out
    or success.params != {"dwell_s": PHYSICAL_DWELL_S}
    or completion is None
    or completion.func is not mount.mount_completion
    or completion.weight != 50.0
    or completion.params
    or "mount_near_goal_max_pose" in cfg.rewards
  ):
    raise ValueError(
      "Readiness objective requires the validated original training recipe"
    )
  configured = deepcopy(cfg)
  configured.terminations["mount_success"] = TerminationTermCfg(
    func=mount_readiness_success,
    params={"dwell_s": PHYSICAL_DWELL_S, "guard_dwell_s": GUARD_DWELL_S},
  )
  # Explicit zero still enables dual dwell, without an extra reward evaluation.
  if pose_lambda:
    configured.rewards["mount_near_goal_max_pose"] = RewardTermCfg(
      func=near_goal_max_pose, weight=float(pose_lambda)
    )
  validate_readiness_configuration(configured, recipe, gamma=gamma)
  return configured, recipe


def validate_readiness_configuration(
  cfg: ManagerBasedRlEnvCfg, recipe: object, *, gamma: float
) -> None:
  """Bind runner metadata to the actual objective, including the reward bound."""
  value = validate_readiness_objective(recipe)
  success = cfg.terminations.get("mount_success")
  pose = cfg.rewards.get("mount_near_goal_max_pose")
  if value is None:
    if (
      success is not None and success.func is mount_readiness_success
    ) or pose is not None:
      raise ValueError("Readiness terms require explicit matching objective metadata")
    return
  completion = cfg.rewards.get("mount_completion")
  hard_limit = cfg.terminations.get("mount_joint_limit_violation")
  if (
    list(cfg.terminations)[-2:] != ["mount_joint_limit_violation", "mount_success"]
    or hard_limit is None
    or hard_limit.func is not mount.mount_joint_limit_violation
    or hard_limit.time_out
    or hard_limit.params
    or success is None
    or success.func is not mount_readiness_success
    or success.time_out
    or success.params != {"dwell_s": PHYSICAL_DWELL_S, "guard_dwell_s": GUARD_DWELL_S}
    or completion is None
    or completion.func is not mount.mount_completion
    or completion.weight != 50.0
    or completion.params
    or not cfg.scale_rewards_by_dt
    or cfg.decimation * cfg.sim.mujoco.timestep != value["step_dt"]
    or gamma != value["gamma"]
  ):
    raise ValueError(
      "Readiness metadata does not match the installed training objective"
    )
  weight = value["pose_lambda"]
  if (weight == 0 and pose is not None) or (
    weight != 0
    and (
      pose is None
      or pose.func is not near_goal_max_pose
      or pose.weight != weight
      or pose.params
    )
  ):
    raise ValueError("Readiness pose reward does not match explicit lambda")
