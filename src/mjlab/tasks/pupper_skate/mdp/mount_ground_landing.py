"""Training-only first eligible landing, with no observation or physics calls.

The original physical/readiness event remains the decision time. An incompatible
first event ends the episode immediately without the completion bonus; it never
continues until a later, more convenient landing. All shared state is updated
once per common control counter and reset by the normal termination manager.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.tasks.pupper_skate.board_aware_objective import (
  GUARD_DWELL_S,
  PHYSICAL_DWELL_S,
)
from mjlab.tasks.pupper_skate.board_ground_landing import (
  FOOT_DWELL_S,
  FOOT_MAX_NORM_M,
  FOOT_REWARD_WEIGHT,
  FOOT_SIGMA_M,
  FOOT_SITE_NAMES,
  FOOT_TARGET_XY_M,
  INCOMPATIBLE_TERM,
  ground_landing_objective,
  validate_ground_landing_objective,
)
from mjlab.tasks.pupper_skate.mdp import mount, mount_readiness
from mjlab.utils.lab_api.math import quat_apply_inverse

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
  from mjlab.managers.termination_manager import TerminationTermCfg


def ground_foot_errors(env: ManagerBasedRlEnv) -> dict[str, torch.Tensor]:
  """Read FR/BR XY in the deck body's axes, never board-root or mesh axes."""
  robot, board = env.scene["robot"], env.scene["board"]
  site_ids, _ = robot.find_sites(FOOT_SITE_NAMES, preserve_order=True)
  body_ids, _ = board.find_bodies("deck")
  deck_pos = board.data.body_link_pos_w[:, body_ids[0]]
  deck_quat = board.data.body_link_quat_w[:, body_ids[0]]
  feet = robot.data.site_pos_w[:, site_ids]
  local = quat_apply_inverse(
    deck_quat[:, None, :].expand(-1, 2, -1), feet - deck_pos[:, None, :]
  )[..., :2]
  target = local.new_tensor(FOOT_TARGET_XY_M)
  error = local - target
  norms = error.norm(dim=-1)
  return {
    "foot_xy_deck": local,
    "errors_xy": error,
    "norm_errors": norms,
    "finite": torch.isfinite(error).all(dim=(-2, -1)),
  }


def ground_foot_xy_errors(
  env: ManagerBasedRlEnv, metrics: dict | None = None
) -> torch.Tensor:
  """Convenience API for independent first-episode audit/calibration trackers."""
  del metrics
  return ground_foot_errors(env)["errors_xy"]


def current_physical_failure(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Keep the new incompatibility outcome separate from physical failure cost."""
  manager = env.termination_manager
  failed = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
  for name in manager.active_terms:
    if name not in {"mount_success", INCOMPATIBLE_TERM} and not (
      manager.get_term_cfg(name).time_out
    ):
      failed |= manager.get_term(name)
  return failed


class GroundLandingState:
  """Read-only measurements plus independent contiguous clocks and first event."""

  def __init__(self, env: ManagerBasedRlEnv):
    self.stable_time = torch.zeros(env.num_envs, device=env.device)
    self.guard_time = torch.zeros_like(self.stable_time)
    self.foot_time = torch.zeros_like(self.stable_time)
    self.original_eligible = torch.zeros_like(self.stable_time, dtype=torch.bool)
    self.first_event = torch.zeros_like(self.original_eligible)
    self.compatible_first_event = torch.zeros_like(self.original_eligible)
    self.incompatible_first_event = torch.zeros_like(self.original_eligible)
    self.decided = torch.zeros_like(self.original_eligible)
    self.errors_xy = torch.zeros(env.num_envs, 2, 2, device=env.device)
    self.norm_errors = torch.zeros(env.num_envs, 2, device=env.device)
    self.foot_xy_deck = torch.zeros_like(self.errors_xy)
    self.shaping = torch.zeros_like(self.stable_time)
    # Expose the exact already-evaluated predicates to bounded diagnostics.
    self.physical_stable = torch.zeros_like(self.original_eligible)
    self.guard_ready = torch.zeros_like(self.original_eligible)
    self.current_safe = torch.zeros_like(self.original_eligible)
    self._last_step: int | None = None

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    selected = slice(None) if env_ids is None else env_ids
    for name in (
      "stable_time",
      "guard_time",
      "foot_time",
      "original_eligible",
      "first_event",
      "compatible_first_event",
      "incompatible_first_event",
      "decided",
      "errors_xy",
      "norm_errors",
      "foot_xy_deck",
      "shaping",
      "physical_stable",
      "guard_ready",
      "current_safe",
    ):
      getattr(self, name)[selected] = 0
    # Do not invalidate the global cache: a same-tick post-reset diagnostic
    # must not advance the non-reset worlds a second time. The next env step
    # increments common_step_counter before any termination term is evaluated.

  def update(
    self, env: ManagerBasedRlEnv, metrics: dict | None = None
  ) -> GroundLandingState:
    step = env.common_step_counter
    if self._last_step == step:
      return self
    self._last_step = step
    metrics = mount.mount_metrics(env) if metrics is None else metrics
    feet = ground_foot_errors(env)
    safe = ~current_physical_failure(env)
    stable = metrics["stable"]
    ready = mount_readiness.guard_ready(env, metrics)
    self.physical_stable = stable.clone()
    self.guard_ready = ready.clone()
    self.current_safe = safe.clone()
    foot_ready = (
      stable
      & ready
      & safe
      & feet["finite"]
      & (feet["norm_errors"].amax(dim=1) <= FOOT_MAX_NORM_M)
    )
    self.stable_time = torch.where(stable & safe, self.stable_time + env.step_dt, 0.0)
    self.guard_time = torch.where(ready & safe, self.guard_time + env.step_dt, 0.0)
    self.foot_time = torch.where(foot_ready, self.foot_time + env.step_dt, 0.0)
    self.original_eligible = (
      (self.stable_time >= PHYSICAL_DWELL_S - 1e-6)
      & (self.guard_time >= GUARD_DWELL_S - 1e-6)
      & safe
    )
    self.first_event = self.original_eligible & ~self.decided
    compatible = self.foot_time >= FOOT_DWELL_S - 1e-6
    self.compatible_first_event |= self.first_event & compatible
    self.incompatible_first_event |= self.first_event & ~compatible
    self.decided |= self.first_event
    # Current physical failure always vetoes success, including in direct
    # diagnostic calls that deliberately omit the usual immediate reset.
    self.compatible_first_event &= safe
    self.errors_xy = feet["errors_xy"]
    self.norm_errors = feet["norm_errors"]
    self.foot_xy_deck = feet["foot_xy_deck"]
    score = torch.exp(
      -self.errors_xy.square().sum(dim=-1).mean(dim=-1) / (2 * FOOT_SIGMA_M**2)
    )
    self.shaping = torch.where(stable & feet["finite"], score, 0.0)
    return self


class mount_ground_landing_success(GroundLandingState):
  def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRlEnv):
    del cfg
    super().__init__(env)

  def __call__(
    self, env: ManagerBasedRlEnv, dwell_s: float, guard_dwell_s: float
  ) -> torch.Tensor:
    if dwell_s != PHYSICAL_DWELL_S or guard_dwell_s != GUARD_DWELL_S:
      raise ValueError("Ground landing retains physical 1.5s and readiness 1s")
    return self.update(env).compatible_first_event


def _training_state(env: ManagerBasedRlEnv) -> mount_ground_landing_success:
  state = env.termination_manager.get_term_cfg("mount_success").func
  if not isinstance(state, mount_ground_landing_success):
    raise ValueError("Ground landing terms require their shared success state")
  return state.update(env)


def incompatible_first_handoff(env: ManagerBasedRlEnv) -> torch.Tensor:
  return _training_state(env).incompatible_first_event


def ground_foot_shaping(env: ManagerBasedRlEnv) -> torch.Tensor:
  return _training_state(env).shaping


def physical_failure_cost(env: ManagerBasedRlEnv) -> torch.Tensor:
  return current_physical_failure(env).float() / env.step_dt


def configure_ground_landing_objective(
  cfg: ManagerBasedRlEnvCfg, *, gamma: float
) -> tuple[ManagerBasedRlEnvCfg, dict]:
  """Overlay the exact v2 recipe on the original hard-limit training config."""
  from mjlab.managers.reward_manager import RewardTermCfg
  from mjlab.managers.termination_manager import TerminationTermCfg

  configured, _ = mount_readiness.configure_readiness_objective(
    cfg, pose_lambda=2.0, gamma=gamma
  )
  failure = configured.rewards.get("mount_failure")
  if failure is None or failure.func is not mount.mount_failure or failure.params:
    raise ValueError("Ground landing requires the original physical failure reward")
  configured.terminations.pop("mount_success")
  configured.terminations[INCOMPATIBLE_TERM] = TerminationTermCfg(
    func=incompatible_first_handoff,
  )
  configured.terminations["mount_success"] = TerminationTermCfg(
    func=mount_ground_landing_success,
    params={"dwell_s": PHYSICAL_DWELL_S, "guard_dwell_s": GUARD_DWELL_S},
  )
  configured.rewards["mount_near_goal_ground_feet"] = RewardTermCfg(
    func=ground_foot_shaping, weight=FOOT_REWARD_WEIGHT
  )
  configured.rewards["mount_failure"].func = physical_failure_cost
  recipe = ground_landing_objective()
  validate_ground_landing_configuration(configured, recipe, gamma=gamma)
  return configured, recipe


def validate_ground_landing_configuration(
  cfg: ManagerBasedRlEnvCfg, recipe: object, *, gamma: float
) -> None:
  """Require the selected objective and ordering without altering defaults."""
  from copy import deepcopy

  validate_ground_landing_objective(recipe)
  success = cfg.terminations.get("mount_success")
  incompatible = cfg.terminations.get(INCOMPATIBLE_TERM)
  feet = cfg.rewards.get("mount_near_goal_ground_feet")
  failure = cfg.rewards.get("mount_failure")
  if (
    list(cfg.terminations)[-3:]
    != ["mount_joint_limit_violation", INCOMPATIBLE_TERM, "mount_success"]
    or success is None
    or success.func is not mount_ground_landing_success
    or incompatible is None
    or incompatible.func is not incompatible_first_handoff
    or incompatible.params
    or incompatible.time_out
    or feet is None
    or feet.func is not ground_foot_shaping
    or feet.weight != FOOT_REWARD_WEIGHT
    or feet.params
    or failure is None
    or failure.func is not physical_failure_cost
    or failure.params
  ):
    raise ValueError("Ground landing metadata does not match installed v2 objective")
  # Reconstruct the preserved v1 base and let its exact validator check the
  # physical dwell, readiness, pose term, bonus, timestep, gamma and hard limit.
  restored = deepcopy(cfg)
  restored.terminations.pop(INCOMPATIBLE_TERM)
  restored.terminations["mount_success"].func = mount_readiness.mount_readiness_success
  restored.rewards.pop("mount_near_goal_ground_feet")
  restored.rewards["mount_failure"].func = mount.mount_failure
  from mjlab.tasks.pupper_skate.board_aware_objective import readiness_objective

  mount_readiness.validate_readiness_configuration(
    restored, readiness_objective(2.0), gamma=gamma
  )
