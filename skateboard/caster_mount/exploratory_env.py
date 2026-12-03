"""Early prepared-state exploration, with a matched front-left reward candidate.

The actor, physical criteria and paired reset remain unchanged. Geometry enters
only this training reward and the existing privileged critic. Actual clean
phase3/0 captures may have failed future suffixes; they are not demonstrations
of successful full prepared mounts.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch

RECIPE = "exploratory_early_v1"
CONTRACT = "caster_exploratory_early_env_v1"
REWARD_VARIANTS = ("baseline", "fl_acquisition_v1")
REWARD_NAME = "front_left_acquisition"
REWARD_WEIGHT = 1.0
FIRST_TICK, LAST_TICK = 58, 228
FOOT_RADIUS_M = 0.01995
TARGET_X_M = 0.076
CLEARANCE_M = 0.008
TARGET_GAP_M = 0.025
BORROWED_FORMULA_SOURCE = "src/mjlab/tasks/pupper_skate/mdp/mount.py"
BORROWED_FORMULA_SHA256 = (
  "0edcaf5fabcfe1dae25dcc7a3dfdbe54e76fd545f55a3efe02beda957109a37f"
)


def geometry_contract() -> dict[str, Any]:
  """Read the actual traced deck outline; never instantiate a physical model."""
  from mjlab.asset_zoo.robots.mini_cruiser import skateboard_constants as board
  from mjlab.tasks.pupper_skate.mdp import mount

  x, width = board.DECK_STATIONS_X, board.DECK_STATIONS_HALF_WIDTH
  if (
    mount._FOOT_RADIUS != FOOT_RADIUS_M
    or x.ndim != 1
    or width.shape != x.shape
    or len(x) < 2
    or not np.isfinite(x).all()
    or not np.isfinite(width).all()
    or not np.all(np.diff(x) > 0)
    or np.any(width < 0)
    or not x[0] < TARGET_X_M < x[-1]
  ):
    raise ValueError(
      "Front-left reward requires the recorded sphere/traced-deck geometry"
    )
  half = float(np.interp(TARGET_X_M, x, width))
  if half <= FOOT_RADIUS_M + 0.005:
    raise ValueError("Front-left target must have space inside the traced deck inset")
  path = Path(board.__file__).parent / "assets/board_geometry.json"
  return {
    "coordinates": "actual deck-body local axes, +x toward nose; actual deck top per world",
    "foot_radius_m": FOOT_RADIUS_M,
    "target_x_m": TARGET_X_M,
    "target_half_width_m": half,
    "outside_target_y_m": -half - FOOT_RADIUS_M - CLEARANCE_M,
    "deck_station_x_extent_m": [float(x[0]), float(x[-1])],
    "deck_geometry_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    "deck_shape": "traced mesh, not an infinite plane or a box-width substitute",
  }


def reward_contract(*, enabled: bool) -> dict[str, Any]:
  if type(enabled) is not bool:
    raise ValueError("Reward enable flag must be explicit boolean")
  return {
    "contract": "caster_fl_acquisition_reward_v1",
    "enabled": enabled,
    "weight": REWARD_WEIGHT if enabled else 0.0,
    "minimum": 0.0,
    "maximum": 0.5,
    "active_control_ticks_inclusive": [FIRST_TICK, LAST_TICK],
    "phase_s": "1.1 <= reference_time < 4.4, sampled at52Hz",
    "geometry": geometry_contract(),
    "clearance_m": CLEARANCE_M,
    "target_gap_m": TARGET_GAP_M,
    "distance_scales_m": {"x": 0.08, "y": 0.06, "z_clear": 0.04, "z_unclear": 0.08},
    "formula": "active*(0.5*loaded+0.25*(clear+exp(-D))*(not loaded)*(not touching))",
    "distance": "D=((x-.076)/.08)^2+((y-y_target)/.06)^2+((z-top-radius-.025)/z_scale)^2",
    "clear": "z-top-radius >= .008",
    "y_target": "0 if clear else -traced_half_width(.076)-radius-.008",
    "loaded": "existing FL load>=1N, traced-inset and deck-top predicate",
    "touching": "existing FL assembly contact-sensor found>0; side contact earns no approach credit",
    "handoff": "at tick229 existing due-FL deck reward supplies0.5 for loaded contact",
    "back_left_bonus": False,
    "front_right_bonus": False,
    "reward_scaled_by_control_dt_once": True,
    "hard_physical_criteria_changed": False,
    "actor_observations_changed": False,
    "borrowed_formula_source": BORROWED_FORMULA_SOURCE,
    "borrowed_formula_source_sha256": BORROWED_FORMULA_SHA256,
  }


def front_left_acquisition_value(
  reference_ticks: torch.Tensor,
  foot_deck_position: torch.Tensor,
  deck_top: torch.Tensor,
  loaded: torch.Tensor,
  touching: torch.Tensor,
  *,
  outside_target_y_m: float,
) -> torch.Tensor:
  """Pure per-row shaping. No back-left state, contact, action or actor is used."""
  n = reference_ticks.numel()
  if (
    reference_ticks.ndim != 1
    or reference_ticks.dtype not in (torch.int32, torch.int64)
    or foot_deck_position.shape != (n, 3)
    or any(value.shape != (n,) for value in (deck_top, loaded, touching))
    or loaded.dtype != torch.bool
    or touching.dtype != torch.bool
    or not np.isfinite(outside_target_y_m)
    or outside_target_y_m >= 0
  ):
    raise ValueError(
      "Front-left reward requires matching ticks, coordinates and contact flags"
    )
  finite = torch.isfinite(foot_deck_position).all(dim=1) & torch.isfinite(deck_top)
  x, y, z = foot_deck_position.unbind(dim=1)
  clear = z - deck_top - FOOT_RADIUS_M >= CLEARANCE_M
  target_y = torch.where(
    clear, torch.zeros_like(y), torch.full_like(y, outside_target_y_m)
  )
  target_z = deck_top + FOOT_RADIUS_M + TARGET_GAP_M
  z_scale = torch.where(clear, torch.full_like(z, 0.04), torch.full_like(z, 0.08))
  distance = (
    ((x - TARGET_X_M) / 0.08).square()
    + ((y - target_y) / 0.06).square()
    + ((z - target_z) / z_scale).square()
  )
  approach = 0.25 * (clear.to(z.dtype) + torch.exp(-distance))
  score = 0.5 * loaded.to(z.dtype) + approach * (~loaded & ~touching).to(z.dtype)
  active = (reference_ticks >= FIRST_TICK) & (reference_ticks <= LAST_TICK) & finite
  # Nonfinite physical state is still a strict termination. Return no shaping
  # credit so its failed transition cannot inject NaN into the PPO reward.
  return torch.where(active, score, torch.zeros_like(score))


def front_left_acquisition(env: Any) -> torch.Tensor:
  from skateboard.caster_mount.robust_env import _monitor

  monitor = _monitor(env)
  monitor.update()
  metrics = monitor.metrics
  sensor = env.scene["deck_feet_contact"]
  names = [name.split("/")[-1] for name in sensor.primary_names]
  if names.count("leg_front_l_3") != 1 or sensor.data.found is None:
    raise ValueError(
      "Front-left reward requires the existing unambiguous contact sensor"
    )
  found = sensor.data.found[:, names.index("leg_front_l_3")] > 0
  geometry = getattr(env, "_caster_fl_reward_geometry", None)
  if geometry is None:
    geometry = geometry_contract()
    env._caster_fl_reward_geometry = geometry
  return front_left_acquisition_value(
    env.command_manager.get_term("motion").reference_control_ticks,
    metrics["left_foot_deck_pos"][:, 0],
    metrics["deck_top"],
    metrics["deck_contacts"][:, 0],
    found,
    outside_target_y_m=geometry["outside_target_y_m"],
  )


def configure_exploratory_env(
  cfg: Any, bank_path: Path, *, reward_variant: str
) -> dict[str, Any]:
  """Opt in to the exact verified early bank and one explicitly selected reward."""
  from skateboard.caster_mount.exploratory_inputs import (
    read_exploratory_bank,
    validate_exploratory_num_envs,
  )
  from skateboard.caster_mount.robust_env import configure_robust_env

  from mjlab.managers.reward_manager import RewardTermCfg

  if reward_variant not in REWARD_VARIANTS:
    raise ValueError("Choose explicit baseline or fl_acquisition_v1 reward variant")
  _, _, admission = read_exploratory_bank(Path(bank_path))
  validate_exploratory_num_envs(cfg.scene.num_envs)
  if not cfg.scale_rewards_by_dt:
    raise ValueError("Exploratory rewards require one control-dt scaling")
  result = configure_robust_env(
    cfg, bank_path, recipe="goal_reverse_v2", require_strict_restore=True
  )
  if not result["bank"]["restore_semantics"]["strict_recorded_restore"]:
    raise ValueError("Exploratory entry must retain strict recorded restoration")
  if REWARD_NAME in cfg.rewards:
    raise ValueError("Exploratory front-left term was already installed")
  enabled = reward_variant == "fl_acquisition_v1"
  if enabled:
    cfg.rewards[REWARD_NAME] = RewardTermCfg(
      func=front_left_acquisition, weight=REWARD_WEIGHT
    )
  result.update(
    contract=CONTRACT,
    recipe=RECIPE,
    reward_variant=reward_variant,
    input_admission=admission,
    front_left_reward=reward_contract(enabled=enabled),
    sampling="50% nominal phase0;50% prepared actual phase3, then phase0 only after complete-source success gate",
    curriculum_scope="Two captured prepared trajectories of hardware seed43; not independent randomized seeds or broad robustness qualification",
    curriculum_gate="Existing3→0 curriculum;all source windows>=60% strict completed18s success;nominal in-flight outcomes retain legacy v1 bookkeeping",
    admission_policy="clean_recorded_prefix_future_failure_allowed",
    full_start_qualification=False,
  )
  return result
