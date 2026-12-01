"""Explicit training-only nominal anchors for the reference mounting task.

This changes which training worlds receive the existing randomization; it does
not change the task's physical model, rewards, observations or audit criteria.
Worlds in a fixed prefix retain nominal model parameters and placement. All
remaining worlds use the original startup and placement events unchanged.

The caller must apply this helper after choosing the number of training worlds.
Evaluation and initialization-only exports should use the unmodified task.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import RecomputeLevel
from mjlab.tasks.pupper_skate.mdp.mount import reset_mount_layout

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg


# These implementations write only selected worlds. Reject new startup terms
# until their subset semantics have been checked; accepting an arbitrary event
# could silently randomize the nominal prefix as well.
_SUBSET_SAFE_STARTUP = frozenset(
  (
    dr.geom_friction,
    dr.encoder_bias,
    dr.body_com_offset,
    dr.pd_gains,
    dr.pseudo_inertia,
    dr.joint_stiffness,
  )
)


def _selected_ids(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | slice | None,
  expected_num_envs: int,
) -> torch.Tensor:
  if env.num_envs != expected_num_envs:
    raise ValueError("Nominal anchor mixture world count changed after configuration")
  if env_ids is None or isinstance(env_ids, slice):
    ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    return ids if env_ids is None else ids[env_ids]
  if (
    not isinstance(env_ids, torch.Tensor)
    or env_ids.ndim != 1
    or env_ids.dtype not in (torch.int32, torch.int64)
  ):
    raise ValueError("Nominal anchor events require one-dimensional integer env_ids")
  if ((env_ids < 0) | (env_ids >= env.num_envs)).any():
    raise ValueError("Nominal anchor event env_ids are out of range")
  return env_ids


@dataclass(frozen=True)
class _RandomizedStartup:
  """Preserve manager metadata while selecting the randomized population."""

  original: Callable[..., None]
  nominal_count: int
  expected_num_envs: int

  @property
  def model_fields(self) -> tuple[str, ...]:
    return getattr(self.original, "model_fields", ())

  @property
  def recompute(self) -> RecomputeLevel:
    return getattr(self.original, "recompute", RecomputeLevel.none)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | slice | None,
    **params: Any,
  ) -> None:
    ids = _selected_ids(env, env_ids, self.expected_num_envs)
    randomized = ids[ids >= self.nominal_count]
    if randomized.numel():
      self.original(env, randomized, **params)


@dataclass(frozen=True)
class _MixedMountReset:
  """Keep partial-reset membership and the original randomized placement."""

  nominal_count: int
  expected_num_envs: int

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | slice | None,
    **params: Any,
  ) -> None:
    ids = _selected_ids(env, env_ids, self.expected_num_envs)
    randomized = ids[ids >= self.nominal_count]
    nominal = ids[ids < self.nominal_count]
    # The random arm retains its configured parameters. Splitting the calls
    # changes RNG consumption compared with a wholly randomized batch; this is
    # a training mixture, not a paired audit with identical random draws.
    if randomized.numel():
      reset_mount_layout(env, randomized, **params)
    if nominal.numel():
      nominal_params: dict[str, Any] = {
        **params,
        "xy_noise": 0.0,
        "yaw_noise": 0.0,
        "relative_yaw_noise": 0.0,
      }
      reset_mount_layout(env, nominal, **nominal_params)


def with_nominal_mount_anchors(
  cfg: ManagerBasedRlEnvCfg,
  fraction: float,
  *,
  training: bool,
) -> tuple[ManagerBasedRlEnvCfg, dict[str, Any]]:
  """Return a cloned training configuration and explicit mixture provenance.

  ``fraction`` is the requested nominal share. Membership is the fixed prefix
  ``env_id < floor(fraction * num_envs)``. A positive mixture must contain at
  least one world in each population. Zero keeps every event unchanged.

  This opt-in requires ``training=True``; no task, evaluator or export invokes it
  automatically. The returned config must not be reused as a randomized audit.
  Actor noise and IMU latency are retained in both populations.
  """
  if training is not True:
    raise ValueError("Nominal mounting anchors are for explicit training only")
  if isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
    raise ValueError("Nominal anchor fraction must be a finite number in [0, 1)")
  if not math.isfinite(fraction) or not 0.0 <= fraction < 1.0:
    raise ValueError("Nominal anchor fraction must be a finite number in [0, 1)")
  num_envs = cfg.scene.num_envs
  if isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs < 1:
    raise ValueError("Nominal anchor mixture requires a positive world count")
  count = math.floor(fraction * num_envs)
  if fraction > 0 and not 1 <= count < num_envs:
    raise ValueError("Nominal anchor mixture needs at least one world in each group")
  if any(
    isinstance(event.func, (_RandomizedStartup, _MixedMountReset))
    for event in cfg.events.values()
  ):
    raise ValueError("Nominal anchor mixture is already configured")

  clone = deepcopy(cfg)
  startup_names = [
    name for name, event in clone.events.items() if event.mode == "startup"
  ]
  metadata: dict[str, Any] = {
    "protocol": "nominal_prefix_v1",
    "scope": "training_only",
    "requested_fraction": float(fraction),
    "realized_fraction": count / num_envs,
    "nominal_env_count": count,
    "randomized_env_count": num_envs - count,
    "num_envs": num_envs,
    "membership": "env_id < nominal_env_count",
    "nominal_definition": "no startup randomization; zero xy/yaw/relative-yaw reset noise",
    "actor_noise_and_imu_latency": "unchanged in both populations",
    "home_hold_seconds": 0.0,
    "startup_events": startup_names,
    "random_draw_pairing": "not paired with an all-randomized batch",
  }
  if count == 0:
    return clone, metadata

  reset = clone.events.get("reset_mount")
  if reset is None or reset.mode != "reset" or reset.func is not reset_mount_layout:
    raise ValueError("Nominal anchors require the original reset_mount_layout event")
  # Keep event order, params and SceneEntityCfg values at their original level.
  # EventManager only resolves entity selectors directly in event.params.
  for name in startup_names:
    event = clone.events[name]
    if not any(event.func is safe for safe in _SUBSET_SAFE_STARTUP):
      raise ValueError(
        f"Startup event {name!r} is not reviewed for nominal-anchor subsets"
      )
    event.func = _RandomizedStartup(event.func, count, num_envs)
  reset.func = _MixedMountReset(count, num_envs)
  return clone, metadata
