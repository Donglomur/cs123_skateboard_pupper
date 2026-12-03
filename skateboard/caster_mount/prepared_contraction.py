"""Optional same-draw contraction before a prepared world's first floor reset.

Only primary parameters are contracted. No recorded loaded state is moved to a
different physical world, and no derived mass or solver fields are interpolated.
This constructs development worlds; it does not qualify the full prepared range.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Mapping

import torch

CONTRACT = "caster_prepared_contraction_v1"
INERTIAL_FIELDS = ("body_mass", "body_inertia", "body_ipos", "body_iquat")
LINEAR_FIELDS = (
  "actuator_gainprm",
  "actuator_biasprm",
  "geom_friction",
  "geom_pos",
  "jnt_stiffness",
  "dof_damping",
  "dof_frictionloss",
)
PRIMARY_FIELDS = INERTIAL_FIELDS + LINEAR_FIELDS


def validate_alpha(alpha: float) -> float:
  if isinstance(alpha, bool) or not isinstance(alpha, (float, int)):
    raise ValueError("prepared alpha must be a finite number in [0,1]")
  alpha = float(alpha)
  if not math.isfinite(alpha) or not 0 <= alpha <= 1:
    raise ValueError("prepared alpha must be a finite number in [0,1]")
  return alpha


def validate_development_seed(seed: int | None) -> None:
  if seed is not None and 101 <= seed <= 116:
    raise ValueError("--prepared-alpha cannot use protected seeds 101..116")


def configure_prepared_contraction(cfg: Any, alpha: float, profile: str) -> dict:
  """Shrink only reset ranges; preserve startup draws and their ordering."""
  from mjlab.envs.mdp import dr

  alpha = validate_alpha(alpha)
  validate_development_seed(getattr(cfg, "seed", None))
  if profile != "prepared":
    raise ValueError("--prepared-alpha requires --profile prepared")
  if hasattr(cfg, "_caster_prepared_contraction"):
    raise ValueError("prepared contraction already configured")
  for name in ("inertial", "board_inertial"):
    event = cfg.events[name]
    if event.func is not dr.pseudo_inertia or event.mode != "startup":
      raise ValueError(f"{name} must remain startup pseudo_inertia")
    for key, value in event.params.items():
      if key.endswith("_range") and key != "alpha_range" and value is not None:
        if any(float(x) != 0 for x in value):
          raise ValueError("contraction supports density-only pseudo_inertia")
  # Current upstream inertia overwrites the earlier base COM draw. Activating
  # that draw by reordering would change the distribution being contracted.
  names = list(cfg.events)
  if names.index("base_com") > names.index("inertial"):
    raise ValueError("prepared base_com/inertial event order changed")
  reset = cfg.events["reset_board"]
  caster = cfg.events["reset_caster_swivel"]
  if reset.mode != "reset" or caster.mode != "reset":
    raise ValueError("placement and caster must remain reset events")
  if tuple(reset.params["stop_height_range"]) != (-0.01, -0.01):
    raise ValueError("contracted prepared worlds require disabled wheel stops")
  placement = {}
  for key in ("x_range", "y_range", "yaw_range"):
    before = list(reset.params[key])
    reset.params[key] = tuple(alpha * x for x in before)
    placement[key] = {"prepared": before, "contracted": list(reset.params[key])}
  before = list(caster.params["position_range"])
  caster.params["position_range"] = tuple(alpha * x for x in before)
  placement["caster_position_range"] = {
    "prepared": before,
    "contracted": list(caster.params["position_range"]),
  }
  receipt = {
    "contract": CONTRACT,
    "alpha": alpha,
    "placement_ranges": placement,
    "nominal_center": "compiled model, zero encoder bias, original parking target and straight caster",
    "scope": "contracted development distribution; not full prepared-envelope qualification",
    "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
  }
  cfg._caster_prepared_contraction = receipt
  return receipt


def _inertia_tensor(inertia: torch.Tensor, quat: torch.Tensor) -> torch.Tensor:
  from mjlab.utils.lab_api.math import matrix_from_quat

  rotation = matrix_from_quat(quat)
  return rotation @ torch.diag_embed(inertia) @ rotation.mT


def contract_primary_arrays(
  defaults: Mapping[str, torch.Tensor], draw: Mapping[str, torch.Tensor], alpha: float
) -> dict[str, torch.Tensor]:
  """Pure array operation, validating the current density-only physical model.

  Defaults are unbatched compiled fields; draw includes the environment axis.
  Quaternion frames may be equivalent without matching element-by-element.
  """
  alpha = validate_alpha(alpha)
  if set(defaults) != set(PRIMARY_FIELDS) or set(draw) != set(PRIMARY_FIELDS):
    raise ValueError("exact declared primary field set required")
  for key in PRIMARY_FIELDS:
    if (
      draw[key].ndim != defaults[key].ndim + 1
      or draw[key].shape[1:] != defaults[key].shape
    ):
      raise ValueError(f"invalid primary field shape: {key}")
    if draw[key].shape[0] != draw["body_mass"].shape[0]:
      raise ValueError("different environment counts in primary fields")
    if not torch.isfinite(draw[key]).all() or not torch.isfinite(defaults[key]).all():
      raise ValueError(f"nonfinite primary field: {key}")
  mass0 = defaults["body_mass"]
  positive = mass0 > 0
  if (mass0 < 0).any() or (draw["body_mass"][:, positive] <= 0).any():
    raise ValueError("invalid body mass")
  if not torch.equal(
    draw["body_mass"][:, ~positive],
    mass0[~positive].expand_as(draw["body_mass"][:, ~positive]),
  ):
    raise ValueError("zero-mass bodies changed")
  scale = torch.ones_like(draw["body_mass"])
  scale[:, positive] = draw["body_mass"][:, positive] / mass0[positive]
  if not torch.allclose(
    draw["body_ipos"],
    defaults["body_ipos"].expand_as(draw["body_ipos"]),
    rtol=2e-4,
    atol=2e-6,
  ):
    raise ValueError("source COM differs from density-only compiled center")
  tensor0 = _inertia_tensor(defaults["body_inertia"], defaults["body_iquat"])
  tensor_draw = _inertia_tensor(draw["body_inertia"], draw["body_iquat"])
  if not torch.allclose(
    tensor_draw, tensor0 * scale[..., None, None], rtol=2e-4, atol=2e-9
  ):
    raise ValueError("source inertia is not a density-scaled compiled tensor")
  if alpha == 1:
    return {key: value.clone() for key, value in draw.items()}
  if alpha == 0:
    return {key: defaults[key].expand_as(draw[key]).clone() for key in PRIMARY_FIELDS}
  result = {
    key: defaults[key] + alpha * (draw[key] - defaults[key]) for key in LINEAR_FIELDS
  }
  density = 1 + alpha * (scale - 1)
  result.update(
    body_mass=mass0 * density,
    body_inertia=defaults["body_inertia"] * density[..., None],
    body_ipos=defaults["body_ipos"].expand_as(draw["body_ipos"]).clone(),
    body_iquat=defaults["body_iquat"].expand_as(draw["body_iquat"]).clone(),
  )
  return result


def _hash_arrays(arrays: Mapping[str, torch.Tensor]) -> str:
  digest = hashlib.sha256()
  for name in sorted(arrays):
    array = arrays[name].detach().cpu().contiguous().numpy()
    digest.update(name.encode())
    digest.update(str(array.dtype).encode())
    digest.update(str(array.shape).encode())
    digest.update(array.tobytes())
  return digest.hexdigest()


@torch.inference_mode()
def apply_prepared_contraction(env: Any) -> dict | None:
  """Apply once after startup DR and before any reset/physics/controller gains."""
  config = getattr(env.cfg, "_caster_prepared_contraction", None)
  if config is None:
    return None
  if hasattr(env, "_caster_prepared_contraction_applied"):
    raise ValueError("prepared contraction already applied")
  motion = env.command_manager.get_term("motion")
  if env._sim_step_counter != 0 or motion.command_counter.any():
    raise ValueError("prepared contraction must precede the first floor reset")
  from skateboard.caster_mount.robust_entry import ensure_per_world_meaninertia

  from mjlab.managers.event_manager import RecomputeLevel

  defaults = {key: env.sim.get_default_field(key).clone() for key in PRIMARY_FIELDS}
  draw = {key: getattr(env.sim.model, key).clone() for key in PRIMARY_FIELDS}
  alpha = config["alpha"]
  contracted = contract_primary_arrays(defaults, draw, alpha)
  bias = env.scene["robot"].data.encoder_bias
  before_bias = bias.clone()
  if not torch.isfinite(before_bias).all():
    raise ValueError("nonfinite encoder bias")
  ensure_per_world_meaninertia(env.sim, env.num_envs)
  for key, value in contracted.items():
    getattr(env.sim.model, key).copy_(value)
  bias.copy_(before_bias * alpha)
  # Never blend body_subtreemass, invweights, actuator_acc0 or solver statistics.
  # The normal subsequent reset clears transient solver state and recomputes
  # forward/sensing from the actual floor placement for this physical world.
  env.sim.recompute_constants(RecomputeLevel.set_const)
  receipt = {
    **config,
    "applied_before_first_reset": True,
    "primary_fields": list(PRIMARY_FIELDS),
    "compiled_primary_sha256": _hash_arrays(defaults),
    "prepared_draw_sha256": _hash_arrays({**draw, "encoder_bias": before_bias}),
    "contracted_primary_sha256": _hash_arrays({**contracted, "encoder_bias": bias}),
    "mass_method": "per-body density 1+alpha*(draw_mass/compiled_mass-1); compiled COM/principal frame",
    "recomputed": "set_const, including per-world meaninertia",
    "state_transplant": False,
  }
  env._caster_prepared_contraction_applied = receipt
  return receipt
