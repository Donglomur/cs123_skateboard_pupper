"""Explicit workload selections, without model/array imports.

No production or preflight dose is selected by this module. Callers must pin a
selection file's original SHA256 and request one independently selected mode.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

CONTRACT = "caster_partial_reverse_training_selection_v1"
RECIPE = "partial_reverse_v1"
EXPLORATORY_CONTRACT = "caster_exploratory_early_training_selection_v1"
EXPLORATORY_RECIPE = "exploratory_early_v1"
_FIXED_ALGORITHM: dict[str, Any] = {
  "steps_per_env": 24,
  "actor_hidden_dims": [384, 256, 256],
  "fixed_raw_std": 0.005,
  "actor_lr": 2e-6,
  "critic_lr": 1e-3,
  "anchor_coefficient": 100,
  "anchor_batch_size": 256,
  "replay_strata": {"nominal_uniform": 96, "nominal_critical": 96, "legacy": 64},
  "entropy_coef": 0,
  "clip_param": 0.1,
  "gamma": 0.995,
  "max_grad_norm": 0.5,
}
_INPUT_KEYS = {"base_checkpoint_sha256", "anchor_sha256", "entry_bank_sha256"}
_MODE_KEYS = {
  "num_envs",
  "total_updates",
  "critic_warmup_updates",
  "max_seconds",
  "checkpoints",
}


def _keys(value: Any, expected: set[str], label: str) -> dict[str, Any]:
  if not isinstance(value, dict) or set(value) != expected:
    raise ValueError(f"{label} must contain exactly the selected fields")
  return value


def _digest(value: Any) -> str:
  if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
    raise ValueError("Input/selection hashes must be lowercase SHA256 strings")
  return value


def _integer(value: Any, label: str, *, minimum: int = 0) -> int:
  if type(value) is not int or value < minimum:
    raise ValueError(f"{label} must be an integer >= {minimum}, never boolean")
  return value


def _numeric(value: Any, label: str, *, positive: bool = False) -> int | float:
  if type(value) not in (int, float):
    raise ValueError(f"{label} must be a finite number, never boolean")
  try:
    finite = math.isfinite(value)
  except OverflowError as exc:
    raise ValueError(f"{label} must be a finite number") from exc
  if not finite or (positive and value <= 0):
    raise ValueError(f"{label} must be finite" + (" and positive" if positive else ""))
  return value


def _algorithm(value: Any) -> dict[str, Any]:
  algorithm = _keys(value, set(_FIXED_ALGORITHM), "algorithm")
  for key, expected in _FIXED_ALGORITHM.items():
    actual = algorithm[key]
    if key == "actor_hidden_dims":
      if not isinstance(actual, list) or any(
        type(width) is not int for width in actual
      ):
        raise ValueError("actor_hidden_dims must be the selected integer widths")
    elif key == "replay_strata":
      strata = _keys(actual, set(expected), "replay_strata")
      for name, count in strata.items():
        _integer(count, f"replay_strata.{name}", minimum=1)
    elif key in ("steps_per_env", "anchor_batch_size"):
      _integer(actual, key, minimum=1)
    else:
      _numeric(actual, key)
    if actual != expected:
      raise ValueError(f"Partial reverse algorithm fixes {key}={expected!r}")
  return json.loads(json.dumps(_FIXED_ALGORITHM))


def _mode(value: Any, name: str) -> dict[str, Any] | None:
  if value is None:
    return None
  mode = _keys(value, _MODE_KEYS, name)
  envs = _integer(mode["num_envs"], f"{name}.num_envs", minimum=1)
  updates = _integer(mode["total_updates"], f"{name}.total_updates", minimum=1)
  warmup = _integer(mode["critic_warmup_updates"], f"{name}.critic_warmup_updates")
  seconds = _numeric(mode["max_seconds"], f"{name}.max_seconds", positive=True)
  if warmup >= updates:
    raise ValueError(f"{name} critic warmup must leave an actor update")
  checkpoints = mode["checkpoints"]
  if (
    not isinstance(checkpoints, list)
    or not checkpoints
    or any(type(tick) is not int or not 0 <= tick <= updates for tick in checkpoints)
    or checkpoints != sorted(set(checkpoints))
    or checkpoints[0] != 0
    or checkpoints[-1] != updates
  ):
    raise ValueError(
      f"{name} checkpoints must be unique increasing integers including0/final"
    )
  if name == "preflight":
    if (envs, updates, warmup, checkpoints) != (4, 2, 1, [0, 2]):
      raise ValueError(
        "Selected preflight requires4 environments,2 updates,1 warmup and checkpoints[0,2]"
      )
  elif warmup not in checkpoints:
    raise ValueError("Training checkpoints must include the selected critic warmup")
  return {
    "num_envs": envs,
    "total_updates": updates,
    "critic_warmup_updates": warmup,
    "max_seconds": seconds,
    "checkpoints": list(checkpoints),
  }


def validate_training_selection(selection: dict[str, Any]) -> dict[str, Any]:
  """Return independent normalized JSON data; never supply a missing dose."""
  if not isinstance(selection, dict):
    raise ValueError("Training selection must be a dictionary")
  recipe = selection.get("recipe")
  if recipe not in (RECIPE, EXPLORATORY_RECIPE):
    raise ValueError("Unknown selected training recipe")
  contract = CONTRACT if recipe == RECIPE else EXPLORATORY_CONTRACT
  source = _keys(
    selection,
    {
      "contract",
      "recipe",
      "inputs",
      "seed",
      "anchor_seed",
      "algorithm",
      "preflight",
      "training",
    }
    | ({"reward_variant"} if recipe == EXPLORATORY_RECIPE else set()),
    "training selection",
  )
  if source["contract"] != contract:
    raise ValueError("Unknown selected training contract/recipe pairing")
  if recipe == EXPLORATORY_RECIPE and source["reward_variant"] not in (
    "baseline",
    "fl_acquisition_v1",
  ):
    raise ValueError(
      "Exploratory reward_variant must explicitly select baseline or fl_acquisition_v1"
    )
  inputs = _keys(source["inputs"], _INPUT_KEYS, "inputs")
  normalized_inputs = {key: _digest(value) for key, value in inputs.items()}
  seed = _integer(source["seed"], "seed")
  anchor_seed = _integer(source["anchor_seed"], "anchor_seed")
  algorithm = _algorithm(source["algorithm"])
  preflight = _mode(source["preflight"], "preflight")
  training = _mode(source["training"], "training")
  if preflight is None and training is None:
    raise ValueError("Training selection must explicitly select at least one mode")
  return {
    "contract": contract,
    "recipe": recipe,
    "inputs": normalized_inputs,
    "seed": seed,
    "anchor_seed": anchor_seed,
    "algorithm": algorithm,
    "preflight": preflight,
    "training": training,
    **(
      {"reward_variant": source["reward_variant"]}
      if recipe == EXPLORATORY_RECIPE
      else {}
    ),
  }


def validate_partial_selection(selection: dict[str, Any]) -> dict[str, Any]:
  """Preserve the strict partial-only API; exploratory recipes never alias it."""
  result = validate_training_selection(selection)
  if result["recipe"] != RECIPE:
    raise ValueError("Partial selection API requires partial_reverse_v1")
  return result


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
  result = {}
  for key, value in pairs:
    if key in result:
      raise ValueError(f"Duplicate selection JSON key: {key}")
    result[key] = value
  return result


def _invalid_constant(value: str) -> None:
  raise ValueError(f"Nonfinite selection JSON number: {value}")


def load_training_selection(
  path: str | Path, expected_sha: str
) -> tuple[dict[str, Any], str]:
  """Verify the original file bytes before parsing duplicate-free finite JSON."""
  expected = _digest(expected_sha)
  payload = Path(path).read_bytes()
  actual = hashlib.sha256(payload).hexdigest()
  if actual != expected:
    raise ValueError("Training selection SHA256 mismatch")
  value = json.loads(
    payload.decode("utf-8"),
    object_pairs_hook=_unique_object,
    parse_constant=_invalid_constant,
  )
  return validate_training_selection(value), actual


def load_partial_selection(
  path: str | Path, expected_sha: str
) -> tuple[dict[str, Any], str]:
  """Load only the historical partial selection contract with pinned bytes."""
  result, sha = load_training_selection(path, expected_sha)
  return validate_partial_selection(result), sha


def selected_mode_configuration(selection: dict[str, Any], mode: str) -> dict[str, Any]:
  """Resolve only the requested mode; preflight never authorizes production."""
  if mode not in ("preflight", "training"):
    raise ValueError("Selected training mode must be preflight or training")
  validated = validate_training_selection(selection)
  result = validated[mode]
  if result is None:
    raise ValueError(f"{validated['recipe']} {mode} dose has not been selected")
  return result


def partial_mode_configuration(selection: dict[str, Any], mode: str) -> dict[str, Any]:
  """Resolve a partial-only mode without accepting an exploratory selection."""
  return selected_mode_configuration(validate_partial_selection(selection), mode)
