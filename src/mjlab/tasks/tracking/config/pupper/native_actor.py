"""Validate a Pupper trick checkpoint's declared dense actor architecture.

Legacy checkpoints without architecture metadata retain the course default.
Wider actors must declare their widths; weight shapes never silently select a
different architecture. The robot observation contract remains 69 -> 12.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

DEFAULT_HIDDEN_DIMS = (256, 128, 128)
INPUT_SIZE = 69
OUTPUT_SIZE = 12


def _declarations(checkpoint: Mapping[str, Any], key: str) -> list[Any]:
  values = []
  if key in checkpoint:
    values.append(checkpoint[key])
  infos = checkpoint.get("infos") or {}
  if not isinstance(infos, Mapping):
    raise ValueError("native checkpoint infos must be a mapping")
  if key in infos:
    values.append(infos[key])
  for info in infos.values():
    if isinstance(info, Mapping) and key in info:
      values.append(info[key])
  return values


def native_actor_hidden_dims(checkpoint: Mapping[str, Any]) -> tuple[int, ...]:
  declarations = _declarations(checkpoint, "actor_hidden_dims")
  dimensions = []
  for value in declarations:
    if (
      not isinstance(value, (list, tuple))
      or not value
      or any(type(width) is not int or width <= 0 for width in value)
    ):
      raise ValueError("actor_hidden_dims must contain positive integer widths")
    dimensions.append(tuple(value))
  hidden = dimensions[0] if dimensions else DEFAULT_HIDDEN_DIMS
  if any(value != hidden for value in dimensions):
    raise ValueError("conflicting actor_hidden_dims declarations")
  for activation in _declarations(checkpoint, "actor_activation"):
    if activation != "elu":
      raise ValueError("Pupper trick native actor requires ELU activation")
  for key, expected in (
    ("actor_input_size", INPUT_SIZE),
    ("actor_output_size", OUTPUT_SIZE),
  ):
    for value in _declarations(checkpoint, key):
      if type(value) is not int or value != expected:
        raise ValueError(f"{key} must be {expected}")

  state = checkpoint.get("actor_state_dict")
  if "model_state_dict" in checkpoint:
    legacy_state = checkpoint["model_state_dict"]
    if not isinstance(legacy_state, Mapping):
      raise ValueError("legacy checkpoint model_state_dict must be a mapping")
    # Inspect the same actor keys that MjlabOnPolicyRunner.load migrates. Keep
    # the checkpoint unchanged so the runner still owns the actual migration.
    state = {
      key.replace("actor.", "mlp."): value
      for key, value in legacy_state.items()
      if key.startswith("actor.")
    }
  if not isinstance(state, Mapping):
    raise ValueError("native checkpoint lacks actor_state_dict")
  weight_keys = sorted(
    (key for key in state if re.fullmatch(r"mlp\.\d+\.weight", key)),
    key=lambda key: int(key.split(".")[1]),
  )
  widths = (INPUT_SIZE, *hidden, OUTPUT_SIZE)
  expected_keys = [f"mlp.{2 * index}.weight" for index in range(len(widths) - 1)]
  if weight_keys != expected_keys:
    raise ValueError(
      "native actor dense layer stack differs from declared architecture"
    )
  for index, key in enumerate(expected_keys):
    expected_shape = (widths[index + 1], widths[index])
    bias_key = key.removesuffix("weight") + "bias"
    if tuple(getattr(state[key], "shape", ())) != expected_shape or tuple(
      getattr(state.get(bias_key), "shape", ())
    ) != (widths[index + 1],):
      raise ValueError(
        f"native actor {key} shape differs from actor_hidden_dims {hidden}"
      )
  return hidden


def configure_native_actor(
  runner_cfg: Any, checkpoint: Mapping[str, Any] | Path
) -> tuple[int, ...]:
  """Set only the actor width before runner construction, after shape checks."""
  if isinstance(checkpoint, Path):
    import torch

    loaded_checkpoint: Mapping[str, Any] = torch.load(
      checkpoint, map_location="cpu", weights_only=False
    )
  else:
    loaded_checkpoint = checkpoint
  hidden = native_actor_hidden_dims(loaded_checkpoint)
  if runner_cfg.actor.activation != "elu":
    raise ValueError("configured Pupper trick actor activation must remain ELU")
  runner_cfg.actor.hidden_dims = hidden
  return hidden
