"""Read-only proof of v2 native counters from already loaded training state.

This module imports only the standard library at import time. It constructs no
model, loads no checkpoint, and executes no optimizer or simulation work. Tensor
scalars and moments are inspected through their nonmutating scalar APIs.
"""

from __future__ import annotations

import copy
import math
import re


def _integer(value: object, name: str, *, minimum: int = 0) -> int:
  if type(value) is not int or value < minimum:
    raise ValueError(f"{name} must be an integer >= {minimum}")
  return value


def _scalar(value: object, name: str) -> float:
  if type(value) not in (int, float):
    item = getattr(value, "item", None)
    if not callable(item):
      raise ValueError(f"{name} must be a finite numeric scalar")
    try:
      value = item()
    except (RuntimeError, TypeError, ValueError) as exc:
      raise ValueError(f"{name} must be a finite numeric scalar") from exc
  if type(value) not in (int, float) or not math.isfinite(value):
    raise ValueError(f"{name} must be a finite numeric scalar")
  return float(value)


def _finite(value: object) -> bool:
  if type(value) in (int, float):
    return math.isfinite(value)
  if type(value) in (list, tuple):
    return bool(value) and all(_finite(item) for item in value)
  finite = getattr(value, "isfinite", None)
  if not callable(finite):
    return False
  try:
    result = finite().all().item()
  except (AttributeError, RuntimeError, TypeError, ValueError):
    return False
  return type(result) is bool and result


def validate_optimizer_counters(
  training_state: object,
  optimizer_state: object,
  common_step_counter: object,
) -> dict:
  """Check the complete native optimizer before loading v1 or v2 weights."""
  from mjlab.tasks.pupper_skate.board_aware_provenance import (
    validate_board_training_state,
  )

  state = validate_board_training_state(training_state)
  if (
    state["bc_optimizer_steps_completed"] != 2000
    or state["bc_optimizer_steps_since_load"] != 0
    or state["curriculum_stage"] != "floor_free"
    or state["policy_stage"] != "floor_free"
    or state["last_update_method"] != "ppo"
  ):
    raise ValueError("Native proof requires the selected full-floor PPO/BC lineage")
  updates = _integer(
    state["actor_updates_completed"], "actual PPO updates", minimum=2000
  )
  controls = _integer(common_step_counter, "common control counter")
  if controls != 32 * updates:
    raise ValueError("Native common controls disagree with actual PPO rollout count")
  if type(optimizer_state) is not dict or set(optimizer_state) != {
    "state",
    "param_groups",
  }:
    raise ValueError("Native proof requires the complete Adam optimizer state")
  states, groups = optimizer_state["state"], optimizer_state["param_groups"]
  if type(states) is not dict or len(states) != 17:
    raise ValueError("Native proof requires all 17 Adam parameter states")
  if any(type(key) is not int or key < 0 for key in states):
    raise ValueError("Adam state identifiers must be nonnegative integers")
  if type(groups) is not list or not groups:
    raise ValueError("Native proof requires Adam parameter groups")
  parameters, learning_rates = [], []
  for group in groups:
    if type(group) is not dict or type(group.get("params")) is not list:
      raise ValueError("Malformed Adam parameter group")
    if any(type(key) is not int or key < 0 for key in group["params"]):
      raise ValueError("Adam group identifiers must be nonnegative integers")
    parameters.extend(group["params"])
    rate = _scalar(group.get("lr"), "Adam learning rate")
    if rate <= 0 or rate != state["scheduler_learning_rate"]:
      raise ValueError("Adam and scheduler learning rates disagree")
    learning_rates.append(rate)
  if (
    len(parameters) != 17
    or len(set(parameters)) != 17
    or set(parameters) != set(states)
  ):
    raise ValueError("Adam groups must cover all 17 states exactly once")
  steps = []
  for key in sorted(states):
    entry = states[key]
    if type(entry) is not dict or not {"step", "exp_avg", "exp_avg_sq"} <= set(entry):
      raise ValueError("Native proof requires complete Adam moments and counters")
    if set(entry) - {"step", "exp_avg", "exp_avg_sq", "max_exp_avg_sq"}:
      raise ValueError("Unexpected Adam state fields")
    step = _scalar(entry["step"], "Adam step")
    if not step.is_integer() or step != 20 * updates:
      raise ValueError("Adam step disagrees with actual PPO update count")
    if not all(_finite(value) for name, value in entry.items() if name != "step"):
      raise ValueError("Adam moments must all be finite")
    steps.append(int(step))
  return {
    "actor_updates_completed": updates,
    "actor_updates_since_load": state["actor_updates_since_load"],
    "bc_optimizer_steps_completed": state["bc_optimizer_steps_completed"],
    "bc_optimizer_steps_since_load": state["bc_optimizer_steps_since_load"],
    "optimizer_state_count": len(states),
    "adam_steps_each": steps,
    "optimizer_learning_rates": learning_rates,
    "optimizer_moments_all_finite": True,
    "common_step_counter": controls,
  }


def native_state_proof(
  *,
  training_state: object,
  readiness_state: object,
  optimizer_state: object,
  common_step_counter: object,
  native_iteration: object,
  checkpoint_sha256: object,
  reset_profile_state: object = None,
) -> dict:
  """Validate the selected full-native lineage and return JSON-safe evidence.

  The caller supplies the SHA of the native bytes it just saved. The native
  iteration label is recorded, never used to infer how many PPO updates ran.
  This is a counter/layout/finiteness proof, not a weight-preservation or policy
  performance proof; independent inspection still compares native tensors.
  """
  from mjlab.tasks.pupper_skate.board_aware_objective import (
    validate_readiness_provenance,
  )
  from mjlab.tasks.pupper_skate.board_aware_provenance import (
    validate_board_training_state,
  )
  from mjlab.tasks.pupper_skate.board_ground_landing import OBJECTIVE_VERSION

  state = validate_board_training_state(training_state)
  readiness = validate_readiness_provenance(readiness_state, state)
  if (
    readiness is None
    or readiness["schema_version"] != 2
    or readiness["configured_objective"]["version"] != OBJECTIVE_VERSION
  ):
    raise ValueError("Native proof requires the selected v2 objective lineage")
  census = validate_optimizer_counters(state, optimizer_state, common_step_counter)
  iteration = _integer(native_iteration, "native iteration")
  if (
    type(checkpoint_sha256) is not str
    or re.fullmatch(r"[0-9a-f]{64}", checkpoint_sha256) is None
  ):
    raise ValueError("Native checkpoint SHA must be lowercase SHA256")
  result = {
    "schema_version": 1,
    "scope": "in_memory_native_counter_layout_and_optimizer_finiteness_proof",
    "checkpoint_sha256": checkpoint_sha256,
    "native_iteration": iteration,
    **census,
    "objective_ppo_updates": copy.deepcopy(readiness["objective_ppo_updates"]),
    "readiness_state": readiness,
  }
  if reset_profile_state is not None:
    from mjlab.tasks.pupper_skate.board_reset_provenance import (
      validate_reset_profile_provenance,
    )

    profile = validate_reset_profile_provenance(reset_profile_state, state)
    if profile is None:
      raise ValueError("Explicit reset profile proof is missing")
    result["reset_profile_state"] = profile
  return result
