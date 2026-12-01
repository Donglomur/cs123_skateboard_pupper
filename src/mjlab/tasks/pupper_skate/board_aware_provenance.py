"""Pure validation for board-aware PPO and supervised initialization provenance.

This module deliberately imports no training, tensor, or simulator packages. A
supervised initialization changes the actor mean only; its steps never count as
PPO updates or advance the curriculum stage. Preserved PPO optimizer moments may
be stale after that change, and the saved record makes that choice explicit.
"""

from __future__ import annotations

import copy
import math
from typing import Any, cast

BOARD_MOUNT_STAGES = ("settle_fixed", "one_foot_fixed", "floor_fixed", "floor_free")
BC_METHOD = "actor_mlp_behavioral_cloning"
BC_OPTIMIZER_POLICY = "preserve_all_ppo_optimizer_state"
_V1_FIELDS = {
  "schema_version",
  "curriculum_stage",
  "policy_stage",
  "source_checkpoint_stage",
  "source_checkpoint_sha256",
  "actor_updates_completed",
  "actor_updates_since_load",
  "scheduler_learning_rate",
  "status",
  "hardware_qualified",
}
_V2_FIELDS = _V1_FIELDS | {
  "last_update_method",
  "bc_optimizer_steps_completed",
  "bc_optimizer_steps_since_load",
  "supervised_initialization",
}
_BC_FIELDS = {
  "schema_version",
  "method",
  "source_checkpoint_sha256",
  "source_policy_stage",
  "source_actor_updates_completed",
  "dataset_sha256",
  "dataset_manifest_sha256",
  "configuration_sha256",
  "initializer_source_sha256",
  "optimizer_policy",
  "optimizer_state_potentially_stale",
}


def _integer(value: object, name: str, minimum: int = 0) -> int:
  if type(value) is not int or value < minimum:
    raise ValueError(f"Invalid {name}: expected an integer >= {minimum}")
  return value


def _stage(value: object, name: str) -> None:
  if type(value) is not str or value not in BOARD_MOUNT_STAGES:
    raise ValueError(f"Invalid {name}")


def _sha(value: object, name: str) -> None:
  if (
    type(value) is not str
    or len(value) != 64
    or any(character not in "0123456789abcdef" for character in value)
  ):
    raise ValueError(f"Invalid {name}: expected a lowercase SHA256")


def board_training_status(method: str) -> str:
  statuses = {
    "baseline": "untrained_constant_split_baseline",
    "ppo": "ppo_candidate_unaudited",
    "behavioral_cloning": "behavior_cloned_candidate_unaudited",
  }
  if type(method) is not str or method not in statuses:
    raise ValueError("Invalid board-aware last update method")
  return statuses[method]


def validate_supervised_provenance(value: object) -> dict[str, Any]:
  """Return an independent, exactly typed record of one actor-only fit."""
  if type(value) is not dict or set(value) != _BC_FIELDS:
    raise ValueError("Invalid supervised initialization provenance fields")
  record = cast(dict[str, Any], value)
  if type(record["schema_version"]) is not int or record["schema_version"] != 1:
    raise ValueError("Invalid supervised initialization provenance version")
  if type(record["method"]) is not str or record["method"] != BC_METHOD:
    raise ValueError("Invalid supervised initialization method")
  _stage(record["source_policy_stage"], "supervised source policy stage")
  _integer(record["source_actor_updates_completed"], "supervised source PPO count")
  for key in (
    "source_checkpoint_sha256",
    "dataset_sha256",
    "dataset_manifest_sha256",
    "configuration_sha256",
    "initializer_source_sha256",
  ):
    _sha(record[key], key)
  if (
    type(record["optimizer_policy"]) is not str
    or record["optimizer_policy"] != BC_OPTIMIZER_POLICY
    or record["optimizer_state_potentially_stale"] is not True
  ):
    raise ValueError("Supervised initialization must declare preserved stale PPO state")
  return copy.deepcopy(record)


def validate_board_training_state(value: object) -> dict[str, Any]:
  """Validate schema 1 or 2 and return independent normalized schema-2 data.

  Schema 1 remains loadable with zero supervised steps. Unknown fields and
  numeric substitutions such as bool-as-int are rejected before any weights load.
  """
  if type(value) is not dict:
    raise ValueError("Invalid board-aware checkpoint training state")
  record = cast(dict[str, Any], value)
  if type(record.get("schema_version")) is not int:
    raise ValueError("Invalid board-aware checkpoint training state")
  version = record["schema_version"]
  if version not in (1, 2) or set(record) != (
    _V1_FIELDS if version == 1 else _V2_FIELDS
  ):
    raise ValueError("Invalid board-aware checkpoint training-state fields/version")
  state = copy.deepcopy(record)
  for key in ("curriculum_stage", "policy_stage"):
    _stage(state[key], key)
  if state["source_checkpoint_stage"] is not None:
    _stage(state["source_checkpoint_stage"], "source checkpoint stage")
  if state["source_checkpoint_sha256"] is not None:
    _sha(state["source_checkpoint_sha256"], "source checkpoint SHA")
  count = _integer(state["actor_updates_completed"], "PPO update count")
  since_load = _integer(state["actor_updates_since_load"], "PPO updates since load")
  if since_load > count:
    raise ValueError("PPO updates since load exceed total")
  rate = state["scheduler_learning_rate"]
  if type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0:
    raise ValueError("Invalid board-aware checkpoint learning rate")
  if state["hardware_qualified"] is not False:
    raise ValueError("Board-aware checkpoints are not hardware qualified")
  if version == 1:
    method = "baseline" if count == 0 else "ppo"
    if state["status"] != board_training_status(method):
      raise ValueError("Invalid legacy board-aware checkpoint training status")
    state.update(
      schema_version=2,
      last_update_method=method,
      bc_optimizer_steps_completed=0,
      bc_optimizer_steps_since_load=0,
      supervised_initialization=None,
    )
  method = state["last_update_method"]
  expected_status = board_training_status(method)
  if type(state["status"]) is not str or state["status"] != expected_status:
    raise ValueError("Invalid board-aware checkpoint training status")
  bc_steps = _integer(state["bc_optimizer_steps_completed"], "BC optimizer steps")
  bc_since = _integer(state["bc_optimizer_steps_since_load"], "BC steps since load")
  if bc_since > bc_steps:
    raise ValueError("BC steps since load exceed total")
  if bc_since not in (0, bc_steps):
    raise ValueError(
      "A single initialization has either zero or all BC steps since load"
    )
  initialization = state["supervised_initialization"]
  if initialization is None:
    if bc_steps or bc_since or method != ("baseline" if count == 0 else "ppo"):
      raise ValueError("BC update method/counts require initialization provenance")
    return state
  if type(initialization) is not dict or set(initialization) != {
    "provenance",
    "optimizer_steps",
  }:
    raise ValueError("Invalid supervised initialization record")
  initialization = cast(dict[str, Any], initialization)
  provenance = validate_supervised_provenance(initialization["provenance"])
  steps = _integer(
    initialization["optimizer_steps"], "initialization optimizer steps", 1
  )
  if steps != bc_steps:
    raise ValueError("BC total differs from recorded initialization steps")
  source_count = provenance["source_actor_updates_completed"]
  if source_count > count:
    raise ValueError("Supervised source PPO count exceeds current total")
  if method == "behavioral_cloning":
    if (
      count != source_count
      or since_load != 0
      or state["policy_stage"] != provenance["source_policy_stage"]
    ):
      raise ValueError("BC cannot change PPO count or promote the policy stage")
  elif method != "ppo" or count <= source_count:
    raise ValueError("PPO after BC requires a subsequent actual PPO update")
  return state


def record_supervised_initialization(
  state: object, provenance: object, optimizer_steps: int
) -> dict[str, Any]:
  """Stamp a completed fit, without accessing parameters or optimizer state.

  One initialization per lineage is supported. The caller must already have
  verified that only actor-MLP parameters changed during fitting.
  """
  result = validate_board_training_state(state)
  source = validate_supervised_provenance(provenance)
  steps = _integer(optimizer_steps, "supervised optimizer steps", 1)
  if result["supervised_initialization"] is not None:
    raise ValueError("This checkpoint lineage already has a supervised initialization")
  if result["actor_updates_since_load"] != 0:
    raise ValueError(
      "Supervised initialization requires an unchanged loaded PPO source"
    )
  if (
    result["source_checkpoint_sha256"] != source["source_checkpoint_sha256"]
    or result["source_checkpoint_stage"] != source["source_policy_stage"]
    or result["policy_stage"] != source["source_policy_stage"]
    or result["actor_updates_completed"] != source["source_actor_updates_completed"]
  ):
    raise ValueError("Supervised initialization provenance differs from loaded source")
  result.update(
    last_update_method="behavioral_cloning",
    status=board_training_status("behavioral_cloning"),
    bc_optimizer_steps_completed=steps,
    bc_optimizer_steps_since_load=steps,
    supervised_initialization={"provenance": source, "optimizer_steps": steps},
  )
  return validate_board_training_state(result)
