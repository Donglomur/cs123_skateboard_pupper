"""Optional training-objective provenance, separate from the actor contract.

Missing metadata means the historical physical-dwell recipe. Neither loading
nor exporting weights may pretend the newly configured objective trained them.
This module does not construct a model, environment, or optimizer.
"""

from __future__ import annotations

import copy
import math
import re

READINESS_KEY = "board_mount_readiness"
OBJECTIVE_VERSION = "physical_and_rider_readiness_v1"
PHYSICAL_DWELL_S = 1.5
GUARD_DWELL_S = 1.0
GUARD_LIMITS = {
  "body_tilt": 0.35,
  "angular_speed": 0.5,
  "joint_speed": 1.0,
  "rider_pose_error": 0.25,
}


def readiness_objective(pose_lambda: float) -> dict:
  """Construct the only supported recipe; the coefficient has no default."""
  if (
    isinstance(pose_lambda, bool)
    or not isinstance(pose_lambda, (int, float))
    or not math.isfinite(pose_lambda)
    or not 0 <= pose_lambda < 11
  ):
    raise ValueError("readiness pose lambda must be finite in [0, 11)")
  return {
    "version": OBJECTIVE_VERSION,
    "scope": "training_only",
    "pose_lambda": float(pose_lambda),
    "physical_predicate": "unchanged_mount_metrics_stable",
    "physical_dwell_s": PHYSICAL_DWELL_S,
    "guard_profile": "board_aware_support_v1",
    "guard_dwell_s": GUARD_DWELL_S,
    "guard_limits": dict(GUARD_LIMITS),
    "pose_reference": "SKATE_SPLIT_POSE_in_JOINT_NAMES_order",
    "guard_measurements": "true_sim_buffers_at_training_termination",
    "guard_supports": "all_geometry_qualified_deck_and_ground_contacts",
    "success": "both_contiguous_dwells_and_no_current_failure",
    "success_term": "mount_success",
    "completion_bonus": 50.0,
    "pose_reward": "lambda*stable*exp(-(max_abs_q_error/0.25)^2)",
    "step_dt": 0.02,
    "gamma": 0.99,
    "base_positive_dense_bound_per_s": 14.0,
    "evaluation_criteria_changed": False,
  }


def _exact(value: object, expected: object) -> bool:
  if type(value) is not type(expected):
    return False
  if isinstance(expected, dict):
    return value.keys() == expected.keys() and all(  # type: ignore[union-attr]
      _exact(value[key], item)
      for key, item in expected.items()  # type: ignore[index]
    )
  return value == expected


def validate_readiness_objective(value: object) -> dict | None:
  if value is None:
    return None
  if not isinstance(value, dict):
    raise ValueError("Readiness objective must be a dictionary or None")
  expected = readiness_objective(value.get("pose_lambda"))
  if not _exact(value, expected):
    raise ValueError("Unknown or changed readiness objective recipe")
  return copy.deepcopy(expected)


def validate_readiness_provenance(value: object, training_state: dict) -> dict | None:
  """Validate before native load, using the existing authoritative PPO counts."""
  if value is None:
    return None
  keys = {
    "schema_version",
    "configured_objective",
    "last_ppo_objective",
    "source_last_ppo_objective",
    "source_checkpoint_sha256",
    "actor_updates_since_load",
  }
  if not isinstance(value, dict) or set(value) != keys:
    raise ValueError("Malformed readiness provenance")
  if type(value["schema_version"]) is not int or value["schema_version"] != 1:
    raise ValueError("Unsupported readiness provenance version")
  configured = validate_readiness_objective(value["configured_objective"])
  last = validate_readiness_objective(value["last_ppo_objective"])
  source = validate_readiness_objective(value["source_last_ppo_objective"])
  updates = value["actor_updates_since_load"]
  sha = value["source_checkpoint_sha256"]
  if configured is None or type(updates) is not int or updates < 0:
    raise ValueError("Readiness provenance requires explicit recipe and real counts")
  if sha is not None and (
    not isinstance(sha, str) or re.fullmatch(r"[0-9a-f]{64}", sha) is None
  ):
    raise ValueError("Malformed readiness source checkpoint SHA")
  if (
    updates != training_state["actor_updates_since_load"]
    or sha != training_state["source_checkpoint_sha256"]
    or last != (configured if updates else source)
    or (sha is None and source is not None)
    or (training_state["actor_updates_completed"] == 0 and last is not None)
  ):
    raise ValueError("Readiness provenance disagrees with native PPO lineage")
  return copy.deepcopy(value)


class ReadinessObjectiveProvenance:
  """Metadata adapter; all update counts remain owned by the existing runner."""

  def __init__(self, configured: object = None):
    self.configured = validate_readiness_objective(configured)
    self.loaded: dict | None = None
    self.partial = False

  def prepare_load(self, infos: dict, state: dict, partial: bool) -> dict | None:
    loaded = validate_readiness_provenance(infos.get(READINESS_KEY), state)
    if (
      not partial
      and loaded is not None
      and (self.configured != loaded["configured_objective"])
    ):
      raise ValueError(
        "Full readiness resume requires the same explicit objective and lambda; "
        "actor-only export remains available"
      )
    return loaded

  def accept_load(self, loaded: dict | None, partial: bool) -> None:
    self.loaded, self.partial = copy.deepcopy(loaded), partial

  def infos(self, state: dict) -> dict:
    configured = self.configured
    if self.partial:
      # Export uses the existing runner's source/zero-since-load counters, while
      # retaining the loaded training recipe; it does not configure evaluation.
      configured = None if self.loaded is None else self.loaded["configured_objective"]
    if configured is None:
      return {}
    source = None if self.loaded is None else self.loaded["last_ppo_objective"]
    value = {
      "schema_version": 1,
      "configured_objective": configured,
      "last_ppo_objective": configured if state["actor_updates_since_load"] else source,
      "source_last_ppo_objective": source,
      "source_checkpoint_sha256": state["source_checkpoint_sha256"],
      "actor_updates_since_load": state["actor_updates_since_load"],
    }
    return {READINESS_KEY: validate_readiness_provenance(value, state)}
