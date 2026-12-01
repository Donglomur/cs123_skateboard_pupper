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
GROUND_MIGRATION_ANCESTRY = {
  "checkpoint_sha256": "78436047dff1296db83db8a09003ecbd3e6ab7fbb46314ed70f40629bcf847fd",
  "proof_sha256": "0fc5a1525e89a0c1698df94b3dec61bd06567aab7fa97b07fd24594dccbd9bd1",
}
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
  if isinstance(expected, list):
    return len(value) == len(expected) and all(  # type: ignore[arg-type]
      _exact(a, b)
      for a, b in zip(value, expected, strict=True)  # type: ignore[arg-type]
    )
  return value == expected


def validate_readiness_objective(value: object) -> dict | None:
  if value is None:
    return None
  if not isinstance(value, dict):
    raise ValueError("Readiness objective must be a dictionary or None")
  from mjlab.tasks.pupper_skate.board_ground_landing import ground_landing_objective

  ground = ground_landing_objective()
  expected = (
    ground
    if value.get("version") == ground["version"]
    else readiness_objective(value.get("pose_lambda"))
  )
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
  if not isinstance(value, dict):
    raise ValueError("Malformed readiness provenance")
  version = value.get("schema_version")
  if type(version) is not int or version not in (1, 2):
    raise ValueError("Unsupported readiness provenance version")
  if set(value) != (
    keys | {"objective_ppo_updates", "objective_ancestry"} if version == 2 else keys
  ):
    raise ValueError("Malformed readiness provenance")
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
  if version == 2:
    from mjlab.tasks.pupper_skate.board_ground_landing import ground_landing_objective

    ground = ground_landing_objective()
    counts = value["objective_ppo_updates"]
    if (
      configured != ground
      or not _exact(value["objective_ancestry"], GROUND_MIGRATION_ANCESTRY)
      or type(counts) is not dict
      or set(counts) != {"physical_legacy", OBJECTIVE_VERSION, ground["version"]}
      or any(type(n) is not int or n < 0 for n in counts.values())
      or counts["physical_legacy"] != 1500
      or counts[OBJECTIVE_VERSION] != 500
      or sum(counts.values()) != training_state["actor_updates_completed"]
      or counts[ground["version"]] < updates
      or last != (ground if counts[ground["version"]] else readiness_objective(2.0))
      or source
      != (ground if counts[ground["version"]] - updates else readiness_objective(2.0))
    ):
      raise ValueError("Ground-landing objective counts disagree with native ancestry")
  elif any(
    recipe is not None and recipe["version"] != OBJECTIVE_VERSION
    for recipe in (configured, last, source)
  ):
    raise ValueError("Ground-landing provenance requires schema 2 ancestry")
  return copy.deepcopy(value)


class ReadinessObjectiveProvenance:
  """Metadata adapter; all update counts remain owned by the existing runner."""

  def __init__(
    self,
    configured: object = None,
    *,
    allow_v1_migration: bool = False,
    checkpoint_sha256: str | None = None,
  ):
    self.configured = validate_readiness_objective(configured)
    if type(allow_v1_migration) is not bool:
      raise ValueError("Objective migration selection must be boolean")
    if checkpoint_sha256 is not None and (
      type(checkpoint_sha256) is not str
      or re.fullmatch(r"[0-9a-f]{64}", checkpoint_sha256) is None
    ):
      raise ValueError("Expected checkpoint SHA must be lowercase SHA256")
    if allow_v1_migration and (
      self.configured is None
      or self.configured["version"] == OBJECTIVE_VERSION
      or checkpoint_sha256 is None
    ):
      raise ValueError("v1 migration requires explicit ground objective and pinned SHA")
    if (
      self.configured is not None
      and self.configured["version"] != OBJECTIVE_VERSION
      and checkpoint_sha256 is None
    ):
      raise ValueError("Ground objective requires a pinned full native checkpoint")
    self.allow_v1_migration = allow_v1_migration
    self.checkpoint_sha256 = checkpoint_sha256
    self.loaded: dict | None = None
    self.partial = False

  def prepare_load(
    self, infos: dict, state: dict, partial: bool, *, actual_sha256: str | None = None
  ) -> dict | None:
    if self.checkpoint_sha256 is not None and actual_sha256 != self.checkpoint_sha256:
      raise ValueError("Native checkpoint SHA does not match pinned input")
    loaded = validate_readiness_provenance(infos.get(READINESS_KEY), state)
    ground = (
      self.configured is not None and self.configured["version"] != OBJECTIVE_VERSION
    )
    if ground:
      if partial or loaded is None:
        raise ValueError(
          "Ground objective requires full native state, never actor-only initialization"
        )
      if self.allow_v1_migration:
        if (
          loaded["configured_objective"] != readiness_objective(2.0)
          or loaded["last_ppo_objective"] != readiness_objective(2.0)
          or actual_sha256 != GROUND_MIGRATION_ANCESTRY["checkpoint_sha256"]
          or loaded["source_last_ppo_objective"] != readiness_objective(2.0)
          or loaded["actor_updates_since_load"] != 34
          or loaded["source_checkpoint_sha256"]
          != "f75c17a712a3ceb15cd038235ced3113a7ff956a74c0c1e08a5ba07eed756c22"
          or state["actor_updates_completed"] != 2000
          or state.get("bc_optimizer_steps_completed") != 2000
        ):
          raise ValueError(
            "Explicit v1 migration requires the selected PPO2000/BC2000, v1-500 native lineage"
          )
        return loaded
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
    if configured["version"] != OBJECTIVE_VERSION:
      if self.loaded is None:
        raise ValueError("Ground objective cannot invent missing native ancestry")
      if self.loaded["schema_version"] == 2:
        counts = copy.deepcopy(self.loaded["objective_ppo_updates"])
      else:
        counts = {
          "physical_legacy": 1500,
          OBJECTIVE_VERSION: 500,
          configured["version"]: 0,
        }
      counts[configured["version"]] += state["actor_updates_since_load"]
      value.update(
        schema_version=2,
        objective_ppo_updates=counts,
        objective_ancestry=copy.deepcopy(GROUND_MIGRATION_ANCESTRY),
      )
    return {READINESS_KEY: validate_readiness_provenance(value, state)}
