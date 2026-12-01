"""Pure, pinned proof readers for profile transitions and frozen probes.

An independent inspector report may authorize a selected profile transition.
A trainer sidecar is only an in-memory counter/layout receipt for a frozen
probe. It is never promoted to independent verification or migration authority.
No checkpoint, tensor, model, optimizer, or environment is constructed here.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from pathlib import Path

INDEPENDENT_KIND = "independent_native_inspection"
TRAINER_KIND = "trainer_sidecar"
TRAINER_SCOPE = "in_memory_native_counter_layout_and_optimizer_finiteness_proof"
_INDEPENDENT_FIELDS = {
  "verification",
  "checkpoint_sha256",
  "native_iteration",
  "native_training_state",
  "native_ground_landing_state",
  "reset_profile_verification",
  "ground_landing_objective_verification",
  "final_common_step_counter",
  "optimizer_parameter_states",
  "optimizer_steps_after",
  "optimizer_learning_rates",
  "critic_and_optimizer_all_finite",
  "trainer_sidecar_independently_matched",
}
_TRAINER_FIELDS = {
  "schema_version",
  "scope",
  "checkpoint_sha256",
  "native_iteration",
  "actor_updates_completed",
  "actor_updates_since_load",
  "bc_optimizer_steps_completed",
  "bc_optimizer_steps_since_load",
  "optimizer_state_count",
  "adam_steps_each",
  "optimizer_learning_rates",
  "optimizer_moments_all_finite",
  "common_step_counter",
  "objective_ppo_updates",
  "readiness_state",
  "reset_profile_state",
}


def _sha(value: object, name: str) -> None:
  if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
    raise ValueError(f"{name} must be a lowercase SHA256")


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


def _require(value: bool, message: str) -> None:
  if not value:
    raise ValueError(message)


def _project(proof: object, fields: set[str], kind: str) -> dict:
  _require(
    type(proof) is dict and fields <= set(proof), "Missing required native proof fields"
  )
  _require(
    proof.get("proof_kind", kind) == kind, "Native proof kind does not match its reader"
  )
  result = {key: copy.deepcopy(proof[key]) for key in sorted(fields)}
  result["proof_kind"] = kind
  if "proof_sha256" in proof:
    _sha(proof["proof_sha256"], "Proof file SHA")
    result["proof_sha256"] = proof["proof_sha256"]
  return result


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
  result = {}
  for key, value in pairs:
    if key in result:
      raise ValueError(f"Duplicate native proof JSON key: {key}")
    result[key] = value
  return result


def _reject_constant(value: str) -> None:
  raise ValueError(f"Nonfinite native proof JSON constant: {value}")


def _read_pinned_json(path: str | Path, expected_sha: str) -> dict:
  _sha(expected_sha, "Expected proof file SHA")
  data = Path(path).read_bytes()
  _require(
    hashlib.sha256(data).hexdigest() == expected_sha, "Native proof file SHA mismatch"
  )
  value = json.loads(
    data, object_pairs_hook=_unique_object, parse_constant=_reject_constant
  )
  _require(type(value) is dict, "Native proof JSON must be an object")
  return value


def _native_metadata(
  *,
  training_state: object,
  readiness_state: object,
  reset_profile_state: object,
  expected_counts: object,
  expected_profile: object,
) -> tuple[dict, dict, dict, dict]:
  from mjlab.tasks.pupper_skate.board_aware_objective import (
    validate_readiness_provenance,
  )
  from mjlab.tasks.pupper_skate.board_aware_provenance import (
    validate_board_training_state,
  )
  from mjlab.tasks.pupper_skate.board_ground_landing import ground_landing_objective
  from mjlab.tasks.pupper_skate.board_reset_profile import validate_reset_profile
  from mjlab.tasks.pupper_skate.board_reset_provenance import (
    validate_reset_profile_provenance,
  )

  state = validate_board_training_state(training_state)
  readiness = validate_readiness_provenance(readiness_state, state)
  profile = validate_reset_profile_provenance(reset_profile_state, state)
  _require(
    state["actor_updates_completed"] >= 2500
    and state["bc_optimizer_steps_completed"] == 2000
    and state["bc_optimizer_steps_since_load"] == 0
    and state["curriculum_stage"] == state["policy_stage"] == "floor_free"
    and state["last_update_method"] == "ppo",
    "Profile proof requires complete full-floor PPO/BC native lineage",
  )
  _require(
    readiness is not None
    and readiness["schema_version"] == 2
    and readiness["configured_objective"] == ground_landing_objective()
    and readiness["last_ppo_objective"] == ground_landing_objective()
    and profile is not None,
    "Profile proof requires trained v2 objective and explicit native reset profile",
  )
  counts = {
    "ppo": state["actor_updates_completed"],
    "bc": state["bc_optimizer_steps_completed"],
    "adam": 20 * state["actor_updates_completed"],
    "common": 32 * state["actor_updates_completed"],
  }
  if expected_counts is not None:
    _require(
      _exact(expected_counts, counts),
      "Native proof differs from declared expected counts",
    )
  if expected_profile is not None:
    if type(expected_profile) is str:
      _require(
        profile["configured_profile"]["name"] == expected_profile,
        "Native proof differs from expected reset profile",
      )
    else:
      _require(
        profile["configured_profile"] == validate_reset_profile(expected_profile),
        "Native proof differs from expected reset profile",
      )
  return state, readiness, profile, counts


def _validate_census(
  *,
  state: dict,
  counts: dict,
  optimizer_count: object,
  steps: object,
  rates: object,
  finite: object,
  common: object,
  iteration: object,
  step_type: type,
  optimizer_census: object,
  native_iteration: object,
) -> None:
  _require(
    type(optimizer_count) is int and optimizer_count == 17,
    "Native proof requires all 17 optimizer parameter states",
  )
  _require(
    type(steps) is list
    and len(steps) == 17
    and all(
      type(step) is step_type and math.isfinite(step) and step == counts["adam"]
      for step in steps
    ),
    "Native proof Adam counters disagree with actual PPO count",
  )
  _require(
    type(rates) is list
    and bool(rates)
    and all(
      type(rate) is float
      and math.isfinite(rate)
      and rate > 0
      and rate == state["scheduler_learning_rate"]
      for rate in rates
    ),
    "Native proof optimizer learning rates disagree with scheduler",
  )
  _require(finite is True, "Native proof does not establish finite optimizer state")
  _require(
    type(common) is int and common == counts["common"],
    "Native proof common controls disagree",
  )
  _require(type(iteration) is int and iteration >= 0, "Invalid native proof iteration")
  if native_iteration is not None:
    _require(
      type(native_iteration) is int and iteration == native_iteration,
      "Native proof iteration differs from loaded native",
    )
  if optimizer_census is not None:
    expected = {
      **{
        key: state[key]
        for key in (
          "actor_updates_completed",
          "actor_updates_since_load",
          "bc_optimizer_steps_completed",
          "bc_optimizer_steps_since_load",
        )
      },
      "optimizer_state_count": 17,
      "adam_steps_each": [counts["adam"]] * 17,
      "optimizer_learning_rates": rates,
      "optimizer_moments_all_finite": True,
      "common_step_counter": common,
    }
    _require(
      _exact(optimizer_census, expected),
      "Native proof differs from actual optimizer census",
    )


def validate_independent_profile_proof(
  proof: object,
  *,
  checkpoint_sha256: str,
  training_state: object,
  readiness_state: object,
  reset_profile_state: object,
  optimizer_census: object = None,
  native_iteration: object = None,
  expected_counts: object = None,
  expected_profile: object = None,
) -> dict:
  """Compare the formal inspector's known fields to the actual loaded native.

  Unrelated report fields are deliberately ignored. Passing no optimizer census
  checks metadata consistency only; the runner supplies its actual census before
  migration, and frozen probes supply it before sampling.
  """
  value = _project(proof, _INDEPENDENT_FIELDS, INDEPENDENT_KIND)
  _sha(checkpoint_sha256, "Actual checkpoint SHA")
  _require(
    value["verification"] == "PASS" and value["checkpoint_sha256"] == checkpoint_sha256,
    "Independent proof did not pass for this checkpoint",
  )
  state, readiness, profile, counts = _native_metadata(
    training_state=training_state,
    readiness_state=readiness_state,
    reset_profile_state=reset_profile_state,
    expected_counts=expected_counts,
    expected_profile=expected_profile,
  )
  _require(
    _exact(value["native_training_state"], state),
    "Independent proof native training state differs",
  )
  _require(
    _exact(value["native_ground_landing_state"], readiness),
    "Independent proof native v2 state differs",
  )
  for key, native in (
    ("reset_profile_verification", profile),
    ("ground_landing_objective_verification", readiness),
  ):
    item = value[key]
    _require(
      type(item) is dict
      and {"verification", "checkpoint_sha256", "native"} <= set(item)
      and item["verification"] == "PASS"
      and item["checkpoint_sha256"] == checkpoint_sha256
      and _exact(item["native"], native),
      f"Independent proof {key} does not bind the actual native metadata",
    )
    value[key] = {
      name: copy.deepcopy(item[name])
      for name in ("verification", "checkpoint_sha256", "native")
    }
  _require(
    value["trainer_sidecar_independently_matched"] is True,
    "Independent proof did not match the trainer sidecar",
  )
  _validate_census(
    state=state,
    counts=counts,
    optimizer_count=value["optimizer_parameter_states"],
    steps=value["optimizer_steps_after"],
    rates=value["optimizer_learning_rates"],
    finite=value["critic_and_optimizer_all_finite"],
    common=value["final_common_step_counter"],
    iteration=value["native_iteration"],
    step_type=float,
    optimizer_census=optimizer_census,
    native_iteration=native_iteration,
  )
  return value


def load_independent_profile_proof(path: str | Path, expected_sha: str) -> dict:
  """Verify exact report bytes before JSON parsing; retain only portable fields."""
  proof = _read_pinned_json(path, expected_sha)
  _require(_INDEPENDENT_FIELDS <= set(proof), "Missing required native proof fields")
  profile = proof["reset_profile_verification"]
  _require(
    type(profile) is dict and "native" in profile,
    "Missing independent native reset profile",
  )
  result = validate_independent_profile_proof(
    proof,
    checkpoint_sha256=proof["checkpoint_sha256"],
    training_state=proof["native_training_state"],
    readiness_state=proof["native_ground_landing_state"],
    reset_profile_state=profile["native"],
  )
  result["proof_sha256"] = expected_sha
  return result


def load_trainer_profile_proof(path: str | Path, expected_sha: str) -> dict:
  """Read a pinned trainer sidecar for a probe; this is not an independent proof."""
  result = _project(
    _read_pinned_json(path, expected_sha), _TRAINER_FIELDS, TRAINER_KIND
  )
  _require(
    type(result["schema_version"]) is int
    and result["schema_version"] == 1
    and result["scope"] == TRAINER_SCOPE,
    "Unexpected trainer sidecar schema/scope",
  )
  result["proof_sha256"] = expected_sha
  return result


def validate_trainer_profile_proof(
  proof: object,
  *,
  checkpoint_sha256: str,
  training_state: object,
  readiness_state: object,
  reset_profile_state: object,
  optimizer_census: object = None,
  native_iteration: object = None,
  expected_counts: object = None,
  expected_profile: object = None,
) -> dict:
  """Compare a sidecar to loaded native data without claiming independent proof."""
  value = _project(proof, _TRAINER_FIELDS, TRAINER_KIND)
  _sha(checkpoint_sha256, "Actual checkpoint SHA")
  _require(
    type(value["schema_version"]) is int
    and value["schema_version"] == 1
    and value["scope"] == TRAINER_SCOPE
    and value["checkpoint_sha256"] == checkpoint_sha256,
    "Trainer sidecar does not match native checkpoint/schema/scope",
  )
  state, readiness, profile, counts = _native_metadata(
    training_state=training_state,
    readiness_state=readiness_state,
    reset_profile_state=reset_profile_state,
    expected_counts=expected_counts,
    expected_profile=expected_profile,
  )
  for key in (
    "actor_updates_completed",
    "actor_updates_since_load",
    "bc_optimizer_steps_completed",
    "bc_optimizer_steps_since_load",
  ):
    _require(
      _exact(value[key], state[key]), f"Trainer sidecar {key} differs from native"
    )
  _require(
    _exact(value["readiness_state"], readiness)
    and _exact(value["objective_ppo_updates"], readiness["objective_ppo_updates"])
    and _exact(value["reset_profile_state"], profile),
    "Trainer sidecar lineage differs from native",
  )
  _validate_census(
    state=state,
    counts=counts,
    optimizer_count=value["optimizer_state_count"],
    steps=value["adam_steps_each"],
    rates=value["optimizer_learning_rates"],
    finite=value["optimizer_moments_all_finite"],
    common=value["common_step_counter"],
    iteration=value["native_iteration"],
    step_type=int,
    optimizer_census=optimizer_census,
    native_iteration=native_iteration,
  )
  return value
