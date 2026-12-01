"""Pure native lineage for the opt-in near-goal reset distribution.

Changing the current reset configuration never relabels inherited PPO updates.
Frozen probes and config-free exports retain the loaded training profile while
leaving their current environment configuration and learned state untouched.
"""

from __future__ import annotations

import copy
import re

PROFILE_KEY = "board_mount_reset_profile"
PROFILE_NAME = "near_goal_80_10_10_v1"
REHEARSAL_PROFILE_NAMES = {
  "floor_rehearsal_10_10_80_v1",
  "floor_rehearsal_20_10_70_v1",
}
PROFILE_ANCESTRY = {
  "checkpoint_sha256": "78436047dff1296db83db8a09003ecbd3e6ab7fbb46314ed70f40629bcf847fd",
  "proof_sha256": "0fc5a1525e89a0c1698df94b3dec61bd06567aab7fa97b07fd24594dccbd9bd1",
}


def _sha(value: object, name: str) -> None:
  if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
    raise ValueError(f"{name} must be a lowercase SHA256")


def _counts(state: dict) -> tuple[int, int]:
  total = state["actor_updates_completed"]
  since = state["actor_updates_since_load"]
  if type(total) is not int or type(since) is not int or not 0 <= since <= total:
    raise ValueError("Reset profile requires valid native PPO counts")
  return total, since


def _validate_transition(value: object, target: dict) -> dict:
  from mjlab.tasks.pupper_skate.board_reset_profile import (
    reset_profile,
    validate_reset_profile,
  )

  keys = {
    "source_profile",
    "target_profile",
    "source_checkpoint_sha256",
    "source_proof_sha256",
    "source_actual_ppo_updates",
    "source_profile_ppo_updates",
    "source_objective_ppo_updates",
  }
  if type(value) is not dict or set(value) != keys:
    raise ValueError("Malformed reset-profile transition")
  source = validate_reset_profile(value["source_profile"])
  chosen = validate_reset_profile(value["target_profile"])
  _sha(value["source_checkpoint_sha256"], "Profile transition source checkpoint")
  _sha(value["source_proof_sha256"], "Profile transition independent proof")
  expected_reset = {"legacy_reset": 2000, PROFILE_NAME: 500}
  expected_objective = {
    "physical_legacy": 1500,
    "physical_and_rider_readiness_v1": 500,
    "physical_readiness_first_ground_landing_v2": 500,
  }
  if (
    source != reset_profile()
    or chosen != target
    or target["name"] not in REHEARSAL_PROFILE_NAMES
    or type(value["source_actual_ppo_updates"]) is not int
    or value["source_actual_ppo_updates"] != 2500
    or value["source_checkpoint_sha256"] == PROFILE_ANCESTRY["checkpoint_sha256"]
    or type(value["source_profile_ppo_updates"]) is not dict
    or value["source_profile_ppo_updates"] != expected_reset
    or any(type(n) is not int for n in value["source_profile_ppo_updates"].values())
    or type(value["source_objective_ppo_updates"]) is not dict
    or value["source_objective_ppo_updates"] != expected_objective
    or any(type(n) is not int for n in value["source_objective_ppo_updates"].values())
  ):
    raise ValueError(
      "Reset-profile transition must preserve the verified near-goal2500 ancestry"
    )
  return copy.deepcopy(value)


def validate_reset_profile_provenance(
  value: object, training_state: dict
) -> dict | None:
  """Validate the exact profile and cumulative counts before a native load."""
  if value is None:
    return None
  from mjlab.tasks.pupper_skate.board_reset_profile import (
    reset_profile,
    validate_reset_profile,
  )

  keys = {
    "schema_version",
    "configured_profile",
    "last_ppo_profile",
    "source_last_ppo_profile",
    "source_checkpoint_sha256",
    "actor_updates_since_load",
    "profile_ppo_updates",
    "profile_ancestry",
  }
  if type(value) is not dict:
    raise ValueError("Malformed reset-profile provenance")
  version = value.get("schema_version")
  if type(version) is not int or version not in (1, 2):
    raise ValueError("Unsupported reset-profile provenance version")
  if set(value) != (keys | {"profile_transition"} if version == 2 else keys):
    raise ValueError("Malformed reset-profile provenance")
  configured = validate_reset_profile(value["configured_profile"])
  last = validate_reset_profile(value["last_ppo_profile"])
  source = validate_reset_profile(value["source_last_ppo_profile"])
  total, since = _counts(training_state)
  counts = value["profile_ppo_updates"]
  _sha(value["source_checkpoint_sha256"], "Reset profile source checkpoint")
  if (
    configured is None
    or type(value["actor_updates_since_load"]) is not int
    or value["actor_updates_since_load"] != since
    or value["source_checkpoint_sha256"] != training_state["source_checkpoint_sha256"]
    or type(counts) is not dict
    or any(type(n) is not int or n < 0 for n in counts.values())
    or sum(counts.values()) != total
    or type(value["profile_ancestry"]) is not dict
    or value["profile_ancestry"] != PROFILE_ANCESTRY
  ):
    raise ValueError("Reset-profile provenance disagrees with native PPO ancestry")
  if version == 1:
    if (
      configured != reset_profile()
      or set(counts) != {"legacy_reset", PROFILE_NAME}
      or counts["legacy_reset"] != 2000
      or counts[PROFILE_NAME] < since
      or last != (configured if counts[PROFILE_NAME] else None)
      or source != (configured if counts[PROFILE_NAME] - since else None)
    ):
      raise ValueError("Reset-profile provenance disagrees with native PPO ancestry")
  else:
    target = configured["name"]
    _validate_transition(value["profile_transition"], configured)
    if (
      target not in REHEARSAL_PROFILE_NAMES
      or set(counts) != {"legacy_reset", PROFILE_NAME, target}
      or counts["legacy_reset"] != 2000
      or counts[PROFILE_NAME] != 500
      or counts[target] < since
      or last != (configured if counts[target] else reset_profile())
      or source != (configured if counts[target] - since else reset_profile())
    ):
      raise ValueError(
        "Rehearsal-profile provenance disagrees with native PPO ancestry"
      )
  return copy.deepcopy(value)


class ResetProfileProvenance:
  """Track one explicitly selected profile transition; never update PPO counts."""

  def __init__(
    self,
    configured: object = None,
    *,
    allow_profile_migration: bool = False,
    checkpoint_sha256: str | None = None,
    readonly_probe: bool = False,
    allow_profile_transition: bool = False,
    transition_proof: dict | None = None,
    transition_proof_sha256: str | None = None,
  ):
    from mjlab.tasks.pupper_skate.board_reset_profile import validate_reset_profile

    self.configured = validate_reset_profile(configured)
    if any(
      type(flag) is not bool
      for flag in (allow_profile_migration, readonly_probe, allow_profile_transition)
    ):
      raise ValueError("Reset-profile migration/probe selections must be boolean")
    if checkpoint_sha256 is not None:
      _sha(checkpoint_sha256, "Expected reset-profile checkpoint")
    if (self.configured is not None or readonly_probe) and checkpoint_sha256 is None:
      raise ValueError(
        "Reset profile and frozen probe require a pinned native checkpoint"
      )
    if allow_profile_migration and (
      self.configured is None
      or self.configured["name"] != PROFILE_NAME
      or readonly_probe
      or allow_profile_transition
    ):
      raise ValueError("Profile migration requires explicit training configuration")
    if allow_profile_transition:
      if (
        self.configured is None
        or self.configured["name"] not in REHEARSAL_PROFILE_NAMES
        or readonly_probe
        or type(transition_proof) is not dict
        or transition_proof_sha256 is None
      ):
        raise ValueError(
          "Profile transition requires explicit rehearsal configuration and independent proof pins"
        )
      _sha(transition_proof_sha256, "Profile transition proof SHA")
      if (
        transition_proof.get("proof_kind") != "independent_native_inspection"
        or transition_proof.get("proof_sha256") != transition_proof_sha256
      ):
        raise ValueError(
          "Profile transition requires a SHA-verified independent inspector report"
        )
    elif transition_proof is not None or transition_proof_sha256 is not None:
      raise ValueError(
        "Transition proof is only valid with explicit profile transition"
      )
    self.allow_profile_migration = allow_profile_migration
    self.checkpoint_sha256 = checkpoint_sha256
    self.readonly_probe = readonly_probe
    self.allow_profile_transition = allow_profile_transition
    self.transition_proof = copy.deepcopy(transition_proof)
    self.transition_proof_sha256 = transition_proof_sha256
    self._transition: dict | None = None
    self._pending_transition: dict | None = None
    self.loaded: dict | None = None
    self.partial = False
    self.load_accepted = False
    self._pending: tuple[dict | None, bool, int, str | None] | None = None
    self._source_total: int | None = None
    self._source_sha: str | None = None

  def prepare_load(
    self,
    infos: dict,
    state: dict,
    partial: bool,
    *,
    actual_sha256: str | None = None,
  ) -> dict | None:
    """Validate before loading weights; frozen probes require a full native load."""
    self._pending = None
    self._pending_transition = None
    if type(partial) is not bool:
      raise ValueError("Partial-load selection must be boolean")
    if self.checkpoint_sha256 is not None and actual_sha256 != self.checkpoint_sha256:
      raise ValueError("Reset-profile checkpoint SHA does not match pinned input")
    if actual_sha256 is not None:
      _sha(actual_sha256, "Loaded reset-profile checkpoint")
    total, _ = _counts(state)
    loaded = validate_reset_profile_provenance(infos.get(PROFILE_KEY), state)
    if self.readonly_probe:
      if partial:
        raise ValueError("Frozen profile probe requires complete native state")
    elif partial:
      if self.configured is not None:
        raise ValueError("Profile training cannot use actor-only initialization")
    elif self.configured is not None:
      if self.allow_profile_transition:
        from mjlab.tasks.pupper_skate.board_aware_objective import READINESS_KEY
        from mjlab.tasks.pupper_skate.board_profile_source_proof import (
          validate_independent_profile_proof,
        )

        if (
          loaded is None
          or loaded["schema_version"] != 1
          or loaded["configured_profile"]["name"] != PROFILE_NAME
          or loaded["profile_ppo_updates"] != {"legacy_reset": 2000, PROFILE_NAME: 500}
          or total != 2500
          or state.get("bc_optimizer_steps_completed") != 2000
        ):
          raise ValueError(
            "Profile transition requires the verified near-goal2500 native exactly once"
          )
        proof = validate_independent_profile_proof(
          self.transition_proof,
          checkpoint_sha256=actual_sha256,
          training_state=state,
          readiness_state=infos.get(READINESS_KEY),
          reset_profile_state=loaded,
          expected_counts={"ppo": 2500, "bc": 2000, "adam": 50000, "common": 80000},
          expected_profile=PROFILE_NAME,
        )
        transition = {
          "source_profile": loaded["configured_profile"],
          "target_profile": self.configured,
          "source_checkpoint_sha256": actual_sha256,
          "source_proof_sha256": self.transition_proof_sha256,
          "source_actual_ppo_updates": total,
          "source_profile_ppo_updates": loaded["profile_ppo_updates"],
          "source_objective_ppo_updates": proof["native_ground_landing_state"][
            "objective_ppo_updates"
          ],
        }
        self._pending_transition = _validate_transition(transition, self.configured)
      elif self.allow_profile_migration:
        if (
          loaded is not None
          or actual_sha256 != PROFILE_ANCESTRY["checkpoint_sha256"]
          or total != 2000
          or type(state.get("bc_optimizer_steps_completed")) is not int
          or state["bc_optimizer_steps_completed"] != 2000
        ):
          raise ValueError(
            "Profile migration requires selected unprofiled PPO2000/BC2000 native input"
          )
      elif loaded is None or self.configured != loaded["configured_profile"]:
        raise ValueError("Full resume requires the same explicit reset profile")
    elif loaded is not None:
      raise ValueError("Full resume requires the same explicit reset profile")
    if loaded is not None and actual_sha256 is None:
      raise ValueError("Profiled native load requires its actual checkpoint SHA")
    if loaded is not None and loaded["schema_version"] == 2:
      self._pending_transition = copy.deepcopy(loaded["profile_transition"])
    self._pending = (copy.deepcopy(loaded), partial, total, actual_sha256)
    return loaded

  def accept_load(self, loaded: dict | None, partial: bool) -> None:
    if (
      self._pending is None
      or type(partial) is not bool
      or loaded != self._pending[0]
      or partial != self._pending[1]
    ):
      raise ValueError("Reset profile must accept the validated native load")
    self.loaded, self.partial = copy.deepcopy(loaded), partial
    self._source_total, self._source_sha = self._pending[2:]
    self.load_accepted = True
    self._transition = copy.deepcopy(self._pending_transition)
    self._pending = None
    self._pending_transition = None

  def infos(self, state: dict) -> dict:
    total, since = _counts(state)
    readonly = self.readonly_probe or self.partial
    if readonly and (
      not self.load_accepted or since != 0 or total != self._source_total
    ):
      raise ValueError("Frozen profile/export cannot claim new PPO updates")
    if (
      self.load_accepted
      and self._source_sha is not None
      and (state["source_checkpoint_sha256"] != self._source_sha)
    ):
      raise ValueError("Reset-profile source SHA disagrees with accepted native input")
    configured = (
      (None if self.loaded is None else self.loaded["configured_profile"])
      if readonly
      else self.configured
    )
    if configured is None:
      return {}
    if not self.load_accepted:
      raise ValueError(
        "Reset-profile training requires its validated native load first"
      )
    source = None if self.loaded is None else self.loaded["last_ppo_profile"]
    counts = (
      {"legacy_reset": 2000, PROFILE_NAME: 0}
      if self.loaded is None
      else copy.deepcopy(self.loaded["profile_ppo_updates"])
    )
    name = configured["name"]
    if self._transition is not None:
      counts.setdefault(name, 0)
    counts[name] += since
    value = {
      "schema_version": 2 if self._transition is not None else 1,
      "configured_profile": configured,
      "last_ppo_profile": configured if since else source,
      "source_last_ppo_profile": source,
      "source_checkpoint_sha256": state["source_checkpoint_sha256"],
      "actor_updates_since_load": since,
      "profile_ppo_updates": counts,
      "profile_ancestry": copy.deepcopy(PROFILE_ANCESTRY),
    }
    if self._transition is not None:
      value["profile_transition"] = copy.deepcopy(self._transition)
    return {PROFILE_KEY: validate_reset_profile_provenance(value, state)}
