"""Pure one-time near-goal-to-rehearsal transition and resume/export checks."""

from __future__ import annotations

import copy
import json

import pytest
from test_board_ground_native_proof import _case
from test_board_profile_source_proof import (
  arguments,
  near_bundle,
  pinned_file,
)
from test_board_profile_source_proof import (
  profile_modules as _profile_modules,
)

profile_modules = _profile_modules
TARGETS = ("floor_rehearsal_10_10_80_v1", "floor_rehearsal_20_10_70_v1")


def transition(modules, tmp_path, name=TARGETS[0]):
  case, census, sidecar, report = near_bundle(modules)
  path, proof_sha = pinned_file(tmp_path, report)
  proof = modules["board_profile_source_proof"].load_independent_profile_proof(
    path, proof_sha
  )
  configured = modules["board_reset_profile"].reset_profile(name)
  adapter = modules["board_reset_provenance"].ResetProfileProvenance(
    configured,
    checkpoint_sha256=case["checkpoint_sha256"],
    allow_profile_transition=True,
    transition_proof=proof,
    transition_proof_sha256=proof_sha,
  )
  infos = {
    "board_mount_reset_profile": case["reset_profile_state"],
    "board_mount_readiness": case["readiness_state"],
  }
  return adapter, case, infos, proof


def loaded_transition(modules, tmp_path, name=TARGETS[0]):
  adapter, case, infos, proof = transition(modules, tmp_path, name)
  adapter.accept_load(
    adapter.prepare_load(
      infos, case["training_state"], False, actual_sha256=case["checkpoint_sha256"]
    ),
    False,
  )
  return adapter, case, proof


def new_state(case, *, total, since, sha=None):
  value = copy.deepcopy(case["training_state"])
  value.update(
    actor_updates_completed=total,
    actor_updates_since_load=since,
    source_checkpoint_sha256=sha or case["checkpoint_sha256"],
  )
  return value


@pytest.mark.parametrize("name", TARGETS)
def test_one_explicit_transition_preserves_ancestry_at_zero_then_genuine_updates(
  profile_modules, tmp_path, name
):
  modules = profile_modules
  provenance = modules["board_reset_provenance"]
  adapter, case, proof = loaded_transition(modules, tmp_path, name)
  near = modules["board_reset_profile"].reset_profile()
  target = modules["board_reset_profile"].reset_profile(name)
  zero = adapter.infos(new_state(case, total=2500, since=0))[provenance.PROFILE_KEY]
  assert zero["schema_version"] == 2
  assert zero["configured_profile"] == target
  assert zero["last_ppo_profile"] == zero["source_last_ppo_profile"] == near
  assert zero["profile_ppo_updates"] == {
    "legacy_reset": 2000,
    provenance.PROFILE_NAME: 500,
    name: 0,
  }
  assert zero["profile_ancestry"] == provenance.PROFILE_ANCESTRY
  record = zero["profile_transition"]
  assert record == {
    "source_profile": near,
    "target_profile": target,
    "source_checkpoint_sha256": case["checkpoint_sha256"],
    "source_proof_sha256": proof["proof_sha256"],
    "source_actual_ppo_updates": 2500,
    "source_profile_ppo_updates": {"legacy_reset": 2000, provenance.PROFILE_NAME: 500},
    "source_objective_ppo_updates": {
      "physical_legacy": 1500,
      "physical_and_rider_readiness_v1": 500,
      "physical_readiness_first_ground_landing_v2": 500,
    },
  }
  final = adapter.infos(new_state(case, total=2750, since=250))[provenance.PROFILE_KEY]
  assert (
    final["last_ppo_profile"] == target and final["source_last_ppo_profile"] == near
  )
  assert final["profile_ppo_updates"][name] == 250
  assert final["profile_transition"] == record
  assert json.loads(json.dumps(final)) == final


def test_same_profile_preempt_resume_export_and_fixed_neargoal_probe_keep_transition(
  profile_modules, tmp_path
):
  modules = profile_modules
  provenance = modules["board_reset_provenance"]
  adapter, case, _ = loaded_transition(modules, tmp_path)
  saved_state = new_state(case, total=2600, since=100)
  saved = adapter.infos(saved_state)
  resume_sha = "b" * 64
  target = modules["board_reset_profile"].reset_profile(TARGETS[0])
  resumed = provenance.ResetProfileProvenance(target, checkpoint_sha256=resume_sha)
  resumed.accept_load(
    resumed.prepare_load(saved, saved_state, False, actual_sha256=resume_sha), False
  )
  final_state = new_state(case, total=2750, since=150, sha=resume_sha)
  final = resumed.infos(final_state)
  assert final[provenance.PROFILE_KEY]["profile_ppo_updates"][TARGETS[0]] == 250
  assert final[provenance.PROFILE_KEY]["source_last_ppo_profile"] == target
  assert (
    final[provenance.PROFILE_KEY]["profile_transition"]
    == saved[provenance.PROFILE_KEY]["profile_transition"]
  )
  for readonly in (False, True):
    exported = provenance.ResetProfileProvenance(
      modules["board_reset_profile"].reset_profile() if readonly else None,
      checkpoint_sha256="c" * 64 if readonly else None,
      readonly_probe=readonly,
    )
    exported.accept_load(
      exported.prepare_load(final, final_state, not readonly, actual_sha256="c" * 64),
      not readonly,
    )
    value = exported.infos(new_state(case, total=2750, since=0, sha="c" * 64))[
      provenance.PROFILE_KEY
    ]
    assert value["configured_profile"] == value["last_ppo_profile"] == target
    assert (
      value["profile_ppo_updates"]
      == final[provenance.PROFILE_KEY]["profile_ppo_updates"]
    )
    assert (
      value["profile_transition"] == final[provenance.PROFILE_KEY]["profile_transition"]
    )


@pytest.mark.parametrize(
  "fault",
  [
    "no_opt",
    "partial",
    "wrong_sha",
    "wrong_native",
    "wrong_ready",
    "missing_ready",
    "wrong_bc",
  ],
)
def test_transition_admission_rejects_unverified_or_changed_native(
  profile_modules, tmp_path, fault
):
  modules = profile_modules
  adapter, case, infos, _ = transition(modules, tmp_path)
  partial, actual = False, case["checkpoint_sha256"]
  if fault == "no_opt":
    adapter = modules["board_reset_provenance"].ResetProfileProvenance(
      adapter.configured, checkpoint_sha256=actual
    )
  if fault == "partial":
    partial = True
  if fault == "wrong_sha":
    actual = "a" * 64
  if fault == "wrong_native":
    case["training_state"]["scheduler_learning_rate"] *= 2
  if fault == "wrong_ready":
    infos["board_mount_readiness"]["configured_objective"]["pose_lambda"] = 0.0
  if fault == "missing_ready":
    infos.pop("board_mount_readiness")
  if fault == "wrong_bc":
    case["training_state"]["bc_optimizer_steps_completed"] = 2001
  with pytest.raises(ValueError):
    adapter.prepare_load(infos, case["training_state"], partial, actual_sha256=actual)
  assert not adapter.load_accepted


@pytest.mark.parametrize(
  "fault",
  [
    "no_proof",
    "no_proof_sha",
    "wrong_proof_sha",
    "trainer_sidecar",
    "near_target",
    "readonly",
    "both_migrations",
    "unused_proof",
  ],
)
def test_transition_flags_and_independent_proof_pins_are_mandatory(
  profile_modules, tmp_path, fault
):
  modules = profile_modules
  _, case, _, proof = transition(modules, tmp_path)
  kwargs = {
    "configured": modules["board_reset_profile"].reset_profile(TARGETS[0]),
    "checkpoint_sha256": case["checkpoint_sha256"],
    "allow_profile_transition": True,
    "transition_proof": proof,
    "transition_proof_sha256": proof["proof_sha256"],
  }
  if fault == "no_proof":
    kwargs["transition_proof"] = None
  if fault == "no_proof_sha":
    kwargs["transition_proof_sha256"] = None
  if fault == "wrong_proof_sha":
    kwargs["transition_proof_sha256"] = "e" * 64
  if fault == "trainer_sidecar":
    kwargs["transition_proof"]["proof_kind"] = "trainer_sidecar"
  if fault == "near_target":
    kwargs["configured"] = modules["board_reset_profile"].reset_profile()
  if fault == "readonly":
    kwargs["readonly_probe"] = True
  if fault == "both_migrations":
    kwargs["allow_profile_migration"] = True
  if fault == "unused_proof":
    kwargs["allow_profile_transition"] = False
  with pytest.raises(ValueError):
    modules["board_reset_provenance"].ResetProfileProvenance(**kwargs)


def test_repeated_transition_and_profile_switch_are_not_resume(
  profile_modules, tmp_path
):
  modules = profile_modules
  provenance = modules["board_reset_provenance"]
  adapter, case, _ = loaded_transition(modules, tmp_path)
  state = new_state(case, total=2750, since=250)
  saved = adapter.infos(state)
  repeated, _, _, _ = transition(modules, tmp_path)
  with pytest.raises(ValueError, match="exactly once"):
    repeated.prepare_load(saved, state, False, actual_sha256=case["checkpoint_sha256"])
  other = provenance.ResetProfileProvenance(
    modules["board_reset_profile"].reset_profile(TARGETS[1]),
    checkpoint_sha256="b" * 64,
  )
  with pytest.raises(ValueError, match="same explicit"):
    other.prepare_load(saved, state, False, actual_sha256="b" * 64)
  with pytest.raises(ValueError):
    provenance.ResetProfileProvenance(
      other.configured,
      allow_profile_migration=True,
      checkpoint_sha256=provenance.PROFILE_ANCESTRY["checkpoint_sha256"],
    )


@pytest.mark.parametrize(
  "fault",
  [
    "schema1",
    "counts",
    "float_count",
    "source_profile",
    "last_profile",
    "transition_target",
    "transition_source",
    "transition_count",
    "transition_proof",
    "missing_transition",
    "ancestry",
  ],
)
def test_schema2_transition_cannot_relabel_or_drop_inherited_history(
  profile_modules, tmp_path, fault
):
  modules = profile_modules
  provenance = modules["board_reset_provenance"]
  adapter, case, _ = loaded_transition(modules, tmp_path)
  state = new_state(case, total=2750, since=250)
  value = adapter.infos(state)[provenance.PROFILE_KEY]
  if fault == "schema1":
    value["schema_version"] = 1
  if fault == "counts":
    value["profile_ppo_updates"][provenance.PROFILE_NAME] = 499
  if fault == "float_count":
    value["profile_ppo_updates"][TARGETS[0]] = 250.0
  if fault == "source_profile":
    value["source_last_ppo_profile"] = value["configured_profile"]
  if fault == "last_profile":
    value["last_ppo_profile"] = modules["board_reset_profile"].reset_profile()
  if fault == "transition_target":
    value["profile_transition"]["target_profile"] = modules[
      "board_reset_profile"
    ].reset_profile(TARGETS[1])
  if fault == "transition_source":
    value["profile_transition"]["source_checkpoint_sha256"] = (
      provenance.PROFILE_ANCESTRY["checkpoint_sha256"]
    )
  if fault == "transition_count":
    value["profile_transition"]["source_actual_ppo_updates"] = 2501
  if fault == "transition_proof":
    value["profile_transition"]["source_proof_sha256"] = None
  if fault == "missing_transition":
    value.pop("profile_transition")
  if fault == "ancestry":
    value["profile_ancestry"]["checkpoint_sha256"] = "c" * 64
  with pytest.raises(ValueError):
    provenance.validate_reset_profile_provenance(value, state)


def test_registry_extension_does_not_allow_floor_profile_in_schema1(profile_modules):
  modules = profile_modules
  case, _, _, _ = near_bundle(modules)
  profile = case["reset_profile_state"]
  profile["configured_profile"] = profile["last_ppo_profile"] = modules[
    "board_reset_profile"
  ].reset_profile(TARGETS[0])
  with pytest.raises(ValueError):
    modules["board_reset_provenance"].validate_reset_profile_provenance(
      profile, case["training_state"]
    )


def test_future_trainer_sidecar_probe_accepts_actual_rehearsal_counts_without_independent_claim(
  profile_modules, tmp_path
):
  modules = profile_modules
  adapter, source, _ = loaded_transition(modules, tmp_path)
  case = _case(modules, total=2750, since=250)
  case["training_state"] = new_state(source, total=2750, since=250)
  case["readiness_state"]["source_checkpoint_sha256"] = source["checkpoint_sha256"]
  case["reset_profile_state"] = adapter.infos(case["training_state"])[
    "board_mount_reset_profile"
  ]
  native = modules["board_ground_native_proof"]
  sidecar = native.native_state_proof(**case)
  census = native.validate_optimizer_counters(
    case["training_state"], case["optimizer_state"], 88000
  )
  args = arguments(case, census)
  args.update(
    expected_counts={"ppo": 2750, "bc": 2000, "adam": 55000, "common": 88000},
    expected_profile=TARGETS[0],
  )
  result = modules["board_profile_source_proof"].validate_trainer_profile_proof(
    sidecar, **args
  )
  assert result["proof_kind"] == "trainer_sidecar"
  assert result["reset_profile_state"]["profile_ppo_updates"][TARGETS[0]] == 250
