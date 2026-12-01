"""Synthetic proof JSON only; run with --noconftest and no native imports."""

from __future__ import annotations

import builtins
import copy
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest
from test_board_ground_native_proof import _case

SOURCE = Path(__file__).resolve().parents[1] / "src/mjlab/tasks/pupper_skate"


@pytest.fixture
def profile_modules(monkeypatch):
  original = builtins.__import__

  def guarded(name, *args, **kwargs):
    if name.split(".")[0] in {"torch", "numpy", "mujoco", "warp", "rsl_rl"}:
      raise AssertionError(f"Pure profile proof imported {name}")
    return original(name, *args, **kwargs)

  monkeypatch.setattr(builtins, "__import__", guarded)
  modules = {}
  for short in (
    "board_aware_provenance",
    "board_aware_objective",
    "board_ground_landing",
    "board_reset_profile",
    "board_reset_provenance",
    "board_ground_native_proof",
    "board_profile_source_proof",
  ):
    name = f"mjlab.tasks.pupper_skate.{short}"
    spec = importlib.util.spec_from_file_location(name, SOURCE / f"{short}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    modules[short] = module
  return modules


def near_bundle(modules):
  case = _case(modules)
  ancestor = modules["board_reset_provenance"].PROFILE_ANCESTRY
  case["training_state"]["source_checkpoint_sha256"] = ancestor["checkpoint_sha256"]
  case["readiness_state"]["source_checkpoint_sha256"] = ancestor["checkpoint_sha256"]
  profile = modules["board_reset_profile"].reset_profile()
  case["reset_profile_state"] = {
    "schema_version": 1,
    "configured_profile": profile,
    "last_ppo_profile": profile,
    "source_last_ppo_profile": None,
    "source_checkpoint_sha256": ancestor["checkpoint_sha256"],
    "actor_updates_since_load": 500,
    "profile_ppo_updates": {"legacy_reset": 2000, "near_goal_80_10_10_v1": 500},
    "profile_ancestry": copy.deepcopy(ancestor),
  }
  native = modules["board_ground_native_proof"]
  census = native.validate_optimizer_counters(
    case["training_state"], case["optimizer_state"], 80000
  )
  sidecar = native.native_state_proof(**case)
  proof = {
    "verification": "PASS",
    "checkpoint_sha256": case["checkpoint_sha256"],
    "native_iteration": case["native_iteration"],
    "native_training_state": copy.deepcopy(case["training_state"]),
    "native_ground_landing_state": copy.deepcopy(case["readiness_state"]),
    "reset_profile_verification": {
      "verification": "PASS",
      "checkpoint_sha256": case["checkpoint_sha256"],
      "native": copy.deepcopy(case["reset_profile_state"]),
      "unrelated_export_detail": "ignored",
    },
    "ground_landing_objective_verification": {
      "verification": "PASS",
      "checkpoint_sha256": case["checkpoint_sha256"],
      "native": copy.deepcopy(case["readiness_state"]),
    },
    "final_common_step_counter": 80000,
    "optimizer_parameter_states": 17,
    "optimizer_steps_after": [50000.0] * 17,
    "optimizer_learning_rates": census["optimizer_learning_rates"],
    "critic_and_optimizer_all_finite": True,
    "trainer_sidecar_independently_matched": True,
    "unrelated_audit_field": {"result": "not part of profile transition authority"},
  }
  return case, census, sidecar, proof


def arguments(case, census):
  return {
    "checkpoint_sha256": case["checkpoint_sha256"],
    "training_state": case["training_state"],
    "readiness_state": case["readiness_state"],
    "reset_profile_state": case["reset_profile_state"],
    "optimizer_census": census,
    "native_iteration": case["native_iteration"],
    "expected_counts": {"ppo": 2500, "bc": 2000, "adam": 50000, "common": 80000},
    "expected_profile": "near_goal_80_10_10_v1",
  }


def pinned_file(tmp_path, value, name="proof.json"):
  path = tmp_path / name
  path.write_text(json.dumps(value, indent=2) + "\n")
  return path, hashlib.sha256(path.read_bytes()).hexdigest()


def test_formal_inspector_projection_compares_all_actual_native_fields(
  profile_modules, tmp_path
):
  modules = profile_modules
  helper = modules["board_profile_source_proof"]
  case, census, _, proof = near_bundle(modules)
  before = copy.deepcopy(proof)
  path, sha = pinned_file(tmp_path, proof)
  loaded = helper.load_independent_profile_proof(path, sha)
  result = helper.validate_independent_profile_proof(loaded, **arguments(case, census))
  assert result["proof_sha256"] == sha
  assert result["proof_kind"] == "independent_native_inspection"
  assert "unrelated_audit_field" not in result
  assert set(result["reset_profile_verification"]) == {
    "verification",
    "checkpoint_sha256",
    "native",
  }
  assert result["native_training_state"] == case["training_state"]
  assert proof == before
  result["native_training_state"]["actor_updates_completed"] = -1
  assert proof == before


@pytest.mark.parametrize(
  "fault",
  [
    "verification",
    "checkpoint",
    "training",
    "ready",
    "profile",
    "nested_hash",
    "nested_pass",
    "common",
    "state_count",
    "step_count",
    "step_type",
    "step_nonfinite",
    "lr",
    "lr_bool",
    "finite",
    "sidecar_match",
    "iteration",
    "missing",
    "kind",
    "actual_census",
    "actual_iteration",
    "expected_count",
    "expected_profile",
  ],
)
def test_independent_projection_fails_closed_on_wrong_or_incomplete_evidence(
  profile_modules, fault
):
  modules = profile_modules
  case, census, _, proof = near_bundle(modules)
  args = arguments(case, census)
  if fault == "verification":
    proof["verification"] = "FAIL"
  if fault == "checkpoint":
    proof["checkpoint_sha256"] = "b" * 64
  if fault == "training":
    proof["native_training_state"]["actor_updates_completed"] = 2501
  if fault == "ready":
    proof["native_ground_landing_state"]["actor_updates_since_load"] = 499
  if fault == "profile":
    proof["reset_profile_verification"]["native"]["actor_updates_since_load"] = 499
  if fault == "nested_hash":
    proof["reset_profile_verification"]["checkpoint_sha256"] = "c" * 64
  if fault == "nested_pass":
    proof["ground_landing_objective_verification"]["verification"] = "FAIL"
  if fault == "common":
    proof["final_common_step_counter"] += 1
  if fault == "state_count":
    proof["optimizer_parameter_states"] = 16
  if fault == "step_count":
    proof["optimizer_steps_after"][0] -= 20
  if fault == "step_type":
    proof["optimizer_steps_after"][0] = 50000
  if fault == "step_nonfinite":
    proof["optimizer_steps_after"][0] = float("nan")
  if fault == "lr":
    proof["optimizer_learning_rates"] = [0.1]
  if fault == "lr_bool":
    proof["optimizer_learning_rates"] = [True]
  if fault == "finite":
    proof["critic_and_optimizer_all_finite"] = 1
  if fault == "sidecar_match":
    proof["trainer_sidecar_independently_matched"] = False
  if fault == "iteration":
    proof["native_iteration"] = True
  if fault == "missing":
    proof.pop("native_ground_landing_state")
  if fault == "kind":
    proof["proof_kind"] = "trainer_sidecar"
  if fault == "actual_census":
    args["optimizer_census"]["adam_steps_each"][0] = 49980
  if fault == "actual_iteration":
    args["native_iteration"] += 1
  if fault == "expected_count":
    args["expected_counts"]["ppo"] = 2750
  if fault == "expected_profile":
    args["expected_profile"] = "floor_rehearsal_10_10_80_v1"
  with pytest.raises(ValueError):
    modules["board_profile_source_proof"].validate_independent_profile_proof(
      proof, **args
    )


def test_exact_bytes_are_hashed_before_parsing_and_duplicate_nonfinite_json_rejected(
  profile_modules, tmp_path
):
  helper = profile_modules["board_profile_source_proof"]
  path = tmp_path / "broken.json"
  path.write_text("not JSON")
  with pytest.raises(ValueError, match="SHA mismatch"):
    helper.load_independent_profile_proof(path, "a" * 64)
  for text, message in (('{"a":1,"a":2}', "Duplicate"), ('{"a":NaN}', "Nonfinite")):
    path.write_text(text)
    with pytest.raises(ValueError, match=message):
      helper.load_independent_profile_proof(
        path, hashlib.sha256(path.read_bytes()).hexdigest()
      )


def test_trainer_sidecar_is_compared_but_cannot_be_promoted_to_independent(
  profile_modules, tmp_path
):
  modules = profile_modules
  helper = modules["board_profile_source_proof"]
  case, census, sidecar, _ = near_bundle(modules)
  path, sha = pinned_file(tmp_path, sidecar)
  loaded = helper.load_trainer_profile_proof(path, sha)
  result = helper.validate_trainer_profile_proof(loaded, **arguments(case, census))
  assert result["proof_kind"] == "trainer_sidecar" and result["proof_sha256"] == sha
  assert "verification" not in result
  with pytest.raises(ValueError):
    helper.validate_independent_profile_proof(result, **arguments(case, census))
  with pytest.raises(ValueError):
    helper.load_independent_profile_proof(path, sha)


@pytest.mark.parametrize(
  "fault",
  ["schema", "scope", "profile", "objective", "adam", "common", "counts", "kind"],
)
def test_trainer_sidecar_must_match_the_actual_frozen_native(profile_modules, fault):
  modules = profile_modules
  case, census, sidecar, _ = near_bundle(modules)
  if fault == "schema":
    sidecar["schema_version"] = True
  if fault == "scope":
    sidecar["scope"] = "independent"
  if fault == "profile":
    sidecar["reset_profile_state"]["last_ppo_profile"] = None
  if fault == "objective":
    sidecar["objective_ppo_updates"]["physical_legacy"] = 1499
  if fault == "adam":
    sidecar["adam_steps_each"][0] = 50000.0
  if fault == "common":
    sidecar["common_step_counter"] += 1
  if fault == "counts":
    sidecar["actor_updates_since_load"] -= 1
  if fault == "kind":
    sidecar["proof_kind"] = "independent_native_inspection"
  with pytest.raises(ValueError):
    modules["board_profile_source_proof"].validate_trainer_profile_proof(
      sidecar, **arguments(case, census)
    )
