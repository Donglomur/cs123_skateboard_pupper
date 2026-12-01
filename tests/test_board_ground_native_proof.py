"""Pure synthetic native-counter proofs: no models, tensors or simulation.

Run with --noconftest to avoid unrelated simulator fixtures.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "src/mjlab/tasks/pupper_skate"


@pytest.fixture
def modules(monkeypatch):
  loaded = {}
  for short in (
    "board_aware_provenance",
    "board_aware_objective",
    "board_ground_landing",
    "board_ground_native_proof",
  ):
    name = f"mjlab.tasks.pupper_skate.{short}"
    spec = importlib.util.spec_from_file_location(name, SOURCE / f"{short}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    loaded[short] = module
  return loaded


def _case(modules, *, total=2500, since=500):
  objective = modules["board_aware_objective"]
  ground = modules["board_ground_landing"].ground_landing_objective()
  prior = objective.readiness_objective(2.0)
  if total - since > 2000:
    prior = ground
  state = {
    "schema_version": 2,
    "curriculum_stage": "floor_free",
    "policy_stage": "floor_free",
    "source_checkpoint_stage": "floor_free",
    "source_checkpoint_sha256": "a" * 64,
    "actor_updates_completed": total,
    "actor_updates_since_load": since,
    "scheduler_learning_rate": 0.00005,
    "status": "ppo_candidate_unaudited",
    "hardware_qualified": False,
    "last_update_method": "ppo",
    "bc_optimizer_steps_completed": 2000,
    "bc_optimizer_steps_since_load": 0,
    "supervised_initialization": {
      "optimizer_steps": 2000,
      "provenance": {
        "schema_version": 1,
        "method": "actor_mlp_behavioral_cloning",
        "source_checkpoint_sha256": "b" * 64,
        "source_policy_stage": "one_foot_fixed",
        "source_actor_updates_completed": 500,
        "dataset_sha256": "c" * 64,
        "dataset_manifest_sha256": "d" * 64,
        "configuration_sha256": "e" * 64,
        "initializer_source_sha256": "f" * 64,
        "optimizer_policy": "preserve_all_ppo_optimizer_state",
        "optimizer_state_potentially_stale": True,
      },
    },
  }
  readiness = {
    "schema_version": 2,
    "configured_objective": ground,
    "last_ppo_objective": ground if since else prior,
    "source_last_ppo_objective": prior,
    "source_checkpoint_sha256": state["source_checkpoint_sha256"],
    "actor_updates_since_load": since,
    "objective_ancestry": copy.deepcopy(objective.GROUND_MIGRATION_ANCESTRY),
    "objective_ppo_updates": {
      "physical_legacy": 1500,
      objective.OBJECTIVE_VERSION: 500,
      ground["version"]: total - 2000,
    },
  }
  optimizer = {
    "state": {
      i: {"step": float(total * 20), "exp_avg": [0.0, -0.2], "exp_avg_sq": [0.0, 0.4]}
      for i in range(17)
    },
    "param_groups": [
      {"params": list(range(17)), "lr": state["scheduler_learning_rate"]}
    ],
  }
  return {
    "training_state": state,
    "readiness_state": readiness,
    "optimizer_state": optimizer,
    "common_step_counter": total * 32,
    "native_iteration": total - 8,
    "checkpoint_sha256": "f" * 64,
  }


def _proof(modules, case):
  return modules["board_ground_native_proof"].native_state_proof(**case)


@pytest.mark.parametrize(
  "total,since", [(2000, 0), (2340, 340), (2500, 160), (2500, 500)]
)
def test_counts_use_actual_updates_and_preserve_preempted_ancestry(
  modules, total, since
):
  case = _case(modules, total=total, since=since)
  before = copy.deepcopy(case)
  value = _proof(modules, case)
  assert case == before
  assert json.loads(json.dumps(value)) == value
  assert value["actor_updates_completed"] == total
  assert value["actor_updates_since_load"] == since
  assert value["bc_optimizer_steps_completed"] == 2000
  assert value["optimizer_state_count"] == 17
  assert value["adam_steps_each"] == [total * 20] * 17
  assert value["common_step_counter"] == total * 32
  assert value["native_iteration"] == total - 8
  assert sum(value["objective_ppo_updates"].values()) == total
  assert value["readiness_state"] == case["readiness_state"]
  value["readiness_state"]["actor_updates_since_load"] = -1
  assert case == before


class Scalar:
  def __init__(self, value):
    self.value = value

  def item(self):
    return self.value


class FiniteMoment:
  """Only the nonmutating tensor inspection protocol used by the helper."""

  def isfinite(self):
    return self

  def all(self):
    return Scalar(True)


def test_tensor_scalar_protocol_needs_no_tensor_package(modules):
  case = _case(modules)
  for state in case["optimizer_state"]["state"].values():
    state["step"] = Scalar(50000.0)
    state["exp_avg"] = FiniteMoment()
    state["exp_avg_sq"] = FiniteMoment()
  assert _proof(modules, case)["adam_steps_each"] == [50000] * 17


@pytest.mark.parametrize(
  "fault",
  [
    "missing_state",
    "unused_state",
    "duplicate_parameter",
    "unknown_parameter",
    "missing_moment",
    "nonfinite_moment",
    "nonfinite_step",
    "fractional_step",
    "wrong_step",
    "bool_step",
    "bad_scalar",
    "lr_mismatch",
    "controls_mismatch",
    "bool_controls",
    "bool_iteration",
    "bad_sha",
    "wrong_ancestry",
    "missing_v2",
    "new_bc",
    "bool_state_id",
    "extra_optimizer_field",
  ],
)
def test_partial_or_inconsistent_native_state_is_rejected(modules, fault):
  case = _case(modules)
  optimizer = case["optimizer_state"]
  first = optimizer["state"][0]
  group = optimizer["param_groups"][0]
  if fault == "missing_state":
    optimizer["state"].pop(16)
  elif fault == "unused_state":
    group["params"].pop()
  elif fault == "duplicate_parameter":
    group["params"][-1] = 0
  elif fault == "unknown_parameter":
    group["params"][-1] = 100
  elif fault == "missing_moment":
    first.pop("exp_avg")
  elif fault == "nonfinite_moment":
    first["exp_avg_sq"][0] = float("inf")
  elif fault == "nonfinite_step":
    first["step"] = float("nan")
  elif fault == "fractional_step":
    first["step"] += 0.5
  elif fault == "wrong_step":
    first["step"] -= 20
  elif fault == "bool_step":
    first["step"] = Scalar(True)
  elif fault == "bad_scalar":
    first["step"] = Scalar([50000])
  elif fault == "lr_mismatch":
    group["lr"] *= 2
  elif fault == "controls_mismatch":
    case["common_step_counter"] += 1
  elif fault == "bool_controls":
    case["common_step_counter"] = True
  elif fault == "bool_iteration":
    case["native_iteration"] = True
  elif fault == "bad_sha":
    case["checkpoint_sha256"] = "ABC"
  elif fault == "wrong_ancestry":
    case["readiness_state"]["objective_ppo_updates"]["physical_legacy"] += 1
  elif fault == "missing_v2":
    case["readiness_state"] = None
  elif fault == "new_bc":
    case["training_state"]["bc_optimizer_steps_since_load"] = 2000
  elif fault == "bool_state_id":
    optimizer["state"][False] = optimizer["state"].pop(0)
  elif fault == "extra_optimizer_field":
    optimizer["extra"] = 1
  with pytest.raises(ValueError):
    _proof(modules, case)


def test_iteration_label_is_recorded_without_inventing_ppo_count(modules):
  case = _case(modules)
  case["native_iteration"] = 2492
  value = _proof(modules, case)
  assert value["native_iteration"] == 2492
  assert value["actor_updates_completed"] == 2500


def test_optimizer_census_accepts_v1_input_without_a_v2_readiness_claim(modules):
  case = _case(modules, total=2000, since=34)
  value = modules["board_ground_native_proof"].validate_optimizer_counters(
    case["training_state"], case["optimizer_state"], case["common_step_counter"]
  )
  assert value["adam_steps_each"] == [40000] * 17
  assert value["common_step_counter"] == 64000
  assert "readiness_state" not in value
