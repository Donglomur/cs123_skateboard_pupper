"""Synthetic bookkeeping only: no actual bank loading, model, or physics."""

from __future__ import annotations

import copy
import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from skateboard.caster_mount import exploratory_inputs as inputs


def _hash(array: np.ndarray) -> str:
  return hashlib.sha256(
    str(array.dtype).encode() + str(array.shape).encode() + array.tobytes()
  ).hexdigest()


def _fixture() -> tuple[dict[str, Any], dict[str, np.ndarray]]:
  # Names/hashes represent selected declarations; these zero arrays deliberately
  # make no claim to be the selected artifact or a physically valid reset.
  sources = inputs._source_records()
  declarations = {}
  for name, source in sources.items():
    nominal = source["profile"] == "nominal"
    declarations[name] = {
      "origin": (
        "compiled_nominal_template"
        if nominal
        else "reconstructed_from_recorded_primaries_at_qpos0"
      ),
      "source_template_model_mjb_sha256": source["source_template_model_mjb_sha256"],
      "source_qpos0_float32": [0.0] * 32,
      "historical_meaninertia_recorded": nominal,
      "source_equality": {
        "eq_type": [2],
        "eq_obj1id": [17],
        "eq_obj2id": [14],
        "eq_objtype": [3],
        "eq_active0": [1],
        "eq_data": [[0.0, 0.5] + [0.0] * 8 + [1.0]],
        "eq_names": ["board/steer_r"],
        "joint_names": [["board/truck_r_yaw", "board/deck_roll"]],
        "eq_solref": [[0.015625, 1.0]],
        "eq_solimp": [[0.5, 0.75, 0.125, 0.5, 2.0]],
      },
      **({"meaninertia_float32": 0.45288631319999695} if nominal else {}),
    }
  meta = {
    "contract": inputs.BANK_CONTRACT,
    "control_hz": 52,
    "physics_hz": 520,
    "motor_lag": 8,
    "action_scale": 0.75,
    "kp": 5.5,
    "kd": 0.25,
    "source_policy_sha256": inputs.POLICY_SHA256,
    "motion_joint_pos_sha256": inputs.MOTION_JOINT_POS_SHA256,
    "joint_names": list(inputs.JOINT_NAMES),
    "model_fields": list(inputs.MODEL_SHAPES),
    "model_shapes": {key: list(shape) for key, shape in inputs.MODEL_SHAPES.items()},
    "sources": sources,
    "entries": inputs._entry_records(),
    "missing_state": list(inputs.MISSING_STATE),
    "missing_state_handling": inputs.MISSING_STATE_HANDLING,
    "layout": {"nq": 32},
    "restore_semantics": {
      "contract": "caster_recorded_model_restore_v1",
      "authoritative_model_fields": list(inputs.MODEL_SHAPES),
      "model_scope": {"neq": 1, "ntendon": 0, "nflex": 0},
      "sources": declarations,
    },
  }
  arrays: dict[str, np.ndarray] = {
    key: np.zeros((8, *shape), dtype=np.float32)
    for key, shape in {
      **inputs.STATE_SHAPES,
      **{f"model__{key}": shape for key, shape in inputs.MODEL_SHAPES.items()},
    }.items()
  }
  arrays["start_control_tick"] = np.array([0, 156] * 4, dtype=np.int64)
  meta["array_sha256"] = {key: _hash(array) for key, array in arrays.items()}
  return meta, arrays


def _rehash(meta: dict, arrays: dict, key: str) -> None:
  meta["array_sha256"][key] = _hash(arrays[key])


def test_receipt_preserves_failed_future_and_one_seed_scope_without_mutation():
  meta, arrays = _fixture()
  saved_meta = copy.deepcopy(meta)
  saved_arrays = {key: array.copy() for key, array in arrays.items()}
  receipt = inputs.validate_exploratory_metadata(meta, arrays)
  assert receipt["admission"] == "clean_recorded_prefix_future_failure_allowed"
  assert receipt["future_suffix_pass_required"] is False
  assert receipt["prepared_baseline_full_pass"] is False
  assert receipt["full_mount_qualified"] is False
  assert receipt["bank_file_verified"] is False
  assert receipt["prepared_capture_sources"] == 2
  assert receipt["prepared_domain_seeds"] == [43]
  assert receipt["independent_prepared_seed_count"] == 1
  assert receipt["nominal_domain_seeds"] == [44]
  assert receipt["prepared_historical_meaninertia_recorded"] is False
  assert receipt["original_first_failure_boundary_s"]["cpu_prepared_43"] == (
    17.326923076923077
  )
  assert receipt["original_first_failure_boundary_s"]["gpu_prepared_43"] == (
    14.807692307692308
  )
  assert receipt["nominal_training_start_control_ticks"] == [0]
  assert receipt["prepared_training_start_control_ticks"] == [156, 0]
  assert meta == saved_meta
  assert all(np.array_equal(array, saved_arrays[key]) for key, array in arrays.items())
  receipt["source_provenance_pins"]["cpu_prepared_43"]["profile"] = "nominal"
  receipt["source_entry_provenance"][0]["start_control_tick"] = 900
  assert meta == saved_meta


@pytest.mark.parametrize("num_envs", [4, 8, 512])
def test_all_four_contexts_have_rows(num_envs):
  assert inputs.validate_exploratory_num_envs(num_envs) is None


@pytest.mark.parametrize("num_envs", [True, False, 0, -4, 2, 6, 4.0, "4", None])
def test_reject_incomplete_or_ambiguous_context_assignment(num_envs):
  with pytest.raises(ValueError, match="num_envs"):
    inputs.validate_exploratory_num_envs(num_envs)


@pytest.mark.parametrize(
  ("key", "replacement"),
  [
    ("contract", "caster_partial_reverse_entry_v1"),
    ("control_hz", 50),
    ("physics_hz", 500),
    ("motor_lag", 0),
    ("action_scale", 1.0),
    ("source_policy_sha256", "f" * 64),
    ("motion_joint_pos_sha256", "f" * 64),
    ("missing_state", []),
  ],
)
def test_reject_incompatible_selected_contract(key, replacement):
  meta, arrays = _fixture()
  meta[key] = replacement
  with pytest.raises(ValueError, match=key):
    inputs.validate_exploratory_metadata(meta, arrays)


@pytest.mark.parametrize(
  ("key", "replacement"),
  [
    ("first_failure_boundary_s", None),
    ("source_trace_npz_sha256", "f" * 64),
    ("profile", "nominal"),
  ],
)
def test_reject_relabelled_or_unpinned_source(key, replacement):
  meta, arrays = _fixture()
  meta["sources"]["gpu_prepared_43"][key] = replacement
  with pytest.raises(ValueError, match="sources"):
    inputs.validate_exploratory_metadata(meta, arrays)


@pytest.mark.parametrize(
  ("key", "replacement"),
  [
    ("first_failure_boundary_s", None),
    ("source_boundary_s", 14.807692307692308),
    ("start_control_tick", 650),
    ("source_trace_index", 726),
    ("yaw_latch_boundary_s", 11.0),
    ("prefix_torque_saturated_fraction", 0.05),
  ],
)
def test_reject_retimed_or_cleaned_failure_provenance(key, replacement):
  meta, arrays = _fixture()
  meta["entries"][7][key] = replacement
  with pytest.raises(ValueError, match="entries"):
    inputs.validate_exploratory_metadata(meta, arrays)


def test_reject_missing_source_row():
  meta, arrays = _fixture()
  meta["entries"].pop()
  with pytest.raises(ValueError, match="entries"):
    inputs.validate_exploratory_metadata(meta, arrays)


def test_reject_payload_hash_change():
  meta, arrays = _fixture()
  arrays["qpos"][3, 0] = 1
  with pytest.raises(ValueError, match="array hash.*qpos"):
    inputs.validate_exploratory_metadata(meta, arrays)


@pytest.mark.parametrize("change", ["dtype", "shape", "nonfinite", "inventory"])
def test_reject_malformed_payload_even_with_updated_hash(change):
  meta, arrays = _fixture()
  if change == "inventory":
    arrays["unexpected"] = np.zeros(8, dtype=np.float32)
  elif change == "dtype":
    arrays["qpos"] = arrays["qpos"].astype(np.float64)
  elif change == "shape":
    arrays["qpos"] = arrays["qpos"][:, :-1]
  else:
    arrays["qpos"][0, 0] = np.nan
  _rehash(meta, arrays, "qpos")
  with pytest.raises(ValueError, match="inventory|shape/dtype"):
    inputs.validate_exploratory_metadata(meta, arrays)


@pytest.mark.parametrize(
  "key", ["model__body_mass", "encoder_bias", "reference_translation", "yaw_offset"]
)
def test_reject_same_capture_world_or_anchor_drift(key):
  meta, arrays = _fixture()
  arrays[key][5] += 0.125
  _rehash(meta, arrays, key)
  with pytest.raises(ValueError, match="physical world/anchor"):
    inputs.validate_exploratory_metadata(meta, arrays)


def test_reject_invented_clock_array_and_motor_queue():
  meta, arrays = _fixture()
  arrays["start_control_tick"][1] = 155
  _rehash(meta, arrays, "start_control_tick")
  with pytest.raises(ValueError, match="clocks"):
    inputs.validate_exploratory_metadata(meta, arrays)
  meta, arrays = _fixture()
  arrays["motor_history"][1, 8, 0] = 0.01
  _rehash(meta, arrays, "motor_history")
  with pytest.raises(ValueError, match="motor queue"):
    inputs.validate_exploratory_metadata(meta, arrays)


def test_reject_lost_restore_semantics_or_invented_prepared_statistic():
  meta, arrays = _fixture()
  del meta["restore_semantics"]
  with pytest.raises(ValueError):
    inputs.validate_exploratory_metadata(meta, arrays)
  meta, arrays = _fixture()
  declaration = meta["restore_semantics"]["sources"]["cpu_prepared_43"]
  declaration["historical_meaninertia_recorded"] = True
  declaration["meaninertia_float32"] = 0.5
  with pytest.raises(ValueError):
    inputs.validate_exploratory_metadata(meta, arrays)


def test_reject_changed_nominal_compiled_statistic():
  meta, arrays = _fixture()
  meta["restore_semantics"]["sources"]["cpu_nominal_44"]["meaninertia_float32"] = 0.5
  with pytest.raises(ValueError, match="compiled statistic"):
    inputs.validate_exploratory_metadata(meta, arrays)


def _mock_file(tmp_path: Path, monkeypatch):
  path = tmp_path / "synthetic_mock_reader_only.npz"
  np.savez(path, fixture=np.array([123]))
  monkeypatch.setattr(
    inputs, "BANK_SHA256", hashlib.sha256(path.read_bytes()).hexdigest()
  )
  meta, arrays = _fixture()
  calls = []

  def reader(received, *, require_strict_restore):
    calls.append((received, require_strict_restore))
    return meta, arrays

  monkeypatch.setitem(
    sys.modules,
    "skateboard.caster_mount.robust_entry",
    SimpleNamespace(read_robust_bank=reader),
  )
  return path, meta, arrays, calls


def test_selected_mock_loader_requires_strict_read_and_returns_same_objects(
  tmp_path, monkeypatch
):
  path, meta, arrays, calls = _mock_file(tmp_path, monkeypatch)
  returned_meta, returned_arrays, receipt = inputs.read_exploratory_bank(path)
  assert calls == [(path, True)]
  assert returned_meta is meta
  assert returned_arrays is arrays
  assert receipt["bank_file_verified"] is True
  assert receipt["bank_path"] == str(path.resolve())


def test_unselected_file_rejected_before_reader(tmp_path, monkeypatch):
  path, _, _, calls = _mock_file(tmp_path, monkeypatch)
  path.write_bytes(b"not the selected content")
  with pytest.raises(ValueError, match="explicitly selected"):
    inputs.read_exploratory_bank(path)
  assert calls == []


def test_file_change_during_reader_rejected(tmp_path, monkeypatch):
  path, meta, arrays, _ = _mock_file(tmp_path, monkeypatch)

  def reader(received, *, require_strict_restore):
    assert received == path and require_strict_restore is True
    path.write_bytes(b"changed during strict read")
    return meta, arrays

  monkeypatch.setitem(
    sys.modules,
    "skateboard.caster_mount.robust_entry",
    SimpleNamespace(read_robust_bank=reader),
  )
  with pytest.raises(ValueError, match="changed while reading"):
    inputs.read_exploratory_bank(path)


def test_production_selection_has_no_caller_supplied_hash_override():
  assert inputs.BANK_SHA256 == (
    "db755f47329c5b9a270b28a5a9b55aa041c76da484e48d543da05557089e3399"
  )
  with pytest.raises(TypeError):
    cast(Any, inputs.read_exploratory_bank)("unused", expected_sha256="f" * 64)
