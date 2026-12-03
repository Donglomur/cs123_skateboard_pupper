"""Synthetic-array contract checks only; no physical state is generated."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pytest
from skateboard.caster_mount.robust_partial_bank import (
  ADMISSION_POLICY,
  CONTRACT,
  JOINT_NAMES,
  MODEL_FIELDS,
  MOUNT_SHA,
  NOMINAL_KIND,
  PRE_ACTOR_KIND,
  STATE_ORIGIN,
  STATE_SHAPES,
  TERMINAL_KIND,
  array_sha256,
  assemble_partial_bank,
  group_prepared_captures,
  read_partial_bank,
  validate_partial_bank,
  write_partial_bank,
)


def fixture_bank():
  arrays: dict[str, np.ndarray] = {
    key: np.zeros(
      (3, *shape), dtype=np.int64 if key == "start_control_tick" else np.float32
    )
    for key, shape in STATE_SHAPES.items()
  }
  arrays.update(
    {f"model__{key}": np.ones((3, 1), dtype=np.float32) for key in MODEL_FIELDS}
  )
  arrays["qpos"][:, 3] = arrays["qpos"][:, 22] = 1
  arrays["mocap_quat"][:, :, 0] = 1
  arrays["stat_meaninertia"][:] = 0.5
  arrays["start_control_tick"][:] = [0, 780, 650]
  # Varied historical writes/actions are valid. Only the latest write matches
  # current target; this fixture deliberately defeats the old constant rule.
  arrays["motor_history"][:, :8] = np.arange(8, dtype=np.float32)[None, :, None] / 100
  arrays["action_history"][:, 1:] = np.float32(0.1)
  anchor = {
    key: array_sha256(arrays[key][0]) for key in ("reference_translation", "yaw_offset")
  }
  sources: dict[str, Any] = {
    "nominal": {
      "profile": "nominal",
      "curriculum_profile": "nominal",
      "seed": 44,
      "source_template_model_mjb_sha256": "a" * 64,
      "source_report_sha256": "b" * 64,
      "source_trace_npz_sha256": "c" * 64,
      "source_model_fields_npz_sha256": "8" * 64,
      "source_policy_sha256": MOUNT_SHA,
      "first_failure_boundary_s": None,
      "source_full_sequence_pass": True,
      "available_start_control_ticks": [0],
      "original_anchor_array_sha256": anchor.copy(),
    },
    "prepared": {
      "profile": "prepared",
      "curriculum_profile": "prepared",
      "seed": 43,
      "source_template_model_mjb_sha256": "d" * 64,
      "source_full_sequence_pass": False,
      "available_start_control_ticks": [780, 650],
      "source_state_origin": STATE_ORIGIN,
      "original_anchor_array_sha256": anchor.copy(),
      "captured_reports": {
        "780": {
          "capture_report_sha256": "e" * 64,
          "capture_state_sha256": "f" * 64,
          "meaninertia_float32": 0.5,
          "kind": TERMINAL_KIND,
        },
        "650": {
          "capture_report_sha256": "1" * 64,
          "capture_state_sha256": "2" * 64,
          "meaninertia_float32": 0.5,
          "kind": PRE_ACTOR_KIND,
        },
      },
    },
  }
  entries = []
  for i, tick in enumerate((0, 780, 650)):
    name = "nominal" if i == 0 else "prepared"
    source = sources[name]
    entry = {
      "source_name": name,
      "profile": source["profile"],
      "curriculum_profile": source["profile"],
      "seed": source["seed"],
      "start_control_tick": tick,
      "start_elapsed_s": tick / 52,
      "next_reference_frame": tick * 50 // 52,
      "kind": NOMINAL_KIND if i == 0 else source["captured_reports"][str(tick)]["kind"],
      "qualification": False,
      "original_anchor_array_sha256": anchor.copy(),
      "capture_state_array_sha256": {
        key: array_sha256(value[i]) for key, value in arrays.items()
      },
    }
    if i:
      capture = source["captured_reports"][str(tick)]
      entry.update(
        source_state_origin=STATE_ORIGIN,
        source_full_sequence_pass=False,
        accepted_for_training=True,
        initial_physical_validity=True,
        suffix_pass=True,
        validation_scope="preceding_terminal_hold"
        if tick == 780
        else "forward_suffix_from_captured_start",
        continuation_from_saved_reset_tested=tick == 650,
        source_capture_report_sha256=capture["capture_report_sha256"],
        source_capture_state_sha256=capture["capture_state_sha256"],
      )
    entries.append(entry)
  declarations = {}
  for name, source in sources.items():
    declarations[name] = {
      "origin": "compiled_nominal_template"
      if name == "nominal"
      else "recorded_validated_partial_capture_reports",
      "source_template_model_mjb_sha256": source["source_template_model_mjb_sha256"],
      "source_qpos0_float32": arrays["qpos"][0].tolist(),
      "source_equality": {
        "eq_type": [2],
        "eq_obj1id": [3],
        "eq_obj2id": [4],
        "eq_objtype": [3],
        "eq_active0": [1],
        "eq_names": ["board/steer_r"],
        "joint_names": [["board/truck_r_yaw", "board/deck_roll"]],
        "eq_data": [[0.0, 0.5, 0.0, 0.0, 0.0] + [0.0] * 6],
        "eq_solref": [[0.015625, 1.0]],
        "eq_solimp": [[0.5, 0.75, 0.125, 0.5, 2.0]],
      },
      "historical_meaninertia_recorded": True,
      "meaninertia_float32": 0.5,
    }
    if name == "prepared":
      declarations[name]["captured_reports"] = copy.deepcopy(source["captured_reports"])
  meta = {
    "contract": CONTRACT,
    "admission_policy": ADMISSION_POLICY,
    "full_start_qualification": False,
    "actor_inputs": 69,
    "actor_board_inputs": False,
    "source_policy_sha256": MOUNT_SHA,
    "joint_names": list(JOINT_NAMES),
    "model_fields": list(MODEL_FIELDS),
    "model_shapes": {key: [1] for key in MODEL_FIELDS},
    "layout": {"nq": 32},
    "control_hz": 52,
    "physics_hz": 520,
    "motor_lag": 8,
    "action_scale": 0.75,
    "kp": 5.5,
    "kd": 0.25,
    "motion_joint_pos_sha256": "9" * 64,
    "missing_state": ["solver_warmstart", "RNG", "noisy_IMU_history"],
    "missing_state_handling": "Fresh solver and sensor history; no bitwise continuation claim",
    "default_joint_pos": [0.0] * 12,
    "joint_lower_limits": [-1.0] * 12,
    "joint_upper_limits": [1.0] * 12,
    "sources": sources,
    "entries": entries,
    "prepared_start_control_ticks": [780, 650],
    "prepared_start_levels_s": [15.0, 12.5],
    "array_sha256": {key: array_sha256(value) for key, value in arrays.items()},
    "restore_semantics": {
      "contract": "caster_recorded_model_restore_v1",
      "authoritative_model_fields": list(MODEL_FIELDS),
      "model_scope": {"neq": 1, "ntendon": 0, "nflex": 0},
      "sources": declarations,
    },
  }
  return meta, arrays


def rehash(meta, arrays):
  meta["array_sha256"] = {key: array_sha256(value) for key, value in arrays.items()}
  for i, entry in enumerate(meta["entries"]):
    entry["capture_state_array_sha256"] = {
      key: array_sha256(value[i]) for key, value in arrays.items()
    }


def test_accepts_actual_nonconstant_history_without_mutation():
  meta, arrays = fixture_bank()
  before = copy.deepcopy(meta)
  validate_partial_bank(meta, arrays)
  assert meta == before
  assert not np.all(arrays["motor_history"][2] == arrays["motor_history"][2, -1])


def test_exclusive_roundtrip_and_assembly(tmp_path):
  meta, arrays = fixture_bank()
  records = [
    (entry, {key: value[i] for key, value in arrays.items()})
    for i, entry in enumerate(meta["entries"])
  ]
  assembled, values = assemble_partial_bank(
    meta, meta["sources"], meta["restore_semantics"]["sources"], records
  )
  path = tmp_path / "synthetic.npz"
  receipt = write_partial_bank(path, assembled, values)
  recovered, actual = read_partial_bank(path)
  assert recovered == meta
  assert receipt["full_start_qualification"] is False
  assert all(np.array_equal(actual[key], arrays[key]) for key in arrays)
  with pytest.raises(FileExistsError):
    write_partial_bank(path, assembled, values)


@pytest.mark.parametrize(
  "key,value",
  [
    ("contract", "caster_robust_entry_v2"),
    ("full_start_qualification", True),
    ("actor_board_inputs", True),
    ("actor_inputs", 70),
    ("motor_lag", 0),
    ("admission_policy", "exploratory_valid_reset"),
  ],
)
def test_rejects_changed_admission_or_deployment(key, value):
  meta, arrays = fixture_bank()
  meta[key] = value
  with pytest.raises(ValueError):
    validate_partial_bank(meta, arrays)


@pytest.mark.parametrize("seed", [True, -1, 101, 116, 301, 308])
def test_training_seed_boundary(seed):
  meta, arrays = fixture_bank()
  meta["sources"]["prepared"]["seed"] = seed
  for entry in meta["entries"][1:]:
    entry["seed"] = seed
  with pytest.raises(ValueError, match="development seeds"):
    validate_partial_bank(meta, arrays)


@pytest.mark.parametrize(
  "field", ["accepted_for_training", "initial_physical_validity", "suffix_pass"]
)
def test_failed_suffix_capture_is_not_admitted(field):
  meta, arrays = fixture_bank()
  meta["entries"][2][field] = False
  with pytest.raises(ValueError, match="validated capture"):
    validate_partial_bank(meta, arrays)


@pytest.mark.parametrize(
  "key", ["motor_history", "qpos", "stat_meaninertia", "model__body_mass"]
)
def test_hash_corruption_fails(key):
  meta, arrays = fixture_bank()
  arrays[key].flat[0] += 0.01
  with pytest.raises(ValueError, match="content mismatch"):
    validate_partial_bank(meta, arrays)


@pytest.mark.parametrize("kind", ["tail", TERMINAL_KIND])
def test_phase650_cannot_be_terminal_endpoint(kind):
  meta, arrays = fixture_bank()
  meta["entries"][2]["kind"] = kind
  with pytest.raises(ValueError):
    validate_partial_bank(meta, arrays)


def test_terminal_endpoint_cannot_claim_independent_forward_replay():
  meta, arrays = fixture_bank()
  meta["entries"][1]["validation_scope"] = "forward_suffix_from_captured_start"
  meta["entries"][1]["continuation_from_saved_reset_tested"] = True
  with pytest.raises(ValueError, match="validated capture"):
    validate_partial_bank(meta, arrays)


def test_latest_write_must_match_target_but_old_writes_need_not():
  meta, arrays = fixture_bank()
  arrays["motor_history"][2, -1, 0] = 0.01
  rehash(meta, arrays)
  with pytest.raises(ValueError, match="Latest physical"):
    validate_partial_bank(meta, arrays)


def test_world_model_and_anchor_cannot_change_between_phases():
  for key in (
    "model__body_mass",
    "reference_translation",
    "encoder_bias",
    "stat_meaninertia",
  ):
    meta, arrays = fixture_bank()
    arrays[key][2] += 0.125
    rehash(meta, arrays)
    with pytest.raises(ValueError):
      validate_partial_bank(meta, arrays)


def test_source_availability_and_global_levels_are_exact():
  meta, arrays = fixture_bank()
  meta["prepared_start_control_ticks"] = [780, 650, 624]
  meta["prepared_start_levels_s"] = [15.0, 12.5, 12.0]
  with pytest.raises(ValueError, match="intersection"):
    validate_partial_bank(meta, arrays)


def test_row_digest_cannot_be_recomputed_only_at_bank_level():
  meta, arrays = fixture_bank()
  arrays["action_history"][2, 1, 0] = 0.25
  meta["array_sha256"]["action_history"] = array_sha256(arrays["action_history"])
  with pytest.raises(ValueError, match="array identity"):
    validate_partial_bank(meta, arrays)


def test_omitted_source_is_not_silently_removed():
  meta, arrays = fixture_bank()
  meta["sources"]["unused"] = copy.deepcopy(meta["sources"]["prepared"])
  with pytest.raises(ValueError, match="row inventory"):
    validate_partial_bank(meta, arrays)


@pytest.mark.parametrize(
  "key,value",
  [
    ("source_policy_sha256", "0" * 64),
    ("first_failure_boundary_s", 4.0),
    ("source_model_fields_npz_sha256", None),
  ],
)
def test_nominal_cannot_claim_contradictory_success_provenance(key, value):
  meta, arrays = fixture_bank()
  meta["sources"]["nominal"][key] = value
  with pytest.raises(ValueError, match="actual successful"):
    validate_partial_bank(meta, arrays)


def grouped_fixture():
  meta, arrays = fixture_bank()
  original = copy.deepcopy(meta["restore_semantics"]["sources"]["prepared"])
  original.update(
    origin="reconstructed_from_recorded_primaries_at_qpos0",
    historical_meaninertia_recorded=False,
  )
  original.pop("meaninertia_float32")
  original.pop("captured_reports")
  destination = {"profile": "prepared", "seed": 43, "source_report_sha256": "7" * 64}
  captures = []
  for i in (1, 2):
    captures.append(
      (
        meta["entries"][i],
        {key: value[i] for key, value in arrays.items()},
        {
          "destination_source": destination.copy(),
          "source_template_model_mjb_sha256": "d" * 64,
          "source_policy_sha256": MOUNT_SHA,
          "meaninertia_float32": 0.5,
        },
      )
    )
  return meta, arrays, original, captures


def test_grouping_and_assembly_preserve_new_capture_origins():
  meta, arrays, original, captures = grouped_fixture()
  source, declaration, prepared_rows = group_prepared_captures(
    "prepared", captures, original
  )
  rows = [
    (meta["entries"][0], {key: value[0] for key, value in arrays.items()}),
    *prepared_rows,
  ]
  result, values = assemble_partial_bank(
    meta,
    {"nominal": meta["sources"]["nominal"], "prepared": source},
    {
      "nominal": meta["restore_semantics"]["sources"]["nominal"],
      "prepared": declaration,
    },
    rows,
  )
  assert result["prepared_start_control_ticks"] == [780, 650]
  assert result["entries"][1]["kind"] == TERMINAL_KIND
  assert result["entries"][2]["kind"] == PRE_ACTOR_KIND
  assert all(np.array_equal(values[key], arrays[key]) for key in arrays)
  assert original["historical_meaninertia_recorded"] is False


def test_grouping_rejects_different_world_or_differing_stat():
  for mismatch in ("source_report_sha256", "meaninertia_float32"):
    _, _, original, captures = grouped_fixture()
    if mismatch == "source_report_sha256":
      captures[1][2]["destination_source"][mismatch] = "6" * 64
    else:
      captures[1][2][mismatch] = 0.75
    with pytest.raises(ValueError):
      group_prepared_captures("prepared", captures, original)
