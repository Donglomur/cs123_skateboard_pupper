"""Constructed provenance records only; no arrays, models or physics."""

from __future__ import annotations

import copy
import json
import struct
from typing import Any

import pytest
from skateboard.caster_mount.robust_restore_metadata import (
  CONSTRUCTED_GOAL_ORIGIN,
  CONSTRUCTED_GOAL_STATE_ORIGIN,
  CONTRACT,
  NOMINAL_ORIGIN,
  PARTIAL_CAPTURE_ORIGIN,
  PARTIAL_CAPTURE_STATE_ORIGIN,
  RECONSTRUCTED_ORIGIN,
  source_meaninertia,
  validate_restore_metadata,
)

MODEL_FIELDS = (
  "actuator_acc0",
  "actuator_biasprm",
  "actuator_gainprm",
  "body_inertia",
  "body_invweight0",
  "body_ipos",
  "body_iquat",
  "body_mass",
  "body_subtreemass",
  "dof_damping",
  "dof_frictionloss",
  "dof_invweight0",
  "geom_friction",
  "geom_pos",
  "jnt_stiffness",
  "tendon_invweight0",
  "tendon_length0",
)


def metadata() -> dict[str, Any]:
  # These synthetic values test declarations; they are not physical start states.
  sources: dict[str, dict[str, Any]] = {
    "nominal": {
      "profile": "nominal",
      "curriculum_profile": "nominal",
      "source_template_model_mjb_sha256": "a" * 64,
    },
    "prepared": {
      "profile": "prepared",
      "curriculum_profile": "prepared",
      "source_template_model_mjb_sha256": "b" * 64,
    },
    "contracted": {
      "profile": "prepared_contracted",
      "curriculum_profile": "prepared",
      "base_profile": "prepared",
      "contraction_alpha": 0.25,
      "source_template_model_mjb_sha256": "c" * 64,
      "prepared_contraction": {
        "contract": "caster_prepared_contraction_v1",
        "alpha": 0.25,
      },
    },
  }
  declarations: dict[str, dict[str, Any]] = {}
  for name, source in sources.items():
    nominal = name == "nominal"
    declarations[name] = {
      "origin": NOMINAL_ORIGIN if nominal else RECONSTRUCTED_ORIGIN,
      "source_template_model_mjb_sha256": source["source_template_model_mjb_sha256"],
      "historical_meaninertia_recorded": nominal,
      "source_qpos0_float32": [0.0, -0.5, 0.25, 1.0] + [0.0] * 28,
      "source_equality": {
        "eq_type": [2],
        "eq_obj1id": [3],
        "eq_obj2id": [4],
        "eq_objtype": [3],
        "eq_active0": [1],
        "eq_data": [[0.0, 0.5, 0.0, 0.0, 0.0, -0.25] + [0.0] * 5],
        "eq_names": ["skateboard/steer_r"],
        "joint_names": [["skateboard/truck_r_yaw", "skateboard/deck_roll"]],
        "eq_solref": [[0.015625, 1.0]],
        "eq_solimp": [[0.5, 0.75, 0.125, 0.5, 2.0]],
      },
      **({"meaninertia_float32": 0.5} if nominal else {}),
    }
  return {
    "contract": "caster_robust_entry_v2",
    "model_fields": list(MODEL_FIELDS),
    "layout": {"nq": 32},
    "sources": sources,
    "entries": [
      {
        "source_name": name,
        **{
          key: value
          for key, value in source.items()
          if key
          in ("profile", "curriculum_profile", "base_profile", "contraction_alpha")
        },
      }
      for name, source in sources.items()
    ],
    "restore_semantics": {
      "contract": CONTRACT,
      "authoritative_model_fields": list(MODEL_FIELDS),
      "model_scope": {"neq": 1, "ntendon": 0, "nflex": 0},
      "sources": declarations,
    },
  }


@pytest.mark.parametrize("strict", [False, True])
def test_present_semantics_select_strict_and_preserve_profiles_and_provenance(strict):
  meta = metadata()
  before = copy.deepcopy(meta)
  receipt = validate_restore_metadata(meta, MODEL_FIELDS, strict=strict)
  assert receipt["contract"] == CONTRACT
  assert receipt["strict_recorded_restore"] is True
  assert receipt["mode"] == "strict_recorded"
  assert receipt["historical_exactness_claim"] is False
  assert receipt["sources"]["nominal"]["meaninertia_float32"] == 0.5
  assert receipt["sources"]["nominal"]["historical_meaninertia_recorded"] is True
  for name in ("prepared", "contracted"):
    assert receipt["sources"][name]["origin"] == RECONSTRUCTED_ORIGIN
    assert receipt["sources"][name]["meaninertia_float32"] is None
    assert receipt["sources"][name]["historical_meaninertia_recorded"] is False
  assert receipt["sources"]["contracted"]["profile"] == "prepared_contracted"
  assert receipt["sources"]["contracted"]["contraction_alpha"] == 0.25
  assert json.loads(json.dumps(receipt, allow_nan=False)) == receipt
  assert meta == before
  receipt["sources"]["nominal"]["source_qpos0_float32"][0] = 9.0
  assert meta == before
  assert source_meaninertia(meta) == {
    "nominal": 0.5,
    "prepared": None,
    "contracted": None,
  }


@pytest.mark.parametrize(
  "contract", ["caster_robust_entry_v1", "caster_robust_entry_v2"]
)
def test_legacy_missing_semantics_remains_readable_without_new_provenance_checks(
  contract,
):
  meta = {"contract": contract, "sources": "legacy content not revalidated here"}
  receipt = validate_restore_metadata(meta, MODEL_FIELDS, strict=False)
  assert receipt["strict_recorded_restore"] is False
  assert receipt["mode"] == "legacy_unverified"
  assert receipt["model_field_restore"] == "copy_before_global_set_const"
  assert receipt["solver_meaninertia_restore"] == "recomputed_by_global_set_const"
  assert receipt["historical_exactness_claim"] is False
  assert receipt["sources"] == {}
  with pytest.raises(ValueError, match="requires restore_semantics"):
    validate_restore_metadata(meta, MODEL_FIELDS, strict=True)
  with pytest.raises(ValueError, match="requires restore_semantics"):
    source_meaninertia(meta)


@pytest.mark.parametrize("semantics", [None, [], {}, {"contract": "unknown"}])
def test_present_invalid_semantics_never_falls_back_to_legacy(semantics):
  meta = metadata()
  meta["restore_semantics"] = semantics
  with pytest.raises(ValueError, match="restore_semantics"):
    validate_restore_metadata(meta, MODEL_FIELDS, strict=False)


@pytest.mark.parametrize("strict", [0, 1, "False", None])
def test_strict_switch_requires_real_boolean(strict):
  with pytest.raises(ValueError, match="strict must be"):
    validate_restore_metadata(metadata(), MODEL_FIELDS, strict=strict)


@pytest.mark.parametrize(
  "fields", [MODEL_FIELDS[:-1], (*MODEL_FIELDS[:-1], MODEL_FIELDS[0]), "x" * 17]
)
def test_incomplete_or_duplicate_expected_field_inventory_is_rejected(fields):
  with pytest.raises(ValueError, match="17 distinct"):
    validate_restore_metadata(metadata(), fields, strict=True)


@pytest.mark.parametrize("location", ["bank", "semantics"])
def test_authoritative_field_order_must_match_supplied_inventory(location):
  meta = metadata()
  if location == "bank":
    meta["model_fields"].reverse()
  else:
    meta["restore_semantics"]["authoritative_model_fields"].reverse()
  with pytest.raises(ValueError, match="Authoritative model fields"):
    validate_restore_metadata(meta, MODEL_FIELDS, strict=True)


@pytest.mark.parametrize(
  "scope",
  [
    {"neq": False, "ntendon": 0, "nflex": 0},
    {"neq": 1, "ntendon": 1, "nflex": 0},
    {"neq": 1, "ntendon": 0, "nflex": 0.0},
    {"neq": 1, "ntendon": 0},
    {"neq": 1, "ntendon": 0, "nflex": 0, "extra": 0},
    {"neq": 0, "ntendon": 0, "nflex": 0},
    {"neq": 2, "ntendon": 0, "nflex": 0},
  ],
)
def test_model_scope_must_declare_one_caster_equality_and_no_tendon_flex(scope):
  meta = metadata()
  meta["restore_semantics"]["model_scope"] = scope
  with pytest.raises(ValueError, match="neq/ntendon/nflex"):
    validate_restore_metadata(meta, MODEL_FIELDS, strict=True)


@pytest.mark.parametrize(
  "change",
  ["missing_declaration", "extra_declaration", "missing_entry", "unknown_entry"],
)
def test_source_inventories_match_bank_and_all_entries(change):
  meta = metadata()
  declarations = meta["restore_semantics"]["sources"]
  if change == "missing_declaration":
    declarations.pop("prepared")
  elif change == "extra_declaration":
    declarations["extra"] = copy.deepcopy(declarations["nominal"])
  elif change == "missing_entry":
    meta["entries"].pop()
  else:
    meta["entries"][0]["source_name"] = "unknown"
  with pytest.raises(ValueError, match="source|Source"):
    validate_restore_metadata(meta, MODEL_FIELDS, strict=True)


@pytest.mark.parametrize(
  "field,value",
  [
    ("profile", "prepared"),
    ("curriculum_profile", "nominal"),
    ("base_profile", "nominal"),
    ("contraction_alpha", 0.125),
  ],
)
def test_entry_cannot_relabel_or_change_source_distribution(field, value):
  meta = metadata()
  meta["entries"][2][field] = value
  with pytest.raises(ValueError, match="source|Source"):
    validate_restore_metadata(meta, MODEL_FIELDS, strict=True)


@pytest.mark.parametrize("profile", ["unknown", None, True])
def test_unsupported_source_profiles_are_rejected(profile):
  meta = metadata()
  meta["sources"]["nominal"]["profile"] = profile
  with pytest.raises(ValueError, match="unsupported source profile"):
    validate_restore_metadata(meta, MODEL_FIELDS, strict=True)


@pytest.mark.parametrize("bad_hash", ["z" * 64, "A" * 64, "a" * 63, "", None])
def test_source_template_hash_must_be_valid_and_match(bad_hash):
  meta = metadata()
  meta["sources"]["nominal"]["source_template_model_mjb_sha256"] = bad_hash
  meta["restore_semantics"]["sources"]["nominal"][
    "source_template_model_mjb_sha256"
  ] = bad_hash
  with pytest.raises(ValueError, match="template SHA256"):
    validate_restore_metadata(meta, MODEL_FIELDS, strict=True)
  meta = metadata()
  meta["restore_semantics"]["sources"]["nominal"][
    "source_template_model_mjb_sha256"
  ] = "d" * 64
  with pytest.raises(ValueError, match="template SHA256"):
    validate_restore_metadata(meta, MODEL_FIELDS, strict=True)


@pytest.mark.parametrize(
  "name,field,value",
  [
    ("nominal", "origin", RECONSTRUCTED_ORIGIN),
    ("prepared", "origin", NOMINAL_ORIGIN),
    ("nominal", "historical_meaninertia_recorded", False),
    ("nominal", "historical_meaninertia_recorded", 1),
    ("prepared", "historical_meaninertia_recorded", True),
    ("prepared", "historical_meaninertia_recorded", 0),
  ],
)
def test_origin_and_historical_flags_cannot_misrepresent_source(name, field, value):
  meta = metadata()
  meta["restore_semantics"]["sources"][name][field] = value
  with pytest.raises(ValueError, match="origin of its solver statistic"):
    validate_restore_metadata(meta, MODEL_FIELDS, strict=True)


@pytest.mark.parametrize("name", ["prepared", "contracted"])
@pytest.mark.parametrize("value", [None, 0.5])
def test_reconstructed_sources_cannot_claim_a_recorded_mean_even_null(name, value):
  meta = metadata()
  meta["restore_semantics"]["sources"][name]["meaninertia_float32"] = value
  with pytest.raises(ValueError, match="missing/extra restoration"):
    validate_restore_metadata(meta, MODEL_FIELDS, strict=True)


@pytest.mark.parametrize(
  "value",
  [
    0.5,
    1,
    2**100,
    struct.unpack("!f", bytes.fromhex("00000001"))[0],
    struct.unpack("!f", bytes.fromhex("7f7fffff"))[0],
  ],
)
def test_nominal_stat_accepts_exact_positive_float32_including_extremes(value):
  meta = metadata()
  meta["restore_semantics"]["sources"]["nominal"]["meaninertia_float32"] = value
  receipt = validate_restore_metadata(meta, MODEL_FIELDS, strict=True)
  assert receipt["sources"]["nominal"]["meaninertia_float32"] == value


@pytest.mark.parametrize(
  "value",
  [
    True,
    "0.5",
    None,
    0,
    -0.0,
    -0.5,
    float("nan"),
    float("inf"),
    0.1,
    1e-50,
    1e39,
    2**100 + 1,
    10**1000,
  ],
)
def test_nominal_stat_rejects_nonfinite_nonpositive_or_rounded_float32(value):
  meta = metadata()
  meta["restore_semantics"]["sources"]["nominal"]["meaninertia_float32"] = value
  with pytest.raises(ValueError, match="meaninertia_float32"):
    validate_restore_metadata(meta, MODEL_FIELDS, strict=True)


@pytest.mark.parametrize("value", [True, float("nan"), float("inf"), 0.1, 1e39])
def test_source_qpos0_requires_finite_exact_float32(value):
  meta = metadata()
  meta["restore_semantics"]["sources"]["prepared"]["source_qpos0_float32"][0] = value
  with pytest.raises(ValueError, match="qpos0"):
    validate_restore_metadata(meta, MODEL_FIELDS, strict=True)


@pytest.mark.parametrize(
  "change", ["missing_qpos0", "short_qpos0", "missing_layout", "invalid_nq"]
)
def test_source_qpos0_requires_declared_layout_and_full_inventory(change):
  meta = metadata()
  source = meta["restore_semantics"]["sources"]["prepared"]
  if change == "missing_qpos0":
    del source["source_qpos0_float32"]
  elif change == "short_qpos0":
    source["source_qpos0_float32"].pop()
  elif change == "missing_layout":
    del meta["layout"]
  else:
    meta["layout"]["nq"] = True
  with pytest.raises(ValueError):
    validate_restore_metadata(meta, MODEL_FIELDS, strict=True)


def joint_equality_metadata():
  return metadata()


def test_joint_polynomial_equality_is_pinned_and_preserved_without_reconstruction():
  meta = joint_equality_metadata()
  before = copy.deepcopy(meta)
  receipt = validate_restore_metadata(meta, MODEL_FIELDS, strict=True)
  assert receipt["model_scope"]["neq"] == 1
  for name in meta["sources"]:
    assert (
      receipt["sources"][name]["source_equality"]
      == meta["restore_semantics"]["sources"][name]["source_equality"]
    )
  receipt["sources"]["nominal"]["source_equality"]["eq_data"][0][0] = 0.25
  assert meta == before


@pytest.mark.parametrize("kind", [0, 1, 3, 4, -1])
def test_only_joint_equalities_are_supported(kind):
  meta = joint_equality_metadata()
  meta["restore_semantics"]["sources"]["prepared"]["source_equality"]["eq_type"] = [
    kind
  ]
  with pytest.raises(ValueError, match="mjEQ_JOINT"):
    validate_restore_metadata(meta, MODEL_FIELDS, strict=True)


@pytest.mark.parametrize(
  "field,value",
  [
    ("eq_type", [2.0]),
    ("eq_obj1id", [True]),
    ("eq_obj2id", []),
    ("eq_objtype", ["3"]),
    ("eq_objtype", [1]),
    ("eq_active0", [True]),
    ("eq_active0", [2]),
    ("eq_active0", [0]),
    ("eq_obj1id", [-1]),
    ("eq_obj2id", [-2]),
    ("eq_obj1id", [0]),
    ("eq_obj2id", [3]),
    ("eq_data", [[0.0] * 10]),
    ("eq_data", [[0.1] * 11]),
    ("eq_data", [[float("nan")] * 11]),
    ("eq_names", []),
    ("eq_names", [""]),
    ("eq_names", [True]),
    ("eq_names", ["skateboard/steer_l"]),
    ("joint_names", [["skateboard/deck_roll", "skateboard/truck_r_yaw"]]),
    ("joint_names", [["skateboard/truck_r_yaw", "skateboard/other_joint"]]),
    ("joint_names", [[True, "skateboard/deck_roll"]]),
    ("joint_names", [["skateboard/truck_r_yaw"]]),
    ("eq_solref", [[0.5]]),
    ("eq_solref", [[0.1, 1.0]]),
    ("eq_solref", [[float("inf"), 1.0]]),
    ("eq_solimp", [[0.0] * 4]),
    ("eq_solimp", [[0.0, 0.0, 0.0, 0.0, float("nan")]]),
  ],
)
def test_equality_arrays_require_pinned_types_lengths_and_float32(field, value):
  meta = joint_equality_metadata()
  meta["restore_semantics"]["sources"]["nominal"]["source_equality"][field] = value
  with pytest.raises(ValueError, match="eq_|equality"):
    validate_restore_metadata(meta, MODEL_FIELDS, strict=True)


def test_zero_equality_bank_is_legacy_only_and_strict_cannot_fall_back():
  meta = metadata()
  meta["restore_semantics"]["model_scope"]["neq"] = 0
  for declaration in meta["restore_semantics"]["sources"].values():
    declaration["source_equality"] = {key: [] for key in declaration["source_equality"]}
  with pytest.raises(ValueError, match="exactly"):
    validate_restore_metadata(meta, MODEL_FIELDS, strict=True)
  with pytest.raises(ValueError, match="exactly"):
    validate_restore_metadata(meta, MODEL_FIELDS, strict=False)
  del meta["restore_semantics"]
  assert (
    validate_restore_metadata(meta, MODEL_FIELDS, strict=False)["mode"]
    == "legacy_unverified"
  )


@pytest.mark.parametrize(
  "field", ["eq_solref", "eq_solimp", "joint_names", "eq_objtype"]
)
def test_precise_steering_inventory_is_mandatory(field):
  meta = metadata()
  del meta["restore_semantics"]["sources"]["prepared"]["source_equality"][field]
  with pytest.raises(ValueError, match="complete pinned source_equality inventory"):
    validate_restore_metadata(meta, MODEL_FIELDS, strict=True)


@pytest.mark.parametrize(
  "polynomial",
  [
    [0.25, 0.5, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, -0.5, 0.0, 0.0, 0.0],
    [0.0, 0.5, 0.25, 0.0, 0.0],
    [0.0, 0.5, 0.0, 0.25, 0.0],
    [0.0, 0.5, 0.0, 0.0, 0.25],
  ],
)
def test_changed_steering_polynomial_is_rejected(polynomial):
  meta = metadata()
  meta["restore_semantics"]["sources"]["prepared"]["source_equality"]["eq_data"][0][
    :5
  ] = polynomial
  with pytest.raises(ValueError, match="supported linear steering law"):
    validate_restore_metadata(meta, MODEL_FIELDS, strict=True)


def constructed_goal_metadata(name="prepared"):
  meta = metadata()
  meta["sources"][name].update(
    source_state_origin=CONSTRUCTED_GOAL_STATE_ORIGIN,
    source_goal_report_sha256="d" * 64,
  )
  meta["restore_semantics"]["sources"][name].update(
    origin=CONSTRUCTED_GOAL_ORIGIN,
    source_goal_report_sha256="d" * 64,
    meaninertia_float32=0.75,
    historical_meaninertia_recorded=True,
  )
  for entry in meta["entries"]:
    if entry["source_name"] == name:
      entry["source_state_origin"] = CONSTRUCTED_GOAL_STATE_ORIGIN
  return meta


@pytest.mark.parametrize("name", ["nominal", "prepared", "contracted"])
def test_constructed_goal_report_stat_is_recorded_for_every_profile(name):
  meta = constructed_goal_metadata(name)
  before = copy.deepcopy(meta)
  receipt = validate_restore_metadata(meta, MODEL_FIELDS, strict=True)
  source = receipt["sources"][name]
  assert source["profile"] == meta["sources"][name]["profile"]
  assert source["origin"] == CONSTRUCTED_GOAL_ORIGIN
  assert source["source_state_origin"] == CONSTRUCTED_GOAL_STATE_ORIGIN
  assert source["source_goal_report_sha256"] == "d" * 64
  assert source["historical_meaninertia_recorded"] is True
  assert source["meaninertia_float32"] == 0.75
  assert source_meaninertia(meta)[name] == 0.75
  assert (
    source["source_equality"]
    == meta["restore_semantics"]["sources"][name]["source_equality"]
  )
  assert (
    source["source_qpos0_float32"]
    == meta["restore_semantics"]["sources"][name]["source_qpos0_float32"]
  )
  assert json.loads(json.dumps(receipt, allow_nan=False)) == receipt
  assert meta == before


@pytest.mark.parametrize(
  "change",
  [
    "missing_source_marker",
    "missing_entry_marker",
    "wrong_entry_marker",
    "missing_all_source_goal_provenance",
  ],
)
def test_recorded_goal_origin_cannot_bypass_source_and_entry_markers(change):
  meta = constructed_goal_metadata()
  if change == "missing_source_marker":
    del meta["sources"]["prepared"]["source_state_origin"]
  elif change == "missing_all_source_goal_provenance":
    del meta["sources"]["prepared"]["source_state_origin"]
    del meta["sources"]["prepared"]["source_goal_report_sha256"]
  else:
    entry = next(
      entry for entry in meta["entries"] if entry["source_name"] == "prepared"
    )
    if change == "missing_entry_marker":
      del entry["source_state_origin"]
    else:
      entry["source_state_origin"] = "recorded_trajectory"
  with pytest.raises(ValueError):
    validate_restore_metadata(meta, MODEL_FIELDS, strict=False)


def test_goal_report_evidence_is_not_silently_ignored_for_unmarked_prepared_source():
  meta = metadata()
  meta["sources"]["prepared"]["source_goal_report_sha256"] = "d" * 64
  with pytest.raises(ValueError, match="requires a constructed-terminal marker"):
    validate_restore_metadata(meta, MODEL_FIELDS, strict=True)


@pytest.mark.parametrize(
  "change",
  [
    "missing_source_hash",
    "missing_declaration_hash",
    "invalid_hash",
    "mismatched_hash",
  ],
)
def test_constructed_goal_report_hash_is_required_valid_and_pinned(change):
  meta = constructed_goal_metadata()
  source, declaration = (
    meta["sources"]["prepared"],
    meta["restore_semantics"]["sources"]["prepared"],
  )
  if change == "missing_source_hash":
    del source["source_goal_report_sha256"]
  elif change == "missing_declaration_hash":
    del declaration["source_goal_report_sha256"]
  elif change == "invalid_hash":
    source["source_goal_report_sha256"] = declaration["source_goal_report_sha256"] = (
      "z" * 64
    )
  else:
    declaration["source_goal_report_sha256"] = "e" * 64
  with pytest.raises(ValueError):
    validate_restore_metadata(meta, MODEL_FIELDS, strict=True)


@pytest.mark.parametrize("value", [None, False, 0, 0.1, float("nan"), float("inf")])
def test_constructed_goal_scalar_must_be_positive_finite_exact_float32(value):
  meta = constructed_goal_metadata()
  meta["restore_semantics"]["sources"]["prepared"]["meaninertia_float32"] = value
  with pytest.raises(ValueError, match="meaninertia_float32"):
    validate_restore_metadata(meta, MODEL_FIELDS, strict=True)


def test_constructed_goal_scalar_cannot_be_omitted_or_reconstructed():
  meta = constructed_goal_metadata()
  declaration = meta["restore_semantics"]["sources"]["prepared"]
  del declaration["meaninertia_float32"]
  with pytest.raises(ValueError, match="missing/extra restoration"):
    validate_restore_metadata(meta, MODEL_FIELDS, strict=True)
  declaration["meaninertia_float32"] = 0.75
  declaration["historical_meaninertia_recorded"] = False
  with pytest.raises(ValueError, match="misrepresents the origin"):
    validate_restore_metadata(meta, MODEL_FIELDS, strict=True)
  declaration["historical_meaninertia_recorded"] = True
  declaration["origin"] = RECONSTRUCTED_ORIGIN
  with pytest.raises(ValueError, match="misrepresents the origin"):
    validate_restore_metadata(meta, MODEL_FIELDS, strict=True)


def test_optional_entry_goal_report_hash_must_match_its_source():
  meta = constructed_goal_metadata()
  entry = next(entry for entry in meta["entries"] if entry["source_name"] == "prepared")
  entry["source_goal_report_sha256"] = "e" * 64
  with pytest.raises(ValueError, match="Entry goal-report SHA256"):
    validate_restore_metadata(meta, MODEL_FIELDS, strict=True)


@pytest.mark.parametrize("goal_hash", [None, "d" * 64])
def test_unmarked_entry_cannot_claim_goal_report_hash(goal_hash):
  meta = metadata()
  meta["entries"][0]["source_goal_report_sha256"] = goal_hash
  with pytest.raises(ValueError, match="Entry goal-report SHA256"):
    validate_restore_metadata(meta, MODEL_FIELDS, strict=True)


def partial_capture_metadata(name="prepared", *, terminal_endpoint=False):
  meta = metadata()
  captures = {
    "650": {
      "capture_report_sha256": "d" * 64,
      "capture_state_sha256": "e" * 64,
      "meaninertia_float32": 0.75,
      "kind": "validated_pre_actor_phase_reset",
    },
    "780": {
      "capture_report_sha256": "f" * 64,
      "capture_state_sha256": "0" * 64,
      "meaninertia_float32": 0.75,
      "kind": (
        "validated_terminal_endpoint_clamped15"
        if terminal_endpoint
        else "validated_pre_actor_phase_reset"
      ),
    },
  }
  meta["sources"][name].update(
    source_state_origin=PARTIAL_CAPTURE_STATE_ORIGIN,
    captured_reports=copy.deepcopy(captures),
    available_start_control_ticks=[780, 650],
  )
  meta["restore_semantics"]["sources"][name].update(
    origin=PARTIAL_CAPTURE_ORIGIN,
    historical_meaninertia_recorded=True,
    meaninertia_float32=0.75,
    captured_reports=copy.deepcopy(captures),
  )
  original_entry = next(e for e in meta["entries"] if e["source_name"] == name)
  meta["entries"] = [e for e in meta["entries"] if e["source_name"] != name]
  for tick, capture in captures.items():
    meta["entries"].append(
      {
        **original_entry,
        "source_state_origin": PARTIAL_CAPTURE_STATE_ORIGIN,
        "start_control_tick": int(tick),
        "kind": capture["kind"],
        "source_capture_report_sha256": capture["capture_report_sha256"],
        "source_capture_state_sha256": capture["capture_state_sha256"],
      }
    )
  return meta


@pytest.mark.parametrize("name", ["prepared", "contracted"])
@pytest.mark.parametrize("terminal_endpoint", [False, True])
@pytest.mark.parametrize("strict", [False, True])
def test_partial_capture_mean_is_recorded_and_preserves_per_tick_provenance(
  name, terminal_endpoint, strict
):
  meta = partial_capture_metadata(name, terminal_endpoint=terminal_endpoint)
  before = copy.deepcopy(meta)
  receipt = validate_restore_metadata(meta, MODEL_FIELDS, strict=strict)
  source = receipt["sources"][name]
  assert source["origin"] == PARTIAL_CAPTURE_ORIGIN
  assert source["source_state_origin"] == PARTIAL_CAPTURE_STATE_ORIGIN
  assert source["profile"] == meta["sources"][name]["profile"]
  assert source["captured_reports"] == meta["sources"][name]["captured_reports"]
  assert source["available_start_control_ticks"] == [780, 650]
  assert source["meaninertia_float32"] == 0.75
  assert source["historical_meaninertia_recorded"] is True
  assert source_meaninertia(meta)[name] == 0.75
  assert receipt["sources"]["nominal"]["origin"] == NOMINAL_ORIGIN
  assert json.loads(json.dumps(receipt, allow_nan=False)) == receipt
  source["captured_reports"]["650"]["kind"] = "mutated receipt"
  source["available_start_control_ticks"].append(0)
  assert meta == before


def test_partial_capture_single_actual_780_is_valid_without_fabricated_650():
  meta = partial_capture_metadata()
  for record in (
    meta["sources"]["prepared"],
    meta["restore_semantics"]["sources"]["prepared"],
  ):
    del record["captured_reports"]["650"]
  meta["sources"]["prepared"]["available_start_control_ticks"] = [780]
  meta["entries"] = [e for e in meta["entries"] if e.get("start_control_tick") != 650]
  assert validate_restore_metadata(meta, MODEL_FIELDS, strict=True)["sources"][
    "prepared"
  ]["available_start_control_ticks"] == [780]


@pytest.mark.parametrize(
  "change",
  [
    "source_marker",
    "entry_marker",
    "source_inventory",
    "declaration_inventory",
    "mean",
    "recorded",
    "origin",
  ],
)
def test_partial_capture_cannot_omit_provenance_or_reconstruct_stat(change):
  meta = partial_capture_metadata()
  source = meta["sources"]["prepared"]
  declaration = meta["restore_semantics"]["sources"]["prepared"]
  if change == "source_marker":
    del source["source_state_origin"]
  elif change == "entry_marker":
    del meta["entries"][-1]["source_state_origin"]
  elif change == "source_inventory":
    del source["captured_reports"]
  elif change == "declaration_inventory":
    del declaration["captured_reports"]
  elif change == "mean":
    del declaration["meaninertia_float32"]
  elif change == "recorded":
    declaration["historical_meaninertia_recorded"] = False
  else:
    declaration["origin"] = RECONSTRUCTED_ORIGIN
  with pytest.raises(ValueError):
    validate_restore_metadata(meta, MODEL_FIELDS, strict=False)


@pytest.mark.parametrize(
  "value", [None, True, 0, -1.0, 0.1, float("inf"), float("nan")]
)
def test_partial_capture_scalar_must_be_positive_finite_exact_float32(value):
  meta = partial_capture_metadata()
  for record in (
    meta["sources"]["prepared"],
    meta["restore_semantics"]["sources"]["prepared"],
  ):
    record["captured_reports"]["650"]["meaninertia_float32"] = value
  with pytest.raises(ValueError, match="meaninertia_float32"):
    validate_restore_metadata(meta, MODEL_FIELDS, strict=True)


@pytest.mark.parametrize(
  "change",
  [
    "capture_disagreement",
    "shared_stat_disagreement",
    "declaration_inventory_disagreement",
  ],
)
def test_partial_capture_stat_must_match_every_same_world_capture(change):
  meta = partial_capture_metadata()
  source = meta["sources"]["prepared"]
  declaration = meta["restore_semantics"]["sources"]["prepared"]
  if change == "capture_disagreement":
    for record in (source, declaration):
      record["captured_reports"]["650"]["meaninertia_float32"] = 0.5
  elif change == "shared_stat_disagreement":
    declaration["meaninertia_float32"] = 0.5
  else:
    declaration["captured_reports"]["650"]["capture_report_sha256"] = "1" * 64
  with pytest.raises(ValueError, match="differs"):
    validate_restore_metadata(meta, MODEL_FIELDS, strict=True)


@pytest.mark.parametrize(
  "ticks",
  [None, [], [650, 780], [780, 650, 650], [780], [780.0, 650], [True, 650], [780, 624]],
)
def test_partial_capture_available_ticks_are_exact_actual_descending_inventory(ticks):
  meta = partial_capture_metadata()
  meta["sources"]["prepared"]["available_start_control_ticks"] = ticks
  with pytest.raises(ValueError, match="available capture ticks"):
    validate_restore_metadata(meta, MODEL_FIELDS, strict=True)


@pytest.mark.parametrize(
  "key,value",
  [
    ("capture_report_sha256", None),
    ("capture_state_sha256", "z" * 64),
    ("kind", "validated_terminal_endpoint_clamped15"),
    ("kind", "old_endpoint_relabeled_650"),
  ],
)
def test_partial_capture_record_hashes_and_phase_kinds_are_validated(key, value):
  meta = partial_capture_metadata()
  for record in (
    meta["sources"]["prepared"],
    meta["restore_semantics"]["sources"]["prepared"],
  ):
    record["captured_reports"]["650"][key] = value
  with pytest.raises(ValueError):
    validate_restore_metadata(meta, MODEL_FIELDS, strict=True)


@pytest.mark.parametrize(
  "change",
  [
    "numeric_key",
    "leading_zero_key",
    "other_tick",
    "empty",
    "extra_record_field",
    "missing_record_field",
    "same_state_two_ticks",
  ],
)
def test_partial_capture_inventory_rejects_aliases_and_unpinned_records(change):
  meta = partial_capture_metadata()
  for record in (
    meta["sources"]["prepared"],
    meta["restore_semantics"]["sources"]["prepared"],
  ):
    captures = record["captured_reports"]
    if change in {"numeric_key", "leading_zero_key", "other_tick"}:
      key = {"numeric_key": 650, "leading_zero_key": "0650", "other_tick": "624"}[
        change
      ]
      captures[key] = captures.pop("650")
    elif change == "empty":
      captures.clear()
    elif change == "extra_record_field":
      captures["650"]["unverified"] = True
    elif change == "missing_record_field":
      del captures["650"]["kind"]
    else:
      captures["780"]["capture_state_sha256"] = captures["650"]["capture_state_sha256"]
  with pytest.raises(ValueError):
    validate_restore_metadata(meta, MODEL_FIELDS, strict=True)


@pytest.mark.parametrize(
  "key,value",
  [
    ("source_capture_report_sha256", None),
    ("source_capture_report_sha256", "1" * 64),
    ("source_capture_state_sha256", "2" * 64),
    ("kind", "validated_terminal_endpoint_clamped15"),
    ("start_control_tick", True),
    ("start_control_tick", 650.0),
    ("start_control_tick", 624),
    ("start_control_tick", 780),
  ],
)
def test_partial_capture_entry_must_match_its_exact_record(key, value):
  meta = partial_capture_metadata()
  entry = next(e for e in meta["entries"] if e.get("start_control_tick") == 650)
  entry[key] = value
  with pytest.raises(ValueError, match="Entry"):
    validate_restore_metadata(meta, MODEL_FIELDS, strict=True)


def test_partial_capture_inventory_cannot_advertise_an_unused_phase():
  meta = partial_capture_metadata()
  meta["entries"] = [e for e in meta["entries"] if e.get("start_control_tick") != 650]
  with pytest.raises(ValueError, match="Entry capture ticks"):
    validate_restore_metadata(meta, MODEL_FIELDS, strict=True)


@pytest.mark.parametrize("origin", ["legacy", "goal"])
@pytest.mark.parametrize(
  "key",
  ["captured_reports", "source_capture_report_sha256", "source_capture_state_sha256"],
)
def test_other_source_origins_cannot_silently_claim_partial_capture_evidence(
  origin, key
):
  meta = metadata() if origin == "legacy" else constructed_goal_metadata()
  if key == "captured_reports":
    meta["sources"]["prepared"][key] = {}
  else:
    entry = next(e for e in meta["entries"] if e["source_name"] == "prepared")
    entry[key] = None
  with pytest.raises(ValueError, match="partial-capture"):
    validate_restore_metadata(meta, MODEL_FIELDS, strict=True)


def test_nominal_source_retains_compiled_origin_instead_of_partial_capture_marker():
  with pytest.raises(ValueError, match="Nominal sources retain"):
    validate_restore_metadata(
      partial_capture_metadata("nominal"), MODEL_FIELDS, strict=True
    )
