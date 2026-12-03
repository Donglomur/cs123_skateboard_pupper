"""Explicit partial reverse starts from validated captures, never full mounts.

This module reads arrays and provenance only. It neither constructs a model nor
generates a pose. Legacy recorded-bank readers keep their original contracts.
Prepared sources may contain terminal780 alone or terminal780 plus true650;
the global curriculum may visit only their common available phases.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
from skateboard.caster_mount.phase_reset_contract import (
  MODEL_FIELDS,
  MOUNT_SHA,
  STATE_SHAPES,
  array_sha256,
)
from skateboard.caster_mount.robust_restore_metadata import validate_restore_metadata

CONTRACT = "caster_partial_reverse_entry_v1"
STATE_ORIGIN = "validated_partial_reset_captures"
PRE_ACTOR_KIND = "validated_pre_actor_phase_reset"
TERMINAL_KIND = "validated_terminal_endpoint_clamped15"
NOMINAL_KIND = "recorded_nominal_full_start"
PREPARED_TICKS = (780, 650)
JOINT_NAMES = tuple(
  f"leg_{leg}_{joint}"
  for leg in ("front_r", "front_l", "back_r", "back_l")
  for joint in (1, 2, 3)
)
ADMISSION_POLICY = "validated_suffix_pass_only"


def _digest(value: Any) -> bool:
  return (
    isinstance(value, str)
    and len(value) == 64
    and all(c in "0123456789abcdef" for c in value)
  )


def _seed(value: Any) -> None:
  if type(value) is not int or value < 0 or 101 <= value <= 116 or 301 <= value <= 308:
    raise ValueError("Partial training banks require development seeds")


def _ticks(value: Any, *, nominal: bool = False) -> tuple[int, ...]:
  allowed = ((0,),) if nominal else ((780,), (780, 650))
  if (
    not isinstance(value, list)
    or any(type(tick) is not int for tick in value)
    or tuple(value) not in allowed
  ):
    raise ValueError("Invalid available partial-bank reference ticks")
  return tuple(value)


def _vector(meta: Mapping[str, Any], key: str) -> np.ndarray:
  value = np.asarray(meta.get(key), dtype=np.float32)
  if value.shape != (12,) or not np.isfinite(value).all():
    raise ValueError(f"Partial bank needs finite canonical {key}")
  return value


def validate_partial_bank(
  meta: dict[str, Any],
  arrays: dict[str, np.ndarray],
  *,
  model_fields: Sequence[str] = MODEL_FIELDS,
  state_shapes: Mapping[str, tuple[int, ...]] | None = None,
  joint_names: Sequence[str] = JOINT_NAMES,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
  """Validate the new schema without weakening old constant-queue banks.

  Captured queues contain the actual nine chronological writes and can vary.
  Only the latest write must equal the current clipped encoder target minus
  bias. Every capture carries per-array hashes in addition to whole-bank hashes.
  """
  if not isinstance(meta, dict) or not isinstance(arrays, dict):
    raise ValueError("Partial bank requires metadata and array dictionaries")
  if (
    meta.get("contract") != CONTRACT
    or meta.get("admission_policy") != ADMISSION_POLICY
    or meta.get("full_start_qualification") is not False
    or meta.get("actor_board_inputs") is not False
    or meta.get("actor_inputs") != 69
    or meta.get("source_policy_sha256") != MOUNT_SHA
  ):
    raise ValueError("Unknown partial-bank admission, actor or qualification contract")
  if tuple(model_fields) != MODEL_FIELDS or tuple(joint_names) != JOINT_NAMES:
    raise ValueError("Partial-bank canonical model/joint inventory changed")
  if meta.get("model_fields") != list(MODEL_FIELDS) or meta.get("joint_names") != list(
    JOINT_NAMES
  ):
    raise ValueError("Partial-bank model/joint metadata changed")
  if tuple(meta.get(k) for k in ("control_hz", "physics_hz", "motor_lag")) != (
    52,
    520,
    8,
  ) or tuple(meta.get(k) for k in ("action_scale", "kp", "kd")) != (0.75, 5.5, 0.25):
    raise ValueError(
      "Partial bank must preserve deployed clock, delay and action affine"
    )
  if not _digest(meta.get("motion_joint_pos_sha256")):
    raise ValueError("Partial bank needs the pinned reference joint array")
  if (
    not isinstance(meta.get("missing_state"), list)
    or not meta["missing_state"]
    or any(not isinstance(item, str) or not item for item in meta["missing_state"])
    or not isinstance(meta.get("missing_state_handling"), str)
    or not meta["missing_state_handling"]
  ):
    raise ValueError("Partial bank must disclose missing state and its reset handling")
  shapes = dict(STATE_SHAPES)
  if (
    state_shapes is not None
    and {
      **state_shapes,
      "stat_meaninertia": (),
    }
    != shapes
  ):
    raise ValueError("Partial-bank state inventory changed")
  entries, sources = meta.get("entries"), meta.get("sources")
  if (
    not isinstance(entries, list)
    or not entries
    or not isinstance(sources, dict)
    or not sources
    or any(not isinstance(name, str) or not name for name in sources)
  ):
    raise ValueError("Partial bank needs nonempty entries and named sources")
  n = len(entries)
  model_shapes = meta.get("model_shapes")
  if not isinstance(model_shapes, dict) or set(model_shapes) != set(MODEL_FIELDS):
    raise ValueError("Missing partial-bank model shapes")
  for key, shape in model_shapes.items():
    if not isinstance(shape, list) or any(type(v) is not int or v < 0 for v in shape):
      raise ValueError("Invalid partial-bank model shape")
    shapes[f"model__{key}"] = tuple(shape)
  hashes = meta.get("array_sha256")
  if (
    set(arrays) != set(shapes)
    or not isinstance(hashes, dict)
    or set(hashes) != set(shapes)
  ):
    raise ValueError("Partial-bank array inventory changed")
  for key, shape in shapes.items():
    array = arrays[key]
    dtype = np.dtype(np.int64 if key == "start_control_tick" else np.float32)
    if (
      not isinstance(array, np.ndarray)
      or array.dtype != dtype
      or array.shape != (n, *shape)
      or not np.isfinite(array).all()
      or array_sha256(array) != hashes[key]
    ):
      raise ValueError(f"Partial-bank dtype/shape/content mismatch:{key}")
  default, lower, upper = (
    _vector(meta, k)
    for k in ("default_joint_pos", "joint_lower_limits", "joint_upper_limits")
  )
  if np.any(lower >= upper):
    raise ValueError("Partial-bank action limits are invalid")
  target = np.clip(
    default + np.float32(0.75) * arrays["action_history"][:, 0], lower, upper
  )
  if not np.allclose(target, arrays["joint_target"], atol=2e-6, rtol=0):
    raise ValueError("Current raw action does not produce the captured encoder target")
  physical = arrays["joint_target"] - arrays["encoder_bias"]
  if not np.allclose(arrays["motor_history"][:, -1], physical, atol=2e-6, rtol=0):
    raise ValueError(
      "Latest physical motor write differs from encoder target minus bias"
    )
  historical_encoder = arrays["motor_history"] + arrays["encoder_bias"][:, None]
  if np.any(historical_encoder < lower - 2e-6) or np.any(
    historical_encoder > upper + 2e-6
  ):
    raise ValueError("Captured physical motor history exceeds encoder command bounds")
  if np.any(arrays["stat_meaninertia"] <= 0):
    raise ValueError("Captured solver statistic must be positive")
  for quaternion in (
    arrays["qpos"][:, 3:7],
    arrays["qpos"][:, 22:26],
    arrays["mocap_quat"],
  ):
    if not np.allclose(np.linalg.norm(quaternion, axis=-1), 1, atol=2e-5, rtol=0):
      raise ValueError("Captured orientation must remain a unit quaternion")

  source_rows: dict[str, list[int]] = {name: [] for name in sources}
  for i, entry in enumerate(entries):
    if not isinstance(entry, dict) or entry.get("source_name") not in sources:
      raise ValueError("Partial entry references an unknown world")
    name = entry["source_name"]
    source = sources[name]
    if not isinstance(source, dict):
      raise ValueError("Partial source must be a dictionary")
    profile = source.get("profile")
    if profile not in ("nominal", "prepared") or any(
      entry.get(k) != profile or source.get(k) != profile
      for k in ("profile", "curriculum_profile")
    ):
      raise ValueError("Partial source distribution cannot be relabeled")
    _seed(source.get("seed"))
    if entry.get("seed") != source["seed"]:
      raise ValueError("Partial entry seed differs from its source")
    tick = int(arrays["start_control_tick"][i])
    if (
      type(entry.get("start_control_tick")) is not int
      or entry["start_control_tick"] != tick
      or entry.get("start_elapsed_s") != tick / 52
      or entry.get("next_reference_frame") != min(tick * 50 // 52, 750)
      or entry.get("qualification") is not False
    ):
      raise ValueError("Partial capture phase or qualification metadata changed")
    available = _ticks(
      source.get("available_start_control_ticks"), nominal=profile == "nominal"
    )
    if tick not in available:
      raise ValueError("Partial entry phase is not available in its source")
    row_hashes = {key: array_sha256(array[i]) for key, array in arrays.items()}
    if entry.get("capture_state_array_sha256") != row_hashes:
      raise ValueError("Captured partial reset array identity changed")
    anchor_hashes = {
      key: row_hashes[key] for key in ("reference_translation", "yaw_offset")
    }
    if (
      entry.get("original_anchor_array_sha256") != anchor_hashes
      or source.get("original_anchor_array_sha256") != anchor_hashes
    ):
      raise ValueError(
        "Partial reset must preserve its world's original floor/yaw anchors"
      )
    if profile == "nominal":
      if (
        entry.get("kind") != NOMINAL_KIND
        or source.get("source_full_sequence_pass") is not True
        or source.get("source_policy_sha256") != MOUNT_SHA
        or "first_failure_boundary_s" not in source
        or source["first_failure_boundary_s"] is not None
        or entry.get("source_state_origin") is not None
        or not _digest(source.get("source_report_sha256"))
        or not _digest(source.get("source_trace_npz_sha256"))
        or not _digest(source.get("source_model_fields_npz_sha256"))
      ):
        raise ValueError(
          "Nominal retention requires an actual successful recorded full start"
        )
    elif (
      entry.get("source_state_origin") != STATE_ORIGIN
      or source.get("source_state_origin") != STATE_ORIGIN
      or source.get("source_full_sequence_pass") is not False
      or entry.get("source_full_sequence_pass") is not False
      or any(
        entry.get(k) is not True
        for k in ("accepted_for_training", "initial_physical_validity", "suffix_pass")
      )
      or entry.get("kind") not in (PRE_ACTOR_KIND, TERMINAL_KIND)
      or (entry.get("kind") == TERMINAL_KIND and tick != 780)
      or entry.get("validation_scope")
      != (
        "preceding_terminal_hold"
        if entry.get("kind") == TERMINAL_KIND
        else "forward_suffix_from_captured_start"
      )
      or entry.get("continuation_from_saved_reset_tested")
      is not (entry.get("kind") == PRE_ACTOR_KIND)
      or any(
        not _digest(entry.get(k))
        for k in ("source_capture_report_sha256", "source_capture_state_sha256")
      )
    ):
      raise ValueError(
        "Prepared entry lacks a validated capture or mislabels terminal provenance"
      )
    source_rows[name].append(i)

  prepared_sets = []
  for name, rows in source_rows.items():
    source = sources[name]
    available = _ticks(
      source.get("available_start_control_ticks"),
      nominal=source["profile"] == "nominal",
    )
    actual = [int(arrays["start_control_tick"][i]) for i in rows]
    if sorted(actual, reverse=True) != list(available):
      raise ValueError(
        "Partial source availability differs from its exact captured row inventory"
      )
    if source["profile"] == "prepared":
      prepared_sets.append(set(available))
    for i in rows[1:]:
      if any(
        not np.array_equal(arrays[f"model__{key}"][i], arrays[f"model__{key}"][rows[0]])
        for key in MODEL_FIELDS
      ):
        raise ValueError(
          "One partial source world has inconsistent physical model fields"
        )
      if not np.array_equal(arrays["encoder_bias"][i], arrays["encoder_bias"][rows[0]]):
        raise ValueError("One partial source world has inconsistent encoder bias")
  if not prepared_sets or not any(s["profile"] == "nominal" for s in sources.values()):
    raise ValueError("Partial bank requires nominal retention and prepared worlds")
  common = [
    tick for tick in PREPARED_TICKS if all(tick in ticks for ticks in prepared_sets)
  ]
  if meta.get("prepared_start_control_ticks") != common or meta.get(
    "prepared_start_levels_s"
  ) != [tick / 52 for tick in common]:
    raise ValueError(
      "Curriculum phases must equal the intersection of available prepared captures"
    )
  restore = validate_restore_metadata(meta, MODEL_FIELDS, strict=True)
  for name, rows in source_rows.items():
    mean = restore["sources"][name]["meaninertia_float32"]
    if mean is None or any(float(arrays["stat_meaninertia"][i]) != mean for i in rows):
      raise ValueError(
        "Partial capture statistic must match exact recorded source provenance"
      )
  return meta, arrays


def read_partial_bank(path: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
  with np.load(path, allow_pickle=False) as stored:
    meta = json.loads(str(stored["metadata_json"].item()))
    arrays = {key: stored[key].copy() for key in stored.files if key != "metadata_json"}
  return validate_partial_bank(meta, arrays)


def group_prepared_captures(
  source_name: str,
  captures: Sequence[
    tuple[Mapping[str, Any], Mapping[str, np.ndarray], Mapping[str, Any]]
  ],
  original_restore_declaration: Mapping[str, Any],
) -> tuple[
  dict[str, Any], dict[str, Any], list[tuple[dict[str, Any], dict[str, np.ndarray]]]
]:
  """Group admitted captures from one actual world without loading its model.

  The declaration comes from that world's verified strict-model bank. Its
  template/qpos0/equality pins remain unchanged; only the statistic's origin is
  replaced with the newly measured capture reports. Source adapters, not this
  grouping helper, verify the external artifact hashes and suffix results.
  """
  if not isinstance(source_name, str) or not source_name or not captures:
    raise ValueError("Prepared grouping needs a named world and admitted captures")
  first_provenance = captures[0][2]
  destination = first_provenance.get("destination_source")
  if not isinstance(destination, Mapping) or destination.get("profile") != "prepared":
    raise ValueError(
      "Prepared grouping requires original full-prepared world provenance"
    )
  source = copy.deepcopy(dict(destination))
  _seed(source.get("seed"))
  template_sha = first_provenance.get("source_template_model_mjb_sha256")
  declaration = copy.deepcopy(dict(original_restore_declaration))
  if (
    not _digest(template_sha)
    or declaration.get("source_template_model_mjb_sha256") != template_sha
    or declaration.get("origin") != "reconstructed_from_recorded_primaries_at_qpos0"
    or declaration.get("historical_meaninertia_recorded") is not False
  ):
    raise ValueError(
      "Prepared capture requires the matching original paired-model declaration"
    )
  inventory, rows = {}, []
  for entry, arrays, provenance in captures:
    entry, values = (
      copy.deepcopy(dict(entry)),
      {k: np.asarray(v).copy() for k, v in arrays.items()},
    )
    tick = entry.get("start_control_tick")
    if (
      type(tick) is not int
      or tick not in PREPARED_TICKS
      or str(tick) in inventory
      or provenance.get("destination_source") != destination
      or provenance.get("source_template_model_mjb_sha256") != template_sha
      or provenance.get("source_policy_sha256") != MOUNT_SHA
      or entry.get("seed") != source["seed"]
      or entry.get("source_state_origin") != STATE_ORIGIN
      or entry.get("accepted_for_training") is not True
    ):
      raise ValueError(
        "Cannot merge unaccepted captures or different original prepared worlds"
      )
    mean = float(values["stat_meaninertia"])
    if mean != provenance.get("meaninertia_float32"):
      raise ValueError("Capture statistic differs from its pinned report provenance")
    inventory[str(tick)] = {
      "capture_report_sha256": entry["source_capture_report_sha256"],
      "capture_state_sha256": entry["source_capture_state_sha256"],
      "meaninertia_float32": mean,
      "kind": entry["kind"],
    }
    entry["source_name"] = source_name
    entry["capture_provenance"] = copy.deepcopy(dict(provenance))
    rows.append((entry, values))
  ticks = [tick for tick in PREPARED_TICKS if str(tick) in inventory]
  _ticks(ticks)
  mean = inventory[str(ticks[0])]["meaninertia_float32"]
  if any(record["meaninertia_float32"] != mean for record in inventory.values()):
    raise ValueError("Same-world captures have differing recorded solver statistics")
  source.update(
    profile="prepared",
    curriculum_profile="prepared",
    source_state_origin=STATE_ORIGIN,
    source_full_sequence_pass=False,
    source_template_model_mjb_sha256=template_sha,
    available_start_control_ticks=ticks,
    captured_reports=inventory,
    original_anchor_array_sha256=copy.deepcopy(
      rows[0][0]["original_anchor_array_sha256"]
    ),
  )
  declaration.update(
    origin="recorded_validated_partial_capture_reports",
    historical_meaninertia_recorded=True,
    meaninertia_float32=mean,
    captured_reports=copy.deepcopy(inventory),
  )
  return source, declaration, rows


def assemble_partial_bank(
  common_metadata: Mapping[str, Any],
  sources: Mapping[str, Any],
  restoration_sources: Mapping[str, Any],
  rows: Sequence[tuple[Mapping[str, Any], Mapping[str, np.ndarray]]],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
  """Stack already-admitted immutable captures; perform no extraction or inference.

  Callers obtain rows through format-specific hash-pinned source adapters. The
  original collection must retain rejected capture/outcome artifacts separately;
  this admission policy intentionally excludes failed suffixes from training.
  """
  if not rows:
    raise ValueError("Cannot assemble an empty partial bank")
  meta = copy.deepcopy(dict(common_metadata))
  keys = set(rows[0][1])
  if any(set(values) != keys for _, values in rows):
    raise ValueError("Partial row inventories differ")
  arrays = {key: np.stack([values[key] for _, values in rows]) for key in sorted(keys)}
  entries = [copy.deepcopy(dict(entry)) for entry, _ in rows]
  sources = copy.deepcopy(dict(sources))
  prepared = [
    set(s["available_start_control_ticks"])
    for s in sources.values()
    if s["profile"] == "prepared"
  ]
  if not prepared:
    raise ValueError("Partial assembly needs prepared worlds")
  common = [tick for tick in PREPARED_TICKS if all(tick in ticks for ticks in prepared)]
  meta.update(
    contract=CONTRACT,
    admission_policy=ADMISSION_POLICY,
    full_start_qualification=False,
    actor_inputs=69,
    actor_board_inputs=False,
    sources=sources,
    entries=entries,
    prepared_start_control_ticks=common,
    prepared_start_levels_s=[tick / 52 for tick in common],
    model_shapes={key: list(arrays[f"model__{key}"].shape[1:]) for key in MODEL_FIELDS},
    array_sha256={key: array_sha256(array) for key, array in arrays.items()},
  )
  meta["restore_semantics"] = {
    "contract": "caster_recorded_model_restore_v1",
    "authoritative_model_fields": list(MODEL_FIELDS),
    "model_scope": {"neq": 1, "ntendon": 0, "nflex": 0},
    "sources": copy.deepcopy(dict(restoration_sources)),
  }
  return validate_partial_bank(meta, arrays)


def write_partial_bank(
  path: Path, meta: dict[str, Any], arrays: dict[str, np.ndarray]
) -> dict[str, Any]:
  """Explicit exclusive write; never invoked merely by import or validation."""
  validate_partial_bank(meta, arrays)
  payload = json.dumps(meta, sort_keys=True, allow_nan=False)
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  with path.open("xb") as stream:
    np.savez_compressed(
      stream, **cast(dict[str, Any], arrays), metadata_json=np.asarray(payload)
    )
  return {
    "contract": CONTRACT,
    "bank_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    "entries": len(meta["entries"]),
    "full_start_qualification": False,
  }
