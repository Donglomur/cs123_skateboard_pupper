"""Portable recorded-model restoration provenance; no model or array imports.

Validation establishes declared restoration semantics, not physical replay or
the contents of a source MJB/goal report. Bank construction verifies source files;
the runtime separately checks actual model scope.
"""

from __future__ import annotations

import math
import re
import struct
from collections.abc import Mapping, Sequence
from typing import Any

CONTRACT = "caster_recorded_model_restore_v1"
NOMINAL_ORIGIN = "compiled_nominal_template"
RECONSTRUCTED_ORIGIN = "reconstructed_from_recorded_primaries_at_qpos0"
CONSTRUCTED_GOAL_ORIGIN = "recorded_constructed_goal_report"
CONSTRUCTED_GOAL_STATE_ORIGIN = "constructed_terminal_goal"
PARTIAL_CAPTURE_ORIGIN = "recorded_validated_partial_capture_reports"
PARTIAL_CAPTURE_STATE_ORIGIN = "validated_partial_reset_captures"


def _capture_inventory(value: Any, label: str) -> dict[str, dict[str, Any]]:
  if (
    not isinstance(value, Mapping)
    or not value
    or not set(value).issubset({"650", "780"})
  ):
    raise ValueError(f"{label} captured_reports requires actual tick keys650/780")
  result = {}
  for tick, record in value.items():
    if not isinstance(record, Mapping) or set(record) != {
      "capture_report_sha256",
      "capture_state_sha256",
      "meaninertia_float32",
      "kind",
    }:
      raise ValueError(f"{label} capture requires exact report/state/stat/kind fields")
    if not all(
      _sha256(record[key]) for key in ("capture_report_sha256", "capture_state_sha256")
    ):
      raise ValueError(f"{label} capture report/state SHA256 is invalid")
    kind = record["kind"]
    if kind != "validated_pre_actor_phase_reset" and not (
      tick == "780" and kind == "validated_terminal_endpoint_clamped15"
    ):
      raise ValueError(f"{label} capture kind is invalid for its actual tick")
    result[tick] = {
      **record,
      "meaninertia_float32": _float32(
        record["meaninertia_float32"],
        f"{label} capture meaninertia_float32",
        positive=True,
      ),
    }
  if len({record["capture_state_sha256"] for record in result.values()}) != len(result):
    raise ValueError(f"{label} different capture ticks cannot reuse one state SHA256")
  return result


def _fields(model_fields: Sequence[str]) -> list[str]:
  if (
    not isinstance(model_fields, Sequence)
    or isinstance(model_fields, (str, bytes))
    or len(model_fields) != 17
    or any(type(field) is not str or not field for field in model_fields)
    or len(set(model_fields)) != 17
  ):
    raise ValueError("Restoration requires the supplied17 distinct model field names")
  return list(model_fields)


def _sha256(value: Any) -> bool:
  return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _float32(value: Any, label: str, *, positive: bool = False) -> float:
  if type(value) not in (int, float):
    raise ValueError(f"{label} must be a finite number")
  try:
    number = float(value)
    if not math.isfinite(number) or (positive and number <= 0):
      raise ValueError(
        f"{label} must be finite" + (" and positive" if positive else "")
      )
    restored = struct.unpack("!f", struct.pack("!f", number))[0]
  except (OverflowError, struct.error) as exc:
    raise ValueError(f"{label} is outside finite float32 range") from exc
  if not math.isfinite(restored) or (positive and restored <= 0) or restored != value:
    raise ValueError(f"{label} must be exactly representable as float32")
  return restored


def _profile(
  record: Mapping[str, Any], label: str
) -> tuple[str, str, str | None, float | None]:
  profile = record.get("profile")
  category = record.get("curriculum_profile", profile)
  base = record.get("base_profile")
  alpha: Any = record.get("contraction_alpha")
  if profile in ("nominal", "prepared"):
    if (
      category != profile
      or base is not None
      or alpha is not None
      or record.get("prepared_contraction") is not None
    ):
      raise ValueError(f"{label} relabels a contracted source distribution")
    return profile, category, None, None
  if profile == "prepared_contracted":
    if (
      category != "prepared"
      or base != "prepared"
      or alpha is None
      or type(alpha) not in (int, float)
      or not 0 <= alpha < 1
      or not math.isfinite(alpha)
    ):
      raise ValueError(f"{label} has inconsistent contracted source profile metadata")
    contraction = record.get("prepared_contraction")
    if contraction is not None and (
      not isinstance(contraction, Mapping)
      or contraction.get("contract") != "caster_prepared_contraction_v1"
      or type(contraction.get("alpha")) not in (int, float)
      or contraction.get("alpha") != alpha
    ):
      raise ValueError(f"{label} disagrees with its contraction receipt")
    return profile, category, base, float(alpha)
  raise ValueError(f"{label} has an unsupported source profile")


def _source_equality(value: Any, neq: int, label: str) -> dict[str, list[Any]]:
  integer_fields = ("eq_type", "eq_obj1id", "eq_obj2id", "eq_objtype", "eq_active0")
  if not isinstance(value, Mapping) or set(value) != {
    *integer_fields,
    "eq_data",
    "eq_names",
    "joint_names",
    "eq_solref",
    "eq_solimp",
  }:
    raise ValueError(f"{label} requires the complete pinned source_equality inventory")
  names = value["eq_names"]
  if (
    not isinstance(names, list)
    or len(names) != neq
    or any(type(name) is not str or not name for name in names)
    or len(set(names)) != neq
  ):
    raise ValueError(f"{label} eq_names must contain neq distinct nonempty strings")
  if neq != 1 or [name.split("/")[-1] for name in names] != ["steer_r"]:
    raise ValueError(f"{label} only supports the single pinned steer_r equality")
  joint_names = value["joint_names"]
  if (
    not isinstance(joint_names, list)
    or len(joint_names) != 1
    or not isinstance(joint_names[0], list)
    or len(joint_names[0]) != 2
    or any(type(name) is not str or not name for name in joint_names[0])
    or [name.split("/")[-1] for name in joint_names[0]] != ["truck_r_yaw", "deck_roll"]
  ):
    raise ValueError(
      f"{label} equality joint names must preserve truck_r_yaw then deck_roll"
    )
  result: dict[str, list[Any]] = {
    "eq_names": list(names),
    "joint_names": [list(joint_names[0])],
  }
  for key in integer_fields:
    vector = value[key]
    if (
      not isinstance(vector, list)
      or len(vector) != neq
      or any(type(item) is not int for item in vector)
    ):
      raise ValueError(f"{label} {key} must contain neq integer values")
    result[key] = list(vector)
  if any(kind != 2 for kind in result["eq_type"]):
    raise ValueError(f"{label} only supports pinned mjEQ_JOINT equalities")
  if (
    result["eq_obj1id"][0] <= 0
    or result["eq_obj2id"][0] <= 0
    or result["eq_obj1id"][0] == result["eq_obj2id"][0]
  ):
    raise ValueError(f"{label} equality requires two distinct positive joint IDs")
  if result["eq_objtype"] != [3] or result["eq_active0"] != [1]:
    raise ValueError(f"{label} equality must be active and use mjOBJ_JOINT objects")
  for key, width in (("eq_data", 11), ("eq_solref", 2), ("eq_solimp", 5)):
    data = value[key]
    if (
      not isinstance(data, list)
      or len(data) != 1
      or not isinstance(data[0], list)
      or len(data[0]) != width
    ):
      raise ValueError(f"{label} {key} must have shape (1,{width})")
    result[key] = [[_float32(item, f"{label} {key}") for item in data[0]]]
  polynomial = result["eq_data"][0][:5]
  if polynomial[1] <= 0 or any(polynomial[index] != 0 for index in (0, 2, 3, 4)):
    raise ValueError(
      f"{label} equality polynomial differs from the supported linear steering law"
    )
  return result


def validate_restore_metadata(
  meta: Mapping[str, Any], model_fields: Sequence[str], *, strict: bool
) -> dict[str, Any]:
  """Validate strict declarations, or explicitly retain unverified legacy rules.

  Recorded values come from compiled nominal templates or explicitly pinned
  constructed-goal reports (goal_state.runtime_stat_meaninertia), or validated
  partial capture reports. Unmarked prepared sources require reconstruction.
  """
  if not isinstance(meta, Mapping) or type(strict) is not bool:
    raise ValueError("Restoration metadata must be a mapping and strict must beboolean")
  if "restore_semantics" not in meta:
    if strict:
      raise ValueError("Strict recorded-model restoration requires restore_semantics")
    return {
      "contract": "caster_legacy_model_restore_v1",
      "mode": "legacy_unverified",
      "strict_recorded_restore": False,
      "model_field_restore": "copy_before_global_set_const",
      "solver_meaninertia_restore": "recomputed_by_global_set_const",
      "historical_exactness_claim": False,
      "authoritative_model_fields": [],
      "model_scope": None,
      "sources": {},
    }

  fields = _fields(model_fields)
  semantics = meta["restore_semantics"]
  if (
    not isinstance(semantics, Mapping)
    or set(semantics)
    != {
      "contract",
      "authoritative_model_fields",
      "model_scope",
      "sources",
    }
    or semantics.get("contract") != CONTRACT
  ):
    raise ValueError("Unknown or malformed recorded-model restore_semantics")
  if (
    semantics.get("authoritative_model_fields") != fields
    or meta.get("model_fields") != fields
  ):
    raise ValueError(
      "Authoritative model fields differ from the supplied bank inventory"
    )
  scope = semantics["model_scope"]
  if (
    not isinstance(scope, Mapping)
    or set(scope) != {"neq", "ntendon", "nflex"}
    or any(type(scope[key]) is not int for key in scope)
    or scope["neq"] != 1
    or scope["ntendon"] != 0
    or scope["nflex"] != 0
  ):
    raise ValueError(
      "Recorded-model scope neq/ntendon/nflex requires exactly(1,0,0) for caster steering"
    )
  layout = meta.get("layout")
  if (
    not isinstance(layout, Mapping)
    or type(layout.get("nq")) is not int
    or layout["nq"] <= 0
  ):
    raise ValueError(
      "Strict restoration requires the bank's positive integer layout.nq"
    )
  sources, declarations, entries = (
    meta.get("sources"),
    semantics["sources"],
    meta.get("entries"),
  )
  if (
    not isinstance(sources, Mapping)
    or not sources
    or any(type(name) is not str or not name for name in sources)
    or not isinstance(declarations, Mapping)
    or set(declarations) != set(sources)
    or not isinstance(entries, list)
    or not entries
  ):
    raise ValueError(
      "Restore source inventory must exactly match nonempty bank sources/entries"
    )

  profiles = {}
  state_origins = {}
  receipt_sources = {}
  for name, source in sources.items():
    if not isinstance(source, Mapping):
      raise ValueError(f"Source{name} metadata must be a mapping")
    profiles[name] = _profile(source, f"Source{name}")
    profile, category, base, alpha = profiles[name]
    state_origin = source.get("source_state_origin")
    if state_origin not in (
      None,
      CONSTRUCTED_GOAL_STATE_ORIGIN,
      PARTIAL_CAPTURE_STATE_ORIGIN,
    ):
      raise ValueError(f"Source {name} has an unsupported source_state_origin")
    state_origins[name] = state_origin
    constructed_goal = state_origin == CONSTRUCTED_GOAL_STATE_ORIGIN
    partial_capture = state_origin == PARTIAL_CAPTURE_STATE_ORIGIN
    if partial_capture and profile == "nominal":
      raise ValueError(
        "Nominal sources retain compiled-template restoration provenance"
      )
    if not constructed_goal and "source_goal_report_sha256" in source:
      raise ValueError(
        f"Source {name} goal-report provenance requires a constructed-terminal marker"
      )
    if not partial_capture and "captured_reports" in source:
      raise ValueError(
        f"Source {name} capture inventory requires a partial-capture marker"
      )
    recorded = constructed_goal or partial_capture or profile == "nominal"
    declaration = declarations[name]
    keys = {
      "origin",
      "source_template_model_mjb_sha256",
      "source_qpos0_float32",
      "source_equality",
      "historical_meaninertia_recorded",
    }
    if recorded:
      keys.add("meaninertia_float32")
    if constructed_goal:
      keys.add("source_goal_report_sha256")
    if partial_capture:
      keys.add("captured_reports")
    if not isinstance(declaration, Mapping) or set(declaration) != keys:
      raise ValueError(f"Source{name} has missing/extra restoration declarations")
    template_sha = source.get("source_template_model_mjb_sha256")
    if (
      not _sha256(template_sha)
      or declaration["source_template_model_mjb_sha256"] != template_sha
    ):
      raise ValueError(
        f"Source{name} template SHA256 is missing, invalid or mismatched"
      )
    goal_report_sha = source.get("source_goal_report_sha256")
    if constructed_goal and (
      not _sha256(goal_report_sha)
      or declaration["source_goal_report_sha256"] != goal_report_sha
    ):
      raise ValueError(
        f"Source {name} goal-report SHA256 is missing, invalid or mismatched"
      )
    origin = (
      CONSTRUCTED_GOAL_ORIGIN
      if constructed_goal
      else (
        PARTIAL_CAPTURE_ORIGIN
        if partial_capture
        else (NOMINAL_ORIGIN if recorded else RECONSTRUCTED_ORIGIN)
      )
    )
    if (
      declaration["origin"] != origin
      or declaration["historical_meaninertia_recorded"] is not recorded
    ):
      raise ValueError(f"Source{name} misrepresents the origin of its solver statistic")
    qpos0 = declaration["source_qpos0_float32"]
    if not isinstance(qpos0, list) or len(qpos0) != layout["nq"]:
      raise ValueError(f"Source {name} qpos0 must match layout.nq")
    qpos0 = [_float32(value, f"Source {name} qpos0") for value in qpos0]
    equality = _source_equality(
      declaration["source_equality"], scope["neq"], f"Source {name}"
    )
    meaninertia = (
      _float32(
        declaration["meaninertia_float32"],
        "Recorded meaninertia_float32",
        positive=True,
      )
      if recorded
      else None
    )
    captured_reports = {}
    available_ticks = []
    if partial_capture:
      captured_reports = _capture_inventory(
        source.get("captured_reports"), f"Source {name}"
      )
      declared_captures = _capture_inventory(
        declaration["captured_reports"], f"Declaration {name}"
      )
      if declared_captures != captured_reports:
        raise ValueError(f"Source {name} declaration capture inventory differs")
      if any(
        record["meaninertia_float32"] != meaninertia
        for record in captured_reports.values()
      ):
        raise ValueError(
          f"Source {name} capture meaninertia differs from its shared recorded statistic"
        )
      available_ticks = source.get("available_start_control_ticks")
      if (
        not isinstance(available_ticks, list)
        or any(type(tick) is not int for tick in available_ticks)
        or available_ticks
        != sorted((int(tick) for tick in captured_reports), reverse=True)
      ):
        raise ValueError(
          f"Source {name} available capture ticks differ from its inventory"
        )
    receipt_sources[name] = {
      "profile": profile,
      "curriculum_profile": category,
      "base_profile": base,
      "contraction_alpha": alpha,
      "origin": origin,
      "source_template_model_mjb_sha256": template_sha,
      "source_qpos0_float32": qpos0,
      "source_equality": equality,
      "historical_meaninertia_recorded": recorded,
      "meaninertia_float32": meaninertia,
      **(
        {
          "source_state_origin": state_origin,
          "source_goal_report_sha256": goal_report_sha,
        }
        if constructed_goal
        else {}
      ),
      **(
        {
          "source_state_origin": state_origin,
          "captured_reports": captured_reports,
          "available_start_control_ticks": list(available_ticks),
        }
        if partial_capture
        else {}
      ),
    }

  referenced = set()
  referenced_captures: dict[str, set[int]] = {}
  for entry in entries:
    if not isinstance(entry, Mapping) or not isinstance(entry.get("source_name"), str):
      raise ValueError("Entry must declare a valid source_name")
    name = entry["source_name"]
    if name not in profiles or _profile(entry, f"Entry for{name}") != profiles[name]:
      raise ValueError("Entry source/profile differs from its declared source world")
    if entry.get("source_state_origin") != state_origins[name]:
      raise ValueError(
        "Entry source_state_origin differs from its declared source world"
      )
    if "source_goal_report_sha256" in entry and (
      state_origins[name] != CONSTRUCTED_GOAL_STATE_ORIGIN
      or not _sha256(entry["source_goal_report_sha256"])
      or entry["source_goal_report_sha256"]
      != receipt_sources[name].get("source_goal_report_sha256")
    ):
      raise ValueError(
        "Entry goal-report SHA256 differs from its declared source world"
      )
    if state_origins[name] == PARTIAL_CAPTURE_STATE_ORIGIN:
      tick = entry.get("start_control_tick")
      captures = receipt_sources[name]["captured_reports"]
      if type(tick) is not int or str(tick) not in captures:
        raise ValueError("Entry start tick lacks an actual partial capture")
      record = captures[str(tick)]
      if any(
        entry.get(entry_key) != record[capture_key]
        for entry_key, capture_key in (
          ("source_capture_report_sha256", "capture_report_sha256"),
          ("source_capture_state_sha256", "capture_state_sha256"),
          ("kind", "kind"),
        )
      ):
        raise ValueError(
          "Entry report/state/kind differs from its actual partial capture"
        )
      referenced_captures.setdefault(name, set()).add(tick)
    elif any(
      key in entry
      for key in ("source_capture_report_sha256", "source_capture_state_sha256")
    ):
      raise ValueError("Entry capture provenance requires a partial-capture source")
    referenced.add(name)
  if referenced != set(sources):
    raise ValueError(
      "Entry source inventory differs from the restoration source inventory"
    )
  for name, ticks in referenced_captures.items():
    if ticks != set(receipt_sources[name]["available_start_control_ticks"]):
      raise ValueError("Entry capture ticks differ from their source inventory")
  return {
    "contract": CONTRACT,
    "mode": "strict_recorded",
    "strict_recorded_restore": True,
    "model_field_restore": "authoritative_recorded_fields_preserved",
    "solver_meaninertia_restore": "per_source_declared_origin",
    "historical_exactness_claim": False,
    "authoritative_model_fields": fields,
    "model_scope": dict(scope),
    "sources": receipt_sources,
  }


def source_meaninertia(meta: Mapping[str, Any]) -> dict[str, float | None]:
  """Return recorded template/report values or None after strict validation.

  This convenience view uses the bank's advertised inventory. A model importer
  must additionally validate against its own expected model_fields inventory.
  """
  if not isinstance(meta, Mapping):
    raise ValueError("Restoration metadata must be a mapping")
  receipt = validate_restore_metadata(meta, meta.get("model_fields", ()), strict=True)
  return {
    name: source["meaninertia_float32"] for name, source in receipt["sources"].items()
  }
