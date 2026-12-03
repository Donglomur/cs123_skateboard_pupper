"""Paired recorded physical worlds/states for mount training; no replay claim.

Extraction runs no inference or physics. Solver warmstarts, RNG and noisy sensor
history are absent. Never transplant a nominal contact pose onto a changed deck.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from skateboard.caster_mount.controller_runtime import yaw
from skateboard.caster_mount.metrics import CRITERIA
from skateboard.caster_mount.prepared_entry import (
  JOINT_NAMES,
  PreparedEntryMotionCommand,
  file_sha256,
  model_layout,
)
from skateboard.caster_mount.robust_model_restore import RecordedModelRestorer
from skateboard.caster_mount.robust_reset_control import ResetControlWriteGate
from skateboard.caster_mount.robust_restore_metadata import validate_restore_metadata

from mjlab.envs.mdp.actions.actions import JointPositionAction
from mjlab.managers.event_manager import (
  EventTermCfg,
  RecomputeLevel,
  requires_model_fields,
)
from mjlab.tasks.tracking.mdp.commands import MotionCommand, MotionCommandCfg

CONTRACT = "caster_robust_entry_v1"
CONTRACT_V2 = "caster_robust_entry_v2"
SUCCESSFUL_START_LEVELS_S = (15.0, 12.0, 9.0, 6.0, 3.0, 0.0)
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
STATE_SHAPES = {
  "qpos": (32,),
  "qvel": (30,),
  "joint_target": (12,),
  "action_history": (3, 12),
  "encoder_bias": (12,),
  "yaw_offset": (),
  "reference_translation": (3,),
  "motor_history": (9, 12),
  "start_control_tick": (),
  "mocap_pos": (1, 3),
  "mocap_quat": (1, 4),
}
SOURCE_HARNESS = "71915695a54299ca93c113cd4e03136e5db73ad01788eb8f3161616e883955da"
SOURCE_RUNTIME = "6ba115fd18f8792cc5d358672b7312d5de494498554ed2c6f86d043bed6a7b43"
CAPTURE_HARNESS = "9c5cd504489c4fac92592cc6db81fe9b76eede6a9be836c27443e97ec322a27d"
CONTRACTION_SOURCE = "bb2ed7044616a5be6ab2567613980e508654014be0bfd4d0dee89a49d6a5fe02"
Selector = Callable[[Any, torch.Tensor], torch.Tensor]


def entry_curriculum_profile(entry: Mapping[str, Any]) -> str:
  """Training category is explicit; it never renames the recorded distribution."""
  actual = entry["profile"]
  category = entry.get("curriculum_profile", actual)
  if actual in {"nominal", "prepared"} and category == actual:
    return category
  alpha = entry.get("contraction_alpha")
  if (
    actual == "prepared_contracted"
    and category == "prepared"
    and entry.get("base_profile") == "prepared"
    and isinstance(alpha, (int, float))
    and not isinstance(alpha, bool)
    and np.isfinite(alpha)
    and 0 <= alpha < 1
  ):
    return category
  raise ValueError("Unsupported or relabeled source profile/category")


def _digest(value: Any) -> bool:
  return (
    isinstance(value, str)
    and len(value) == 64
    and all(c in "0123456789abcdef" for c in value)
  )


def source_profile_metadata(report: Mapping[str, Any]) -> dict:
  profile = report["profile"]
  info = {"profile": profile, "curriculum_profile": profile}
  contraction = report.get("prepared_contraction")
  if profile == "prepared_contracted":
    if (
      not isinstance(contraction, dict)
      or contraction.get("contract") != "caster_prepared_contraction_v1"
      or contraction.get("source_sha256") != CONTRACTION_SOURCE
      or contraction.get("applied_before_first_reset") is not True
      or contraction.get("state_transplant") is not False
      or report.get("base_profile") != "prepared"
      or not all(
        _digest(contraction.get(k))
        for k in (
          "compiled_primary_sha256",
          "prepared_draw_sha256",
          "contracted_primary_sha256",
        )
      )
    ):
      raise ValueError("Missing or changed contracted-world provenance")
    info.update(
      curriculum_profile="prepared",
      base_profile="prepared",
      contraction_alpha=contraction.get("alpha"),
      prepared_contraction=contraction,
    )
  elif contraction is not None or report.get("base_profile") is not None:
    raise ValueError("Contraction provenance cannot be labeled nominal/full prepared")
  entry_curriculum_profile(info)
  return info


def validate_source_report(
  report: Mapping[str, Any], policy_sha: str, *, successful_trajectory: bool
) -> dict:
  """Validate frozen execution and, for v2, an actually successful full sequence."""
  info = source_profile_metadata(report)
  expected_harnesses = (
    {SOURCE_HARNESS, CAPTURE_HARNESS} if successful_trajectory else {SOURCE_HARNESS}
  )
  if (
    report["mount_kind"] != "learned_exported_policy"
    or report["harness_source_sha256"] not in expected_harnesses
    or report["runtime_source_sha256"] != SOURCE_RUNTIME
    or report["policies"]["mount"]["sha256"] != policy_sha
  ):
    raise ValueError(
      "Source policy/controller hashes or learned-actor contract changed"
    )
  if info["profile"] == "prepared_contracted" and (
    not successful_trajectory or report["harness_source_sha256"] != CAPTURE_HARNESS
  ):
    raise ValueError("Contracted sources require successful v2 captured trajectories")
  if (
    report["failure"] is not None
    or not report["no_reset_after_initialization"]
    or any(report["reset_ever"])
  ):
    raise ValueError("Runtime failure or reset invalidates source")
  if (
    report["contract"],
    report["control_hz"],
    report["physics_hz"],
    report["actuator_delay_steps"],
    report["decimation"],
  ) != ("caster_controller_sequence_v2", 52, 520, 8, 10):
    raise ValueError("Source timing contract changed")
  if successful_trajectory:
    hold = report["terminal_hold"]
    if (
      report["pass"] is not True
      or report["learned_goal_pass"] is not True
      or report["require_ride"] is not True
      or report["trials"] != 1
      or report["passed"] != 1
      or report["pass_per_trial"] != [True]
      or report["failure_reasons"] != [[]]
      or report.get("physical_stop") is not None
      or report["criteria"] != asdict(CRITERIA)
      or hold["criteria"] != asdict(CRITERIA)
      or hold["pass"] is not True
      or hold["hold_duration_s"] + 1e-8 < CRITERIA.minimum_hold_s
      or min(hold["hold_terminal_ready_s"]) + 1e-8 < CRITERIA.terminal_ready_dwell_s
      or min(report["ride_duration_s"]) + 1e-8 < CRITERIA.minimum_ride_s
      or (report["approach_required"] and report["approach_pass"] is not True)
      or any(
        any(report[k])
        for k in (
          "joint_limit_ever",
          "shell_collision_ever",
          "tipped_ever",
          "nonfinite_ever",
        )
      )
      or max(report["torque_saturated_fraction"]) > CRITERIA.maximum_saturated_fraction
    ):
      raise ValueError(
        "Successful trajectory requires unchanged strict full-sequence PASS"
      )
  return info


def load_verified_source_report(
  directory: Path,
  policy_sha: str,
  *,
  successful_trajectory: bool,
  expected_report_sha256: str | None = None,
) -> tuple[dict, dict]:
  """Pin the report externally, then verify every paired artifact it names."""
  report_path = directory / "report.json"
  if successful_trajectory and not _digest(expected_report_sha256):
    raise ValueError("Successful source requires an expected report SHA256")
  if (
    expected_report_sha256 is not None
    and file_sha256(report_path) != expected_report_sha256
  ):
    raise ValueError("Changed source report")
  report = json.loads(report_path.read_text())
  info = validate_source_report(
    report, policy_sha, successful_trajectory=successful_trajectory
  )
  for name in ("trace.npz", "template_model.mjb", "model_fields.npz"):
    expected = report["artifacts"][name]["sha256"]
    if not _digest(expected) or file_sha256(directory / name) != expected:
      raise ValueError(f"Changed source artifact: {name}")
  return report, info


def array_sha256(value: np.ndarray) -> str:
  a = np.ascontiguousarray(value)
  return hashlib.sha256(
    str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()
  ).hexdigest()


def physical_layout(model: Any) -> dict:
  return {
    **model_layout(model),
    "nbody": int(model.nbody),
    "ngeom": int(model.ngeom),
    "nu": int(model.nu),
    "nmocap": int(model.nmocap),
    "na": int(model.na),
    "body_names": [model.body(i).name for i in range(model.nbody)],
    "geom_names": [model.geom(i).name for i in range(model.ngeom)],
    "actuator_names": [model.actuator(i).name for i in range(model.nu)],
    "geom_bodyid": model.geom_bodyid.tolist(),
    "geom_type": model.geom_type.tolist(),
    "actuator_trnid": model.actuator_trnid.tolist(),
    "fixed_geometry": {
      k: np.round(getattr(model, k), 10).tolist()
      for k in ("geom_size", "jnt_axis", "jnt_pos", "body_pos", "body_quat")
    },
  }


def first_prefix_failure(trace: Mapping[str, np.ndarray]) -> int | None:
  n = len(trace["time_s"])
  bad = np.zeros(n, dtype=bool)
  for key in ("body_collision", "physics_joint_limit_ever", "physics_nonfinite_ever"):
    bad |= np.asarray(trace[key], dtype=bool)
  bad |= np.max(abs(trace["robot_tilt"]), axis=1) > CRITERIA.maximum_robot_tilt_rad
  bad |= np.max(abs(trace["board_tilt"]), axis=1) > CRITERIA.maximum_board_tilt_rad
  for key in (
    "qpos",
    "qvel",
    "encoder_bias",
    "joint_target_substeps",
    "unlagged_physical_joint_target_substeps",
    "faded_action",
  ):
    bad |= ~np.isfinite(trace[key]).reshape(n, -1).all(axis=1)
  if "reset" in trace:
    bad |= np.asarray(trace["reset"], dtype=bool).reshape(n, -1).any(axis=1)
  ids = np.flatnonzero(bad)
  return int(ids[0]) if len(ids) else None


def _boundary(times: np.ndarray, seconds: float) -> int:
  ids = np.flatnonzero(np.isclose(times, seconds, atol=1e-9, rtol=0))
  if len(ids) != 1:
    raise ValueError(f"Missing exact recorded boundary {seconds}s")
  return int(ids[0])


def read_robust_bank(
  path: Path, *, require_strict_restore: bool = False
) -> tuple[dict, dict[str, np.ndarray]]:
  with np.load(path, allow_pickle=False) as z:
    meta = json.loads(str(z["metadata_json"].item()))
    arrays = {k: z[k].copy() for k in z.files if k != "metadata_json"}
  if meta.get("contract") == "caster_partial_reverse_entry_v1":
    # This distinct contract admits actual variable motor histories and pinned
    # capture statistics. Legacy v1/v2 validation below remains unchanged.
    from skateboard.caster_mount.robust_partial_bank import validate_partial_bank

    return validate_partial_bank(
      meta,
      arrays,
      model_fields=MODEL_FIELDS,
      state_shapes=STATE_SHAPES,
      joint_names=JOINT_NAMES,
    )
  if meta.get("contract") not in {CONTRACT, CONTRACT_V2} or meta.get(
    "model_fields"
  ) != list(MODEL_FIELDS):
    raise ValueError("Unknown robust entry contract/model fields")
  n = len(meta["entries"])
  if n < 1 or tuple(meta["joint_names"]) != JOINT_NAMES:
    raise ValueError("Empty bank or different joint ordering")
  if (meta.get("control_hz"), meta.get("physics_hz"), meta.get("motor_lag")) != (
    52,
    520,
    8,
  ):
    raise ValueError("Bank must preserve52/520Hz and fixed8-step delay")
  expected = {
    **STATE_SHAPES,
    **{f"model__{k}": tuple(meta["model_shapes"][k]) for k in MODEL_FIELDS},
  }
  if set(arrays) != set(expected) or set(arrays) != set(meta["array_sha256"]):
    raise ValueError("Bank array inventory changed")
  for key, shape in expected.items():
    a = arrays[key]
    if a.shape != (n, *shape) or not np.isfinite(a).all():
      raise ValueError(f"Invalid finite bank shape: {key}")
    if array_sha256(a) != meta["array_sha256"][key]:
      raise ValueError(f"Bank content hash mismatch: {key}")
  if arrays["start_control_tick"].dtype.kind not in "iu":
    raise ValueError("Reference ticks must remain integers")
  for i, entry in enumerate(meta["entries"]):
    tick = int(arrays["start_control_tick"][i])
    if (
      tick < 0
      or tick > 780
      or entry["start_control_tick"] != tick
      or entry["start_elapsed_s"] != tick / 52
    ):
      raise ValueError("Bank reference clock/metadata mismatch")
    if entry["next_reference_frame"] != tick * 50 // 52:
      raise ValueError("Bank next reference frame mismatch")
    failure = entry["first_failure_boundary_s"]
    if failure is not None and entry["source_boundary_s"] >= failure:
      raise ValueError("Bank starts at/after source physical failure")
    if meta["contract"] == CONTRACT and entry["profile"] not in {"nominal", "prepared"}:
      raise ValueError("Unsupported source profile")
    entry_curriculum_profile(entry)
  if meta["contract"] == CONTRACT_V2:
    _validate_successful_bank_metadata(meta)
  # A world ID may vary in state/phase only, never in its physical parameters.
  source_rows: dict[str, int] = {}
  for i, entry in enumerate(meta["entries"]):
    name = entry["source_name"]
    previous = source_rows.setdefault(name, i)
    if any(
      not np.array_equal(arrays[f"model__{k}"][i], arrays[f"model__{k}"][previous])
      for k in MODEL_FIELDS
    ):
      raise ValueError("One source world has inconsistent paired model fields")
  physical = arrays["joint_target"] - arrays["encoder_bias"]
  if not np.allclose(arrays["motor_history"], physical[:, None, :], atol=2e-6, rtol=0):
    raise ValueError("Physical motor queue differs from command minus bias")
  validate_restore_metadata(meta, MODEL_FIELDS, strict=require_strict_restore)
  return meta, arrays


def _validate_successful_bank_metadata(meta: Mapping[str, Any]) -> None:
  if meta.get("prepared_start_levels_s") != list(SUCCESSFUL_START_LEVELS_S):
    raise ValueError(
      "Successful bank must declare the six recorded reverse-start levels"
    )
  source_names = {e["source_name"] for e in meta["entries"]}
  if set(meta["sources"]) != source_names:
    raise ValueError("Successful bank source inventory differs from entries")
  for name, source in meta["sources"].items():
    profile_info = source_profile_metadata(source)
    if any(
      source.get(k) != profile_info.get(k)
      for k in ("profile", "curriculum_profile", "base_profile", "contraction_alpha")
    ):
      raise ValueError(
        "Source distribution metadata disagrees with contraction receipt"
      )
    if (
      source.get("source_full_sequence_pass") is not True
      or source.get("first_failure_boundary_s") is not None
      or source.get("source_harness_sha256") not in {SOURCE_HARNESS, CAPTURE_HARNESS}
      or source.get("source_runtime_sha256") != SOURCE_RUNTIME
      or source.get("source_policy_sha256") != meta["source_policy_sha256"]
      or not all(
        _digest(source.get(k))
        for k in (
          "source_report_sha256",
          "source_trace_npz_sha256",
          "source_template_model_mjb_sha256",
          "source_model_fields_npz_sha256",
        )
      )
    ):
      raise ValueError("Successful bank source provenance changed")
    if (
      source["profile"] == "prepared_contracted"
      and source["source_harness_sha256"] != CAPTURE_HARNESS
    ):
      raise ValueError("Contracted bank source used an unsupported harness")
    entries = [e for e in meta["entries"] if e["source_name"] == name]
    levels = [e["start_elapsed_s"] for e in entries]
    if sorted(levels) != sorted(SUCCESSFUL_START_LEVELS_S):
      raise ValueError("Each successful source needs all six recorded start levels")
    for entry in entries:
      if entry.get("first_failure_boundary_s") is not None or any(
        entry.get(k) != source.get(k)
        for k in ("profile", "curriculum_profile", "base_profile", "contraction_alpha")
      ):
        raise ValueError("Entry distribution metadata differs from its source world")


def extract_robust_bank(
  sources: Mapping[str, Path],
  output: Path,
  *,
  mount_policy: Path,
  start_seconds: Sequence[float] = (0.0, 3.0),
  source_origins: Mapping[str, Sequence[float]] | None = None,
  successful_trajectories: bool = False,
  source_report_sha256: Mapping[str, str] | None = None,
) -> dict:
  """Read original artifacts, validating each world's model and clean prefix."""
  import mujoco

  output = Path(output)
  if output.exists():
    raise FileExistsError(output)
  policy = json.loads(Path(mount_policy).read_text())
  policy_sha = file_sha256(Path(mount_policy))
  if (policy["kp"], policy["kd"], policy["action_scale"]) != (5.5, 0.25, 0.75):
    raise ValueError("Changed frozen policy gain/action contract")
  ticks = [round(float(s) * 52) for s in start_seconds]
  if (
    not ticks
    or len(set(ticks)) != len(ticks)
    or any(
      t < 0 or t > 780 or abs(t / 52 - s) > 1e-10
      for t, s in zip(ticks, start_seconds, strict=True)
    )
  ):
    raise ValueError("Starts must be distinct recorded52Hz boundaries within motion")
  if successful_trajectories and sorted(start_seconds) != sorted(
    SUCCESSFUL_START_LEVELS_S
  ):
    raise ValueError("Successful v2 extraction requires all six recorded start levels")
  if source_report_sha256 is not None and set(source_report_sha256) != set(sources):
    raise ValueError("Expected report SHA inventory differs from selected sources")
  rows: dict[str, list] = {
    k: [] for k in (*STATE_SHAPES, *(f"model__{k}" for k in MODEL_FIELDS))
  }
  entries, provenance, layout = [], {}, None
  for source_name, directory in sources.items():
    directory = Path(directory)
    r, profile_info = load_verified_source_report(
      directory,
      policy_sha,
      successful_trajectory=successful_trajectories,
      expected_report_sha256=(source_report_sha256 or {}).get(source_name),
    )
    model = mujoco.MjModel.from_binary_path(str(directory / "template_model.mjb"))
    this_layout = physical_layout(model)
    if (
      this_layout["nq"],
      this_layout["nv"],
      this_layout["nmocap"],
      this_layout["na"],
    ) != (32, 30, 1, 0):
      raise ValueError("Unsupported physical scene dimensions")
    if layout is not None and this_layout != layout:
      raise ValueError("Different physical layouts/invariant geometry")
    layout = this_layout
    with np.load(directory / "model_fields.npz", allow_pickle=False) as z:
      if not set(z.files).issubset(MODEL_FIELDS):
        raise ValueError("Unrecognized randomized fields")
      world = {
        k: np.asarray(z[k] if k in z else getattr(model, k), dtype=np.float32).copy()
        for k in MODEL_FIELDS
      }
    if not all(np.isfinite(a).all() for a in world.values()):
      raise ValueError("Nonfinite model fields")
    with np.load(directory / "trace.npz", allow_pickle=False) as z:
      trace = {k: z[k].copy() for k in z.files}
    if np.any(trace["teacher_sample_index"] != -1):
      raise ValueError("Teacher states are not deployed actor states")
    origin = np.asarray(
      (source_origins or {}).get(source_name, (0.0, 0.0, 0.0)), dtype=np.float32
    )
    if (
      origin.shape != (3,)
      or not np.isfinite(origin).all()
      or not np.allclose(trace["initial_qpos"][:2], origin[:2], atol=1e-7)
    ):
      raise ValueError("Source environment origin unverified")
    failure_index = first_prefix_failure(trace)
    failure_time = (
      None if failure_index is None else float(trace["time_s"][failure_index])
    )
    if successful_trajectories and (
      failure_index is not None
      or len(trace["time_s"]) != r["control_steps"]
      or not np.isclose(trace["time_s"][-1], r["timeline_s"]["stop"], atol=1e-9, rtol=0)
    ):
      raise ValueError(
        "Successful source trace is incomplete or contains a strict failure"
      )
    start = r["timeline_s"]["mount_motion_start"]
    latch = _boundary(trace["time_s"], r["timeline_s"]["circle"] + 2)
    frame_zero = _boundary(trace["time_s"], start)
    yaw_offset = yaw(trace["qpos"][latch, 3:7]) - yaw(
      np.asarray(policy["motion"]["anchor_quat_wxyz"][0])
    )
    translation = np.r_[trace["qpos"][frame_zero, :2] - origin[:2], 0.0].astype(
      np.float32
    )
    provenance[source_name] = {
      **profile_info,
      "source_report_sha256": file_sha256(directory / "report.json"),
      **{
        f"source_{name.replace('.', '_')}_sha256": file_sha256(directory / name)
        for name in ("trace.npz", "template_model.mjb", "model_fields.npz")
      },
      "source_harness_sha256": r["harness_source_sha256"],
      "source_runtime_sha256": r["runtime_source_sha256"],
      "source_origin": origin.tolist(),
      "source_policy_sha256": policy_sha,
      "first_failure_boundary_s": failure_time,
    }
    if successful_trajectories:
      provenance[source_name]["source_full_sequence_pass"] = True
    for tick in ticks:
      seconds, boundary_s = tick / 52, start + tick / 52
      i = _boundary(trace["time_s"], boundary_s)
      if i < 2 or (failure_index is not None and i >= failure_index):
        raise ValueError(f"{source_name} start{seconds}s at/after first strict failure")
      if trace["controller_mode"][i] != "mount" or trace["controller_stage"][i] not in {
        "fade",
        "active",
      }:
        raise ValueError("Entry must be a held mount boundary")
      if int(trace["motion_frame"][i]) != max(0, (tick - 1) * 50 // 52):
        raise ValueError("Recorded phase differs from integer52Hz reference clock")
      target, bias = trace["joint_target"][i], trace["encoder_bias"][i]
      substeps, physical = (
        trace["joint_target_substeps"][i],
        trace["unlagged_physical_joint_target_substeps"][i],
      )
      if (
        substeps.shape != (10, 12)
        or not np.allclose(substeps, target, atol=2e-6, rtol=0)
        or not np.allclose(physical, substeps - bias, atol=2e-6, rtol=0)
      ):
        raise ValueError("Cannot reconstruct held physical motor queue")
      saturation = float(
        trace["saturated_physics_samples"][i] / trace["physics_samples"][i]
      )
      if saturation > CRITERIA.maximum_saturated_fraction:
        raise ValueError("Prefix already exceeds torque-saturation budget")
      qpos = trace["qpos"][i].copy()
      for address in (0, 19):
        qpos[address : address + 3] -= origin
      values = {
        "qpos": qpos,
        "qvel": trace["qvel"][i],
        "joint_target": target,
        "action_history": trace["faded_action"][[i, i - 1, i - 2]],
        "encoder_bias": bias,
        "yaw_offset": yaw_offset,
        "reference_translation": translation,
        "motor_history": physical[-9:].copy(),
        "start_control_tick": tick,
        "mocap_pos": [[0.0, 0.0, -0.01]],
        "mocap_quat": [[1.0, 0.0, 0.0, 0.0]],
      }
      for key, value in values.items():
        rows[key].append(value)
      for key, value in world.items():
        rows[f"model__{key}"].append(value)
      entries.append(
        {
          "source_name": source_name,
          **{k: v for k, v in profile_info.items() if k != "prepared_contraction"},
          "start_elapsed_s": seconds,
          "start_control_tick": tick,
          "next_reference_frame": tick * 50 // 52,
          "source_boundary_s": boundary_s,
          "source_trace_index": i,
          "yaw_latch_boundary_s": r["timeline_s"]["circle"] + 2,
          "first_failure_boundary_s": failure_time,
          "prefix_torque_saturated_fraction": saturation,
        }
      )
  values = {
    k: np.asarray(v, dtype=np.int64 if k == "start_control_tick" else np.float32)
    for k, v in rows.items()
  }
  meta = {
    "contract": CONTRACT_V2 if successful_trajectories else CONTRACT,
    "entries": entries,
    "sources": provenance,
    "layout": layout,
    "model_fields": list(MODEL_FIELDS),
    "model_shapes": {k: list(values[f"model__{k}"].shape[1:]) for k in MODEL_FIELDS},
    "joint_names": list(JOINT_NAMES),
    "control_hz": 52,
    "physics_hz": 520,
    "motor_lag": 8,
    "source_policy_sha256": policy_sha,
    "default_joint_pos": policy["default_joint_pos"],
    "action_scale": policy["action_scale"],
    "kp": policy["kp"],
    "kd": policy["kd"],
    "motion_joint_pos_sha256": hashlib.sha256(
      np.asarray(policy["motion"]["joint_pos"], dtype=np.float32).tobytes()
    ).hexdigest(),
    "array_sha256": {k: array_sha256(v) for k, v in values.items()},
    "missing_state": [
      "qacc_warmstart",
      "RNG_state",
      "noisy_IMU_delay_history",
      "original_mocap_pose",
    ],
    "missing_state_handling": "Normal solver reset; sensor histories backfill fresh observation; disabled wheel stops reconstructed with tops1cm below floor.",
    "reference_translation": "Privileged bodyXY anchored at original frame0 entry, never suffix position; frozen actor orientation/q/qd unchanged.",
    "scope": "Paired recorded model/state initialization, not bitwise continuation; replicated rows are not independent hardware draws.",
  }
  if successful_trajectories:
    meta["prepared_start_levels_s"] = list(SUCCESSFUL_START_LEVELS_S)
  output.parent.mkdir(parents=True, exist_ok=True)
  with output.open("xb") as f:
    np.savez_compressed(
      f,
      **cast(dict[str, Any], values),
      metadata_json=np.asarray(json.dumps(meta, sort_keys=True)),
    )
  read_robust_bank(output)
  return {"bank_sha256": file_sha256(output), **meta}


@torch.inference_mode()
def restore_motor_history(
  delay: Any, env_ids: torch.Tensor, history: torch.Tensor
) -> None:
  if delay.min_lag != 8 or delay.max_lag != 8 or history.shape != (len(env_ids), 9, 12):
    raise ValueError("Expected fixed8-step,12-joint chronological motor history")
  if not torch.isfinite(history).all():
    raise ValueError("Motor history must be finite")
  if (
    env_ids.ndim != 1
    or len(torch.unique(env_ids)) != len(env_ids)
    or (env_ids < 0).any()
    or (env_ids >= delay.batch_size).any()
  ):
    raise ValueError("Invalid motor-history environment rows")
  ring = delay._buffer
  if ring._buffer is None:
    with torch.inference_mode(False):
      ring._buffer = torch.zeros(
        (9, ring.batch_size, 12), device=delay.device, dtype=history.dtype
      )
  slots = (torch.arange(9, device=delay.device) + ring._pointer + 1) % 9
  ring._buffer[slots[:, None], env_ids[None, :]] = history.transpose(0, 1)
  ring._num_pushes[env_ids] = 9
  delay._current_lags[env_ids] = 8
  delay._step_count[env_ids] = 0


def advance_robust_clock(
  ticks: torch.Tensor, fresh: torch.Tensor, max_frame: int = 750
) -> torch.Tensor:
  ticks[~fresh] += 1
  fresh.zero_()
  return torch.div(ticks * 50, 52, rounding_mode="floor").clamp(max=max_frame)


@requires_model_fields(*MODEL_FIELDS, recompute=RecomputeLevel.set_const)
def declare_bank_model_fields(env: Any, env_ids: Any) -> None:
  """Expand primary/derived arrays before command construction and graph use."""
  del env, env_ids


def ensure_per_world_meaninertia(sim: Any, num_envs: int) -> None:
  """Nested Warp solver statistics also need one value per physical world."""
  import warp as wp

  previous = sim.wp_model.stat.meaninertia
  if previous.shape == (num_envs,):
    return
  if previous.shape != (1,):
    raise ValueError("Unexpected solver meaninertia layout")
  sim.wp_model.stat.meaninertia = wp.full(
    (num_envs,),
    float(previous.numpy()[0]),
    dtype=previous.dtype,
    device=previous.device,
  )
  # Discard any previously cached nested Torch view of the old statistic.
  sim.model.clear_cache()
  # Captured step/forward graphs otherwise retain the old shared array address.
  sim.create_graph()


@dataclass(kw_only=True)
class RobustEntryMotionCommandCfg(MotionCommandCfg):
  bank_path: str
  entry_selector: Selector | None = None
  require_strict_restore: bool = False

  def build(self, env):
    return RobustEntryMotionCommand(self, env)


class RobustEntryMotionCommand(PreparedEntryMotionCommand):
  def __init__(self, cfg: RobustEntryMotionCommandCfg, env: Any):
    MotionCommand.__init__(self, cfg, env)
    self.bank_metadata, arrays = read_robust_bank(
      Path(cfg.bank_path), require_strict_restore=cfg.require_strict_restore
    )
    self.restore_semantics = validate_restore_metadata(
      self.bank_metadata, MODEL_FIELDS, strict=cfg.require_strict_restore
    )
    if self.restore_semantics["strict_recorded_restore"] and (
      any(getattr(env.sim.mj_model, name) != 0 for name in ("ntendon", "nflex"))
      or env.sim.mj_model.neq != self.restore_semantics["model_scope"]["neq"]
    ):
      raise ValueError(
        "Strict recorded model restore requires pinned JOINT equalities and no tendons/flex"
      )
    if physical_layout(env.sim.mj_model) != self.bank_metadata["layout"]:
      raise ValueError("Scene layout differs from recorded bank")
    if not set(MODEL_FIELDS).issubset(env.sim.expanded_fields):
      raise ValueError("Bank fields must be expanded before command construction")
    motion = self.motion.joint_pos.detach().cpu().numpy().astype(np.float32)
    if (
      hashlib.sha256(motion.tobytes()).hexdigest()
      != self.bank_metadata["motion_joint_pos_sha256"]
    ):
      raise ValueError("Motion reference changed")
    ensure_per_world_meaninertia(env.sim, self.num_envs)
    self.entry = {k: torch.as_tensor(v, device=self.device) for k, v in arrays.items()}
    self.entry_selector = cfg.entry_selector
    self._strict_model_restorer = (
      RecordedModelRestorer(
        self.bank_metadata, MODEL_FIELDS, num_envs=self.num_envs, device=self.device
      )
      if self.restore_semantics["strict_recorded_restore"]
      else None
    )
    self._reset_control_write = (
      ResetControlWriteGate(
        self.robot._builtin_group,
        num_envs=self.num_envs,
        resampling_time_range=cfg.resampling_time_range,
      )
      if self.restore_semantics["strict_recorded_restore"]
      else None
    )
    names = list(dict.fromkeys(e["source_name"] for e in self.bank_metadata["entries"]))
    self._bank_world_ids = torch.tensor(
      [names.index(e["source_name"]) for e in self.bank_metadata["entries"]],
      device=self.device,
    )
    self._restored_world_ids = torch.full(
      (self.num_envs,), -1, dtype=torch.long, device=self.device
    )
    self.selected_entry_ids = torch.zeros(
      self.num_envs, dtype=torch.long, device=self.device
    )
    self.reference_control_ticks = torch.zeros_like(self.selected_entry_ids)
    self.entry_start_s = torch.zeros(self.num_envs, device=self.device)
    self.entry_stage = torch.zeros_like(self.selected_entry_ids)
    self.entry_prepared = torch.zeros(
      self.num_envs, dtype=torch.bool, device=self.device
    )
    self._entry_fresh = torch.ones_like(self.entry_prepared)
    self._entry_yaw = torch.zeros(self.num_envs, 4, device=self.device)
    self._entry_yaw[:, 0] = 1
    self._entry_translation = torch.zeros(self.num_envs, 3, device=self.device)

  @property
  def reference_elapsed_s(self):
    return self.reference_control_ticks / 52.0

  @property
  def body_pos_w(self):
    value = super().body_pos_w
    return (
      value + self._entry_translation[:, None, :]
      if hasattr(self, "_entry_translation")
      else value
    )

  def set_entry_selector(self, selector: Selector) -> None:
    self.entry_selector = selector

  @torch.inference_mode()
  def _resample_command(self, env_ids: torch.Tensor):
    if self.entry_selector is None:
      raise ValueError("Explicit entry selector required; no hidden training mixture")
    gate = getattr(self, "_reset_control_write", None)
    if gate is not None:
      gate.assert_unarmed()
    self.restore_entries(
      env_ids,
      self.entry_selector(self, env_ids).to(device=self.device, dtype=torch.long),
    )
    if gate is not None:
      gate.arm(env_ids)

  @torch.inference_mode()
  def restore_entries(self, env_ids: torch.Tensor, ids: torch.Tensor) -> None:
    if (
      ids.shape != env_ids.shape
      or (ids < 0).any()
      or (ids >= len(self.bank_metadata["entries"])).any()
    ):
      raise ValueError("Invalid selected bank rows")
    if len(torch.unique(env_ids)) != len(env_ids):
      raise ValueError("Duplicate environment IDs")
    term = cast(JointPositionAction, self._env.action_manager.get_term("joint_pos"))
    if tuple(self.robot.joint_names[i] for i in term._target_ids) != JOINT_NAMES:
      raise ValueError("Action joints differ from bank")
    expected = torch.as_tensor(
      self.bank_metadata["default_joint_pos"], device=self.device
    )
    if float(term.scale) != 0.75 or not torch.allclose(
      cast(torch.Tensor, term.offset)[env_ids],
      expected.expand(len(ids), -1),
      atol=1e-6,
      rtol=0,
    ):
      raise ValueError("Action offset/scale differs from bank")
    for name in MODEL_FIELDS:
      tensor = getattr(self._env.sim.model, name)
      if tensor.shape[0] != self.num_envs or tuple(tensor.shape[1:]) != tuple(
        self.entry[f"model__{name}"].shape[1:]
      ):
        raise ValueError(f"Model field not expanded with bank layout: {name}")
    builtin = self.robot._builtin_group
    if builtin is None or len(builtin._delayed_groups) != 1:
      raise ValueError("Expected one fused12-joint delayed motor group")
    group = builtin._delayed_groups[0]
    if (
      group.target_attr != "joint_pos_target"
      or group.min_lag != 8
      or group.max_lag != 8
      or len(group.target_ids) != 12
    ):
      raise ValueError("Motor delay contract changed")
    strict_restorer = getattr(self, "_strict_model_restorer", None)
    if strict_restorer is not None:
      self.last_model_restore = strict_restorer.restore(
        self._env.sim.model,
        self._env.sim.mj_model,
        self.entry,
        env_ids,
        ids,
        recompute=lambda: self._env.sim.recompute_constants(RecomputeLevel.set_const),
      )
    else:
      world_ids = self._bank_world_ids[ids]
      changed = self._restored_world_ids[env_ids] != world_ids
      if changed.any():
        for name in MODEL_FIELDS:
          getattr(self._env.sim.model, name)[env_ids[changed]] = self.entry[
            f"model__{name}"
          ][ids[changed]]
        # Includes stat.meaninertia; no physics/history append. Repeated resets of
        # the same paired world skip this expensive all-world constant rebuild.
        self._env.sim.recompute_constants(RecomputeLevel.set_const)
        self._restored_world_ids[env_ids[changed]] = world_ids[changed]
    origins = self._env.scene.env_origins[env_ids]
    qpos = self.entry["qpos"][ids].clone()
    for address in (0, 19):
      qpos[:, address : address + 3] += origins
    self._env.sim.data.qpos[env_ids] = qpos
    self._env.sim.data.qvel[env_ids] = self.entry["qvel"][ids]
    self._env.sim.data.mocap_pos[env_ids] = (
      self.entry["mocap_pos"][ids] + origins[:, None, :]
    )
    self._env.sim.data.mocap_quat[env_ids] = self.entry["mocap_quat"][ids]
    bias = self.entry["encoder_bias"][ids]
    self.robot.data.encoder_bias[env_ids[:, None], term._target_ids] = bias
    history = self.entry["action_history"][ids]
    manager = self._env.action_manager
    (
      manager._action[env_ids],
      manager._prev_action[env_ids],
      manager._prev_prev_action[env_ids],
    ) = history[:, 0], history[:, 1], history[:, 2]
    term._raw_actions[env_ids] = history[:, 0]
    term._processed_actions[env_ids] = self.entry["joint_target"][ids]
    # Action term later subtracts bias; actuator memory already has physical targets.
    self.robot.data.joint_pos_target[env_ids[:, None], term._target_ids] = (
      self.entry["joint_target"][ids] - bias
    )
    order = torch.stack(
      [(term._target_ids == j).nonzero().squeeze() for j in group.target_ids]
    )
    restore_motor_history(
      group.delay_buffer, env_ids, self.entry["motor_history"][ids][:, :, order]
    )
    self.selected_entry_ids[env_ids] = ids
    self.reference_control_ticks[env_ids] = self.entry["start_control_tick"][ids]
    self.time_steps[env_ids] = (self.reference_control_ticks[env_ids] * 50 // 52).clamp(
      max=self.motion.time_step_total - 1
    )
    self.entry_start_s[env_ids] = self.reference_control_ticks[env_ids] / 52
    self.entry_stage[env_ids] = torch.round(self.entry_start_s[env_ids]).long()
    self.entry_prepared[env_ids] = torch.tensor(
      [
        entry_curriculum_profile(self.bank_metadata["entries"][i]) == "prepared"
        for i in ids.tolist()
      ],
      device=self.device,
    )
    offset = self.entry["yaw_offset"][ids]
    self._entry_yaw[env_ids] = 0
    self._entry_yaw[env_ids, 0] = torch.cos(offset / 2)
    self._entry_yaw[env_ids, 3] = torch.sin(offset / 2)
    self._entry_translation[env_ids] = self.entry["reference_translation"][ids]
    self._entry_fresh[env_ids] = True

  def compute(self, dt: float) -> None:
    if dt == 0.0:
      # Explicit subset env.reset performs a global zero-time compute. Neither
      # live rows nor freshly reset rows may consume a policy/reference tick.
      self._update_metrics()
      self._entry_fresh.zero_()
      self.update_relative_body_poses()
      return
    if abs(dt - 1 / 52) > 1e-10:
      raise ValueError("Robust clock requires one52Hz interval or zero-time reset")
    super().compute(dt)

  def _update_command(self):
    self.time_steps[:] = advance_robust_clock(
      self.reference_control_ticks, self._entry_fresh, self.motion.time_step_total - 1
    )
    self.update_relative_body_poses()


def configure_robust_entry(
  cfg: Any,
  bank_path: Path,
  selector: Selector | None = None,
  *,
  require_strict_restore: bool = False,
) -> dict:
  bank_path = Path(bank_path).expanduser().resolve()
  meta, _ = read_robust_bank(bank_path, require_strict_restore=require_strict_restore)
  restore_semantics = validate_restore_metadata(
    meta, MODEL_FIELDS, strict=require_strict_restore
  )
  if abs(cfg.sim.mujoco.timestep - 1 / 520) > 1e-10 or cfg.decimation != 10:
    raise ValueError("Robust entry requires deployed52/520Hz")
  if tuple(cfg.observations["actor"].terms) != (
    "command",
    "motion_anchor_ori_b",
    "base_ang_vel",
    "joint_pos",
    "joint_vel",
    "actions",
  ):
    raise ValueError("Unchanged69-input observation terms required")
  if any(
    a.delay_min_lag != 8 or a.delay_max_lag != 8
    for a in cfg.scene.entities["robot"].articulation.actuators
  ):
    raise ValueError("Fixed8-step motor delay required")
  kwargs = {
    f.name: getattr(cfg.commands["motion"], f.name) for f in fields(MotionCommandCfg)
  }
  kwargs.update(
    pose_range={},
    velocity_range={},
    joint_position_range=(0.0, 0.0),
    sampling_mode="start",
    resampling_time_range=(1e9, 1e9),
  )
  cfg.commands["motion"] = RobustEntryMotionCommandCfg(
    **kwargs,
    bank_path=str(bank_path),
    entry_selector=selector,
    require_strict_restore=bool(restore_semantics["strict_recorded_restore"]),
  )
  removed = sorted(cfg.events)
  cfg.events = {
    "robust_bank_fields": EventTermCfg(func=declare_bank_model_fields, mode="startup")
  }
  cfg.episode_length_s = 18.0
  return {
    "contract": meta["contract"],
    "bank_sha256": file_sha256(bank_path),
    "entries": len(meta["entries"]),
    "source_policy_sha256": meta["source_policy_sha256"],
    "control_hz": 52,
    "physics_hz": 520,
    "removed_unpaired_events": removed,
    "paired_model_state": True,
    "restore_semantics": restore_semantics,
    "reset_actuator_write": (
      "caster_strict_reset_control_write_v1: current lag8 without append/RNG/counter mutation"
      if restore_semantics["strict_recorded_restore"]
      else "legacy default all-world append on reset"
    ),
    "missing_state": meta["missing_state"],
    "reference_terminal_frame_clamped": True,
    "fresh_sensor_history": meta["missing_state_handling"],
    **(
      {
        "prepared_start_control_ticks": list(meta["prepared_start_control_ticks"]),
        "prepared_start_levels_s": list(meta["prepared_start_levels_s"]),
        "source_available_start_control_ticks": {
          name: list(source["available_start_control_ticks"])
          for name, source in meta["sources"].items()
        },
        "admission_policy": meta["admission_policy"],
        "full_start_qualification": False,
      }
      if meta["contract"] == "caster_partial_reverse_entry_v1"
      else {}
    ),
  }


def main(argv=None):
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument(
    "--source", action="append", required=True, help="source_name=controller_directory"
  )
  p.add_argument("--mount-policy", type=Path, required=True)
  p.add_argument("--start-seconds", type=float, nargs="+", default=[0.0, 3.0])
  p.add_argument(
    "--successful-trajectories",
    action="store_true",
    help="Write v2 from strict full-PASS sources at all six recorded start levels",
  )
  p.add_argument(
    "--source-report-sha256",
    action="append",
    default=[],
    help="source_name=expected_report_sha256; required for every v2 source",
  )
  p.add_argument("--output", type=Path, required=True)
  args = p.parse_args(argv)
  sources = dict(s.split("=", 1) for s in args.source)
  if len(sources) != len(args.source):
    raise ValueError("Duplicate source names")
  report_hashes = dict(s.split("=", 1) for s in args.source_report_sha256)
  if len(report_hashes) != len(args.source_report_sha256):
    raise ValueError("Duplicate source report hashes")
  print(
    json.dumps(
      extract_robust_bank(
        {k: Path(v) for k, v in sources.items()},
        args.output,
        mount_policy=args.mount_policy,
        start_seconds=args.start_seconds,
        successful_trajectories=args.successful_trajectories,
        source_report_sha256=report_hashes or None,
      ),
      indent=2,
    )
  )


if __name__ == "__main__":
  main()
