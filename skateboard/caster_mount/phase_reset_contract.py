"""Pure provenance contract for a newly captured phase12.5 training reset.

This validates a pre-inference capture, not the later suffix outcome. A reset
may be accepted for training only after its complete12.5→18s suffix passes the
unchanged physical criteria. No model, kinematics, simulator, or actor is used.
"""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any, Mapping

import numpy as np

CONTRACT = "caster_pre_actor_phase12_5_reset_v1"
PROTOCOL_CONTRACT = "caster_phase12_5_feasibility_v1"
MOUNT_SHA = "176dd31ecd9d8c8211b3a9351dc18a3d7deae7c00c31cd690297f3da7e6fbbf2"
MOTION_SHA = "77ff9aa2d128295c94914167ab014f9cb0a18bd92b2d11a7d0e2f42ab7d74855"
CASE_NAMES = (
  "nominal_restore",
  "nominal_constructed",
  "prepared_cpu43",
  "prepared_gpu43",
)
START_TICK, START_FRAME, HOLD_TICK, END_TICK = 650, 625, 780, 936
CONTROL_HZ, PHYSICS_HZ, MOTOR_LAG = 52, 520, 8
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
  "stat_meaninertia": (),
}
ANCHOR_DESCRIPTION = "original floor frame0, never terminal robot recentering"


def array_sha256(value: Any) -> str:
  array = np.ascontiguousarray(value)
  digest = hashlib.sha256()
  digest.update(str(array.dtype).encode())
  digest.update(str(array.shape).encode())
  digest.update(array.tobytes())
  return digest.hexdigest()


def _digest(value: Any) -> bool:
  return (
    isinstance(value, str)
    and len(value) == 64
    and all(c in "0123456789abcdef" for c in value)
  )


def _integer(value: Any, name: str) -> int:
  if type(value) is not int or value < 0:
    raise ValueError(f"Expected nonnegative integer:{name}")
  return value


def case_budget(case_name: str) -> dict[str, Any]:
  if case_name not in CASE_NAMES:
    raise ValueError("Unknown phase12.5 feasibility case")
  preload = 0 if case_name == "nominal_restore" else 26
  motion, hold = HOLD_TICK - START_TICK, END_TICK - HOLD_TICK
  return {
    "preload_controls": preload,
    "remaining_motion_controls": motion,
    "terminal_hold_controls": hold,
    "mount_controls": motion + hold,
    "control_samples": preload + motion + hold,
    "physics_steps": (preload + motion + hold) * 10,
    "nn_samples": motion + hold,
    "control_hz": CONTROL_HZ,
    "physics_hz": PHYSICS_HZ,
    "motor_lag": MOTOR_LAG,
    "start_control_tick": START_TICK,
    "next_reference_frame": START_FRAME,
    "end_control_tick": END_TICK,
    "maximum_wall_seconds": 180,
    "maximum_cpu_threads": 4,
  }


def describe_phase_protocol() -> dict[str, Any]:
  cases = []
  for name in CASE_NAMES:
    dependencies = [] if name == "nominal_restore" else ["nominal_restore"]
    if name.startswith("prepared_"):
      dependencies.append("nominal_constructed")
    cases.append(
      {"name": name, "dependencies": dependencies, "budget": case_budget(name)}
    )
  return {
    "contract": PROTOCOL_CONTRACT,
    "cases": cases,
    "total_control_samples": sum(c["budget"]["control_samples"] for c in cases),
    "total_physics_steps": sum(c["budget"]["physics_steps"] for c in cases),
    "total_nn_samples": sum(c["budget"]["nn_samples"] for c in cases),
    "capture": "After preload and before first phase12.5 actor inference; retain this start separately from final endpoint",
    "qualification": False,
    "scope": "Four feasibility controls, not broad randomization or full-start qualification",
    "training_acceptance": "Capture validity AND complete corresponding suffix physical PASS required",
  }


def _validate_sources(case: str, provenance: Mapping[str, Any]) -> None:
  for role in ("nominal_source", "destination_source"):
    source = provenance[role]
    if not _digest(source.get("source_report_sha256")) or not all(
      _digest(source.get("artifact_sha256", {}).get(name))
      for name in ("trace.npz", "template_model.mjb", "model_fields.npz")
    ):
      raise ValueError(f"Missing pinned source artifacts:{role}")
    if source.get("reference_anchor") != ANCHOR_DESCRIPTION:
      raise ValueError("Source reference anchor must remain the observed floor anchor")
    if (
      source.get("source_policy_sha256") != MOUNT_SHA
      or source.get("motion_sha256") != MOTION_SHA
    ):
      raise ValueError("Recorded source actor/reference identity changed")
    tick = _integer(source.get("start_control_tick"), f"{role}.start_control_tick")
    if source.get("next_reference_frame") != tick * 50 // 52:
      raise ValueError("Source phase/frame mismatch")
    if source.get("start_elapsed_s") != tick / CONTROL_HZ:
      raise ValueError("Source elapsed time differs from its actual control tick")
    boundary = source.get("source_boundary_s")
    if (
      type(boundary) not in (int, float)
      or not np.isfinite(boundary)
      or boundary < tick / 52
    ):
      raise ValueError("Missing actual recorded source boundary")
    floor_boundary = source.get("reference_frame0_boundary_s")
    if (
      type(floor_boundary) not in (int, float)
      or not np.isfinite(floor_boundary)
      or floor_boundary < 0
      or abs(boundary - floor_boundary - tick / CONTROL_HZ) > 1e-9
    ):
      raise ValueError("Source phase does not match its observed frame0 boundary")
    if set(source.get("reference_anchor_array_sha256", {})) != {
      "reference_translation",
      "yaw_offset",
    } or not all(
      _digest(value) for value in source["reference_anchor_array_sha256"].values()
    ):
      raise ValueError("Source loader must pin both original anchor arrays")
    failure = source.get("first_failure_boundary_s")
    if failure is not None and (
      type(failure) not in (int, float)
      or not np.isfinite(failure)
      or boundary >= failure
    ):
      raise ValueError("Recorded source boundary is at or after its first failure")
  nominal, destination = provenance["nominal_source"], provenance["destination_source"]
  if (
    nominal.get("profile"),
    nominal.get("seed"),
    nominal.get("start_control_tick"),
  ) != ("nominal", 44, START_TICK):
    raise ValueError("Nominal reference seed must be actual recorded phase12.5")
  if nominal.get("source_full_sequence_pass") is not True:
    raise ValueError("Nominal reference seed needs its actual full-sequence pass")
  if case.startswith("prepared_"):
    if (
      destination.get("profile"),
      destination.get("seed"),
      destination.get("start_control_tick"),
    ) != ("prepared", 43, 0):
      raise ValueError(
        "Prepared destination must retain its observed phase0 world and anchor"
      )
  elif (destination.get("profile"), destination.get("seed")) != ("nominal", 44):
    raise ValueError("Nominal destination identity changed")
  elif destination.get("start_control_tick") not in (0, START_TICK):
    raise ValueError("Nominal destination must be its actual floor or phase12.5 state")
  if case == "nominal_restore":
    if (
      destination != nominal or provenance.get("constructor_source_sha256") is not None
    ):
      raise ValueError("Exact restoration must retain the same recorded source")
  elif not _digest(provenance.get("constructor_source_sha256")):
    raise ValueError("Synthetic resets require the frozen constructor source hash")


def _validate_array_inventory(
  arrays: Mapping[str, np.ndarray], metadata: Mapping[str, Any]
) -> None:
  expected = {*STATE_SHAPES, *(f"model__{key}" for key in MODEL_FIELDS)}
  if set(arrays) != expected or set(metadata["array_sha256"]) != expected:
    raise ValueError(
      "Phase-reset array inventory differs from exact state+17+stat contract"
    )
  if set(metadata["model_shapes"]) != set(MODEL_FIELDS):
    raise ValueError("Model-shape inventory must identify all17 physical fields")
  for key, value in arrays.items():
    value = np.asarray(value)
    if value.dtype.kind not in "fi" or not np.isfinite(value).all():
      raise ValueError(f"Nonfinite or nonnumeric reset array:{key}")
    expected_shape = STATE_SHAPES.get(
      key, tuple(metadata["model_shapes"].get(key.removeprefix("model__"), ()))
    )
    if (
      value.shape != expected_shape
      or array_sha256(value) != metadata["array_sha256"][key]
    ):
      raise ValueError(f"Changed reset array shape/hash:{key}")
  tick = np.asarray(arrays["start_control_tick"])
  if tick.dtype.kind not in "iu" or tick.item() != START_TICK:
    raise ValueError(
      "Captured start must be integer tick650, never a retimed final state"
    )
  stat = np.asarray(arrays["stat_meaninertia"])
  if stat.dtype != np.dtype("float32") or stat.item() <= 0:
    raise ValueError("Captured solver statistic must be actual positive finite float32")
  for value in (arrays["qpos"][3:7], arrays["qpos"][22:26], arrays["mocap_quat"][0]):
    if abs(float(np.linalg.norm(value)) - 1) > 1e-5:
      raise ValueError("Captured state quaternion is not unit length")


def build_phase_reset_metadata(
  case_name: str,
  source_provenance: Mapping[str, Any],
  original_anchor: Mapping[str, Any],
  measured_action_history: np.ndarray,
  measured_motor_history: np.ndarray,
  stat_source: Mapping[str, Any],
  *,
  captured_arrays: Mapping[str, np.ndarray],
  preload_controls_completed: int,
  actor_inferences_before_capture: int = 0,
  reference_control_tick: int = START_TICK,
) -> dict[str, Any]:
  """Build from independent live manager/ring reads; never fill constant history."""
  budget = case_budget(case_name)
  for key, measured, shape in (
    ("action_history", measured_action_history, (3, 12)),
    ("motor_history", measured_motor_history, (9, 12)),
  ):
    if np.shape(measured) != shape or not np.array_equal(
      captured_arrays[key], measured
    ):
      raise ValueError(f"Captured {key} differs from actual live history")
  metadata = {
    "contract": CONTRACT,
    "case_name": case_name,
    "mount_policy_sha256": MOUNT_SHA,
    "motion_sha256": MOTION_SHA,
    "state_origin": "recorded_controller_boundary"
    if case_name == "nominal_restore"
    else "constructed_reference_phase_reset",
    "capture_boundary": "before_first_phase_actor_inference",
    "preload_controls_completed": preload_controls_completed,
    "actor_inferences_before_capture": actor_inferences_before_capture,
    "start_control_tick": reference_control_tick,
    "start_elapsed_s": reference_control_tick / CONTROL_HZ,
    "next_reference_frame": reference_control_tick * 50 // CONTROL_HZ,
    "preload_clock": "outside_reference_motion; not relabeled actor rollout",
    "final_endpoint_retimed": False,
    "original_anchor": {
      key: np.asarray(original_anchor[key], dtype=np.float32).tolist()
      for key in ("reference_translation", "yaw_offset")
    },
    "source_provenance": copy.deepcopy(dict(source_provenance)),
    "history_capture": {
      "action_history": {
        "order": "newest_first",
        "measured_from": "live_action_manager",
        "sha256": array_sha256(measured_action_history),
      },
      "motor_history": {
        "order": "oldest_first",
        "measured_from": "live_physical_delay_ring",
        "sha256": array_sha256(measured_motor_history),
      },
      "motor_rows_constant": bool(
        np.array_equal(
          measured_motor_history, np.repeat(measured_motor_history[-1:], 9, axis=0)
        )
      ),
    },
    "statistic_provenance": {
      "origin": "recorded_at_pre_actor_capture",
      "value_float32": float(np.asarray(captured_arrays["stat_meaninertia"]).item()),
      "prior_model_statistic_source": copy.deepcopy(dict(stat_source)),
      "historical_prepared_statistic_claim": False,
    },
    "model_shapes": {
      key: list(np.shape(captured_arrays[f"model__{key}"])) for key in MODEL_FIELDS
    },
    "array_sha256": {
      key: array_sha256(value) for key, value in captured_arrays.items()
    },
    "remaining_suffix": budget,
    "accepted_for_training": False,
    "qualification": False,
    "missing_state": ["solver_warmstart", "RNG", "noisy_IMU_history"],
  }
  # Reject non-JSON source metadata before this becomes a persisted receipt.
  json.dumps(metadata, sort_keys=True, allow_nan=False)
  return metadata


def validate_phase_reset(
  metadata: Mapping[str, Any],
  arrays: Mapping[str, np.ndarray],
  policy: Mapping[str, Any],
) -> dict[str, Any]:
  """Validate a capture only. The runner separately gates complete suffix PASS."""
  if metadata.get("contract") != CONTRACT:
    raise ValueError("Unknown phase-reset contract")
  case = metadata["case_name"]
  budget = case_budget(case)
  if metadata.get("remaining_suffix") != budget:
    raise ValueError("Remaining motion/hold budget changed")
  expected_origin = (
    "recorded_controller_boundary"
    if case == "nominal_restore"
    else "constructed_reference_phase_reset"
  )
  if (
    metadata.get("state_origin") != expected_origin
    or metadata.get("capture_boundary") != "before_first_phase_actor_inference"
    or metadata.get("final_endpoint_retimed") is not False
    or metadata.get("preload_clock")
    != "outside_reference_motion; not relabeled actor rollout"
  ):
    raise ValueError("Reset must be captured before the genuine phase12.5 suffix")
  for key, expected in (
    ("preload_controls_completed", budget["preload_controls"]),
    ("actor_inferences_before_capture", 0),
    ("start_control_tick", START_TICK),
    ("next_reference_frame", START_FRAME),
  ):
    if _integer(metadata.get(key), key) != expected:
      raise ValueError(f"Wrong phase capture counter:{key}")
  if metadata.get("start_elapsed_s") != 12.5:
    raise ValueError("Wrong captured phase time")
  if (
    metadata.get("accepted_for_training") is not False
    or metadata.get("qualification") is not False
  ):
    raise ValueError("Capture validation cannot claim suffix or full-start success")
  if (
    metadata.get("mount_policy_sha256") != MOUNT_SHA
    or metadata.get("motion_sha256") != MOTION_SHA
  ):
    raise ValueError("Frozen source actor/reference identity changed")
  _validate_sources(case, metadata["source_provenance"])
  _validate_array_inventory(arrays, metadata)
  for key in ("reference_translation", "yaw_offset"):
    if not np.array_equal(
      np.asarray(metadata["original_anchor"][key], dtype=np.float32), arrays[key]
    ):
      raise ValueError(
        "Captured reference anchor differs from actual destination floor anchor"
      )
    if (
      array_sha256(arrays[key])
      != metadata["source_provenance"]["destination_source"][
        "reference_anchor_array_sha256"
      ][key]
    ):
      raise ValueError(
        "Captured reference anchor differs from verified source-loader hash"
      )
  for key, order, measured_from in (
    ("action_history", "newest_first", "live_action_manager"),
    ("motor_history", "oldest_first", "live_physical_delay_ring"),
  ):
    receipt = metadata["history_capture"][key]
    if receipt != {
      "order": order,
      "measured_from": measured_from,
      "sha256": array_sha256(arrays[key]),
    }:
      raise ValueError(f"Captured history provenance changed:{key}")
  constant = np.array_equal(
    arrays["motor_history"], np.repeat(arrays["motor_history"][-1:], 9, axis=0)
  )
  if metadata["history_capture"].get("motor_rows_constant") is not bool(constant):
    raise ValueError("Measured motor-history constant/varied property changed")
  stat = metadata["statistic_provenance"]
  if (
    stat.get("origin") != "recorded_at_pre_actor_capture"
    or stat.get("value_float32") != float(arrays["stat_meaninertia"])
    or stat.get("historical_prepared_statistic_claim") is not False
    or not isinstance(stat.get("prior_model_statistic_source"), dict)
  ):
    raise ValueError("Current recorded statistic provenance changed")
  if (policy.get("action_scale"), policy.get("kp"), policy.get("kd")) != (
    0.75,
    5.5,
    0.25,
  ):
    raise ValueError("Actor affine/gain metadata changed")
  if (
    policy.get("in_shape") != [None, 69]
    or policy.get("observation_history") != 1
    or policy.get("trick", {}).get("fps") != 50
    or policy.get("trick", {}).get("frames") != 751
  ):
    raise ValueError("Actor must retain ordinary69 single-frame50fps motion interface")
  default, lower, upper = (
    np.asarray(policy[key], dtype=np.float32)
    for key in ("default_joint_pos", "joint_lower_limits", "joint_upper_limits")
  )
  if any(
    v.shape != (12,) or not np.isfinite(v).all() for v in (default, lower, upper)
  ) or np.any(lower >= upper):
    raise ValueError("Invalid canonical target metadata")
  expected_target = np.clip(
    default + np.float32(0.75) * arrays["action_history"][0], lower, upper
  )
  if not np.allclose(expected_target, arrays["joint_target"], atol=2e-6, rtol=0):
    raise ValueError("Current raw action does not produce the clipped encoder target")
  physical = arrays["joint_target"] - arrays["encoder_bias"]
  if not np.allclose(arrays["motor_history"][-1], physical, atol=2e-6, rtol=0):
    raise ValueError("Latest physical motor write differs from target minus bias")
  encoder_queue = arrays["motor_history"] + arrays["encoder_bias"]
  if np.any(encoder_queue < lower - 2e-6) or np.any(encoder_queue > upper + 2e-6):
    raise ValueError("Recorded motor queue exceeds encoder command bounds")
  return {
    "contract": CONTRACT,
    "capture_validated": True,
    "accepted_for_training": False,
    "qualification": False,
    "state_origin": expected_origin,
    "start_control_tick": START_TICK,
    "next_reference_frame": START_FRAME,
    "motor_rows_constant": bool(constant),
    "remaining_suffix": budget,
    "pending": "Corresponding complete suffix physical PASS; preserve this capture separately from final endpoint",
  }
