"""Selected early-prefix inputs, not a new bank format or success certificate.

The pilot admits clean recorded prefixes whose future suffix failed. Only the
already selected strict-v1 artifact may pass the file loader; selecting another
artifact requires a new explicit source selection. This module itself does not
run source trajectories, inference, model construction, or physics.
"""

from __future__ import annotations

import copy
import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from skateboard.caster_mount.robust_restore_metadata import validate_restore_metadata

CONTRACT = "caster_exploratory_early_inputs_v1"
BANK_SHA256 = "db755f47329c5b9a270b28a5a9b55aa041c76da484e48d543da05557089e3399"
BANK_CONTRACT = "caster_robust_entry_v1"
POLICY_SHA256 = "176dd31ecd9d8c8211b3a9351dc18a3d7deae7c00c31cd690297f3da7e6fbbf2"
MOTION_JOINT_POS_SHA256 = (
  "71c5ae0902919fe7cbd6c93462912de52d801954a045765c3bcf2b05f5458716"
)
SOURCE_HARNESS_SHA256 = (
  "71915695a54299ca93c113cd4e03136e5db73ad01788eb8f3161616e883955da"
)
SOURCE_RUNTIME_SHA256 = (
  "6ba115fd18f8792cc5d358672b7312d5de494498554ed2c6f86d043bed6a7b43"
)
MODEL_SHAPES = {
  "actuator_acc0": (12,),
  "actuator_biasprm": (12, 10),
  "actuator_gainprm": (12, 10),
  "body_inertia": (24, 3),
  "body_invweight0": (24, 2),
  "body_ipos": (24, 3),
  "body_iquat": (24, 4),
  "body_mass": (24,),
  "body_subtreemass": (24,),
  "dof_damping": (30,),
  "dof_frictionloss": (30,),
  "dof_invweight0": (30,),
  "geom_friction": (32, 3),
  "geom_pos": (32, 3),
  "jnt_stiffness": (20,),
  "tendon_invweight0": (0,),
  "tendon_length0": (0,),
}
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
JOINT_NAMES = [
  f"leg_{leg}_{joint}"
  for leg in ("front_r", "front_l", "back_r", "back_l")
  for joint in (1, 2, 3)
]
MISSING_STATE = [
  "qacc_warmstart",
  "RNG_state",
  "noisy_IMU_delay_history",
  "original_mocap_pose",
]
MISSING_STATE_HANDLING = (
  "Normal solver reset; sensor histories backfill fresh observation; disabled "
  "wheel stops reconstructed with tops1cm below floor."
)

# Order is the selected bank's row order, not sorted curriculum source order.
SOURCE_PINS = {
  "cpu_nominal_44": {
    "profile": "nominal",
    "first_failure_boundary_s": None,
    "source_report_sha256": "ad123119746bb31b5dc3ceaf4f40203520ea1107b55f23561f469b004cabcfce",
    "source_trace_npz_sha256": "1bb96e3270f68c20133daa6b38e5c1b0866d023e471a19a7fbce15292b2ed646",
    "source_model_fields_npz_sha256": "49283d5a80d5b7baa5dc1b854d25a467d40d282c10dc4b92291f62fc42266cee",
    "source_template_model_mjb_sha256": "fb9e463c4b4f18d92340ada738020b522178b469983395d7c786d009fc949079",
  },
  "gpu_nominal_44": {
    "profile": "nominal",
    "first_failure_boundary_s": None,
    "source_report_sha256": "ae3cdd562cbd8a9a16af37a1ecfb0e81dd9565568d0c606f2a23df13f4e56323",
    "source_trace_npz_sha256": "a124b94d1e40d4ddcf4311f1a13fd93da7c4f914e0ed260f055a874d81582629",
    "source_model_fields_npz_sha256": "49283d5a80d5b7baa5dc1b854d25a467d40d282c10dc4b92291f62fc42266cee",
    "source_template_model_mjb_sha256": "153ef3139f55ec79d5a564a8f69d48ef2e7ac60ddc3544e32cd42af34ba7f92a",
  },
  "cpu_prepared_43": {
    "profile": "prepared",
    "first_failure_boundary_s": 17.326923076923077,
    "source_report_sha256": "89f946e624eeb7b822a318a3bd8f12858c6d3de4ae122652ec49e64853ec6045",
    "source_trace_npz_sha256": "90713ef4e8328e761ed3ae2dd0062b63cf2e5abc73067b103e95693ea023a1a2",
    "source_model_fields_npz_sha256": "9777daf07556a0d39f51957a76d19ca9d9d6db9f69d0c976f0f611de8fc059ac",
    "source_template_model_mjb_sha256": "fb9e463c4b4f18d92340ada738020b522178b469983395d7c786d009fc949079",
  },
  "gpu_prepared_43": {
    "profile": "prepared",
    "first_failure_boundary_s": 14.807692307692308,
    "source_report_sha256": "fa6af8ec16a2be23b44134a415a64a830956a3085959fa1a8b34ffedf754747c",
    "source_trace_npz_sha256": "70a2dc86975277cb045a774b558ee28f44d9de688eb505a7df0286bf6bf85130",
    "source_model_fields_npz_sha256": "6d175238b0306d84386d4772a684b4ffee4b9ea4e6a1b26d73761dabf3cf1d40",
    "source_template_model_mjb_sha256": "153ef3139f55ec79d5a564a8f69d48ef2e7ac60ddc3544e32cd42af34ba7f92a",
  },
}


def _source_records() -> dict[str, dict[str, Any]]:
  return {
    name: {
      **pin,
      "source_origin": [0.0, 0.0, 0.0],
      "source_policy_sha256": POLICY_SHA256,
      "source_harness_sha256": SOURCE_HARNESS_SHA256,
      "source_runtime_sha256": SOURCE_RUNTIME_SHA256,
    }
    for name, pin in SOURCE_PINS.items()
  }


def _entry_records() -> list[dict[str, Any]]:
  entries = []
  for name, source in SOURCE_PINS.items():
    for tick, boundary, trace_index, saturation in (
      (0, 11.0, 571, 0.0006993006993006993),
      (156, 14.0, 727, 0.0005494505494505495),
    ):
      entries.append(
        {
          "source_name": name,
          "profile": source["profile"],
          "start_control_tick": tick,
          "start_elapsed_s": tick / 52,
          "next_reference_frame": tick * 50 // 52,
          "source_boundary_s": boundary,
          "source_trace_index": trace_index,
          "yaw_latch_boundary_s": 9.0,
          "first_failure_boundary_s": source["first_failure_boundary_s"],
          "prefix_torque_saturated_fraction": (
            saturation / 2 if name == "gpu_prepared_43" else saturation
          ),
        }
      )
  return entries


def validate_exploratory_num_envs(num_envs: int) -> None:
  """Every deterministic nominal/prepared source must have assigned rows."""
  if type(num_envs) is not int or num_envs < 4 or num_envs % 4:
    raise ValueError("Exploratory num_envs must be an integer multiple of4, at least4")


def _array_sha256(value: np.ndarray) -> str:
  array = np.ascontiguousarray(value)
  return hashlib.sha256(
    str(array.dtype).encode() + str(array.shape).encode() + array.tobytes()
  ).hexdigest()


def validate_exploratory_metadata(
  meta: Mapping[str, Any], arrays: Mapping[str, np.ndarray]
) -> dict[str, Any]:
  """Pure selection audit; synthetic fixtures do not establish physical validity.

  The strict legacy reader and the whole-file pin are mandatory in production.
  No array, origin, statistic, clock, queue, or metadata object is rewritten here.
  """
  expected = {
    "contract": BANK_CONTRACT,
    "control_hz": 52,
    "physics_hz": 520,
    "motor_lag": 8,
    "action_scale": 0.75,
    "kp": 5.5,
    "kd": 0.25,
    "source_policy_sha256": POLICY_SHA256,
    "motion_joint_pos_sha256": MOTION_JOINT_POS_SHA256,
    "joint_names": JOINT_NAMES,
    "model_fields": list(MODEL_SHAPES),
    "model_shapes": {key: list(shape) for key, shape in MODEL_SHAPES.items()},
    "sources": _source_records(),
    "entries": _entry_records(),
    "missing_state": MISSING_STATE,
    "missing_state_handling": MISSING_STATE_HANDLING,
  }
  for key, value in expected.items():
    if meta.get(key) != value:
      raise ValueError(f"Selected exploratory metadata changed: {key}")
  shapes = {
    **STATE_SHAPES,
    **{f"model__{key}": shape for key, shape in MODEL_SHAPES.items()},
  }
  if set(arrays) != set(shapes) or set(meta.get("array_sha256", {})) != set(shapes):
    raise ValueError("Exploratory array inventory changed")
  for key, shape in shapes.items():
    array = arrays[key]
    dtype = np.dtype("int64" if key == "start_control_tick" else "float32")
    if (
      not isinstance(array, np.ndarray)
      or array.shape != (8, *shape)
      or array.dtype != dtype
      or not np.isfinite(array).all()
    ):
      raise ValueError(f"Exploratory finite array shape/dtype changed: {key}")
    if _array_sha256(array) != meta["array_sha256"][key]:
      raise ValueError(f"Exploratory array hash changed: {key}")
  if not np.array_equal(arrays["start_control_tick"], [0, 156] * 4):
    raise ValueError("Exploratory array clocks changed")
  for first in range(0, 8, 2):
    for key in (
      *(f"model__{field}" for field in MODEL_SHAPES),
      "encoder_bias",
      "reference_translation",
      "yaw_offset",
    ):
      if not np.array_equal(arrays[key][first], arrays[key][first + 1]):
        raise ValueError(f"One captured context changed physical world/anchor: {key}")
  physical = arrays["joint_target"] - arrays["encoder_bias"]
  if not np.allclose(arrays["motor_history"], physical[:, None], atol=2e-6, rtol=0):
    raise ValueError("Exploratory physical motor queue differs from target minus bias")
  restore = validate_restore_metadata(meta, tuple(MODEL_SHAPES), strict=True)
  for name, declaration in meta["restore_semantics"]["sources"].items():
    if SOURCE_PINS[name]["profile"] == "nominal" and (
      declaration["meaninertia_float32"] != 0.45288631319999695
    ):
      raise ValueError("Selected nominal compiled statistic changed")
  return {
    "contract": CONTRACT,
    "bank_contract": BANK_CONTRACT,
    "selected_bank_sha256": BANK_SHA256,
    "bank_file_verified": False,
    "admission": "clean_recorded_prefix_future_failure_allowed",
    "future_suffix_pass_required": False,
    "prepared_baseline_full_pass": False,
    "full_mount_qualified": False,
    "source_prefix_reaudit_performed": False,
    "source_provenance_pins": copy.deepcopy(meta["sources"]),
    "source_entry_provenance": copy.deepcopy(meta["entries"]),
    "original_first_failure_boundary_s": {
      name: source["first_failure_boundary_s"] for name, source in SOURCE_PINS.items()
    },
    "capture_source_count": 4,
    "prepared_capture_sources": 2,
    "prepared_domain_seeds": [43],
    "independent_prepared_seed_count": 1,
    "nominal_capture_sources": 2,
    "nominal_domain_seeds": [44],
    "independent_nominal_seed_count": 1,
    "coverage_scope": "CPU/GPU captures of one prepared and one nominal seed",
    "row_count": 8,
    "nominal_training_start_control_ticks": [0],
    "prepared_training_start_control_ticks": [156, 0],
    "nominal_training_fraction": 0.5,
    "prepared_training_fraction": 0.5,
    "strict_recorded_restore": True,
    "restore_receipt": copy.deepcopy(restore),
    "prepared_historical_meaninertia_recorded": False,
    "missing_state": copy.deepcopy(meta["missing_state"]),
    "missing_state_handling": meta["missing_state_handling"],
    "continuation_claim": "Paired recorded initialization, not bitwise continuation",
  }


def _file_sha256(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as stream:
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
      digest.update(chunk)
  return digest.hexdigest()


def read_exploratory_bank(
  path: str | Path,
) -> tuple[dict, dict[str, np.ndarray], dict[str, Any]]:
  """Read only the selected strict-v1 bank, checking its bytes on both sides."""
  source = Path(path)
  if _file_sha256(source) != BANK_SHA256:
    raise ValueError("Exploratory bank is not the explicitly selected db755f artifact")

  # Keep the pure audit importable without torch, MuJoCo, or model construction.
  from skateboard.caster_mount.robust_entry import read_robust_bank

  meta, arrays = read_robust_bank(source, require_strict_restore=True)
  receipt = validate_exploratory_metadata(meta, arrays)
  if _file_sha256(source) != BANK_SHA256:
    raise ValueError("Selected exploratory bank changed while reading")
  receipt.update({"bank_file_verified": True, "bank_path": str(source.resolve())})
  return meta, arrays, receipt
