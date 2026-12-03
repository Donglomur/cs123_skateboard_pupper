"""Pure phase, provenance and actual-history checks; no model or rollout."""

import copy
from typing import Any

import numpy as np
import pytest
from skateboard.caster_mount import phase_reset_contract as contract


@pytest.fixture
def captured():
  arrays: dict[str, np.ndarray] = {
    key: np.zeros(shape, dtype=np.float32)
    for key, shape in contract.STATE_SHAPES.items()
  }
  arrays["qpos"][[3, 22]] = 1
  arrays["qvel"][6:18] = 0.426  # actual phase12.5 seed may be moving
  arrays["mocap_quat"][0, 0] = 1
  arrays["stat_meaninertia"] = np.asarray(0.473, dtype=np.float32)
  arrays["start_control_tick"] = np.asarray(650, dtype=np.int64)
  arrays["reference_translation"][:] = [0.12, -0.001, 0]
  arrays["yaw_offset"] = np.asarray(0.013, dtype=np.float32)
  arrays["action_history"][:] = np.asarray([0.2, 0.1, -0.1], dtype=np.float32)[:, None]
  arrays["encoder_bias"][:] = 0.01
  arrays["joint_target"][:] = 0.15
  arrays["motor_history"][:] = np.linspace(-0.2, 0.14, 9, dtype=np.float32)[:, None]
  for key in contract.MODEL_FIELDS:
    arrays[f"model__{key}"] = np.zeros(
      0 if key.startswith("tendon") else 3, dtype=np.float32
    )
  policy = {
    "action_scale": 0.75,
    "kp": 5.5,
    "kd": 0.25,
    "default_joint_pos": [0.0] * 12,
    "joint_lower_limits": [-1.0] * 12,
    "joint_upper_limits": [1.0] * 12,
    "in_shape": [None, 69],
    "observation_history": 1,
    "trick": {"frames": 751, "fps": 50},
  }
  anchor = {key: arrays[key].copy() for key in ("reference_translation", "yaw_offset")}
  return arrays, policy, anchor


def source_identity(captured, *, prepared=False):
  arrays, _, _ = captured
  tick = 0 if prepared else 650
  return {
    "profile": "prepared" if prepared else "nominal",
    "seed": 43 if prepared else 44,
    "source_full_sequence_pass": not prepared,
    "source_report_sha256": "a" * 64,
    "artifact_sha256": {
      key: "b" * 64 for key in ("trace.npz", "template_model.mjb", "model_fields.npz")
    },
    "source_policy_sha256": contract.MOUNT_SHA,
    "motion_sha256": contract.MOTION_SHA,
    "reference_anchor": contract.ANCHOR_DESCRIPTION,
    "reference_anchor_array_sha256": {
      key: contract.array_sha256(arrays[key])
      for key in ("reference_translation", "yaw_offset")
    },
    "start_control_tick": tick,
    "start_elapsed_s": tick / 52,
    "next_reference_frame": tick * 50 // 52,
    "source_boundary_s": 11 + tick / 52,
    "reference_frame0_boundary_s": 11.0,
    "first_failure_boundary_s": 17.3269 if prepared else None,
  }


def metadata_for(captured, case="prepared_cpu43", **kwargs):
  arrays, _, anchor = captured
  nominal = source_identity(captured)
  destination = source_identity(captured, prepared=case.startswith("prepared_"))
  return contract.build_phase_reset_metadata(
    case,
    {
      "nominal_source": nominal,
      "destination_source": destination,
      "constructor_source_sha256": None if case == "nominal_restore" else "c" * 64,
    },
    anchor,
    arrays["action_history"].copy(),
    arrays["motor_history"].copy(),
    {
      "origin": "historical_prepared_reconstructed"
      if case.startswith("prepared_")
      else "compiled_nominal"
    },
    captured_arrays=arrays,
    preload_controls_completed=contract.case_budget(case)["preload_controls"],
    **kwargs,
  )


@pytest.mark.parametrize("case", contract.CASE_NAMES)
def test_real_phase_capture_allows_dynamic_raw_history_and_varied_motor_queue(
  captured, case
):
  arrays, policy, _ = captured
  metadata = metadata_for(captured, case)
  receipt = contract.validate_phase_reset(metadata, arrays, policy)
  assert receipt["capture_validated"] and not receipt["accepted_for_training"]
  assert not receipt["motor_rows_constant"]
  assert receipt["remaining_suffix"]["remaining_motion_controls"] == 130
  assert receipt["remaining_suffix"]["terminal_hold_controls"] == 156
  assert np.ptp(arrays["motor_history"], axis=0).max() > 0
  assert np.ptp(arrays["action_history"], axis=0).max() > 0
  assert np.max(arrays["qvel"]) > 0  # no artificial stationary-state requirement


def test_constant_queue_remains_a_measured_property_not_a_schema_requirement(captured):
  arrays, policy, _ = captured
  arrays["motor_history"][:] = arrays["motor_history"][-1]
  metadata = metadata_for(captured)
  assert contract.validate_phase_reset(metadata, arrays, policy)["motor_rows_constant"]
  metadata["history_capture"]["motor_rows_constant"] = False
  with pytest.raises(ValueError, match="constant/varied"):
    contract.validate_phase_reset(metadata, arrays, policy)


def test_protocol_totals_and_dependency_gates():
  protocol = contract.describe_phase_protocol()
  assert (
    protocol["total_control_samples"],
    protocol["total_physics_steps"],
    protocol["total_nn_samples"],
  ) == (1222, 12220, 1144)
  assert protocol["cases"][0]["dependencies"] == []
  assert protocol["cases"][1]["dependencies"] == ["nominal_restore"]
  assert protocol["cases"][2]["dependencies"] == [
    "nominal_restore",
    "nominal_constructed",
  ]
  assert protocol["cases"][3]["dependencies"] == [
    "nominal_restore",
    "nominal_constructed",
  ]
  assert protocol["qualification"] is False
  with pytest.raises(ValueError):
    contract.case_budget("prepared_seed101")


@pytest.mark.parametrize(
  "field,value",
  [
    ("start_control_tick", 780),
    ("next_reference_frame", 750),
    ("start_elapsed_s", 15),
    ("actor_inferences_before_capture", 286),
    ("preload_controls_completed", 25),
    ("final_endpoint_retimed", True),
    ("accepted_for_training", True),
    ("state_origin", "recorded_successful_mount_phase15"),
  ],
)
def test_rejects_final_endpoint_retiming_or_premature_acceptance(
  captured, field, value
):
  arrays, policy, _ = captured
  metadata = metadata_for(captured)
  metadata[field] = value
  with pytest.raises(ValueError):
    contract.validate_phase_reset(metadata, arrays, policy)


@pytest.mark.parametrize("key", ["action_history", "motor_history"])
def test_builder_rejects_capture_not_equal_to_independent_live_history(captured, key):
  arrays, _, anchor = captured
  measured = {name: arrays[name].copy() for name in ("action_history", "motor_history")}
  measured[key][0, 0] += 0.01
  with pytest.raises(ValueError, match="actual live history"):
    contract.build_phase_reset_metadata(
      "nominal_restore",
      {},
      anchor,
      measured["action_history"],
      measured["motor_history"],
      {},
      captured_arrays=arrays,
      preload_controls_completed=0,
    )


def test_history_reorder_detected_even_if_array_hash_updated(captured):
  arrays, policy, _ = captured
  metadata = metadata_for(captured)
  arrays["motor_history"] = arrays["motor_history"][::-1].copy()
  metadata["array_sha256"]["motor_history"] = contract.array_sha256(
    arrays["motor_history"]
  )
  with pytest.raises(ValueError, match="history provenance"):
    contract.validate_phase_reset(metadata, arrays, policy)


def test_reference_anchor_bound_to_verified_source_loader(captured):
  arrays, policy, _ = captured
  metadata = metadata_for(captured)
  arrays["reference_translation"][0] += 0.1
  metadata["original_anchor"]["reference_translation"] = arrays[
    "reference_translation"
  ].tolist()
  metadata["array_sha256"]["reference_translation"] = contract.array_sha256(
    arrays["reference_translation"]
  )
  with pytest.raises(ValueError, match="source-loader hash"):
    contract.validate_phase_reset(metadata, arrays, policy)


@pytest.mark.parametrize(
  "change", ["phase15", "wrong_boundary", "failed_prefix", "prepared_relabel"]
)
def test_source_phase_identity_and_clean_recorded_prefix_are_preserved(
  captured, change
):
  arrays, policy, _ = captured
  metadata = metadata_for(captured)
  nominal = metadata["source_provenance"]["nominal_source"]
  destination = metadata["source_provenance"]["destination_source"]
  if change == "phase15":
    nominal.update(
      start_control_tick=780,
      next_reference_frame=750,
      start_elapsed_s=15,
      source_boundary_s=26,
    )
  elif change == "wrong_boundary":
    nominal["source_boundary_s"] = 26
  elif change == "failed_prefix":
    destination["first_failure_boundary_s"] = 11
  else:
    destination.update(
      start_control_tick=650,
      next_reference_frame=625,
      start_elapsed_s=12.5,
      source_boundary_s=23.5,
      first_failure_boundary_s=None,
    )
  with pytest.raises(ValueError):
    contract.validate_phase_reset(metadata, arrays, policy)


@pytest.mark.parametrize("change", ["target", "double_bias", "queue_bounds"])
def test_target_transport_and_command_bounds(captured, change):
  arrays, policy, _ = captured
  if change == "target":
    arrays["joint_target"][0] += 0.02
  elif change == "double_bias":
    arrays["motor_history"][-1] -= arrays["encoder_bias"]
  else:
    arrays["motor_history"][0, 0] = 2
  metadata = metadata_for(captured)
  with pytest.raises(ValueError):
    contract.validate_phase_reset(metadata, arrays, policy)


@pytest.mark.parametrize(
  "value",
  [
    np.float32(0),
    np.float32(-1),
    np.float32(np.nan),
    np.float32(np.inf),
    np.float64(0.5),
  ],
)
def test_current_solver_statistic_must_be_finite_positive_recorded_float32(
  captured, value
):
  arrays, policy, _ = captured
  arrays["stat_meaninertia"] = np.asarray(value)
  with pytest.raises(ValueError):
    metadata = metadata_for(captured)
    contract.validate_phase_reset(metadata, arrays, policy)


def test_metadata_does_not_alias_mutable_source_evidence(captured):
  arrays, policy, anchor = captured
  source: dict[str, Any] = {
    "nominal_source": source_identity(captured),
    "destination_source": source_identity(captured),
    "constructor_source_sha256": None,
  }
  original = copy.deepcopy(source)
  metadata = contract.build_phase_reset_metadata(
    "nominal_restore",
    source,
    anchor,
    arrays["action_history"],
    arrays["motor_history"],
    {"origin": "compiled"},
    captured_arrays=arrays,
    preload_controls_completed=0,
  )
  source["nominal_source"]["source_boundary_s"] = 100
  anchor["reference_translation"][:] = 100
  assert metadata["source_provenance"] == original
  assert contract.validate_phase_reset(metadata, arrays, policy)["capture_validated"]
