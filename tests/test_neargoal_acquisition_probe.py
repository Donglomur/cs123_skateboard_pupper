"""Pure probe reductions and lineage checks, without models or physics."""

from copy import deepcopy

import numpy as np
import pytest
from skateboard.tools import probe_neargoal_acquisition as probe
from test_ground_landing_calibration import _measurements
from test_ground_landing_provenance import PIN, migration, selected_input, state

from mjlab.tasks.pupper_skate.board_reset_profile import reset_profile
from mjlab.tasks.pupper_skate.board_reset_provenance import ResetProfileProvenance


def sample(n=3):
  return {
    **_measurements(n),
    "foot_shaping": np.zeros(n),
    "both_within_10mm": np.zeros(n, dtype=bool),
  }


def candidate_infos():
  before, after = state(), state(2500, 500, PIN)
  readiness = migration()
  readiness.accept_load(
    readiness.prepare_load(selected_input(), before, False, actual_sha256=PIN), False
  )
  profile = ResetProfileProvenance(
    reset_profile(), allow_profile_migration=True, checkpoint_sha256=PIN
  )
  profile.accept_load(
    profile.prepare_load(selected_input(), before, False, actual_sha256=PIN), False
  )
  return {
    "board_aware_training_state": after,
    **readiness.infos(after),
    **profile.infos(after),
  }


def test_zero_compatible_events_is_valid_when_integrity_checks_pass():
  summary = probe.AcquisitionCollector(np.array([0, 1, 2])).summary()
  errors = {"protocol": [], "configuration": [], "numerical": []}
  gate = probe.probe_gate(summary, errors, True)
  assert gate["passed"]
  assert gate["positive_event_requirement"] is False
  assert all(
    stage["compatible_first_events"] == 0 for stage in summary["by_stage"].values()
  )
  assert not probe.probe_gate(summary, errors, False)["passed"]
  for category in errors:
    invalid = deepcopy(errors)
    invalid[category] = ["failure"]
    assert not probe.probe_gate(summary, invalid, True)["passed"]
  summary["by_stage"]["1"]["worlds"] = 0
  assert not probe.probe_gate(summary, errors, True)["passed"]


def test_no_event_minima_distinguish_individual_from_simultaneous_geometry():
  collector = probe.AcquisitionCollector(np.array([0, 1, 2]))
  for norms in ([0.004, 0.04], [0.04, 0.006]):
    values = sample()
    values["norm_errors"][:] = norms
    values["errors_xy"][:, :, 0] = norms
    values["physical_dwell"][:] = 0.42
    values["guard_dwell"][:] = 0.24
    values["foot_dwell"][:] = 0.02
    values["foot_shaping"][:] = 0.25
    collector.update(**values)
  report = collector.summary()
  for trial in report["trials"]:
    assert trial["first_event"] is None
    assert trial["diagnostics"]["minimum_foot_norm_m"] == [0.004, 0.006]
    assert trial["diagnostics"]["minimum_simultaneous_max_norm_m"] == 0.04
    assert trial["diagnostics"]["stable_gated_foot_shaping_sum"] == 0.5
    assert trial["diagnostics"][
      "stable_gated_foot_shaping_reward_sum"
    ] == pytest.approx(0.02)
    assert trial["diagnostics"]["maximum_physical_dwell_s"] == 0.42
    assert trial["diagnostics"]["maximum_readiness_dwell_s"] == 0.24
    assert trial["diagnostics"]["maximum_qualified_foot_dwell_s"] == 0.02
  assert report["by_stage"]["0"]["scored_controls"] == 2


def test_terminal_sample_is_counted_once_and_postreset_exposure_is_unscored():
  collector = probe.AcquisitionCollector(np.array([0, 1, 2]))
  values = sample()
  values["both_within_10mm"][:] = True
  values["physical_dwell"][:2] = 1.5
  values["guard_dwell"][:2] = 1.0
  values["foot_dwell"][:2] = [1.0, 0.98]
  values["original_eligible"][:2] = True
  values["ground_original_eligible"][:2] = True
  values["compatible_first_event"][0] = True
  values["current_failure"][2] = True
  values["failure_terms"]["joint_limit"][2] = True
  values["guard"][2] = False
  values["done"][:] = True
  collector.update(**values)
  initial = deepcopy(collector.summary())
  assert initial["by_stage"]["0"]["compatible_first_events"] == 1
  assert initial["by_stage"]["1"]["compatible_first_events"] == 0
  assert initial["by_stage"]["2"]["physical_failures"] == 1
  assert initial["trials"][2]["diagnostics"]["safe_controls"] == 0
  assert initial["trials"][2]["diagnostics"]["both_within_10mm_controls"] == 1
  assert initial["trials"][2]["diagnostics"]["qualified_both_within_10mm_controls"] == 0
  collector.update(**sample())
  assert collector.summary() == initial
  assert collector.scored_rows == 3 and collector.unscored_rows == 3


def test_bounded_telemetry_never_serializes_infinite_unobserved_minima():
  import json

  result = probe.AcquisitionCollector(np.array([0, 1, 2])).summary()
  assert result["trials"][0]["diagnostics"]["minimum_foot_norm_m"] == [None, None]
  json.dumps(result, allow_nan=False)
  for bad in (np.nan, np.inf):
    values = sample()
    values["foot_shaping"][0] = bad
    with pytest.raises(probe.CalibrationNumericalError):
      probe.AcquisitionCollector(np.array([0, 1, 2])).update(**values)


@pytest.mark.parametrize("role", ["parent", "candidate"])
def test_role_requires_full_native_counts_and_all_adam_states(role):
  expected = probe.ROLE_COUNTS[role]
  native = {
    "actor_updates_completed": expected["ppo"],
    "bc_optimizer_steps_completed": 2000,
  }
  steps = [expected["adam"]] * 17
  probe.validate_native_role(role, native, steps, expected["controls"])
  with pytest.raises(probe.CalibrationProtocolError):
    probe.validate_native_role(role, native, steps[:-1], expected["controls"])
  with pytest.raises(probe.CalibrationProtocolError):
    probe.validate_native_role(role, native, steps, expected["controls"] + 750)
  with pytest.raises(probe.CalibrationProtocolError):
    probe.validate_native_role(
      role, {**native, "bc_optimizer_steps_completed": 0}, steps, expected["controls"]
    )


def test_candidate_training_recipe_and_profile_are_preserved_under_v1_probe():
  infos = candidate_infos()
  accepted = probe.validate_loaded_provenance("candidate", infos)
  assert accepted == infos
  assert accepted is not infos
  assert accepted["board_mount_reset_profile"]["profile_ppo_updates"] == {
    "legacy_reset": 2000,
    "near_goal_80_10_10_v1": 500,
  }
  with pytest.raises(probe.CalibrationProtocolError):
    probe.validate_loaded_provenance("parent", infos)
  del infos["board_mount_reset_profile"]
  with pytest.raises(probe.CalibrationProtocolError):
    probe.validate_loaded_provenance("candidate", infos)


def test_unprofiled_parent_is_retained_without_claiming_new_training_recipe():
  infos = {"board_aware_training_state": state(), **selected_input()}
  result = probe.validate_loaded_provenance("parent", infos)
  assert result["board_mount_reset_profile"] is None
  assert result["board_mount_readiness"] == infos["board_mount_readiness"]
  with pytest.raises(probe.CalibrationProtocolError):
    probe.validate_loaded_provenance("candidate", infos)


def test_cli_binds_role_and_does_not_expose_protocol_knobs():
  args = [
    "--checkpoint",
    "native.pt",
    "--checkpoint-sha256",
    "a" * 64,
    "--output-dir",
    "probe",
    "--role",
    "candidate",
  ]
  assert probe.parse_args(args).role == "candidate"
  with pytest.raises(SystemExit):
    probe.parse_args(args + ["--num-envs", "2"])
  with pytest.raises(SystemExit):
    probe.parse_args(args[:-2])
