"""Protocol selection checks without simulator execution."""

from types import SimpleNamespace

import pytest
from skateboard.caster_mount.controller_sequence import (
  PhysicalSafetyStop,
  parse_args,
  qualification_flags,
  require_active_controller,
  result_exit_code,
  timeline,
)


def args(*extra):
  return parse_args(
    [
      "--mount-policy",
      "mount.json",
      "--walk-policy",
      "walk.json",
      "--output",
      "results",
      *extra,
    ]
  )


def test_primary_flow_holds_mount_frame_then_rides_without_triangle():
  a = args()
  t = timeline(a, 15.0)
  assert a.control_hz == 52
  assert t["circle"] == 6.0
  assert t["mount_final_hold"] == 25.0
  assert t["triangle"] is None
  assert t["square"] == 28.0
  assert t["ride_start"] == 32.0 and t["stop"] == 42.0


def test_reference_and_learned_sources_cannot_be_combined():
  with pytest.raises(SystemExit):
    args("--reference-mount")


def test_encoder_limit_teacher_requires_a_real_mount_policy():
  assert args("--encoder-limit-teacher").encoder_limit_teacher
  with pytest.raises(SystemExit):
    parse_args(
      [
        "--reference-mount",
        "--encoder-limit-teacher",
        "--walk-policy",
        "walk.json",
        "--output",
        "results",
      ]
    )


def test_optional_triangle_adds_real_init_and_held_stance():
  t = timeline(args("--include-triangle"), 15.0)
  assert t["triangle"] == 28.0 and t["triangle_hold"] == 33.0
  assert t["square"] == 36.0 and t["stop"] == 50.0


def test_nonzero_approach_preserves_settling_and_mount_duration():
  t = timeline(args("--walk-motion-seconds", "1"), 15.0)
  assert t["walk_motion_start"] == 4.0 and t["walk_motion_end"] == 5.0
  assert t["circle"] == 7.0
  assert t["mount_final_hold"] - t["mount_motion_start"] == 15.0


@pytest.mark.parametrize(
  "flag,value", [("--mount-final-hold-seconds", "2"), ("--ride-seconds", "9")]
)
def test_cannot_shorten_physical_acceptance_windows(flag, value):
  with pytest.raises(SystemExit):
    args(flag, value)


@pytest.mark.parametrize(
  "sequence_pass,reference_mount,approach,approach_ok,expected",
  [
    (True, False, False, True, {"pass": True, "learned_goal_pass": False}),
    (True, False, True, True, {"pass": True, "learned_goal_pass": True}),
    (True, False, True, False, {"pass": False, "learned_goal_pass": False}),
    (True, True, True, True, {"pass": True, "learned_goal_pass": False}),
    (False, False, True, True, {"pass": False, "learned_goal_pass": False}),
  ],
)
def test_full_learned_goal_requires_measured_walking_approach(
  sequence_pass,
  reference_mount,
  approach,
  approach_ok,
  expected,
):
  assert (
    qualification_flags(
      sequence_pass=sequence_pass,
      reference_mount=reference_mount,
      approach=approach,
      approach_ok=approach_ok,
      control_hz=52,
    )
    == expected
  )


def test_training_cadence_diagnostic_cannot_qualify_deployed_profile():
  assert qualification_flags(
    sequence_pass=True,
    reference_mount=False,
    approach=True,
    approach_ok=True,
    control_hz=50,
  ) == {"pass": True, "learned_goal_pass": False}


def test_encoder_limit_teacher_cannot_qualify_as_learned_policy():
  assert qualification_flags(
    sequence_pass=True,
    reference_mount=False,
    teacher_mount=True,
    approach=True,
    approach_ok=True,
    control_hz=52,
  ) == {"pass": True, "learned_goal_pass": False}


@pytest.mark.parametrize(
  "passed,failure,expected",
  [
    (True, None, 0),
    (False, None, 1),
    (False, "RuntimeError: backend failed", 2),
    (True, "RuntimeError: incomplete result", 2),
  ],
)
def test_exit_code_distinguishes_physical_failure_from_runtime_failure(
  passed,
  failure,
  expected,
):
  assert result_exit_code(passed=passed, failure=failure) == expected


def test_controller_safety_output_is_physical_failure_with_original_diagnostic():
  with pytest.raises(PhysicalSafetyStop) as stopped:
    require_active_controller(SimpleNamespace(stage="stop"), 7.25)
  record = stopped.value.as_record()
  assert record["reason"] == "controller_safety_stop"
  assert record["time_s"] == 7.25
  assert record["message"] == "Controller tilt/nonfinite stop at t=7.250000s"
  assert result_exit_code(passed=False, failure=None, physical_stop=record) == 1
  assert result_exit_code(passed=True, failure=None, physical_stop=record) == 1
  assert (
    result_exit_code(
      passed=False, failure="Unexpected transport error", physical_stop=record
    )
    == 2
  )


def test_active_output_continues_and_malformed_output_remains_runtime_error():
  require_active_controller(SimpleNamespace(stage="active"), 7.25)
  with pytest.raises(AttributeError):
    require_active_controller(SimpleNamespace(), 7.25)
