"""Pinned entry geometry only: no model, native controller, or physics imports."""

import json
import math
from dataclasses import asdict, replace

import pytest
from skateboard.tools.teleop_mount.entry import (
  FloorResetEnvelope,
  PreparedEntryEnvelope,
  PreparedEntryGeometryResult,
)

SOURCE = "sim_ground_truth_root_poses"
# Saved passing nominal v6/v13 entry, after 50 HOME + 100 measured-q HOLD.
# Report hashes are pinned in PreparedEntryEnvelope.metadata().
NOMINAL_ROOT = (
  -0.013510128483176231,
  -1.0471179479054626e-8,
  0.14936260879039764,
  1.0,
  -2.3940202709127334e-7,
  -4.076538061781321e-6,
  2.0771700803834392e-7,
)
NOMINAL_BOARD = (
  -0.009999320842325687,
  0.22999805212020874,
  0.028578653931617737,
  1.0,
  3.4465414501028135e-5,
  1.1867199646076187e-5,
  1.4926924141178688e-9,
)


def pose(x=0.0, y=0.0, yaw=0.0):
  return (x, y, 0.18, math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))


def relative_pair(x, y, relative_yaw, *, common_yaw=0.0, origin=(0.0, 0.0)):
  c, s = math.cos(common_yaw), math.sin(common_yaw)
  return (
    pose(*origin, yaw=common_yaw + relative_yaw),
    pose(
      origin[0] + c * x - s * y,
      origin[1] + s * x + c * y,
      common_yaw,
    ),
  )


def check_pair(pair):
  return PreparedEntryEnvelope().check(*pair, source=SOURCE)


def test_saved_nominal_is_prepared_center_but_outside_raw_reset_support():
  envelope = PreparedEntryEnvelope()
  result = envelope.check(NOMINAL_ROOT, NOMINAL_BOARD, source=SOURCE)
  assert isinstance(result, PreparedEntryGeometryResult)
  assert result.allowed
  assert result.board_minus_robot_in_board_heading == pytest.approx(
    envelope.center_xy_m, abs=1e-14
  )
  assert result.robot_minus_board_yaw == pytest.approx(
    envelope.center_yaw_rad, abs=1e-14
  )
  assert result.prepared_center_error_xy_m == pytest.approx((0.0, 0.0), abs=1e-14)
  assert result.prepared_center_error_yaw_rad == pytest.approx(0.0, abs=1e-14)
  assert "inferred_reset_xy" not in asdict(result)
  assert (
    not FloorResetEnvelope().check(NOMINAL_ROOT, NOMINAL_BOARD, source=SOURCE).allowed
  )


def test_derived_saved_725_geometry_is_admitted_without_relabeling_it_as_a_pass():
  # Derived from historical home_settle_before_capture/trace.jsonl final row.
  # This synthetic pose pair represents its saved relative geometry only; it
  # does not recreate the historical physical state or prove mount success.
  xy = (0.004758968015942155, 0.23003680936277518)
  yaw = -0.029863302641616313
  result = check_pair(relative_pair(*xy, yaw))
  assert result.allowed
  assert result.board_minus_robot_in_board_heading == pytest.approx(xy, abs=1e-14)
  assert result.robot_minus_board_yaw == pytest.approx(yaw, abs=1e-14)
  assert result.prepared_center_error_xy_m == pytest.approx(
    (0.001248159500316811, 0.00003874678473997317), abs=1e-14
  )
  assert "not mount qualification" in result.reason


def test_raw_reset_center_keeps_old_admission_and_is_not_the_prepared_center():
  pair = relative_pair(-0.01, 0.23, 0.0)
  assert FloorResetEnvelope().check(*pair, source=SOURCE).allowed
  assert not check_pair(pair).allowed


def test_derived_current_walking_entry_is_admitted_by_both_envelopes():
  # Saved geometry from the current 650-control committed-HOME entry. Its
  # physical mount passed but rider readiness failed; admission is not success.
  pair = relative_pair(
    -0.0012194244206597186, 0.2296269210686922, -0.028645809726644385
  )
  assert FloorResetEnvelope().check(*pair, source=SOURCE).allowed
  assert check_pair(pair).allowed


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("sign", [-1, 1])
def test_closed_xy_endpoint_and_next_float_outside(axis, sign):
  envelope = PreparedEntryEnvelope()
  xy = list(envelope.center_xy_m)
  xy[axis] += sign * envelope.xy_half_width
  assert check_pair(relative_pair(*xy, envelope.center_yaw_rad)).allowed
  xy[axis] = math.nextafter(xy[axis], sign * math.inf)
  assert not check_pair(relative_pair(*xy, envelope.center_yaw_rad)).allowed


@pytest.mark.parametrize("sign", [-1, 1])
def test_yaw_rejects_beyond_fixed_window_without_changing_xy(sign):
  envelope = PreparedEntryEnvelope()
  inside = envelope.center_yaw_rad + sign * (envelope.yaw_half_width - 1e-10)
  outside = envelope.center_yaw_rad + sign * (envelope.yaw_half_width + 1e-10)
  assert check_pair(relative_pair(*envelope.center_xy_m, inside)).allowed
  assert not check_pair(relative_pair(*envelope.center_xy_m, outside)).allowed


@pytest.mark.parametrize("yaw", [0.8, -1.2, math.pi - 0.01])
def test_common_yaw_and_translation_preserve_geometry_including_angle_wrap(yaw):
  xy, relative = (0.007, 0.226), 0.03
  baseline = check_pair(relative_pair(*xy, relative))
  transformed = check_pair(
    relative_pair(*xy, relative, common_yaw=yaw, origin=(1.5, -2.75))
  )
  assert baseline.allowed and transformed.allowed
  assert transformed.board_minus_robot_in_board_heading == pytest.approx(
    baseline.board_minus_robot_in_board_heading, abs=1e-14
  )
  assert transformed.prepared_center_error_xy_m == pytest.approx(
    baseline.prepared_center_error_xy_m, abs=1e-14
  )
  assert transformed.prepared_center_error_yaw_rad == pytest.approx(
    baseline.prepared_center_error_yaw_rad, abs=1e-14
  )


def test_rejects_actor_body_features_as_exact_root_geometry():
  with pytest.raises(ValueError, match="simulated root poses"):
    PreparedEntryEnvelope().check(
      NOMINAL_ROOT, NOMINAL_BOARD, source="noisy_actor_deck_BODY"
    )


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("index", [0, 3])
def test_nonfinite_pose_is_rejected(value, index):
  invalid = list(NOMINAL_ROOT)
  invalid[index] = value
  with pytest.raises(ValueError, match="finite"):
    PreparedEntryEnvelope().check(invalid, NOMINAL_BOARD, source=SOURCE)


def test_invalid_quaternion_and_overflowing_relative_position_are_rejected():
  with pytest.raises(ValueError, match="unit length"):
    PreparedEntryEnvelope().check(
      (0, 0, 0.18, 2, 0, 0, 0), NOMINAL_BOARD, source=SOURCE
    )
  with pytest.raises(ValueError, match="remain finite"):
    PreparedEntryEnvelope().check(pose(-1e308), pose(1e308), source=SOURCE)


@pytest.mark.parametrize(
  "changes",
  [
    {"version": "unselected_v2"},
    {"center_xy_m": (-0.01, 0.23)},
    {"center_yaw_rad": 0.0},
    {"xy_half_width": 0.010001},
    {"yaw_half_width": 0.050001},
    {"center_xy_m": (math.nan, 0.23)},
  ],
)
def test_selected_constants_cannot_be_silently_changed(changes):
  with pytest.raises(ValueError, match="new profile"):
    replace(PreparedEntryEnvelope(), **changes)


def test_metadata_pins_both_nominal_reviews_is_json_safe_and_returns_fresh_values():
  envelope = PreparedEntryEnvelope()
  metadata = envelope.metadata()
  canonical = json.dumps(
    metadata, sort_keys=True, separators=(",", ":"), allow_nan=False
  )
  assert json.loads(canonical) == metadata
  assert metadata["calibration"]["source_commit"] == (
    "26c032b37e3112d6793a0992af1e09b2053c1730"
  )
  assert metadata["calibration"]["mount_policy_sha256"] == (
    "9dd6d0ec1439ad7b8935a11b366545de04769c8ac8d46f6d170015734c9d52cc"
  )
  assert {
    item["rider"]: item["review_sha256"] for item in metadata["calibration"]["evidence"]
  } == {
    "v6": "40a8d90383c761a814aeba0131a62c9a3d494f438443b31636137bd9adf1d26f",
    "v13": "ca071d110622dca47c561c3b9cdf383d41ac75dae8946f45eb699067c6ad5b06",
  }
  assert "unqualified" in metadata["scope"]
  metadata["center_xy_m"][0] = 99
  metadata["calibration"]["evidence"][0]["review_sha256"] = "wrong"
  assert (
    json.dumps(envelope.metadata(), sort_keys=True, separators=(",", ":")) == canonical
  )
