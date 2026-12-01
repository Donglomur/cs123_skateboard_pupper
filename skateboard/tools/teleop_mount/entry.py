"""Explicit floor-reset geometry in board heading axes, never actor BODY XY."""

from __future__ import annotations

import math
from dataclasses import dataclass


def _yaw(pose):
  if len(pose) != 7 or not all(math.isfinite(float(v)) for v in pose):
    raise ValueError("world pose must have seven finite position/wxyz values")
  w, x, y, z = map(float, pose[3:])
  norm = math.sqrt(w * w + x * x + y * y + z * z)
  if abs(norm - 1.0) > 1e-3:
    raise ValueError("world quaternion must be unit length")
  w, x, y, z = (v / norm for v in (w, x, y, z))
  return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


@dataclass(frozen=True)
class GeometryResult:
  allowed: bool
  board_minus_robot_in_board_heading: tuple[float, float]
  inferred_reset_xy: tuple[float, float]
  robot_minus_board_yaw: float
  reason: str


@dataclass(frozen=True)
class FloorResetEnvelope:
  """Source initial-placement support, not a learned robustness certificate.

  Floor seed board-root offset=(-.01,.23)m; robot XY noise is ±.01m,
  robot/board relative yaw ±.05rad. Common yaw cancels in these axes.
  Pose source must be unbiased simulated root poses. Noisy deck BODY actor
  features cannot establish exact membership and are rejected as a source.
  """

  version: str = "floor_reset_support_v1"
  offset: tuple[float, float] = (-0.01, 0.23)
  xy_half_width: float = 0.01
  yaw_half_width: float = 0.05
  provenance: str = (
    "mount_curriculum.py floor reset/source0d365c4; qualification unproven"
  )

  def __post_init__(self):
    if (
      self.version != "floor_reset_support_v1"
      or self.offset != (-0.01, 0.23)
      or self.xy_half_width != 0.01
      or self.yaw_half_width != 0.05
    ):
      raise ValueError(
        "this source-supported profile cannot silently widen its envelope"
      )

  def check(self, robot_world, board_root_world, *, source):
    if source != "sim_ground_truth_root_poses":
      raise ValueError("exact reset envelope requires explicit simulated root poses")
    robot_yaw, board_yaw = _yaw(robot_world), _yaw(board_root_world)
    dx, dy = (float(board_root_world[i]) - float(robot_world[i]) for i in range(2))
    c, s = math.cos(board_yaw), math.sin(board_yaw)
    x, y = c * dx + s * dy, -s * dx + c * dy
    inferred = (self.offset[0] - x, self.offset[1] - y)
    relative = math.atan2(
      math.sin(robot_yaw - board_yaw), math.cos(robot_yaw - board_yaw)
    )
    allowed = (
      max(map(abs, inferred)) <= self.xy_half_width
      and abs(relative) <= self.yaw_half_width
    )
    return GeometryResult(
      allowed,
      (x, y),
      inferred,
      relative,
      "inside source initial-reset XY/yaw placement support; not mount qualification"
      if allowed
      else "outside source initial-reset XY/yaw support; mount inference is not permitted",
    )


@dataclass(frozen=True)
class PreparedEntryGeometryResult:
  allowed: bool
  board_minus_robot_in_board_heading: tuple[float, float]
  robot_minus_board_yaw: float
  prepared_center_error_xy_m: tuple[float, float]
  prepared_center_error_yaw_rad: float
  reason: str


@dataclass(frozen=True)
class PreparedEntryEnvelope:
  """Pinned nominal prepared point with an explicit experimental entry window.

  Both nominal rider flows passed at the calibration point. The surrounding
  window is an admission choice, not evidence of neighborhood robustness.
  This envelope applies after HOLD; it does not replace raw-request diagnostics.
  """

  version: str = "nominal_prepared_entry_v1"
  center_xy_m: tuple[float, float] = (
    0.003510808515625344,
    0.2299980625780352,
  )
  center_yaw_rad: float = 4.116325672127224e-7
  xy_half_width: float = 0.01
  yaw_half_width: float = 0.05

  def __post_init__(self):
    if (
      self.version != "nominal_prepared_entry_v1"
      or self.center_xy_m != (0.003510808515625344, 0.2299980625780352)
      or self.center_yaw_rad != 4.116325672127224e-7
      or self.xy_half_width != 0.01
      or self.yaw_half_width != 0.05
    ):
      raise ValueError("prepared entry calibration changes require a new profile")

  def metadata(self):
    """Return a fresh, JSON-compatible calibration record without file access."""
    return {
      "version": self.version,
      "frame": "board_minus_robot_root_in_board_heading_axes",
      "pose_source": "sim_ground_truth_root_poses",
      "center_xy_m": list(self.center_xy_m),
      "center_yaw_rad": self.center_yaw_rad,
      "xy_half_width_m": self.xy_half_width,
      "yaw_half_width_rad": self.yaw_half_width,
      "residual": "observed_minus_calibrated_center; yaw wrapped to [-pi,pi]",
      "applies": "post_hold_before_first_mount_inference",
      "calibration": {
        "source_commit": "26c032b37e3112d6793a0992af1e09b2053c1730",
        "mount_policy_sha256": "9dd6d0ec1439ad7b8935a11b366545de04769c8ac8d46f6d170015734c9d52cc",
        "entry_mode": "nominal",
        "startup_profile": "board_mount_fade_20ms_sim_v1",
        "rider_control_profile": "board_relative_yaw_hold_v1",
        "seed": 10,
        "boundary": "after_50_HOME_and_100_measured_q_HOLD_before_first_mount_inference",
        "center_selection": "identical_observed_prepared_entry_in_both_passing_nominal_flows",
        "evidence": [
          {
            "rider": "v6",
            "report_sha256": "836fd35b93f991734ff1b4276d70c266107984314722b92d903bc7098928945c",
            "review_sha256": "40a8d90383c761a814aeba0131a62c9a3d494f438443b31636137bd9adf1d26f",
          },
          {
            "rider": "v13",
            "report_sha256": "3de0d8f9b1b2320f37199d7a3d0b8f86663791fd231483b1b710867abc0d8a48",
            "review_sha256": "ca071d110622dca47c561c3b9cdf383d41ac75dae8946f45eb699067c6ad5b06",
          },
        ],
      },
      "scope": "calibration_point_passed; surrounding_window_and_new_walking_flow_unqualified",
    }

  def check(self, robot_world, board_root_world, *, source):
    if source != "sim_ground_truth_root_poses":
      raise ValueError("prepared entry envelope requires explicit simulated root poses")
    robot_yaw, board_yaw = _yaw(robot_world), _yaw(board_root_world)
    dx, dy = (float(board_root_world[i]) - float(robot_world[i]) for i in range(2))
    c, s = math.cos(board_yaw), math.sin(board_yaw)
    x, y = c * dx + s * dy, -s * dx + c * dy
    relative = math.atan2(
      math.sin(robot_yaw - board_yaw), math.cos(robot_yaw - board_yaw)
    )
    if not all(math.isfinite(value) for value in (x, y, relative)):
      raise ValueError("prepared entry geometry must remain finite")
    error_xy = (x - self.center_xy_m[0], y - self.center_xy_m[1])
    error_yaw = math.atan2(
      math.sin(relative - self.center_yaw_rad),
      math.cos(relative - self.center_yaw_rad),
    )
    # Compare against the closed endpoints themselves: subtracting the center
    # first can put a representable endpoint one rounding unit outside its width.
    allowed = (
      self.center_xy_m[0] - self.xy_half_width
      <= x
      <= self.center_xy_m[0] + self.xy_half_width
      and self.center_xy_m[1] - self.xy_half_width
      <= y
      <= self.center_xy_m[1] + self.xy_half_width
      and self.center_yaw_rad - self.yaw_half_width
      <= relative
      <= self.center_yaw_rad + self.yaw_half_width
    )
    return PreparedEntryGeometryResult(
      allowed,
      (x, y),
      relative,
      error_xy,
      error_yaw,
      "inside pinned nominal prepared-entry window; not mount qualification"
      if allowed
      else "outside pinned nominal prepared-entry window; mount inference is not permitted",
    )
