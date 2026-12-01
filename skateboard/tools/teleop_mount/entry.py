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
