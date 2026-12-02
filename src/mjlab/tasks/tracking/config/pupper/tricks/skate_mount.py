"""Skateboard mount: from a stand beside the board into the split stance.

The driver walks Pupper up to the board's right side (the board on Pupper's
left), stops at the parking spot, and presses the trick's button. Pupper then
plays the same motion every time:

1. lean forward and to the right, lift the back left foot over the deck edge
   and set it down on the deck's centre line;
2. lean back, onto the right feet and the deck foot, and do the same with the
   front left foot;
3. lean back again and step the front right foot in under the body;
4. lean forward and step the back right foot in;
5. rise and roll into the split stance (SKATE_SPLIT_POSE, left feet on the
   deck, right feet on the floor), where the ride policy takes over.

The deck feet land where the split stance has them, on the board's centre line
(inside the three-wheel support triangle at every caster angle but -90 degrees,
where the front foot is 0.5 cm outside it and tips the board only above about
35 N), and they do not move again. While a foot is in the air the centre of mass
stays inside the other three feet; ``support_margins`` reports by how much.

    uv run python -m mjlab.tasks.tracking.config.pupper.tricks.skate_mount

writes, next to this file: skate_mount.csv, skate_mount.npz (train with a
tracking task that has the board in the scene) and skate_mount_robot.csv.

Frame: the robot's stand at the start, x forward, y left. The board's centre
starts at BOARD_START in that frame; it ends at SKATE_SPLIT_BOARD_OFFSET from
the robot, which is the ride's start.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from mjlab.asset_zoo.robots.mini_cruiser.skateboard_constants import (
  CASTER_SINGLE_PARAMS,
)
from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import (
  SKATE_SPLIT_BOARD_OFFSET,
  SKATE_SPLIT_HEIGHT,
  SKATE_SPLIT_POSE,
  SKATE_SPLIT_ROLL,
)
from mjlab.tasks.tracking.config.pupper import motion_design as md

HERE = Path(__file__).resolve().parent
FPS = 50.0
# The motion reaches the split stance at SETTLE_S and holds it SETTLE_HOLD_S.
SETTLE_S = 7.2
SETTLE_HOLD_S = 1.8

# The parking spot: the board's centre relative to the standing robot (x
# forward, y left), board parallel to the robot. At 0.22 m the deck edge
# (half-width 7.3 to 7.7 cm by the feet) is 2.1 cm clear of the left feet.
BOARD_START = (-0.01, 0.22)
DECK_TOP = CASTER_SINGLE_PARAMS.deck_top_height
STEP_Z = 0.06  # foot centre at the top of a right-foot step
# Body poses while a foot moves, in the start frame: (x, y, z) and rpy in degrees.
# A left foot lifts best from a raised body rolled left side up and pitched to
# raise that foot's hip; the lean shifts the centre of mass away from the foot.
BACK_LEFT_ROOT = ((0.03, 0.01, 0.165), (6.0, 6.0, 0.0))
FRONT_LEFT_ROOT = ((-0.03, 0.03, 0.168), (6.0, -6.0, 0.0))
FRONT_RIGHT_ROOT = ((-0.03, 0.065, 0.16), (3.0, 0.0, 0.0))
BACK_RIGHT_ROOT = ((0.03, 0.075, 0.16), (3.0, 0.0, 0.0))
# A left foot's path from the floor to the deck, as (y, z) of the foot centre:
# up beside the body, out over the deck edge with the sole 3 cm above the deck
# top (the body sags about 1 cm under PD), then down onto its spot.
BACK_LEFT_PATH = ((0.10, 0.11), (0.13, 0.155), (0.18, 0.155))
FRONT_LEFT_PATH = ((0.11, 0.10), (0.13, 0.125), (0.175, 0.145))


def split_root() -> tuple[tuple[float, float, float], tuple[float, float, float]]:
  """The final root position and rpy (degrees) in the start frame."""
  k = md.kinematics()
  quat = md.rpy_to_quat((math.degrees(SKATE_SPLIT_ROLL), 0.0, 0.0))
  feet = k.feet(np.array([0.0, 0.0, SKATE_SPLIT_HEIGHT]), quat, SKATE_SPLIT_POSE)
  right_z = 0.5 * (feet["front_r"][2] + feet["back_r"][2])
  z = SKATE_SPLIT_HEIGHT + md.FOOT_RADIUS - right_z
  x = BOARD_START[0] - SKATE_SPLIT_BOARD_OFFSET[0]
  y = BOARD_START[1] - SKATE_SPLIT_BOARD_OFFSET[1]
  return (x, y, z), (math.degrees(SKATE_SPLIT_ROLL), 0.0, 0.0)


def split_feet() -> dict[str, tuple[float, float, float]]:
  """The split stance's four feet, in the start frame."""
  root, rpy = split_root()
  k = md.kinematics()
  feet = k.feet(np.array(root), md.rpy_to_quat(rpy), SKATE_SPLIT_POSE)
  return {leg: (float(p[0]), float(p[1]), float(p[2])) for leg, p in feet.items()}


def keyframes() -> list[md.Keyframe]:
  stand = md.stand_feet()
  end = split_feet()
  root_end, rpy_end = split_root()
  fr, fl, br, bl = (stand[leg] for leg in md.LEGS)
  fr_d, fl_d, br_d, bl_d = (end[leg] for leg in md.LEGS)

  def kf(t, pose, fr_=fr, fl_=fl, br_=br, bl_=bl):
    feet = {"front_r": fr_, "front_l": fl_, "back_r": br_, "back_l": bl_}
    return md.Keyframe(t, pose[0], pose[1], feet=feet)

  def path(foot, points):
    return [(foot[0], y, z) for y, z in points]

  def step(a, b):  # a right foot in the middle of its step
    return (0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), STEP_Z)

  b1, b2, b3 = path(bl, BACK_LEFT_PATH)
  f1, f2, f3 = path(fl, FRONT_LEFT_PATH)
  bl_pose, fl_pose = BACK_LEFT_ROOT, FRONT_LEFT_ROOT
  fr_pose, br_pose = FRONT_RIGHT_ROOT, BACK_RIGHT_ROOT
  return [
    md.stand(0.0),
    md.stand(0.3),
    # 1. Back left foot onto the deck: lean forward-right onto the other three.
    kf(1.0, bl_pose),
    kf(1.25, bl_pose, bl_=b1),
    kf(1.5, bl_pose, bl_=b2),
    kf(1.8, bl_pose, bl_=b3),
    kf(2.1, bl_pose, bl_=bl_d),
    # 2. Front left foot: lean back, onto the right feet and the deck foot.
    kf(2.8, fl_pose, bl_=bl_d),
    kf(3.05, fl_pose, fl_=f1, bl_=bl_d),
    kf(3.3, fl_pose, fl_=f2, bl_=bl_d),
    kf(3.6, fl_pose, fl_=f3, bl_=bl_d),
    kf(3.9, fl_pose, fl_=fl_d, bl_=bl_d),
    # 3. Front right foot in under the body: lean back and towards the deck.
    kf(4.6, fr_pose, fl_=fl_d, bl_=bl_d),
    kf(4.9, fr_pose, fr_=step(fr, fr_d), fl_=fl_d, bl_=bl_d),
    kf(5.2, fr_pose, fr_=fr_d, fl_=fl_d, bl_=bl_d),
    # 4. Back right foot in: lean forward.
    kf(5.9, br_pose, fr_=fr_d, fl_=fl_d, bl_=bl_d),
    kf(6.2, br_pose, fr_=fr_d, fl_=fl_d, br_=step(br, br_d), bl_=bl_d),
    kf(6.5, br_pose, fr_=fr_d, fl_=fl_d, br_=br_d, bl_=bl_d),
    # 5. Into the split stance, and hold it: the settle phase.
    kf(SETTLE_S, (root_end, rpy_end), fr_d, fl_d, br_d, bl_d),
    kf(SETTLE_S + SETTLE_HOLD_S, (root_end, rpy_end), fr_d, fl_d, br_d, bl_d),
  ]


def build() -> md.Motion:
  return md.build_motion(keyframes(), fps=FPS)


def support_margins(motion: md.Motion, tol: float = 0.003) -> np.ndarray:
  """Per frame, how far the centre of mass is inside the feet that are down [m].

  A foot is down when its centre is within ``tol`` of the floor or the deck
  top. The margin is the smallest distance from the COM's ground projection
  to an edge of the feet's convex hull, negative outside it.
  """
  k = md.kinematics()
  out = np.zeros(len(motion.root_pos))
  heights = (md.FOOT_RADIUS, DECK_TOP + md.FOOT_RADIUS)
  for i in range(len(motion.root_pos)):
    feet = k.feet(motion.root_pos[i], motion.root_quat[i], motion.joint_pos[i])
    com = k.data.subtree_com[1][:2].copy()
    down = [p[:2] for p in feet.values() if min(abs(p[2] - h) for h in heights) < tol]
    out[i] = _hull_margin(np.array(down), com)
  return out


def _hull_margin(points: np.ndarray, p: np.ndarray) -> float:
  if len(points) < 3:
    return -1.0
  c = points.mean(axis=0)
  order = np.argsort(np.arctan2(points[:, 1] - c[1], points[:, 0] - c[0]))
  pts = points[order]
  margin = np.inf
  for a, b in zip(pts, np.roll(pts, -1, axis=0), strict=True):
    edge = b - a
    normal = np.array([-edge[1], edge[0]]) / np.linalg.norm(edge)  # inward (CCW)
    margin = min(margin, float((p - a) @ normal))
  return margin


def main() -> None:
  motion = build()
  for key, value in motion.report.items():
    print(f"{key:36} {value}")
  margins = support_margins(motion)
  print(f"{'min_com_support_margin_m':36} {margins.min():.4f}")
  print("wrote", motion.save_csv(HERE / "skate_mount.csv"))
  print("wrote", motion.save_npz(HERE / "skate_mount.npz"))
  print("wrote", motion.save_robot_csv(HERE / "skate_mount_robot.csv"))


if __name__ == "__main__":
  main()
