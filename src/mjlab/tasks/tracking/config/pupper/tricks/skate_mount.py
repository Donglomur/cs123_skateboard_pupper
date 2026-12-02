"""Skateboard mount: from a stand beside the board into the split stance.

The driver walks Pupper up to the board's right side (the board on Pupper's
left), stops at the parking spot, and presses the trick's button. Pupper then
plays the same slow motion every time. It is the teammate's scripted mount
(pull request 1, ``mount_reference_v1``), unchanged: 15 s, front left, front
right, back right, back left.

1. lean back and to the right, rise and roll the left side up;
2. tuck the front left foot back and up, carry it out over the deck edge and
   forward, and set it straight down on the deck (1.4 cm on the dog's side of
   the centre line);
3. shift a little towards the deck and step the front right foot in under the
   body, standing on the two back feet and the deck foot;
4. shift forward and step the back right foot in;
5. shift back, lift the back left foot up and out over the deck edge while the
   body moves over towards the deck, and set it down;
6. press both deck feet down and hold: the split stance (left feet on the
   deck, right feet on the floor), within 0.15 rad per joint of
   SKATE_SPLIT_POSE and 7 mm of the ride's board offset.

The stance stays at least 19 cm wide throughout (a left foot is on the deck
before the right feet step in), which the leg gains need to hold the roll.

On the three-wheeled caster board the front left foot's spot is outside the
wheels' support triangle when the caster is turned 35 to 85 degrees to the far
side (swivel angle -35 to -85 degrees): open loop the board then tips in the
right-foot steps. With the caster trailing straight (the board rolled forward
into its spot) the spot is 3 mm outside the triangle and the foot's load is
under its tipping limit.

The design is the path file (PATH_FILE): per 50 Hz frame the root pose, the
four feet, the joint angles that put the feet there, and the joints' gravity
feed-forward (static torque / kp 5.5: the extra angle a position-controlled
leg needs to hold its load). ``build`` returns the motion, which is the pose
to be reached; ``pd_targets`` adds the feed-forward and is what an open-loop
replay commands. The robot's trick controller adds nothing to the policy's
action (target = HOME + 0.75 * action), so the motion file carries the
feed-forward in its joint reference (``write_npz``): ``joint_pos`` and
``joint_vel`` are ``pd_targets`` and their rate, what the actor sees and the
exported trick carries, so the action (reference - HOME) / 0.75 replays the
open-loop mount. The body and root arrays stay the designed pose (where the
legs end up under load), which is what the rewards track, and
``joint_pos_kinematic`` holds the designed angles, which resets start from.

    uv run python -m mjlab.tasks.tracking.config.pupper.tricks.skate_mount

writes, next to this file: skate_mount.csv, skate_mount.npz (train with a
tracking task that has the board in the scene) and skate_mount_robot.csv.

Frame: the robot's stand at the start, x forward, y left. The board's centre
starts at BOARD_START in that frame and should not move.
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
# The design: one row per frame, PATH_COLUMNS wide.
PATH_FILE = HERE / "skate_mount_path.csv"
# Root x, y, z [m], roll, pitch [rad]; feet xyz in md.LEGS order; joint angles;
# gravity feed-forward per joint [rad].
PATH_COLUMNS = 5 + 12 + 12 + 12
# The motion reaches the split stance at SETTLE_S and holds it SETTLE_HOLD_S.
SETTLE_S = 13.1
SETTLE_HOLD_S = 1.9

# The parking spot: the board's centre relative to the standing robot (x
# forward, y left), board parallel to the robot: the teammate's. At 0.23 m the
# deck edge (half-width 7.3 to 7.7 cm by the feet) is 3.1 cm clear of the left
# feet, and the back left foot clears it on its way up.
BOARD_START = (0.0035, 0.23)
DECK_TOP = CASTER_SINGLE_PARAMS.deck_top_height
# The motion's phases: (start time [s], name).
PHASES = (
  (0.0, "lean back-right"),
  (1.1, "front left up and over"),
  (4.0, "front left down"),
  (4.4, "shift left"),
  (4.8, "front right steps in"),
  (6.2, "shift forward"),
  (7.7, "back right steps in"),
  (9.1, "shift back"),
  (9.5, "back left up and over, body left"),
  (12.0, "back left down"),
  (12.5, "press down"),
  (SETTLE_S, "hold"),
)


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


def load_path() -> np.ndarray:
  """The design table: frames by PATH_COLUMNS (see PATH_COLUMNS)."""
  path = np.loadtxt(PATH_FILE, delimiter=",")
  assert path.shape[1] == PATH_COLUMNS, path.shape
  return path


def foot_path() -> np.ndarray:
  """The designed foot centres: frames by 4 (md.LEGS) by 3, start frame [m]."""
  return load_path()[:, 5:17].reshape(-1, 4, 3)


def build() -> md.Motion:
  path = load_path()
  quat = np.array([md.rpy_to_quat(np.degrees((r, p, 0.0))) for r, p in path[:, 3:5]])
  motion = md.Motion(
    fps=FPS, root_pos=path[:, :3].copy(), root_quat=quat, joint_pos=path[:, 17:29]
  )
  motion.report = md.check_motion(motion)
  k = md.kinematics()
  feet = foot_path()
  worst = 0.0
  for i in range(0, len(path), 5):
    got = k.feet(motion.root_pos[i], motion.root_quat[i], motion.joint_pos[i])
    for j, leg in enumerate(md.LEGS):
      worst = max(worst, float(np.linalg.norm(got[leg] - feet[i, j])))
  motion.report["max_ik_error_m"] = round(worst, 4)
  return motion


def pd_targets() -> np.ndarray:
  """Joint angles to command for an open-loop replay: frames by 12 [rad].

  The motion's joint angles plus the gravity feed-forward, so legs under
  kp 5.5 end up at the designed angles instead of sagging under the load.
  """
  path = load_path()
  return path[:, 17:29] + path[:, 29:41]


def write_npz(motion: md.Motion, path: Path) -> Path:
  """The tracking motion file, its joint reference carrying the feed-forward.

  ``motion.save_npz`` with ``joint_pos`` replaced by ``pd_targets`` and
  ``joint_vel`` by their central difference (as save_npz differentiates), and
  the designed angles kept as ``joint_pos_kinematic``. Body arrays unchanged.
  """
  path = motion.save_npz(path)
  with np.load(path) as saved:
    data = dict(saved)
  targets = pd_targets()
  data["joint_pos_kinematic"] = data["joint_pos"]
  data["joint_pos"] = targets.astype(np.float32)
  data["joint_vel"] = np.gradient(targets, 1.0 / motion.fps, axis=0).astype(np.float32)
  np.savez(path, **data)
  return path


def support_margins(motion: md.Motion, tol: float = 0.006) -> np.ndarray:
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
  print("wrote", write_npz(motion, HERE / "skate_mount.npz"))
  print("wrote", motion.save_robot_csv(HERE / "skate_mount_robot.csv"))


if __name__ == "__main__":
  main()
