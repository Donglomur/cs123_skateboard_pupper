"""The skateboard-mount trick: the course's tracking task with the board in it.

``Mjlab-Tracking-SkateMount-Caster1-Pupper-v3`` trains a trick policy that
plays ``tricks/skate_mount.py``: from a stand at the parking spot beside the
single-caster board into the split stance the Caster1 ride starts from. It is
``pupper_tracking_env_cfg`` (``Mjlab-Tracking-Flat-Pupper-v3``) with:

* The actor, action, reference and exporter contract unchanged: the actor sees
  the reference joints, the reference body orientation relative to the robot's,
  angular velocity, joints and the last action (export_trick's
  TRICK_OBS_COMPONENTS), so the policy exports and loads on the robot like
  any course trick. It cannot see the board.
* The board: CASTER_SINGLE_PARAMS, free, placed at the reference's
  BOARD_START from the robot plus a placement error (BOARD_X_RANGE,
  BOARD_Y_RANGE, BOARD_YAW_RANGE). Its randomisation is the Caster1 ride's
  (mass, deck and wheel grip, wheel and swivel drag, rear roll stiffness, a
  caster angle anywhere in +-pi), but the deck height only DECK_HEIGHT_RANGE:
  the deck feet land blind, at the reference's height.
* The robot: the mount tasks' (every visual mesh collides, so a shin or the
  torso cannot pass through the deck), with the course trick's latency, gains
  and mass randomisation.
* Starts: always the reference's first frame (``sampling_mode="start"``). The
  driver's button always starts the trick there, and a mid-motion start would
  need the board placed under feet that are already on it. The robot's own
  start pose is the reference's, with a small tilt and joint spread; the
  placement error is the board's.
* Root tracking: kept as the course has it. The reference is written in the
  start stand's frame and every episode starts there, so its "global" root is
  the root relative to the start pose; the board's placement error is not in
  it (the robot cannot see the board), and the 0.3 m position width is loose
  next to the 2 cm error.
* Terminations: the course's (body height, orientation, feet height) plus the
  mount tasks' ``board_tipped``. The episode ends just before the reference
  does, so the reference never wraps back to its first frame.
* One reward added: ``mounted`` pays while the reference is in its settle
  phase (from SETTLE_S) and the robot is mounted by the Caster1 mount task's
  readiness test (``mount_success_within`` without its dwell).
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.tasks.pupper_skate.mdp import mount
from mjlab.tasks.pupper_skate.pupper_skate_mount_env_cfg import (
  CASTER1_MOUNT_BOARD_X_TOLERANCE,
  CASTER1_MOUNT_TRAIN_ANG_SPEED,
  pupper_skate_mount_caster1_env_cfg,
)
from mjlab.tasks.pupper_skate.pupper_skate_split_env_cfg import (
  pupper_skate_split_caster_env_cfg,
)
from mjlab.tasks.tracking.config.pupper import skate_mount_mdp
from mjlab.tasks.tracking.config.pupper.env_cfgs import pupper_tracking_env_cfg
from mjlab.tasks.tracking.config.pupper.tricks.skate_mount import (
  BOARD_START,
  SETTLE_HOLD_S,
  SETTLE_S,
)
from mjlab.tasks.tracking.mdp import MotionCommandCfg

SKATE_MOUNT_MOTION = str(Path(__file__).resolve().parent / "tricks" / "skate_mount.npz")
# The board's placement error at the parking spot, around BOARD_START.
BOARD_X_RANGE = (-0.02, 0.02)
BOARD_Y_RANGE = (-0.02, 0.02)
BOARD_YAW_RANGE = (-0.1, 0.1)
# The caster's swivel angle at the start: anywhere (the robot cannot sense it).
CASTER_ANGLE_RANGE = (-math.pi, math.pi)
# Deck height spread. The ride trains on -3.5 to +1.5 cm; the mount's deck feet
# land at the reference's height without seeing the deck, so only +-1 cm.
DECK_HEIGHT_RANGE = (-0.01, 0.01)
MOUNTED_WEIGHT = 2.0
# Half the course trick's shove (pupper_tracking_env_cfg's velocity_range).
PUSH_VELOCITY_RANGE = {
  "x": (-0.1, 0.1),
  "y": (-0.1, 0.1),
  "z": (-0.05, 0.05),
  "roll": (-0.15, 0.15),
  "pitch": (-0.15, 0.15),
  "yaw": (-0.15, 0.15),
}
# Board events taken from the Caster1 ride, by name.
_RIDE_BOARD_EVENTS = (
  "board_inertial",
  "deck_friction",
  "wheel_friction",
  "wheel_drag",
  "truck_stiffness",
  "deck_height",
  "swivel_drag",
)
# Sensors the mount readiness test reads, taken from the Caster1 mount task.
_MOUNT_SENSORS = (
  "deck_feet_contact",
  "ground_feet_contact",
  "mount_shell_on_deck",
  "mount_shell_on_ground",
)


def pupper_skate_mount_tracking_env_cfg(
  motion_file: str = SKATE_MOUNT_MOTION, play: bool = False
) -> ManagerBasedRlEnvCfg:
  """The course tracking task on the Caster1 board, for the mount trick."""
  cfg = pupper_tracking_env_cfg(motion_file=motion_file, play=play)
  mount_cfg = pupper_skate_mount_caster1_env_cfg(play=play, stage=2)
  ride_cfg = pupper_skate_split_caster_env_cfg(play=play, layout="single")

  # Scene: the mount task's robot (mesh collisions, its latency and gains) and
  # board, its contact sensors and its contact budget.
  tracking_robot = cfg.scene.entities["robot"]
  robot = dataclasses.replace(
    mount_cfg.scene.entities["robot"], articulation=tracking_robot.articulation
  )
  cfg.scene.entities = {"robot": robot, "board": mount_cfg.scene.entities["board"]}
  by_name = {s.name: s for s in mount_cfg.scene.sensors or ()}
  cfg.scene.sensors = (
    *(cfg.scene.sensors or ()),
    *(by_name[n] for n in _MOUNT_SENSORS),
  )
  cfg.sim = mount_cfg.sim

  # Starts: the reference's first frame, the board placed beside it.
  motion = cfg.commands["motion"]
  assert isinstance(motion, MotionCommandCfg)
  motion.sampling_mode = "start"
  motion.pose_range = {
    "z": (0.0, 0.005),
    "roll": (-0.03, 0.03),
    "pitch": (-0.03, 0.03),
  }
  motion.velocity_range = {}
  motion.joint_position_range = (-0.05, 0.05)
  cfg.events["reset_board"] = EventTermCfg(
    func=skate_mount_mdp.reset_board_beside_robot,
    mode="reset",
    params={
      "board_offset": BOARD_START,
      "x_range": BOARD_X_RANGE,
      "y_range": BOARD_Y_RANGE,
      "yaw_range": BOARD_YAW_RANGE,
    },
  )
  for name in _RIDE_BOARD_EVENTS:
    cfg.events[name] = ride_cfg.events[name]
  height = cfg.events["deck_height"]
  cfg.events["deck_height"] = dataclasses.replace(
    height, params={**height.params, "ranges": DECK_HEIGHT_RANGE}
  )
  # After reset_board, which zeroes the swivel.
  cfg.events["reset_caster_swivel"] = EventTermCfg(
    mode="reset",
    func=ride_cfg.events["reset_caster_swivel"].func,
    params={
      **ride_cfg.events["reset_caster_swivel"].params,
      "position_range": CASTER_ANGLE_RANGE,
    },
  )
  # A shove mid-mount pushes the board too: the course's push, at half speed.
  if "push_robot" in cfg.events:  # training only
    cfg.events["push_robot"].params["velocity_range"] = PUSH_VELOCITY_RANGE

  # The episode ends two frames before the reference does (it has
  # (SETTLE_S + SETTLE_HOLD_S) * 50 + 1 frames), so it never wraps around.
  step_dt = cfg.sim.mujoco.timestep * cfg.decimation
  cfg.episode_length_s = (round((SETTLE_S + SETTLE_HOLD_S) / step_dt) - 1) * step_dt

  cfg.terminations["board_tipped"] = mount_cfg.terminations["board_tipped"]
  cfg.rewards["mounted"] = RewardTermCfg(
    func=skate_mount_mdp.mounted_while_settling,
    weight=MOUNTED_WEIGHT,
    params={
      "command_name": "motion",
      "settle_start_s": SETTLE_S,
      "max_board_x": CASTER1_MOUNT_BOARD_X_TOLERANCE,
      "max_angular_speed": (
        mount.MOUNT_STABLE_ANGULAR_SPEED if play else CASTER1_MOUNT_TRAIN_ANG_SPEED
      ),
    },
  )
  cfg.viewer.distance = 1.2
  return cfg
