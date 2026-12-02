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
* The floor: carpet first. The wheels' rolling drag is drawn from
  WHEEL_DRAG_SCALE_RANGE (log-uniform, about a third of the boards under x2.3,
  a hard floor, the rest carpet up to x12).
* A tape wheel stop at the rear wheels is modelled (``wheel_stop=True``: two
  floor strips, height drawn from WHEEL_STOP_HEIGHT_RANGE per episode) but off
  by default: in the one open-loop test a 3 mm stop held the board fore-aft and
  let it pivot about the rear axle instead, which was worse than a free board.
* One reward added: ``mounted`` pays while the reference is in its settle
  phase (from SETTLE_S) and the robot is mounted by the Caster1 mount task's
  readiness test (``mount_success_within`` without its dwell).
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import mujoco

from mjlab.asset_zoo.robots.mini_cruiser.skateboard_constants import (
  CASTER_SINGLE_PARAMS,
)
from mjlab.entity import EntityCfg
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
# Wheel rolling drag, as a multiple of the hard-floor guess (0.22 N for this
# board's three wheels): x3 to x10 is the ride tasks' carpet (0.65 to 2.2 N),
# and the demo room is carpet. Log-uniform; the ride trains on x0.5 to x10.
WHEEL_DRAG_SCALE_RANGE = (1.0, 12.0)
# The wheel stop (optional): two strips of stacked tape across the floor, one
# just ahead of the rear wheels and one just behind, so both rear wheels sit in
# a notch. WHEEL_STOP_GAP is the clear floor between the strips,
# WHEEL_STOP_STRIP their size along and across the board, WHEEL_STOP_HEIGHT the
# build height. With the stop on, training draws the height from
# WHEEL_STOP_HEIGHT_RANGE per episode; a draw at or below zero is a floor with
# no stop (the strips sink under it), a third of the range. The notch's centre
# is up to WHEEL_STOP_SLACK off the rear axle along the board. Off, the strips
# stay WHEEL_STOP_OFF under the floor.
WHEEL_STOP_ENTITY = "wheel_stop"
WHEEL_STOP_HEIGHT = 0.002
WHEEL_STOP_GAP = 0.024
WHEEL_STOP_STRIP = (0.024, 0.20)
WHEEL_STOP_HEIGHT_RANGE = (-0.0015, 0.003)
WHEEL_STOP_SLACK = 0.002
WHEEL_STOP_OFF = -0.01
_WHEEL_STOP_HALF_THICKNESS = 0.01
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


def wheel_stop_spec() -> mujoco.MjSpec:
  """The tape wheel stop: two floor strips, their top faces at the body's z.

  The body's origin goes on the floor under the middle of the rear axle, x
  along the board. The strips are boxes whose tops are at z = 0 in the body
  frame, so the body's height above the floor is the stop's height.
  """
  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body(name="wheel_stop")
  length, width = WHEEL_STOP_STRIP
  for name, sign in (("front", 1.0), ("rear", -1.0)):
    body.add_geom(
      name=f"wheel_stop_{name}",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(length / 2, width / 2, _WHEEL_STOP_HALF_THICKNESS),
      pos=(sign * (WHEEL_STOP_GAP + length) / 2, 0.0, -_WHEEL_STOP_HALF_THICKNESS),
      friction=(1.0, 0.005, 0.0001),
      rgba=(0.2, 0.4, 0.9, 1.0),
    )
  return spec


def pupper_skate_mount_tracking_env_cfg(
  motion_file: str = SKATE_MOUNT_MOTION, play: bool = False, wheel_stop: bool = False
) -> ManagerBasedRlEnvCfg:
  """The course tracking task on the Caster1 board, for the mount trick.

  ``wheel_stop`` puts the tape wheel stop under the rear wheels (see
  WHEEL_STOP_HEIGHT_RANGE); without it the strips are sunk under the floor.
  """
  if not wheel_stop:
    stop_height = (WHEEL_STOP_OFF, WHEEL_STOP_OFF)
  elif play:
    stop_height = (WHEEL_STOP_HEIGHT, WHEEL_STOP_HEIGHT)
  else:
    stop_height = WHEEL_STOP_HEIGHT_RANGE
  cfg = pupper_tracking_env_cfg(motion_file=motion_file, play=play)
  mount_cfg = pupper_skate_mount_caster1_env_cfg(play=play, stage=2)
  ride_cfg = pupper_skate_split_caster_env_cfg(play=play, layout="single")

  # Scene: the mount task's robot (mesh collisions, its latency and gains) and
  # board, its contact sensors and its contact budget.
  tracking_robot = cfg.scene.entities["robot"]
  robot = dataclasses.replace(
    mount_cfg.scene.entities["robot"], articulation=tracking_robot.articulation
  )
  cfg.scene.entities = {
    "robot": robot,
    "board": mount_cfg.scene.entities["board"],
    WHEEL_STOP_ENTITY: EntityCfg(spec_fn=wheel_stop_spec),
  }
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
      "stop_name": WHEEL_STOP_ENTITY,
      "stop_x": -CASTER_SINGLE_PARAMS.wheelbase / 2,
      "stop_height_range": stop_height,
      "stop_slack": WHEEL_STOP_SLACK,
    },
  )
  for name in _RIDE_BOARD_EVENTS:
    cfg.events[name] = ride_cfg.events[name]
  drag = cfg.events["wheel_drag"]
  cfg.events["wheel_drag"] = dataclasses.replace(
    drag, params={**drag.params, "scale_range": WHEEL_DRAG_SCALE_RANGE}
  )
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
