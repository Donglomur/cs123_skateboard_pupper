"""A separate, manually aligned mounting skill for the split-stance rider.

This task learns to put the left feet on the deck while the right feet stay on
the floor. It does not approach an unknown board, ride, or switch controllers.
The three reset stages are an explicit reverse curriculum: settle on the
board, place the second left foot, then mount from the floor. All stages use
the same free board, rewards, actor interface and HOME action/observation
offset. Advance checkpoints only after the preceding stage passes its audit.

Unlike the rider's sparse collision model, this task enables the robot's
visual mesh hulls as collisions. This prevents a mounting policy from passing
its torso or upper legs through the deck. These are approximate convex hulls,
not a validated model of the physical robot's clearances.
"""

from __future__ import annotations

import dataclasses
import math

import mujoco

from mjlab.asset_zoo.robots.mini_cruiser.skateboard_constants import DECK_GEOM_NAME
from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import (
  DEFAULT_POSE,
  HOME_KEYFRAME,
  PUPPER_EFFORT_LIMIT,
  SKATE_SPLIT_BOARD_OFFSET,
  SKATE_SPLIT_KEYFRAME,
  SKATE_SPLIT_POSE,
  get_spec,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.pupper_skate import mdp
from mjlab.tasks.pupper_skate.mdp import mount
from mjlab.tasks.pupper_skate.pupper_skate_split_env_cfg import (
  STEER_TRUCK_STIFFNESS_SCALE,
  _caster_board,
  pupper_skate_split_balance_env_cfg,
)

# The continuous floor-start feasibility trajectory completes its 1.5 s
# stable-goal dwell at 14.02 s. Let training observe that demonstrated outcome;
# the separate audit still requires retention through the same 15 s deadline.
MOUNT_EPISODE_S = 15.0
MOUNT_DWELL_S = 1.5
MOUNT_GROUND_BOARD_OFFSET = (-0.01, 0.23)
MOUNT_ONE_FOOT_BOARD_OFFSET = (-0.01, 0.215)

# Inverse kinematics on the source robot, at root z=0.16 and roll=0.06.
# Foot centres: FR=(.066,-.1,.01995), FL=(.066,.175,.12295),
# BR=(-.084,-.1,.01995), BL=(-.084,.1,.01995). The front left foot is on
# the measured 0.103 m deck; the other three are on the floor. Joint margins
# exceed 0.42 rad. This is a kinematic reset seed, not a demonstrated motion.
MOUNT_ONE_FOOT_POSE = (
  0.1942771872, 0.0516284260, -0.3919945969,
  0.2666065475, -0.8956547470, -0.1778818316,
  0.2236386040, 0.1357721526, -0.4381906386,
  -0.3122993234, -0.0067777861, 0.6137325430,
)  # fmt: skip

# The lower-leg meshes contain the foot itself. Their floor contacts are
# legitimate, so only torso, hip and upper-leg hulls are forbidden supports.
MOUNT_SUPPORT_SHELL_PATTERN = (
  r"^mount_shell_(BodyV4v70_001|LegAssemblyForFlangedv26_"
  r"(001|002|005|006|010|011|013|014))_collision$"
)


def get_mount_robot_spec() -> mujoco.MjSpec:
  """Enable the existing zero-density visual hulls for this task only.

  Every body already has an explicit inertial, and the mesh geoms have zero
  density. Enabling contacts therefore does not add mass or change gains.
  The inherited collision editor also configures these named geoms.
  """
  spec = get_spec()
  for geom in spec.geoms:
    if geom.type != mujoco.mjtGeom.mjGEOM_MESH:
      continue
    geom.name = f"mount_shell_{geom.meshname}_collision"
    geom.contype = 1
    geom.conaffinity = 1
    spec.mesh(geom.meshname).maxhullvert = 64
  return spec


def _shell_contact(name: str, on_deck: bool) -> ContactSensorCfg:
  return ContactSensorCfg(
    name=name,
    primary=ContactMatch(
      mode="geom", pattern=MOUNT_SUPPORT_SHELL_PATTERN, entity="robot"
    ),
    secondary=(
      ContactMatch(mode="geom", pattern=DECK_GEOM_NAME, entity="board")
      if on_deck
      else ContactMatch(mode="body", pattern="terrain")
    ),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )


def pupper_skate_mount_env_cfg(
  play: bool = False, stage: int = 2
) -> ManagerBasedRlEnvCfg:
  """Build stage 0 (settle), 1 (one foot), or 2 (ground start).

  Ground starts cover 1 cm and 0.05 rad of relative placement error. This is
  a bounded skill triggered after the operator aligns Pupper beside the board,
  not a board detector. Stage 2 is the only stage that tests a floor start.
  """
  if stage not in (0, 1, 2):
    raise ValueError(f"mount stage must be 0, 1 or 2, got {stage}")
  cfg = pupper_skate_split_balance_env_cfg(play=play)
  cfg.episode_length_s = MOUNT_EPISODE_S
  robot = cfg.scene.entities["robot"]
  # The controller's initialization pose must be a floor-standing pose. The
  # reset below can place training examples nearer the terminal split stance
  # without silently changing the policy's observation/action coordinates.
  robot.init_state = dataclasses.replace(HOME_KEYFRAME)
  robot.spec_fn = get_mount_robot_spec
  cfg.sim.nconmax = 160
  cfg.sim.njmax = 1600

  if stage == 0:
    # The legacy seed starts with 8--11 mm of soft-contact penetration.
    # Clear the floor/deck before falling onto the full collision hulls.
    root_pos = (*SKATE_SPLIT_KEYFRAME.pos[:2], SKATE_SPLIT_KEYFRAME.pos[2] + 0.014)
    root_quat = SKATE_SPLIT_KEYFRAME.rot
    joints = SKATE_SPLIT_POSE
    board_offset = SKATE_SPLIT_BOARD_OFFSET
  elif stage == 1:
    root_pos = (0.0, 0.0, 0.163)
    root_quat = (math.cos(0.03), math.sin(0.03), 0.0, 0.0)
    joints = MOUNT_ONE_FOOT_POSE
    board_offset = MOUNT_ONE_FOOT_BOARD_OFFSET
  else:
    root_pos = HOME_KEYFRAME.pos
    root_quat = HOME_KEYFRAME.rot
    joints = DEFAULT_POSE
    board_offset = MOUNT_GROUND_BOARD_OFFSET

  # One reset owns both entities; no inherited reset can later scatter a
  # foot through the deck or overwrite a curriculum pose. Keep the IMU reset.
  for name in ("reset_base", "reset_robot_joints", "reset_board"):
    cfg.events.pop(name, None)
  cfg.events["reset_mount"] = EventTermCfg(
    func=mount.reset_mount_layout,
    mode="reset",
    params={
      "robot_pos": root_pos,
      "robot_quat": root_quat,
      "joint_pos": joints,
      "board_offset": board_offset,
      "xy_noise": 0.01 if stage == 2 else 0.003,
      "yaw_noise": 0.02,
      "relative_yaw_noise": 0.05 if stage == 2 else 0.02,
    },
  )
  # The reset seeds are solved at the measured height. Height randomization
  # needs newly solved poses rather than moving a deck into an existing foot.
  cfg.events.pop("deck_height", None)
  cfg.events.pop("push_robot", None)
  cfg.events.pop("nudge_board", None)
  # Match the rider's loosened trucks, retaining board and robot uncertainty.
  cfg.events["truck_stiffness"].params = {
    **cfg.events["truck_stiffness"].params,
    "ranges": STEER_TRUCK_STIFFNESS_SCALE,
  }
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    _shell_contact("mount_shell_on_deck", on_deck=True),
    _shell_contact("mount_shell_on_ground", on_deck=False),
  )
  # A lower-leg visual hull includes the sole and shares load with the old
  # foot sphere. Aggregate each lower-leg body's contacts into one foot
  # assembly; a sphere-only force threshold would miss this real support.
  # The MDP still requires the foot centre inside/above the deck or near the
  # floor, so a shin touching the side cannot count as a mounted foot.
  for sensor in cfg.scene.sensors:
    if isinstance(sensor, ContactSensorCfg) and sensor.name in (
      "deck_feet_contact",
      "ground_feet_contact",
    ):
      side = "l" if sensor.name == "deck_feet_contact" else "r"
      sensor.primary = ContactMatch(
        mode="body", pattern=rf"leg_(front|back)_{side}_3", entity="robot"
      )
  cfg.observations["critic"].terms["mount_state"] = ObservationTermCfg(
    func=mount.mount_observations
  )

  # No velocity command: activating this policy asks for the mount itself.
  # The inherited actor is still zero_reference_actor_obs, 48 x 20.
  cfg.rewards = {
    "mount_progress": RewardTermCfg(func=mount.mount_progress, weight=3.0),
    "mount_stability": RewardTermCfg(func=mount.mount_stability, weight=2.0),
    "right_support": RewardTermCfg(
      func=mdp.contact_count,
      weight=0.5,
      params={"sensor_name": "ground_feet_contact"},
    ),
    "board_still": RewardTermCfg(func=mdp.board_speed_l2, weight=-1.0),
    "knees_on_deck": RewardTermCfg(
      func=mdp.contact_count,
      weight=-1.0,
      params={"sensor_name": "knees_on_deck"},
    ),
    "shell_on_deck": RewardTermCfg(
      func=mdp.contact_count,
      weight=-2.0,
      params={"sensor_name": "mount_shell_on_deck"},
    ),
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.03),
    "joint_vel_l2": RewardTermCfg(func=mdp.joint_vel_l2, weight=-1e-3),
    "joint_speed_limit": RewardTermCfg(
      func=mdp.joint_speed_over_limit, weight=-0.3, params={"limit": 5.0}
    ),
    "torque_saturation": RewardTermCfg(
      func=mdp.torque_saturation,
      weight=-1.5,
      params={"limit": PUPPER_EFFORT_LIMIT},
    ),
    # Exceeds the discounted return of indefinitely hovering near success:
    # bounded dense rewards total at most 12/s, or 24 at dt=.02, gamma=.99.
    "mount_completion": RewardTermCfg(func=mount.mount_completion, weight=50.0),
    "mount_failure": RewardTermCfg(func=mount.mount_failure, weight=-10.0),
  }

  # Starting with no deck contact is the task, not a failure. Falls and a
  # tipped board remain failures throughout; touching the rim is not success.
  cfg.terminations.pop("feet_off_deck", None)
  cfg.terminations["mount_out_of_reach"] = TerminationTermCfg(
    func=mount.mount_out_of_reach, params={"max_distance": 0.45}
  )
  for name, sensor in (
    ("mount_body_on_deck", "mount_shell_on_deck"),
    ("mount_body_on_ground", "mount_shell_on_ground"),
  ):
    cfg.terminations[name] = TerminationTermCfg(
      func=mdp.contact_held,
      params={"sensor_name": sensor, "max_contact_s": 0.12},
    )
  # Success is a true terminal state, not a timeout. This lets PPO learn the
  # completion bonus without bootstrapping through a fresh reset.
  cfg.terminations["mount_success"] = TerminationTermCfg(
    func=mount.mount_success, params={"dwell_s": MOUNT_DWELL_S}
  )
  return cfg


##
# Caster1 (our branch, not PR #1): the three stages on the single front caster
# board as built (CASTER_SINGLE_PARAMS).
##

# The Caster1 ride resets its board within +-3 cm fore-aft of the stance, so a
# mount only counts as done inside that spread (PR #1: 4 cm).
CASTER1_MOUNT_BOARD_X_TOLERANCE = 0.03
# Robot-to-board yaw shaping (``mount.mount_yaw``). The env's own weight, so a
# notebook cell without the line still trains with it.
CASTER1_MOUNT_YAW_WEIGHT = 2.0
# Training only: the success dwell's robot and board angular-speed bound
# (mount_metrics: 0.3 rad/s), so sampled actions can still complete it.
CASTER1_MOUNT_TRAIN_ANG_SPEED = 0.8


def pupper_skate_mount_caster1_env_cfg(
  play: bool = False, stage: int = 2
) -> ManagerBasedRlEnvCfg:
  """``pupper_skate_mount_env_cfg`` (stage 0, 1 or 2) on the Caster1 board.

  What differs from PR #1's stage:

  * ``_caster_board(cfg, "single")``: the single-caster board entity, the
    three wheels in ``wheel_friction``, ``truck_stiffness`` kept (the stage's
    loosened share of the one rear truck), ``swivel_drag`` added, and
    ``reset_caster_swivel`` added after ``reset_mount``, which zeroes every
    board joint, so the caster starts each episode at any angle.
  * ``mount_success`` bounds the board's fore-aft offset to
    CASTER1_MOUNT_BOARD_X_TOLERANCE; in training (not play) its robot and
    board angular-speed bounds are CASTER1_MOUNT_TRAIN_ANG_SPEED, not 0.3.
  * ``mount_yaw`` (CASTER1_MOUNT_YAW_WEIGHT) rewards yaw alignment with the
    board while all four feet are on their supports.
  * Training only: ``mount_joint_limit_violation`` ends an episode whose
    measured joint crosses a hard limit, just before ``mount_success``, as
    PR #1's ``train_mount.py`` installs it (``uv run train`` does not).

  The other rewards, the actor (48 x 20, no board terms), the critic's
  ``mount_state``, the resets and ``board_tipped`` (inherited) are the stage's.
  """
  cfg = pupper_skate_mount_env_cfg(play=play, stage=stage)
  _caster_board(cfg, "single")
  success = cfg.terminations.pop("mount_success")
  if not play:
    cfg.terminations["mount_joint_limit_violation"] = TerminationTermCfg(
      func=mount.mount_joint_limit_violation, time_out=False
    )
  cfg.terminations["mount_success"] = TerminationTermCfg(
    func=mount.mount_success_within,
    params={
      **success.params,
      "max_board_x": CASTER1_MOUNT_BOARD_X_TOLERANCE,
      "max_angular_speed": (
        mount.MOUNT_STABLE_ANGULAR_SPEED if play else CASTER1_MOUNT_TRAIN_ANG_SPEED
      ),
    },
  )
  cfg.rewards["mount_yaw"] = RewardTermCfg(
    func=mount.mount_yaw, weight=CASTER1_MOUNT_YAW_WEIGHT
  )
  return cfg


# The settle start with the board moved away from the robot (+y) by one of
# these, equal shares. The PR's one-foot start puts the board 6.9 cm further
# out than the split stance (0.215 vs 0.146): from there the settle policy
# splays its front-left leg and rolls past fell_over's 0.6 rad within 0.3 s, on
# this board and the stock one. From the settle start it succeeds 16/16 at
# 0 cm, 8/16 at 2 cm and 0/16 at 3.5 cm (14/16 still standing at 4 s).
# Beyond about 4 cm the left feet leave the deck's inset outline.
CASTER1_MOUNT_WIDE_BOARD_DY = (0.0, 0.01, 0.02, 0.03, 0.04)


def pupper_skate_mount_settle_wide_caster1_env_cfg(
  play: bool = False,
  board_dy: tuple[float, ...] = CASTER1_MOUNT_WIDE_BOARD_DY,
) -> ManagerBasedRlEnvCfg:
  """Caster1 stage 0 (settle) with the board further out, a bridge to stage 1.

  ``pupper_skate_mount_caster1_env_cfg(stage=0)`` with its ``reset_mount``
  replaced by ``mount.reset_mount_mixed`` over stage 0's own reset at each
  board offset of ``board_dy`` (equal shares). Success still asks for the
  split stance's offset (2.5 cm laterally), so the wider starts must close the
  gap. Everything else, the event order included, is the settle task's.
  """
  cfg = pupper_skate_mount_caster1_env_cfg(play=play, stage=0)
  settle = cfg.events["reset_mount"].params
  x, y = settle["board_offset"]
  cfg.events["reset_mount"] = EventTermCfg(
    func=mount.reset_mount_mixed,
    mode="reset",
    params={
      "starts": tuple({**settle, "board_offset": (x, y + dy)} for dy in board_dy),
      "shares": tuple(1.0 for _ in board_dy),
    },
  )
  return cfg


# The second wide bridge, overlapping the first's top and reaching the one-foot
# start's 6.9 cm. Holding the settle pose survives 14/14 at 3-4 cm, 13/15 at
# 5-6 cm and only 4/11 at 7 cm (the left feet are then 3 to 6 cm outside the
# caster-to-rear edge), but the MountSettleWide policy keeps 11/11 standing at
# 7 cm for 5 s, so the 7 cm start is in reach of training.
CASTER1_MOUNT_WIDE2_BOARD_DY = (0.03, 0.04, 0.05, 0.06, 0.07)
# MountOneFootMix: the share of resets in the PR's one-foot start; the rest are
# the wide settle start with the board out by CASTER1_MOUNT_ONE_FOOT_MIX_DY,
# the widest offset at which holding the pose survives (20/20 for 1 s).
CASTER1_MOUNT_ONE_FOOT_MIX_DY = 0.06
CASTER1_MOUNT_ONE_FOOT_MIX_SHARE = 0.5


def pupper_skate_mount_one_foot_mix_caster1_env_cfg(
  play: bool = False, one_foot_share: float = CASTER1_MOUNT_ONE_FOOT_MIX_SHARE
) -> ManagerBasedRlEnvCfg:
  """Caster1 stage 1 (one foot), with a share of starts it can already solve.

  ``pupper_skate_mount_caster1_env_cfg(stage=1)`` with its ``reset_mount``
  replaced by ``mount.reset_mount_mixed``: ``one_foot_share`` of the resets are
  stage 1's own, the rest stage 0's reset with the board out by
  CASTER1_MOUNT_ONE_FOOT_MIX_DY. Everything else, the event order included,
  is the one-foot task's.
  """
  cfg = pupper_skate_mount_caster1_env_cfg(play=play, stage=1)
  one_foot = cfg.events["reset_mount"].params
  settle = pupper_skate_mount_env_cfg(play=play, stage=0).events["reset_mount"].params
  x, y = settle["board_offset"]
  wide = {**settle, "board_offset": (x, y + CASTER1_MOUNT_ONE_FOOT_MIX_DY)}
  cfg.events["reset_mount"] = EventTermCfg(
    func=mount.reset_mount_mixed,
    mode="reset",
    params={
      "starts": (wide, dict(one_foot)),
      "shares": (1.0 - one_foot_share, one_foot_share),
    },
  )
  return cfg
