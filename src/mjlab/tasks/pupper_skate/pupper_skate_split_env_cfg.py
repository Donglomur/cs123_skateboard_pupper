"""Pupper v3 on a mini cruiser skateboard, split stance.

One side of the robot stands on the deck, the other on the floor. This is the
second pair of skate tasks, next to the centred stance in
``pupper_skate_env_cfg.py``; the balance deck height range, ride speeds and
shove interval are shared with it. Two tasks share one scene:

* balance -- hold the split stance on a board that is free to roll.
* ride    -- push with the floor-side legs so the board rolls at a commanded
             forward speed.
* steer   -- the ride plus a carve command that turns the board.

The actor is the stock 48-dim zero-reference frame (IMU, joints, command, last
action), so policies export and deploy like any gait policy. Everything about
the board goes to the critic only: the robot has no board sensor.

The board model follows the structure of HUSKY (Han et al., arXiv:2602.03205).
"""

from __future__ import annotations

import dataclasses
import math
from typing import Literal

from mjlab.asset_zoo.robots.mini_cruiser.skateboard_constants import (
  CASTER4_WIDE_PARAMS,
  CASTER_FRONT_WIDE_PARAMS,
  CASTER_SINGLE_PARAMS,
  DECK_GEOM_NAME,
  DECK_ROLL_JOINT_NAME,
  WHEEL_GEOM_NAMES,
  SkateboardParams,
  get_skateboard_cfg,
  wheel_geom_names,
)
from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import (
  PUPPER_EFFORT_LIMIT,
  PUPPER_MUJOCO_OPTIONS,
  SKATE_SPLIT_BOARD_OFFSET,
  SKATE_SPLIT_HEIGHT,
  SKATE_SPLIT_KEYFRAME,
  SKATE_SPLIT_ROLL,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.pupper_gait.pupper_gait_env_cfg import (
  GAIT_HEADING_HOLD_CLIP,
  GAIT_HEADING_HOLD_KP,
  pupper_velocity_fs_env_cfg,
)
from mjlab.tasks.pupper_skate import mdp
from mjlab.tasks.pupper_skate.pupper_skate_env_cfg import (
  BALANCE_TORQUE_SOFT_RATIO,
  DECK_HEIGHT_RANGE,
  PUSH_INTERVAL_S,
  RIDE_SPEED_RANGE,
)

# Which side stands on the deck ("l" or "r"). SKATE_SPLIT_KEYFRAME is solved for
# "l".
DECK_SIDE = "l"
GROUND_SIDE = "r"

_DECK_FEET = rf"^leg_(front|back)_{DECK_SIDE}_3_collision$"
_GROUND_FEET = rf"^leg_(front|back)_{GROUND_SIDE}_3_collision$"
# The foot sites of the _DECK_FEET and _GROUND_FEET geoms, in the sensors' order.
_DECK_FOOT_SITES = tuple(
  f"leg_{end}_{DECK_SIDE}_3_foot_site" for end in ("front", "back")
)
_GROUND_FOOT_SITES = tuple(
  f"leg_{end}_{GROUND_SIDE}_3_foot_site" for end in ("front", "back")
)
_KNEES = r"^leg_(front|back)_(r|l)_2_collision$"

# Steer task: the yaw command is a carve signal that works with the robot's
# heading hold. Quiet (0) is the ride: the hold holds the board's line. The
# steer task clips the hold's correction at STEER_HEADING_HOLD_CLIP, equal to
# the hold's 0.1 rad/s yaw threshold, so the yaw channel cannot be misread:
# |command| <= 0.1 can only be a hold correction and |command| > 0.1 can only
# be the stick. The ride and balance keep the gait tasks' 0.3 clip.
STEER_HEADING_HOLD_CLIP = 0.1
# A carve command is drawn with a magnitude in this range and either sign:
# above the hold's 0.1 rad/s threshold, so the hold lets go and the command
# reaches the policy. Partial turns are trained as well as full ones, since the
# operator's stick can send any value.
STEER_CARVE_COMMAND_RANGE: tuple[float, float] = (0.1, 0.6)
# The board yaw rate [rad/s] a carve asks for, per unit of carve command: 0.01
# to 0.06 rad/s, proportional to the stick. The board turns only when the deck
# tilts.
STEER_CARVE_GAIN = 0.1
# |yaw command| above this is a carve, at or below it a hold correction. It
# equals the steer hold's clip and the hold's yaw threshold.
STEER_CARVE_THRESHOLD = 0.1
# Steer task: truck stiffness scale on the nominal 30 N*m/rad, so 9 to 18
# N*m/rad, loosened trucks that Pupper's weight can tilt. Measured board yaw
# rate at 0.3 m/s with the deck feet 4 cm off the centre line: 0.07 rad/s at 12
# N*m/rad, 0.04 at 20, 0.03 at 30, so stiffer trucks cannot reach a carve
# inside the deck width. The ride keeps 15 to 180.
STEER_TRUCK_STIFFNESS_SCALE: tuple[float, float] = (0.3, 0.6)
# Share of envs told to ride straight (yaw 0, sampled speed kept), and the
# speed command under which yaw is 0: a board that is not rolling cannot carve.
STEER_STRAIGHT_SHARE = 0.4
STEER_YAW_MIN_SPEED = 0.1
# Steer v13: outside carves, the board's yaw rate is paid for matching this
# times the hold's command (at most 0.1, so a 0.03 rad/s target, what a medium
# carve already asks). Steer v10 turned the board only 0.185 rad/s per unit of
# the hold's command (0.06 to 0.34 across boards), so the hold had about 0.019
# rad/s of authority, and with a zero command it pulled the board -0.032 to
# +0.019 rad/s by itself (mean size 0.015). The heading settled where the two
# balanced, and a 25 s ride ended -56 to +85 cm to one side. At zero command
# the target is zero, so the pull is charged as well.
HOLD_BOARD_GAIN = 0.3
# Steer v13: board_alignment's yaw width. Steer v10 stood about 1 degree
# (0.017 rad) rotated against the board in 15 of 16 boards, which the hold
# cannot see; the ride's 0.1 rad width charged 3% of the term for it, this one
# 17%.
STEER_BOARD_ALIGN_STD_YAW = 0.04
# Steer only: board_heading_hold pays the board for staying on the hold's
# target heading. The target is captured from the board's heading when the hold
# engages, but the hold measures its error from the robot's heading. Over a 25 s
# ride on 16 boards, steer v13 held the robot to 0.29 degrees (mean size) of
# that target while the board sat -1.49 degrees against the robot (negative on
# all 16, -0.18 to -3.58). A 0.03 rad (1.7 degree) width pays 0.47 at 1.5
# degrees. Steer v14 (run rd2np6mb) trained it at weight 1.0, resumed from v13,
# and the 25 s drift did not improve: mean size / worst board / mean signed
# 17.0 / 44.2 / -16.1 cm against v13's 16.8 / 41.4 / -15.5 cm. So it is 0.0
# here, and the steer task trains steer v13's rewards. The term stays, and the
# notebook table can turn it back on.
BOARD_HEADING_HOLD_WEIGHT = 0.0
BOARD_HEADING_HOLD_STD = 0.03


# Split ride and steer: the robot holds its place along the deck. The steer
# policy of run 188eygof fell in 4 of 16 envs over 30 s, every fall the same
# way: the deck feet crept forward along the deck at 0.6 to 2.4 cm/s, all of it
# in contact, until the front left foot ran off the nose (29.2 cm ahead of the
# board centre; episodes start with it 3 to 14 cm ahead) and the base pitched
# nose down. The falls came 17 to 22 cm from the start, a median 21 s in.
# board_drifted reads only the sideways offset, and deck_feet_slide charges
# about 1e-4 per step at these speeds. So the episode ends once the robot is
# 8 cm along the deck from the keyframe (a fresh reset starts within 6.6 cm),
# and a 3 cm width pays for staying put long before that.
# Steer run a9x8z66m trained 3000 iterations with both. The deck feet still
# crept forward in 14 of 16 envs, at 0 to 0.66 cm/s (mean about 0.3; the run
# before: 0.6 to 2.4). With board_slid off for 60 s none fell in the first
# 29 s, then 6 of 16 ran the front left foot off the nose. No randomised value
# explains the rate (|r| <= 0.25) and more solver iterations do not change
# it, so it is the gait, and the envs that start furthest forward creep
# fastest. The policy cannot see the board, and the 8 cm end comes 15 to 30 s
# after the creep starts, far past the 2 s the discount looks ahead. So
# board_creep charges the creep rate as it happens, with full cost at
# BOARD_CREEP_CAP. At weight -1, 0.3 cm/s costs 0.15 a step. The rate goes
# through two averages in a row, BOARD_CREEP_TAU each (about 2 s of lag in all),
# to cancel the stride's own back-and-forth (about 2 Hz): one average leaves
# about amplitude / tau of it, two leave about amplitude / (omega * tau^2),
# roughly six times less.
# Steer v6 (run hfd3qhwr) still crept in one env out of 16, the one with the
# softest deck leg gains. The policy cannot see where it stands along the deck,
# and a reset alone could start it 6.2 cm into the 8 cm. So the 8 cm and
# board_fore_aft now count from the episode's own start, and
# BOARD_MAX_SLIDE_ABS from the keyframe is only the backstop that keeps the
# front left foot on the deck.
BOARD_MAX_SLIDE = 0.08
BOARD_MAX_SLIDE_ABS = 0.12
BOARD_SLIDE_STD = 0.03
BOARD_CREEP_TAU = 1.0
BOARD_CREEP_CAP = 0.02
# Steer only: the sideways twin of board_creep, at the same tau and cap. Hard
# right carves under steer v7 end in board_drifted: the deck feet slide right
# across the deck while loaded (5 to 10 N, in contact 99% of steps), and that
# slide is 0.8 to 5.1 cm of the 6 cm in the last 2 s. No term charged it
# before the -100. A lean is a held offset, so it costs nothing once held.
# Steer v8 (69e4d6b) trained it at -1.0 and failed its pass bar. v9 resumes from
# steer v6, which had no such term, and changes one thing at a time (only the
# carpet ranges), so it is 0.0 here. The term stays, and the notebook table can
# turn it back on.
BOARD_SIDE_CREEP_WEIGHT = 0.0

# The creep in steer v6 is a ratchet: when one right foot pushes alone, the
# deck foot on the same end drops to 1 to 2 N and scuffs about 5 mm, and about
# 1 mm of that stays each stride. At weight -2 deck_feet_slide cost 0.0015 to
# 0.011 per step, against 0.07 to 0.33 for board_creep, so the scuff was all
# but free. Ten times that puts it at 0.015 to 0.11. The split ride has
# trained at -20 since then.
DECK_FEET_SLIDE_WEIGHT = -20.0
# Steer's own scuff weight. Steer v6 (9743be3) trained at -2. Steer v7 (5d32fdf)
# took the ride's -20 and pulled right at stick 0 and lost the board in hard
# right carves. v9 resumes from v6 and changes only the carpet ranges, so steer
# is back at v6's -2. v7's fore-aft slide from the episode start stays: it is
# the stricter check and the sim tools read it.
STEER_DECK_FEET_SLIDE_WEIGHT = -2.0

# Steer Long: steer for long rides. Steer v10 rode 60 s at 0.3 m/s (x3 wheel
# drag, 16 envs) with no resets, but the deck feet crept toward the nose at up
# to 0.12 cm/s: the worst board was at 7.19 of the 8 cm board_slid limit at
# 60 s and would cross it near 66 s. A 20 s episode at 0.1 cm/s builds about
# 2 cm, inside board_fore_aft's 3 cm std, so the state the robot falls from is
# never trained. Hence 40 s episodes.
COURSE_EPISODE_LENGTH_S = 40.0
# board_creep pays its full cost from 2 cm/s, so 0.1 cm/s costs about 0.05 a
# step and the slow creep is all but free. From 0.5 cm/s, 0.1 cm/s costs 0.2.
# deck_feet_slide stays at steer's -2 (v7 tried -20 and lost right carves).
COURSE_BOARD_CREEP_CAP = 0.005
# The robot creeps faster than sim, and lower grip tape friction is the
# simplest cause. This widens DECK_FOOT_FRICTION_RANGE's low end; it does not
# tune to one value.
COURSE_DECK_FOOT_FRICTION_RANGE: tuple[float, float] = (0.3, 1.4)
# Steer Slope: a uniform slope per env, by tilting gravity (startup). Steer
# v10 holds 0.3 m/s at 3 degrees up and stalls and rolls back at 6; 5 is the
# most one run might reach. The cross slope is the sideways part a board placed
# off the fall line sees. A share of envs stay flat so level riding is kept.
COURSE_SLOPE_PITCH_RANGE_DEG: tuple[float, float] = (-5.0, 5.0)
COURSE_SLOPE_CROSS_RANGE_DEG: tuple[float, float] = (-1.0, 1.0)
COURSE_SLOPE_FLAT_SHARE = 0.3
# Steer Ramp: the slope alone, on steer's own settings. Slope v16 rode the
# slopes but lost the flat ride, and the Long run (the Long changes without the
# slope) lost it too, so the Long changes are left out. v16 stalls at +5; a
# ramp is built to at most 3 degrees, so 4 is the margin.
RAMP_SLOPE_PITCH_RANGE_DEG: tuple[float, float] = (-4.0, 4.0)
# Steer Back: the steer task ridden backward, as its own policy. Steer v10
# asked for -0.2 m/s moved the board at -0.02 and reset ten times in 10 s. The
# speed range is the forward ride's, mirrored. Back v1 (0 to -0.3) learned to
# stand: standing earned most of track_board_velocity and nothing paid a first
# slow push. Every riding env now asks for at least 0.1 m/s backward, the
# steer task's standing envs still train the zero command, and board_progress
# (the centred ride's weight, where it got the first push started) pays the
# share of the backward speed reached.
BACK_SPEED_RANGE: tuple[float, float] = (-0.3, -0.1)
BACK_BOARD_PROGRESS_WEIGHT = 4.0
# Steer Grip: Slope plus a charge on a deck foot that loses its load. The Long
# and Slope runs still crept, and charging the creep rate harder did not help:
# the policy cannot sense where it stands along the deck. This charges the
# cause the ratchet note above records (the deck foot dropping to 1 to 2 N
# while one right foot pushes alone). Per deck foot, the missing share of
# DECK_FOOT_MIN_LOAD, 0 to 1.
DECK_FOOT_MIN_LOAD = 4.0
DECK_FOOT_UNLOADED_WEIGHT = -2.0
# Steer Hold: the same charge on the flat steer task, with no slope and none of
# the Long changes. Grip v17 crept less than v10 but slope training cost flat
# endurance, and the charge had never been trained without the slope.

# Steer Caster4 and CasterFront: the steer task on the wide caster boards
# (CASTER4_WIDE_PARAMS, CASTER_FRONT_WIDE_PARAMS). The board can now turn, so a
# carve asks for half the stick as the board's yaw rate (0.05 to 0.3 rad/s over
# the carve range), not the trucks' tenth.
CASTER_CARVE_GAIN = 0.5
# The swivel bearings' damping and friction loss are assumed, so both are
# scaled by one factor per env, uniform in the log.
CASTER_SWIVEL_DRAG_SCALE_RANGE: tuple[float, float] = (0.3, 10.0)
# "single": the board as built, one swivel caster at the front and the stock
# rear truck (CASTER_SINGLE_PARAMS); the tasks on it are the Caster1 ids.
CASTER_LAYOUTS = {
  "four": CASTER4_WIDE_PARAMS,
  "front": CASTER_FRONT_WIDE_PARAMS,
  "single": CASTER_SINGLE_PARAMS,
}
CasterLayout = Literal["four", "front", "single"]
# A hand-placed board has its casters at any angle. A reset returns every swivel
# to 0 (MuJoCo's reset restores qpos0, trailing), so each episode draws each
# caster's start angle from this range instead, in training and play, as the
# board's placement is drawn in both.
CASTER_SWIVEL_START_RANGE: tuple[float, float] = (-math.pi, math.pi)
# track_board_yaw_rate's std on the caster tasks. Steer's 0.02 fits its 0.01 to
# 0.06 rad/s targets; here carves ask up to 0.3, and at a 0.15 error 0.02 pays
# about nothing, so the term is all but sparse. 0.05 gives a gradient across
# carves and still charges a board that turns by itself when riding straight.
CASTER_BOARD_YAW_STD = 0.05
# board_heading_hold's weight on the caster tasks. Steer ships it at 0 (see
# BOARD_HEADING_HOLD_WEIGHT): the trucks board could barely be turned. On the
# front-caster board untrained steer v10's board pulled about 40 degrees off its
# line in 20 s at a zero stick, and the board can now be steered, so holding the
# line is paid. Same params as steer's term.
CASTER_BOARD_HEADING_HOLD_WEIGHT = 1.0
# Caster1 Back-Carve only: board_heading_hold again at a wide std, so the line
# is paid well past the narrow term's 1.7 degrees. Rolling backward the rear
# truck leads and the caster trails off its line: pushed backward at 0.15 m/s
# with a 1.5 kg load the board alone kept turning at 0.05 to 0.14 rad/s, and
# forward the turn died out. Resumed from the trucks policy for 850 iterations
# the backward ride (38100, stick centred, 15 s, 6 boards) drifted 18 to 70
# degrees off the hold's target, which never moved (one board reached 103 and
# reset), and the narrow term paid 0.06 of 1. The
# hold's correction is pinned at its 0.1 clip from 6 degrees on, where the
# narrow term already pays nothing, so nothing graded a board 10 or 40 degrees
# off. At a 0.5 rad std the term pays 0.89 at 10 degrees, 0.33 at 30 and 0.01
# at 60. The deploy contract (clip, threshold, gains) is unchanged.
CASTER1_BACK_HEADING_WIDE_STD = 0.5
CASTER1_BACK_HEADING_WIDE_WEIGHT = 2.0
# Caster1 Robust only, in training: a wider hand placement and harder shoves.
# Steer v19 on the Caster1 board tipped boards in the first 2 s of the ride
# audit's board_y_+2cm (board fixed 2 cm further out, the edge of steer's
# +-2 cm), board_yaw_0.15 (the board 0 to 0.3 rad off, past steer's 0.15) and
# kp_x0.7 rows, and on shove_fwd_0.5 (past steer's 0.35 m/s shoves). These
# ranges hold those rows well inside, plus the robot's own +-1 cm and +-0.05
# rad. Toward the robot (-y) the stance cannot hold a wide start: with zero
# actions for 1 s (64 envs) 18 of 64 boards ended (tipped or drifted) at -3
# cm and 37 at -4 cm, against 3 at +3 or +4 cm and none at 0.35 rad alone, so
# the -y side stops at 3 cm. Play keeps the Caster1 task's ranges, so play
# tools and the audit see the same starts on either id.
CASTER1_ROBUST_BOARD_Y_RANGE: tuple[float, float] = (-0.03, 0.04)
CASTER1_ROBUST_BOARD_YAW_RANGE: tuple[float, float] = (-0.35, 0.35)
CASTER1_ROBUST_PUSH_RANGE: tuple[float, float] = (-0.6, 0.6)

# Split tasks: strict friction on the contacts. MuJoCo's soft contacts let a
# loaded foot slip slowly under a steady sideways load; real grip tape holds.
# The a9x8z66m steer policy over 30 s at 0.3 m/s (16 envs): with the shared
# pyramidal cone, 12 board_slid resets and a mean creep of +0.29 cm/s; 30
# solver iterations, 12 and +0.27; the elliptic cone, 4 and -0.13. About half
# of the creep was this slip. PUPPER_MUJOCO_OPTIONS already sets impratio 10;
# it is pinned here too so the split tasks keep it if the shared value moves.
SPLIT_CONTACT_CONE = "elliptic"
SPLIT_CONTACT_IMPRATIO = 10.0

# Carpet (split ride and steer). On Gates carpet (hardware, 2026-11-24) steer
# v6's floor legs stroked but the board did not roll, and in one clip the robot
# crept from mid-deck to the nose in about 10 s. In sim, steer v6 at 0.3 m/s
# (16 boards, 10 s) with the wheel drag pinned made 0.94 of the asked speed
# with no resets at x3 (the old top), 0.70 and 4 resets at x6, 0.36 and 12 at
# x10, 0.18 and 25 at x15, 0.10 and 41 at x25, nearly all board_slid. x15 to
# x25 shows both hardware symptoms, so carpet was first taken to be x15 to x25
# of the nominal drag (4 to 7 N of rolling resistance against about 0.28 N).
# That is a sim estimate, not a measurement.
#
# The range is capped at x10. Steer v9 trained on x0.5 to x25 and learned to
# stand still above x10 (pinned drag, 16 boards, 10 s, 0.3 m/s; speed is the
# share of the asked speed):
#
#   drag     v6 speed  v6 resets  v9 speed  v9 resets
#   x1-x3    0.94-0.99     0        1.04       0
#   x6       0.70          4        0.95       4
#   x10      0.36         12        0.45       3
#   x15      0.18         25        0.07       1
#   x25      0.10         41        0.00       1
#
# Likely cause, not proven: the actor cannot see the board, and pushing at that
# drag ended in board_slid for v6 (25 and 41 resets at x15 and x25), so v9
# learned not to push; whether grip is the limit is untested. The x15 to x25
# estimate came from the 2026-11-24 videos, which the placement error explains;
# x5 to x10 for low-pile carpet is a textbook figure, not measured. The ride
# audit's wheel_drag_x15 and wheel_drag_x25 rows stay as stress rows. The draw
# is uniform in the log, so half the boards are under about x2.2 (the geometric
# mean) and the policy keeps its hard-floor ride.
WHEEL_DRAG_SCALE_RANGE: tuple[float, float] = (0.5, 10.0)
# Floor grip up to carpet: the TA's advice (2026-11-24) was to randomize the
# feet's friction on carpet, since Gates carpet differs from other carpets, so
# the floor feet's draw reaches 1.6, up from 1.2. Unmeasured. The deck feet's
# draw (the grip tape) is unchanged.
FLOOR_FOOT_FRICTION_RANGE: tuple[float, float] = (0.5, 1.6)
DECK_FOOT_FRICTION_RANGE: tuple[float, float] = (0.5, 1.4)
# The deck geom's own friction. Feet have geom priority 1 and keep their own
# draw, so this reaches only the body, knee and shin contacts with the deck,
# which were all at the compiled 1.0 before. The TA's advice was to randomize
# the torso's friction on the board.
DECK_BODY_FRICTION_RANGE: tuple[float, float] = (0.3, 1.2)
# Deck top 6.8 to 11.8 cm: balance's range (DECK_HEIGHT_RANGE) plus 5 mm on
# top, as the TA advised randomizing the board height. The split stance holds
# 10 s with zero actions at +1.5 cm (test_split_stance_holds_for_10_s_across_
# deck_heights; check_split_stance.py --deck-height 0.118: no reset, left feet
# on the deck and right feet on the floor 100% of the time).
SPLIT_RIDE_DECK_HEIGHT_RANGE: tuple[float, float] = (-0.035, 0.015)


def _contact(
  name: str, feet: str, on_deck: bool, track_air_time: bool = False
) -> ContactSensorCfg:
  secondary = (
    ContactMatch(mode="geom", pattern=DECK_GEOM_NAME, entity="board")
    if on_deck
    else ContactMatch(mode="body", pattern="terrain")
  )
  return ContactSensorCfg(
    name=name,
    primary=ContactMatch(mode="geom", pattern=feet, entity="robot"),
    secondary=secondary,
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=track_air_time,
  )


def _balance_rewards() -> dict[str, RewardTermCfg]:
  return {
    # Feet where they belong: +1 per foot, two feet per sensor.
    "feet_on_deck": RewardTermCfg(
      func=mdp.contact_count, weight=1.0, params={"sensor_name": "deck_feet_contact"}
    ),
    "feet_on_ground": RewardTermCfg(
      func=mdp.contact_count, weight=0.5, params={"sensor_name": "ground_feet_contact"}
    ),
    # Feet (or knees) where they do not belong.
    "deck_feet_on_ground": RewardTermCfg(
      func=mdp.contact_count, weight=-2.0, params={"sensor_name": "deck_feet_on_ground"}
    ),
    "ground_feet_on_deck": RewardTermCfg(
      func=mdp.contact_count, weight=-2.0, params={"sensor_name": "ground_feet_on_deck"}
    ),
    "knees_on_deck": RewardTermCfg(
      func=mdp.contact_count, weight=-1.0, params={"sensor_name": "knees_on_deck"}
    ),
    # Body: the stance's tilt and height, joints near the keyframe.
    "tilt": RewardTermCfg(
      func=mdp.gravity_tracking,
      weight=1.0,
      params={"target_xy": (0.0, -math.sin(SKATE_SPLIT_ROLL)), "std": 0.2},
    ),
    "base_height": RewardTermCfg(
      func=mdp.base_height,
      weight=1.0,
      params={"target_height": SKATE_SPLIT_HEIGHT, "std": 0.03},
    ),
    "stance_pose": RewardTermCfg(
      func=mdp.stance_pose,
      weight=1.0,
      params={"std": 0.3, "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
    ),
    # Board: under the deck-side feet, parallel to the robot, flat, not rolling.
    "board_alignment": RewardTermCfg(
      func=mdp.board_alignment,
      weight=1.0,
      params={
        "target_offset": SKATE_SPLIT_BOARD_OFFSET,
        "std_pos": 0.05,
        "std_yaw": 0.3,
      },
    ),
    "deck_flat": RewardTermCfg(
      func=mdp.deck_roll_l2,
      weight=-5.0,
      params={
        "board_cfg": SceneEntityCfg("board", joint_names=(DECK_ROLL_JOINT_NAME,))
      },
    ),
    "board_still": RewardTermCfg(func=mdp.board_speed_l2, weight=-2.0),
    # Smooth, cheap, alive.
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.01),
    "joint_torques_l2": RewardTermCfg(func=mdp.joint_torques_l2, weight=-2e-4),
    "termination": RewardTermCfg(func=mdp.is_terminated, weight=-100.0),
    "torque_saturation": RewardTermCfg(
      func=mdp.torque_saturation,
      weight=-1.0,
      params={"limit": PUPPER_EFFORT_LIMIT, "soft_ratio": BALANCE_TORQUE_SOFT_RATIO},
    ),
  }


def pupper_skate_split_balance_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Hold the split stance on a free-rolling board. Command is always zero."""
  cfg = pupper_velocity_fs_env_cfg(play=play)

  ##
  # Scene: robot in the split stance, board under its deck-side feet.
  ##
  robot = cfg.scene.entities["robot"]
  robot.init_state = dataclasses.replace(SKATE_SPLIT_KEYFRAME)
  board = get_skateboard_cfg()
  board.init_state = dataclasses.replace(
    board.init_state,
    pos=(
      SKATE_SPLIT_BOARD_OFFSET[0],
      SKATE_SPLIT_BOARD_OFFSET[1],
      SkateboardParams().wheel_radius,
    ),
  )
  cfg.scene.entities = {"robot": robot, "board": board}
  # Two bodies in contact with each other and the floor: more contact slots.
  mujoco = MujocoCfg(
    **{
      **PUPPER_MUJOCO_OPTIONS,
      "cone": SPLIT_CONTACT_CONE,
      "impratio": SPLIT_CONTACT_IMPRATIO,
    }
  )
  cfg.sim = SimulationCfg(nconmax=80, njmax=800, mujoco=mujoco)

  ##
  # Sensors. The stock feet_ground_contact (all four feet vs floor) stays for
  # the critic; these split contacts by side and by surface.
  ##
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    _contact("deck_feet_contact", _DECK_FEET, on_deck=True, track_air_time=True),
    _contact("ground_feet_contact", _GROUND_FEET, on_deck=False, track_air_time=True),
    _contact("deck_feet_on_ground", _DECK_FEET, on_deck=False),
    _contact("ground_feet_on_deck", _GROUND_FEET, on_deck=True),
    _contact("knees_on_deck", _KNEES, on_deck=True),
  )

  ##
  # Resets: robot and board start in the keyframe, a little apart from perfect.
  # The stock reset scatters the robot +-0.5 m with a random heading, which
  # would drop it off the board.
  ##
  cfg.events["reset_base"].params["pose_range"] = {
    "x": (-0.01, 0.01),
    "y": (-0.01, 0.01),
    "z": (0.0, 0.01),
    "yaw": (-0.05, 0.05),
  }
  cfg.events["reset_board"] = EventTermCfg(
    func=mdp.reset_root_state_uniform,
    mode="reset",
    params={
      "pose_range": {"x": (-0.03, 0.03), "yaw": (-0.05, 0.05)},
      "velocity_range": {},
      "asset_cfg": SceneEntityCfg("board"),
    },
  )

  ##
  # Board domain randomization (the robot's own randomization is inherited).
  ##
  # Mass and inertia together: alpha scales both by exp(2 * alpha), x[0.7, 1.3].
  cfg.events["board_inertial"] = EventTermCfg(
    mode="startup",
    func=dr.pseudo_inertia,
    params={
      "asset_cfg": SceneEntityCfg("board", body_names=(".*",)),
      "alpha_range": (-0.178, 0.131),
    },
  )
  cfg.events["deck_friction"] = EventTermCfg(
    mode="startup",
    func=dr.geom_friction,
    params={
      "asset_cfg": SceneEntityCfg("board", geom_names=(DECK_GEOM_NAME,)),
      "operation": "abs",
      "ranges": (0.6, 1.2),
    },
  )
  cfg.events["wheel_friction"] = EventTermCfg(
    mode="startup",
    func=dr.geom_friction,
    params={
      "asset_cfg": SceneEntityCfg("board", geom_names=WHEEL_GEOM_NAMES),
      "operation": "abs",
      "ranges": (0.6, 1.1),
      "shared_random": True,
    },
  )
  # Truck stiffness 15 to 180 N*m/rad. The real bushings are unmeasured and are
  # built for a rider about 20 times heavier than Pupper, so the real deck is
  # likely much stiffer than the 30 N*m/rad guess.
  cfg.events["truck_stiffness"] = EventTermCfg(
    mode="startup",
    func=dr.joint_stiffness,
    params={
      "asset_cfg": SceneEntityCfg("board", joint_names=(DECK_ROLL_JOINT_NAME,)),
      "operation": "scale",
      "ranges": (0.5, 6.0),
    },
  )
  cfg.events["deck_height"] = EventTermCfg(
    mode="startup",
    func=dr.geom_pos,
    params={
      "asset_cfg": SceneEntityCfg("board", geom_names=(DECK_GEOM_NAME,)),
      "operation": "add",
      "ranges": DECK_HEIGHT_RANGE,
      "axes": [2],
    },
  )

  ##
  # Shoves (training only). The stock base kick is off for Pupper; this one is
  # linear and small. Both add to the root velocity, so the deck roll joint is
  # untouched. In balance the board yaw stays within +-0.05 rad, so world x is
  # its heading for the board nudge. The ride drops the nudge and places the
  # board at up to +-0.15 rad, and the steer task turns it, but the robot kick
  # is the same in x and y, so it does not depend on the heading.
  ##
  if not play:
    cfg.events["push_robot"] = EventTermCfg(
      func=mdp.push_by_setting_velocity,
      mode="interval",
      interval_range_s=PUSH_INTERVAL_S,
      params={"velocity_range": {"x": (-0.2, 0.2), "y": (-0.2, 0.2)}},
    )
    cfg.events["nudge_board"] = EventTermCfg(
      func=mdp.push_by_setting_velocity,
      mode="interval",
      interval_range_s=PUSH_INTERVAL_S,
      params={
        "velocity_range": {"x": (-0.15, 0.15)},
        "asset_cfg": SceneEntityCfg("board"),
      },
    )

  ##
  # Command: zero. The actor still sees the three command dims (as zeros).
  ##
  twist = cfg.commands["twist"]
  assert isinstance(twist, mdp.PupperVelocityCommandCfg)
  twist.ranges.lin_vel_x = (0.0, 0.0)
  twist.ranges.lin_vel_y = (0.0, 0.0)
  twist.ranges.ang_vel_z = (0.0, 0.0)
  twist.rel_standing_envs = 0.0
  twist.rel_forward_envs = 0.0
  twist.rel_turn_envs = 0.0
  twist.heading_hold_kp = None
  twist.debug_vis = False

  ##
  # Critic: add what the robot cannot sense.
  ##
  critic = cfg.observations["critic"]
  board_cfg = SceneEntityCfg("board")
  critic.terms["board_pose"] = ObservationTermCfg(func=mdp.board_pose_in_robot_frame)
  critic.terms["board_lin_vel"] = ObservationTermCfg(
    func=mdp.base_lin_vel, params={"asset_cfg": board_cfg}
  )
  critic.terms["board_ang_vel"] = ObservationTermCfg(
    func=mdp.base_ang_vel, params={"asset_cfg": board_cfg}
  )
  critic.terms["deck_roll"] = ObservationTermCfg(
    func=mdp.deck_roll_state,
    params={"board_cfg": SceneEntityCfg("board", joint_names=(DECK_ROLL_JOINT_NAME,))},
  )
  critic.terms["deck_feet_contact"] = ObservationTermCfg(
    func=mdp.contact_flags, params={"sensor_name": "deck_feet_contact"}
  )
  critic.terms["ground_feet_contact"] = ObservationTermCfg(
    func=mdp.contact_flags, params={"sensor_name": "ground_feet_contact"}
  )

  cfg.rewards = _balance_rewards()

  ##
  # Terminations. The stance itself is tilted by SKATE_SPLIT_ROLL, so the fall
  # limit is wider than the walking tasks' 30 degrees.
  ##
  cfg.terminations["fell_over"].params["limit_angle"] = 0.6
  cfg.terminations["feet_off_deck"] = TerminationTermCfg(
    func=mdp.contact_lost, params={"sensor_name": "deck_feet_contact", "grace_s": 0.5}
  )
  cfg.terminations["base_too_low"] = TerminationTermCfg(
    func=mdp.root_height_below_minimum, params={"minimum_height": 0.08}
  )
  cfg.terminations["board_tipped"] = TerminationTermCfg(
    func=mdp.bad_orientation,
    params={"limit_angle": 0.3, "asset_cfg": SceneEntityCfg("board")},
  )
  # A diverged env is reset instead of ending the run (see the centred config).
  cfg.terminations["nan"] = TerminationTermCfg(func=mdp.nan_detection)

  return cfg


def pupper_skate_split_ride_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Push with the floor-side legs so the board rolls at the commanded speed."""
  cfg = pupper_skate_split_balance_env_cfg(play=play)

  twist = cfg.commands["twist"]
  assert isinstance(twist, mdp.PupperVelocityCommandCfg)
  twist.ranges.lin_vel_x = RIDE_SPEED_RANGE
  twist.rel_standing_envs = 0.1
  # The board is meant to roll here: no shoving it.
  cfg.events.pop("nudge_board", None)

  # Long rides: the 10 s policy lost the deck in a third of envs by 30 s, as
  # the board walked sideways under the feet. Play keeps its unlimited
  # episodes (the base play config), so play tools can ride past 20 s.
  if not play:
    cfg.episode_length_s = 20.0

  # Grip per side. Feet have geom priority 1, so a foot contact always takes
  # the foot's own friction: the deck feet's draw is the grip tape, the floor
  # feet's the floor. Each side shares one draw. The deck geom's own friction
  # then reaches only the body, knee and shin contacts. Those end the episode
  # or are charged anyway, so the event was dropped once; it is kept now, on
  # its own range, since a torso or shin resting on the deck can hold the
  # robot back on carpet.
  feet = cfg.events.pop("foot_friction")
  for name, pattern, ranges in (
    ("deck_foot_friction", _DECK_FEET, DECK_FOOT_FRICTION_RANGE),
    ("floor_foot_friction", _GROUND_FEET, FLOOR_FOOT_FRICTION_RANGE),
  ):
    cfg.events[name] = dataclasses.replace(
      feet,
      params={
        **feet.params,
        "asset_cfg": SceneEntityCfg("robot", geom_names=pattern),
        "ranges": ranges,
      },
    )
  deck = cfg.events["deck_friction"]
  deck.params = {**deck.params, "ranges": DECK_BODY_FRICTION_RANGE}
  # Wheel bearing drag: damping and frictionloss of all four wheels scaled by
  # one factor per env. The nominal values are guesses, and drag x2 already
  # cost the 10 s policy a fifth of its speed; the range reaches carpet (see
  # WHEEL_DRAG_SCALE_RANGE).
  cfg.events["wheel_drag"] = EventTermCfg(
    mode="startup",
    func=mdp.scale_joint_drag,
    params={
      "scale_range": WHEEL_DRAG_SCALE_RANGE,
      "asset_cfg": SceneEntityCfg("board", joint_names=(r"wheel_.*_spin",)),
      "log_uniform": True,
    },
  )
  height = cfg.events["deck_height"]
  height.params = {**height.params, "ranges": SPLIT_RIDE_DECK_HEIGHT_RANGE}
  # Hand placement: the board can start 2 cm to either side and 0.15 rad off
  # the robot's heading. No term reads the board's heading from world x (see
  # the steer docstring); the heading hold below reads it relative to the
  # robot's, so the placement error is what the hold corrects.
  cfg.events["reset_board"].params["pose_range"] = {
    "x": (-0.03, 0.03),
    "y": (-0.02, 0.02),
    "yaw": (-0.15, 0.15),
  }
  # Heading hold against the board's line: run cfcrepfu yawed 0.1 rad off the
  # board in the first 0.5 s and the feet crept off the deck at 1 cm/s, with a
  # yaw command that was always 0. Walking, the hold captures the board's
  # heading and the emitted yaw command is the clipped P-correction of the
  # robot's yaw error against it. On the robot the same loop captures the IMU
  # yaw with the robot placed parallel to the board, so the gains are the gait
  # tasks' (the robot-side controller's).
  fields = {f.name: getattr(twist, f.name) for f in dataclasses.fields(twist)}
  hold = mdp.BoardHeadingHoldCommandCfg(**fields)
  hold.heading_hold_kp = GAIT_HEADING_HOLD_KP
  hold.heading_hold_clip = GAIT_HEADING_HOLD_CLIP
  cfg.commands["twist"] = hold
  if not play:
    cfg.events["push_robot"].params["velocity_range"] = {
      "x": (-0.35, 0.35),
      "y": (-0.35, 0.35),
    }

  r = cfg.rewards
  del r["board_still"]
  r["track_board_velocity"] = RewardTermCfg(
    func=mdp.track_board_velocity,
    weight=3.0,
    params={"command_name": "twist", "std": 0.15},
  )
  r["board_yaw_rate"] = RewardTermCfg(func=mdp.board_yaw_rate_l2, weight=-0.5)
  # Follow the heading hold's yaw command: the policy observed it but no term
  # paid for it, and error_vel_yaw stayed near 0.6 for 1500 iterations. sigma
  # 0.05 divides the squared error, so a 0.22 rad/s error keeps 37% of the term.
  r["track_yaw_rate"] = RewardTermCfg(
    func=mdp.track_yaw_velocity,
    weight=1.0,
    params={"sigma": 0.05, "command_name": "twist"},
  )
  # Pushing: pay once per stride for a planted stance followed by a swing of
  # 0.2 to 0.5 s (only when a speed is commanded). The stance target is the
  # time a 10 cm stroke takes at the commanded speed, 0.25 to 0.5 s; the back
  # right leg has about 10 cm of reach, so a fixed 0.4 s asked for a 16 cm
  # stroke at 0.4 m/s. Short stances pay proportionally less, and short_stride
  # below charges for them outright, so a fast tap costs more than it earns.
  # Paying for air time taught a 3 Hz leg windmill.
  r["push_stride"] = RewardTermCfg(
    func=mdp.push_stride,
    weight=0.5,
    params={
      "sensor_name": "ground_feet_contact",
      "stroke_m": 0.10,
      "stance_range": (0.25, 0.5),
      "air_range": (0.2, 0.5),
      "command_name": "twist",
      "command_threshold": 0.1,
    },
  )
  # Taps and dragged feet cost something, at any command: with push_stride
  # alone, run vzs88cci shuffled the right feet at 5 strides a second.
  r["short_stride"] = RewardTermCfg(
    func=mdp.short_stride,
    weight=-0.3,
    params={
      "sensor_name": "ground_feet_contact",
      "stroke_m": 0.10,
      "stance_range": (0.25, 0.5),
      "command_name": "twist",
    },
  )
  r["feet_slide"] = RewardTermCfg(
    func=mdp.feet_slide,
    weight=-2.0,
    params={
      "sensor_name": "ground_feet_contact",
      "asset_cfg": SceneEntityCfg(
        "robot", site_names=_GROUND_FOOT_SITES, preserve_order=True
      ),
    },
  )
  # The deck feet ride the deck: charge their slip relative to the deck (not
  # the world, the deck moves). A deck foot that creeps lets the board walk out
  # from under the robot. Ten times the floor feet's weight (see the constant).
  r["deck_feet_slide"] = RewardTermCfg(
    func=mdp.deck_feet_slide,
    weight=DECK_FEET_SLIDE_WEIGHT,
    params={
      "sensor_name": "deck_feet_contact",
      "asset_cfg": SceneEntityCfg(
        "robot", site_names=_DECK_FOOT_SITES, preserve_order=True
      ),
      "deck_cfg": SceneEntityCfg("board", body_names=("deck",)),
    },
  )
  # Board under the feet: twice the balance weight and a 3 cm width, so a
  # board 3 cm out of place already costs most of the term.
  r["board_alignment"].weight = 2.0
  r["board_alignment"].params["std_pos"] = 0.03
  # And pointing along the robot: a 0.1 rad yaw error costs most of the term.
  r["board_alignment"].params["std_yaw"] = 0.1
  r["feet_on_ground"].weight = 0.1
  # Hold the keyframe firmly on the deck-side legs and loosely on the pushing
  # legs, so they stride around the stance instead of flailing.
  r["stance_pose"].params["asset_cfg"] = SceneEntityCfg(
    "robot", joint_names=(rf"leg_(front|back)_{DECK_SIDE}_[123]",)
  )
  r["push_leg_pose"] = RewardTermCfg(
    func=mdp.stance_pose,
    weight=0.3,
    params={
      "std": 0.6,
      "asset_cfg": SceneEntityCfg(
        "robot", joint_names=(rf"leg_(front|back)_{GROUND_SIDE}_[123]",)
      ),
    },
  )
  # A pushing foot held up instead of stepping: run ffcxbwup rode on three
  # points with the back right foot never touching down.
  r["push_foot_idle"] = RewardTermCfg(
    func=mdp.foot_idle_air,
    weight=-0.5,
    params={"sensor_name": "ground_feet_contact", "max_air_s": 0.5},
  )
  # Keep the motion inside what the motors can do. The sim actuator limits
  # torque but not speed, so speed is limited here. The penalty starts at
  # 5 rad/s, well under the gait check's 12. A smooth push at 0.4 m/s needs
  # about 7, which costs little; the cost is squared, so snaps cost much more.
  # Both weights were raised after ffcxbwup peaked at 10.6 rad/s with 21% of
  # samples torque-saturated; the onset came down from 6 after 3qmtsv4o peaked
  # at 9.2 rad/s.
  r["joint_vel_l2"] = RewardTermCfg(func=mdp.joint_vel_l2, weight=-1e-3)
  r["joint_speed_limit"] = RewardTermCfg(
    func=mdp.joint_speed_over_limit,
    weight=-0.3,
    params={"limit": 5.0},
  )
  # Smoother lift-offs and touchdowns: 3qmtsv4o's speed peaks came from snaps
  # at contact changes, not from its cadence. Action rate is five times the
  # balance weight, action and joint acceleration are new, and a swing foot
  # pays for lifting its underside more than 3 cm off the floor.
  r["action_rate_l2"].weight = -0.05
  r["action_acc"] = RewardTermCfg(func=mdp.action_acc_l2, weight=-0.02)
  r["joint_acc"] = RewardTermCfg(
    func=mdp.joint_acc_l2,
    weight=-1e-6,
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
  )
  r["swing_height"] = RewardTermCfg(
    func=mdp.foot_height_over,
    weight=-5.0,
    params={
      "max_height": 0.03,
      "foot_radius": 0.02,
      "sensor_name": "ground_feet_contact",
      "foot_cfg": SceneEntityCfg(
        "robot", site_names=_GROUND_FOOT_SITES, preserve_order=True
      ),
    },
  )
  r["torque_saturation"] = RewardTermCfg(
    func=mdp.torque_saturation, weight=-1.5, params={"limit": PUPPER_EFFORT_LIMIT}
  )

  # The board slid out from under the feet: its sideways offset from the robot,
  # in the board's heading frame, is more than 6 cm from the keyframe's. The
  # deck feet stand near the deck's centre line; the traced deck is at most
  # 7.9 cm from it to either edge and narrower toward the ends
  # (deck_half_width_at), so this ends the ride before they slip off. Ends the
  # episode in play too.
  cfg.terminations["board_drifted"] = TerminationTermCfg(
    func=mdp.board_drifted, params={"max_drift": 0.06}
  )
  # The fore-aft twin: the robot slid BOARD_MAX_SLIDE along the deck from its
  # start, either way, or is BOARD_MAX_SLIDE_ABS from the keyframe (see the
  # constants). board_fore_aft pays for staying put before that, with a
  # tighter width than board_alignment's, which also reads this axis.
  cfg.terminations["board_slid"] = TerminationTermCfg(
    func=mdp.board_slid,
    params={"max_slide": BOARD_MAX_SLIDE, "max_slide_abs": BOARD_MAX_SLIDE_ABS},
  )
  r["board_fore_aft"] = RewardTermCfg(
    func=mdp.board_fore_aft, weight=1.0, params={"std": BOARD_SLIDE_STD}
  )
  # And the slow slide that leads there, charged while it happens (see the
  # constants).
  r["board_creep"] = RewardTermCfg(
    func=mdp.board_creep,
    weight=-1.0,
    params={"tau": BOARD_CREEP_TAU, "rate_cap": BOARD_CREEP_CAP},
  )
  return cfg


def pupper_skate_split_steer_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """The split ride plus a carve command: push and lean to steer.

  The yaw command is a carve signal that works with the robot's heading hold
  (see ``SteerVelocityCommand``). At yaw 0 the task is the ride: the hold keeps
  the robot on the board's line. A carve command (0.1 to 0.6 rad/s, either
  sign) is above the hold's threshold, so it reaches the policy as it is, and
  asks for a board yaw rate of STEER_CARVE_GAIN times the command (0.01 to
  0.06 rad/s) with the robot turning along with the board. The hold's
  correction is clipped at STEER_HEADING_HOLD_CLIP (0.1), so it never looks
  like a carve. When the carve ends the hold recaptures the board's heading.

  The board turns only when the deck tilts, so this task trains on loosened
  trucks (STEER_TRUCK_STIFFNESS_SCALE) that Pupper's weight can tilt. The
  board's turn is paid, not how the lean is made: a tight tracking term plus
  board_turn_progress, which pays from the first bit of turn. Outside carves
  the same tracking term pays a rolling board for turning at HOLD_BOARD_GAIN
  times the hold's correction, so it answers the hold and does not pull by
  itself. board_heading_hold (paying a rolling board for staying on the hold's
  target heading, which the hold measures from the robot's heading) ships at
  weight 0: steer v14 trained it at 1.0 and its 25 s drift was no better than
  steer v13's, so this task trains v13's rewards. The ride's robot yaw-rate
  term stays, with a carve asking the body
  for the board's rate. Board alignment is twice as wide sideways as the
  ride's, since a lean needs the deck feet about 4 cm off the centre line, and
  tighter in yaw (STEER_BOARD_ALIGN_STD_YAW), so the robot stands square on the
  board where the hold cannot see it. The deck feet's scuff is
  charged at steer v6's weight, a tenth of the ride's, and board_side_creep
  (charging a sideways board slide as board_creep does along the deck) ships
  at weight 0. Every other term is the ride's: none of them reads a world-frame
  heading (forward speed is along the board's own axis, board alignment is in
  the robot's heading frame, board drift and slide in the board's, foot slide
  and the shoves are the same in every direction), so they hold once the board
  has turned.
  """
  cfg = pupper_skate_split_ride_env_cfg(play=play)

  # The ride's board heading-hold command with carves on the yaw channel.
  # STEER_STRAIGHT_SHARE of envs ride straight at their sampled speed
  # (rel_forward_envs would also lift it to 0.3 m/s, so it stays at the ride's
  # 0), and speed commands under STEER_YAW_MIN_SPEED get no carve. The standing
  # share is drawn on its own and zeroes everything. rel_turn_envs stays 0: it
  # would zero the speed. The yaw range is not drawn from; it is the export's
  # wz clip, so it covers the carves.
  twist = cfg.commands["twist"]
  assert isinstance(twist, mdp.BoardHeadingHoldCommandCfg)
  fields = {f.name: getattr(twist, f.name) for f in dataclasses.fields(twist)}
  steer = mdp.SteerVelocityCommandCfg(
    **fields,
    carve_range=STEER_CARVE_COMMAND_RANGE,
    rel_straight_envs=STEER_STRAIGHT_SHARE,
    yaw_min_speed=STEER_YAW_MIN_SPEED,
  )
  top = STEER_CARVE_COMMAND_RANGE[1]
  steer.ranges = dataclasses.replace(twist.ranges, ang_vel_z=(-top, top))
  steer.rel_turn_envs = 0.0
  # The hold's correction stops at the carve threshold (see the constants).
  steer.heading_hold_clip = STEER_HEADING_HOLD_CLIP
  cfg.commands["twist"] = steer

  # Loosened trucks: the ride's stiffer range barely tilts under Pupper.
  stiffness = cfg.events["truck_stiffness"]
  stiffness.params = {**stiffness.params, "ranges": STEER_TRUCK_STIFFNESS_SCALE}

  carve = {
    "carve_threshold": STEER_CARVE_THRESHOLD,
    "carve_gain": STEER_CARVE_GAIN,
  }
  r = cfg.rewards
  # The ride's board yaw penalty, outside carves only.
  r["board_yaw_rate"].params = {
    "command_name": "twist",
    "carve_threshold": STEER_CARVE_THRESHOLD,
  }
  # The robot follows the hold's correction as in the ride, and in a carve
  # turns at the board's target rate.
  r["track_yaw_rate"].params = {**r["track_yaw_rate"].params, **carve}
  # The board's yaw rate. The std is tight so a partial carve and a full one
  # pay differently: a board turning at a 0.02 rad/s target under a 0.06
  # command keeps 2% of the term. Riding straight under a 0.01 to 0.06 rad/s
  # target pays 78 to 0%; board_turn_progress pays from the first bit of turn.
  # Outside carves, a rolling board (speed command at least STEER_YAW_MIN_SPEED)
  # is paid for turning at HOLD_BOARD_GAIN times the hold's correction, so it
  # answers the hold and does not pull at a zero command (see the constant).
  # Steer v8 (69e4d6b) paid a target of 0 there together with board_side_creep
  # and failed its pass bar; v13 scales the target and leaves the creep off.
  r["track_board_yaw_rate"] = RewardTermCfg(
    func=mdp.track_board_yaw_rate,
    weight=2.0,
    params={
      "command_name": "twist",
      "std": 0.02,
      **carve,
      "straight_min_speed": STEER_YAW_MIN_SPEED,
      "straight_gain": HOLD_BOARD_GAIN,
    },
  )
  # A rolling board on the hold's target heading, while the hold is on, off by
  # default (see the constants).
  r["board_heading_hold"] = RewardTermCfg(
    func=mdp.board_heading_hold,
    weight=BOARD_HEADING_HOLD_WEIGHT,
    params={
      "command_name": "twist",
      "std": BOARD_HEADING_HOLD_STD,
      "min_speed": STEER_YAW_MIN_SPEED,
    },
  )
  r["board_turn_progress"] = RewardTermCfg(
    func=mdp.board_turn_progress,
    weight=1.0,
    params={
      "command_name": "twist",
      "command_threshold": STEER_CARVE_THRESHOLD,
      **carve,
    },
  )
  # A lean needs the deck feet about 4 cm off the centre line, which the
  # ride's 3 cm width charges 83% of the term for. The yaw width is tighter than
  # the ride's, so the robot stands square on the board (see the constant).
  r["board_alignment"].params = {
    **r["board_alignment"].params,
    "std_pos": 0.06,
    "std_yaw": STEER_BOARD_ALIGN_STD_YAW,
  }
  # The deck feet's scuff at steer v6's weight, not the ride's (see the
  # constants).
  r["deck_feet_slide"].weight = STEER_DECK_FEET_SLIDE_WEIGHT
  # The slow sideways slide that ends hard carves in board_drifted, off by
  # default (see the constants).
  r["board_side_creep"] = RewardTermCfg(
    func=mdp.board_side_creep,
    weight=BOARD_SIDE_CREEP_WEIGHT,
    params={"tau": BOARD_CREEP_TAU, "rate_cap": BOARD_CREEP_CAP},
  )
  return cfg


def pupper_skate_split_course_env_cfg(
  play: bool = False, slope: bool = False
) -> ManagerBasedRlEnvCfg:
  """The steer task for long rides, and with ``slope`` for ramps."""
  cfg = pupper_skate_split_steer_env_cfg(play=play)
  if not play:
    cfg.episode_length_s = COURSE_EPISODE_LENGTH_S
  creep = cfg.rewards["board_creep"]
  creep.params = {**creep.params, "rate_cap": COURSE_BOARD_CREEP_CAP}
  grip = cfg.events["deck_foot_friction"]
  grip.params = {**grip.params, "ranges": COURSE_DECK_FOOT_FRICTION_RANGE}
  if slope:
    _add_slope(cfg, play, COURSE_SLOPE_PITCH_RANGE_DEG)
  return cfg


def _add_slope(
  cfg: ManagerBasedRlEnvCfg, play: bool, pitch_range_deg: tuple[float, float]
) -> None:
  """Add a uniform slope per env (tilted gravity, flat in play) to ``cfg``."""
  cfg.events["slope_gravity"] = EventTermCfg(
    mode="startup",
    func=mdp.slope_gravity,
    params={
      "pitch_range_deg": (0.0, 0.0) if play else pitch_range_deg,
      "cross_range_deg": (0.0, 0.0) if play else COURSE_SLOPE_CROSS_RANGE_DEG,
      "flat_share": COURSE_SLOPE_FLAT_SHARE,
    },
  )
  # The stance's tilt is a pose against the floor, not against gravity.
  tilt = cfg.rewards["tilt"]
  tilt.params = {**tilt.params, "against_floor": True}


def pupper_skate_split_ramp_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """The steer task on a slope (RAMP_SLOPE_PITCH_RANGE_DEG), on steer's settings.

  The Slope task's two slope pieces (the ``slope_gravity`` event and ``tilt``
  against the floor) without the Long changes.
  """
  cfg = pupper_skate_split_steer_env_cfg(play=play)
  _add_slope(cfg, play, RAMP_SLOPE_PITCH_RANGE_DEG)
  return cfg


def pupper_skate_split_back_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """The steer task ridden backward (BACK_SPEED_RANGE), straight only.

  The command changes, and board_progress pays the share of the backward
  speed reached. Every env rides straight: a carve's turn would
  flip direction when rolling backward, and the carve rewards do not flip it.
  The yaw range is the export's wz clip, so it admits the heading hold's
  correction (STEER_HEADING_HOLD_CLIP) and nothing more. The rewards that
  gate on the speed command read its size, so a backward command pays as a
  forward one does.
  """
  cfg = pupper_skate_split_steer_env_cfg(play=play)
  twist = cfg.commands["twist"]
  assert isinstance(twist, mdp.SteerVelocityCommandCfg)
  clip = STEER_HEADING_HOLD_CLIP
  twist.ranges = dataclasses.replace(
    twist.ranges, lin_vel_x=BACK_SPEED_RANGE, ang_vel_z=(-clip, clip)
  )
  twist.rel_straight_envs = 1.0
  cfg.rewards["board_progress"] = RewardTermCfg(
    func=mdp.board_progress,
    weight=BACK_BOARD_PROGRESS_WEIGHT,
    params={"command_name": "twist", "command_threshold": 0.05},
  )
  return cfg


def pupper_skate_split_back_carve_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """The Back task with the steer task's carves put back: ride backward, steer.

  STEER_STRAIGHT_SHARE of envs ride straight and the yaw range is the steer
  task's (it is the export's wz clip, so it covers the carves). Everything
  else is the Back task's: speed range, board_progress, rewards, terminations
  and events. A carve's sign keeps its meaning: a positive command asks the
  board for a positive yaw rate about world z, whichever way it rolls, and the
  carve rewards measure exactly that, so rolling backward the policy has to
  learn the opposite lean. The command's carve gate reads the speed command's
  size, so a backward command of STEER_YAW_MIN_SPEED or more keeps its carve.
  """
  cfg = pupper_skate_split_back_env_cfg(play=play)
  twist = cfg.commands["twist"]
  assert isinstance(twist, mdp.SteerVelocityCommandCfg)
  top = STEER_CARVE_COMMAND_RANGE[1]
  twist.ranges = dataclasses.replace(twist.ranges, ang_vel_z=(-top, top))
  twist.rel_straight_envs = STEER_STRAIGHT_SHARE
  return cfg


def pupper_skate_split_grip_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Steer Slope plus a charge on a deck foot that loses its load.

  ``deck_foot_unloaded`` reads the deck feet's own contact sensor (the one
  ``feet_on_deck`` counts). Everything else is the Slope task's.
  """
  cfg = pupper_skate_split_course_env_cfg(play=play, slope=True)
  _add_deck_foot_unloaded(cfg)
  return cfg


def _add_deck_foot_unloaded(cfg: ManagerBasedRlEnvCfg) -> None:
  """Add the charge on a deck foot that carries under DECK_FOOT_MIN_LOAD."""
  cfg.rewards["deck_foot_unloaded"] = RewardTermCfg(
    func=mdp.deck_foot_unloaded,
    weight=DECK_FOOT_UNLOADED_WEIGHT,
    params={"sensor_name": "deck_feet_contact", "min_load": DECK_FOOT_MIN_LOAD},
  )


def pupper_skate_split_hold_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """The flat steer task plus a charge on a deck foot that loses its load.

  The Grip task's ``deck_foot_unloaded`` term without the slope or the Long
  changes. Everything else is the steer task's.
  """
  cfg = pupper_skate_split_steer_env_cfg(play=play)
  _add_deck_foot_unloaded(cfg)
  return cfg


def pupper_skate_split_caster_env_cfg(
  play: bool = False, layout: CasterLayout = "front"
) -> ManagerBasedRlEnvCfg:
  """The steer task on a wide caster board: "four" swivel casters, or swivel
  casters at the "front" with the stock rear truck, or the "single" front
  caster board as built (see ``_on_casters`` for what differs there).

  The board entity is built from the layout's preset (CASTER_LAYOUTS), placed
  where steer places its board at the preset's axle height; the deck top is
  the stock 0.103 m, so the stance is steer's. A carve asks for
  CASTER_CARVE_GAIN times the stick as the board's yaw rate. Steer's events,
  one by one:

  * ``truck_stiffness`` is dropped: it scales ``deck_roll``'s bushing
    stiffness, which the casters lock with a limit at zero stiffness, so it
    did nothing.
  * ``wheel_friction``, ``wheel_drag``, ``deck_friction``, ``deck_height``,
    ``board_inertial`` and ``reset_board`` are kept as they are: the wheel,
    spin and deck names they use exist on both layouts (the caster wheels and
    the kept rear truck's), and the wheel grip, rolling drag, deck grip, deck
    height and board mass are as uncertain on casters as on trucks.
  * The robot's events (gains, friction, shoves, resets) are kept.
  * ``swivel_drag`` is added: the swivels' damping and friction loss, one
    factor per env (CASTER_SWIVEL_DRAG_SCALE_RANGE, log-uniform).
  * ``reset_caster_swivel`` is added: each caster starts each episode at its
    own angle (CASTER_SWIVEL_START_RANGE), at rest.

  Every reward, termination, command and observation is steer's, with
  CASTER_CARVE_GAIN in place of STEER_CARVE_GAIN in the carve terms,
  ``track_board_yaw_rate`` at CASTER_BOARD_YAW_STD and ``board_heading_hold``
  at CASTER_BOARD_HEADING_HOLD_WEIGHT (see the constants).
  """
  cfg = pupper_skate_split_steer_env_cfg(play=play)
  _on_casters(cfg, layout)
  return cfg


def pupper_skate_split_caster1_robust_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """The Caster1 steer task with a wider start, for a hand-placed board.

  In training only, ``reset_board`` draws the board's sideways offset from
  CASTER1_ROBUST_BOARD_Y_RANGE and its yaw from CASTER1_ROBUST_BOARD_YAW_RANGE,
  and ``push_robot`` kicks at up to CASTER1_ROBUST_PUSH_RANGE in x and y (see
  the constants). Everything else, and the whole play config, is the Caster1
  task's.
  """
  cfg = pupper_skate_split_caster_env_cfg(play=play, layout="single")
  if not play:
    board = cfg.events["reset_board"]
    pose = {
      **board.params["pose_range"],
      "y": CASTER1_ROBUST_BOARD_Y_RANGE,
      "yaw": CASTER1_ROBUST_BOARD_YAW_RANGE,
    }
    board.params = {**board.params, "pose_range": pose}
    push = cfg.events["push_robot"]
    kick = {"x": CASTER1_ROBUST_PUSH_RANGE, "y": CASTER1_ROBUST_PUSH_RANGE}
    push.params = {**push.params, "velocity_range": kick}
  return cfg


def _on_casters(cfg: ManagerBasedRlEnvCfg, layout: CasterLayout = "front") -> None:
  """Put a split steer-family ``cfg`` on a caster board, in place.

  Everything ``pupper_skate_split_caster_env_cfg`` does on top of steer (see
  its docstring): the layout's board entity where ``cfg`` places its board,
  ``truck_stiffness`` dropped, ``swivel_drag`` and ``reset_caster_swivel``
  added, CASTER_CARVE_GAIN in every term that takes a carve gain,
  ``track_board_yaw_rate`` at CASTER_BOARD_YAW_STD and ``board_heading_hold``
  at CASTER_BOARD_HEADING_HOLD_WEIGHT. Commands, terminations, observations and
  every other term and event are left as ``cfg`` has them, so a parent's own
  settings (a backward speed range, board_progress, a slope) carry over. Call
  it on the fully built parent.

  On the "single" layout the deck is not locked: it leans on the rear truck's
  bushing and steers that truck, so ``truck_stiffness`` is kept as ``cfg`` has
  it. Its board has three wheels, so ``wheel_friction`` names those
  (``wheel_geom_names``); on the other layouts that is the same four names.
  """
  _caster_board(cfg, layout)

  r = cfg.rewards
  for term in r.values():
    if "carve_gain" in term.params:
      term.params = {**term.params, "carve_gain": CASTER_CARVE_GAIN}
  yaw = r["track_board_yaw_rate"]
  yaw.params = {**yaw.params, "std": CASTER_BOARD_YAW_STD}
  r["board_heading_hold"].weight = CASTER_BOARD_HEADING_HOLD_WEIGHT


def _caster_board(cfg: ManagerBasedRlEnvCfg, layout: CasterLayout = "front") -> None:
  """The board half of ``_on_casters``: put ``cfg``'s board on casters, in place.

  The layout's board entity where ``cfg`` places its board, ``wheel_friction``
  on the layout's wheels, ``truck_stiffness`` dropped (kept on "single"), and
  ``swivel_drag`` and ``reset_caster_swivel`` added. No reward, command,
  observation or termination is touched, so it fits any split task with a
  board, ``wheel_friction`` and ``truck_stiffness`` (the mount tasks too).
  ``reset_caster_swivel`` is appended to the events, so it runs after every
  reset event ``cfg`` already has.
  """
  params = CASTER_LAYOUTS[layout]
  stock = cfg.scene.entities["board"]
  board = get_skateboard_cfg(params)
  x, y, _ = stock.init_state.pos
  board.init_state = dataclasses.replace(
    stock.init_state, pos=(x, y, params.wheel_radius)
  )
  cfg.scene.entities = {**cfg.scene.entities, "board": board}

  friction = cfg.events["wheel_friction"]
  wheels = dataclasses.replace(
    friction.params["asset_cfg"], geom_names=wheel_geom_names(params)
  )
  friction.params = {**friction.params, "asset_cfg": wheels}
  if params.running_gear != "front_caster_single":
    cfg.events.pop("truck_stiffness")
  cfg.events["swivel_drag"] = EventTermCfg(
    mode="startup",
    func=mdp.scale_joint_drag,
    params={
      "scale_range": CASTER_SWIVEL_DRAG_SCALE_RANGE,
      "asset_cfg": SceneEntityCfg("board", joint_names=(r"caster_.*_swivel",)),
      "log_uniform": True,
    },
  )
  # After the sim reset (swivels to 0) and the board's root reset. The swivels
  # are unlimited, so the offset from the default 0 is the angle, unclamped.
  cfg.events["reset_caster_swivel"] = EventTermCfg(
    mode="reset",
    func=mdp.reset_joints_by_offset,
    params={
      "position_range": CASTER_SWIVEL_START_RANGE,
      "velocity_range": (0.0, 0.0),
      "asset_cfg": SceneEntityCfg("board", joint_names=(r"caster_.*_swivel",)),
    },
  )


def pupper_skate_split_caster_back_carve_env_cfg(
  play: bool = False, layout: CasterLayout = "front"
) -> ManagerBasedRlEnvCfg:
  """The Back-Carve task on the front-caster board (or the ``layout`` board).

  ``pupper_skate_split_back_carve_env_cfg`` through ``_on_casters``: the
  backward speeds, the steer carves and board_progress are Back-Carve's, and
  the board and the caster changes are the CasterFront task's. On the
  "single" board (the Caster1 id) ``board_heading_wide`` is added as well:
  ``board_heading_hold`` at CASTER1_BACK_HEADING_WIDE_STD (see the constant).
  """
  cfg = pupper_skate_split_back_carve_env_cfg(play=play)
  _on_casters(cfg, layout)
  if layout == "single":
    hold = cfg.rewards["board_heading_hold"]
    cfg.rewards["board_heading_wide"] = RewardTermCfg(
      func=mdp.board_heading_hold,
      weight=CASTER1_BACK_HEADING_WIDE_WEIGHT,
      params={**hold.params, "std": CASTER1_BACK_HEADING_WIDE_STD},
    )
  return cfg


def pupper_skate_split_caster_ramp_env_cfg(
  play: bool = False, layout: CasterLayout = "front"
) -> ManagerBasedRlEnvCfg:
  """The steer task on a slope with the unloaded-deck-foot charge, on casters.

  Steer plus the Ramp task's slope (RAMP_SLOPE_PITCH_RANGE_DEG, flat in play)
  and the Hold task's ``deck_foot_unloaded``, none of the Long changes, then
  ``_on_casters`` onto the front-caster board (or the ``layout`` board).
  """
  cfg = pupper_skate_split_steer_env_cfg(play=play)
  _add_slope(cfg, play, RAMP_SLOPE_PITCH_RANGE_DEG)
  _add_deck_foot_unloaded(cfg)
  _on_casters(cfg, layout)
  return cfg
