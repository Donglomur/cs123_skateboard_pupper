"""The mount trick as scripted playback plus learned corrections.

``Mjlab-Tracking-SkateMount-Residual-Caster1-Pupper-v3`` is
``Mjlab-Tracking-SkateMount-Caster1-Pupper-v3`` (see skate_mount_env_cfg.py)
set up so the scripted motion stays the backbone:

* The actor starts as exact playback of the reference's joint angles and
  explores with a small, bounded noise (skate_mount_residual_rl.py).
* ``playback_deviation`` penalises the action's distance from the playback
  action, so the policy only leaves the script where that pays.
* The course's six tracking rewards are kept at TRACKING_SCALE of their weight
  (the motion's look), and the mount itself is rewarded densely:
  ``deck_feet_on_time`` while each left foot that the script has put down
  stands on the deck, ``board_path`` against the board being pushed around,
  ``mount_settled`` (smooth, from the press-down phase) and ``mounted`` (the
  readiness test, from the settle phase).
* The envelope starts where plain playback mounts (ENVELOPE_START: the board
  within 5 mm, the caster near straight, motor gains within 2 %, the deck
  within 1 mm of the reference's height, no shoves) and widens towards
  ENVELOPE_END only while the mounts hold: ``mount_envelope`` raises its level
  by ENVELOPE_STEP when at least ENVELOPE_RAISE_AT of the last batch of
  episodes ended mounted and lowers it under ENVELOPE_LOWER_AT. Plain playback
  falls at gains x0.9, at a deck 3 mm off and at carpet drag x6 (task 30's
  table), so the full ranges from the first step leave no mounts to learn
  from. The gains, the deck height and the wheel drag are redrawn at every
  reset for that. The robot starts at the
  reference's first frame within RESET_JOINT_RANGE (the trick starts after
  an ease to the pose).
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import torch

from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import PUPPER_ACTION_SCALE
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.tasks.pupper_skate.mdp import mount
from mjlab.tasks.tracking.config.pupper.skate_mount_env_cfg import (
  pupper_skate_mount_tracking_env_cfg,
)
from mjlab.tasks.tracking.config.pupper.tricks.skate_mount import SETTLE_S
from mjlab.tasks.tracking.mdp import MotionCommand, MotionCommandCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

# The envelope at level 0 and level 1. x, y (m), yaw and caster (rad) and
# deck (m) are half-widths around the nominal set-up; kp and kd are the gain
# scales' ranges; drag_max is the top of the wheel drag's scale range, from
# WHEEL_DRAG_MIN (x1 is the hard-floor guess, x6 the ride tasks' mid carpet,
# log-uniform); push scales PUSH_VELOCITY_RANGE.
ENVELOPE_START = {
  "x": 0.005,
  "y": 0.005,
  "yaw": 0.02,
  "caster": 0.15,
  "deck": 0.001,
  "kp_min": 0.98,
  "kp_max": 1.02,
  "kd_min": 0.95,
  "kd_max": 1.05,
  "drag_max": 1.5,
  "push": 0.0,
}
ENVELOPE_END = {
  "x": 0.02,
  "y": 0.02,
  "yaw": 0.1,
  "caster": 1.0,
  "deck": 0.01,
  "kp_min": 0.8,
  "kp_max": 1.1,
  "kd_min": 0.8,
  "kd_max": 1.5,
  "drag_max": 6.0,
  "push": 1.0,
}
ENVELOPE_STEP = 0.05
ENVELOPE_RAISE_AT = 0.6
ENVELOPE_LOWER_AT = 0.3
# Episodes per decision, as a share of the number of envs.
ENVELOPE_BATCH = 0.5
# The robot's own spread, drawn once per env and so not part of the envelope:
# the course trick's centre-of-mass offset (1 cm), mass scale and encoder bias
# (0.01 rad) each break plain playback on their own (2, 2 and 5 of 6 mount),
# so the task keeps a fifth of them.
BASE_COM_RANGE = 0.0015
INERTIAL_ALPHA_RANGE = (-0.01, 0.02)
ENCODER_BIAS_RANGE = (-0.002, 0.002)
# The robot's joints at the start, around the reference's first frame (rad).
RESET_JOINT_RANGE = (-0.01, 0.01)
WHEEL_DRAG_MIN = 1.0
# A quarter of the course trick's shove: wobbles, not falls.
PUSH_VELOCITY_RANGE = {
  "x": (-0.05, 0.05),
  "y": (-0.05, 0.05),
  "z": (-0.02, 0.02),
  "roll": (-0.1, 0.1),
  "pitch": (-0.1, 0.1),
  "yaw": (-0.1, 0.1),
}
TRACKING_SCALE = 0.5
_TRACKING_TERMS = (
  "motion_global_root_pos",
  "motion_global_root_ori",
  "motion_body_pos",
  "motion_body_ori",
  "motion_body_lin_vel",
  "motion_body_ang_vel",
)
PLAYBACK_DEVIATION_WEIGHT = -0.5
DECK_FEET_WEIGHT = 1.0
# The script's "shift left" and "press down" phases start here: the front left
# foot, then the back left foot, has been put down on the deck.
FRONT_LEFT_DOWN_S = 4.4
BACK_LEFT_DOWN_S = 12.5
BOARD_PATH_WEIGHT = -10.0
# Metres of wheel travel that a radian of board yaw counts as.
BOARD_YAW_ARM = 0.1
SETTLED_WEIGHT = 5.0
SETTLED_OFFSET_STD = 0.04
SETTLED_YAW_STD = 0.15
SETTLED_TILT_STD = 0.2
MOUNTED_WEIGHT = 10.0


def _motion(env: ManagerBasedRlEnv, command_name: str) -> MotionCommand:
  cmd = env.command_manager.get_term(command_name)
  assert isinstance(cmd, MotionCommand)
  return cmd


def playback_action(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """The action that commands the reference's joint angles at this frame."""
  default = env.scene["robot"].data.default_joint_pos
  return (_motion(env, command_name).joint_pos - default) / PUPPER_ACTION_SCALE


def playback_deviation(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Squared distance of the action from the playback action, summed over joints."""
  diff = env.action_manager.action - playback_action(env, command_name)
  return diff.square().sum(dim=1)


def deck_feet_on_time(
  env: ManagerBasedRlEnv,
  command_name: str,
  front_down_s: float,
  back_down_s: float,
) -> torch.Tensor:
  """Share of the two left feet that are due on the deck and stand on it.

  A foot is due from the time the script has put it down (front, back), and
  stands on the deck by ``mount_metrics``' test: it loads the deck's top inside
  the inset. 0 before the front foot is due, at most 0.5 until the back one is.
  """
  t = _motion(env, command_name).time_steps * env.step_dt
  due = torch.stack((t >= front_down_s, t >= back_down_s), dim=1)
  on_deck = mount.mount_metrics(env)["deck_contacts"]
  return (due & on_deck).float().mean(dim=1)


def board_path(env: ManagerBasedRlEnv, yaw_arm: float) -> torch.Tensor:
  """The board's planar speed plus ``yaw_arm`` times its yaw rate (m/s).

  Summed over an episode this is the distance the board was pushed and turned,
  whichever way, so pushing it away and pulling it back costs twice.
  """
  board = env.scene["board"]
  speed = board.data.root_link_lin_vel_w[:, :2].norm(dim=1)
  return speed + yaw_arm * board.data.root_link_ang_vel_w[:, 2].abs()


def mount_settled(
  env: ManagerBasedRlEnv,
  command_name: str,
  start_s: float,
  offset_std: float,
  yaw_std: float,
  tilt_std: float,
) -> torch.Tensor:
  """How close the end state is to the split stance on the board, in 0 to 1.

  From ``start_s`` of the reference: the share of the four feet on their
  surface (left on the deck, right on the floor) times Gaussian kernels on the
  board's offset error from the stance, its yaw error and the body's tilt
  error. Smooth where ``mounted`` is all or nothing.
  """
  cmd = _motion(env, command_name)
  m = mount.mount_metrics(env)
  feet = torch.cat((m["deck_contacts"], m["ground_contacts"]), dim=1).float().mean(1)
  offset = (m["offset_error"].norm(dim=1) / offset_std).square()
  yaw = (m["yaw_error"] / yaw_std).square()
  tilt = (m["body_tilt"].abs().amax(dim=1) / tilt_std).square()
  value = feet * torch.exp(-offset - yaw - tilt)
  return value * (cmd.time_steps >= round(start_s / env.step_dt)).float()


def envelope_at(
  level: float, start: dict[str, float], end: dict[str, float]
) -> dict[str, float]:
  """The envelope ``level`` (0 to 1) of the way from ``start`` to ``end``."""
  p = min(max(level, 0.0), 1.0)
  return {k: start[k] + p * (end[k] - start[k]) for k in start}


def apply_envelope(env: ManagerBasedRlEnv, envelope: dict[str, float]) -> None:
  """Write ``envelope`` into the events that draw the set-up at each reset."""
  events = env.event_manager
  board = events.get_term_cfg("reset_board").params
  for key in ("x", "y", "yaw"):
    board[f"{key}_range"] = (-envelope[key], envelope[key])
  caster = events.get_term_cfg("reset_caster_swivel").params
  caster["position_range"] = (-envelope["caster"], envelope["caster"])
  deck = events.get_term_cfg("deck_height").params
  deck["ranges"] = (-envelope["deck"], envelope["deck"])
  gains = events.get_term_cfg("pd_gains").params
  gains["kp_range"] = (envelope["kp_min"], envelope["kp_max"])
  gains["kd_range"] = (envelope["kd_min"], envelope["kd_max"])
  drag = events.get_term_cfg("wheel_drag").params
  drag["scale_range"] = (WHEEL_DRAG_MIN, envelope["drag_max"])
  push = events.get_term_cfg("push_robot").params
  push["velocity_range"] = {
    k: (envelope["push"] * lo, envelope["push"] * hi)
    for k, (lo, hi) in PUSH_VELOCITY_RANGE.items()
  }


def next_level(
  level: float,
  mounted: int,
  episodes: int,
  step: float,
  raise_at: float,
  lower_at: float,
) -> float:
  """The level after a batch of ``episodes`` of which ``mounted`` ended mounted."""
  rate = mounted / max(episodes, 1)
  if rate >= raise_at:
    level += step
  elif rate < lower_at:
    level -= step
  return min(max(level, 0.0), 1.0)


class mount_envelope:
  """Widen the set-up envelope while the mounts hold; returns the level.

  An episode counts as mounted when it ran to its end and the robot is then
  mounted by ``mounted``'s readiness test (``max_board_x``,
  ``max_angular_speed``). After every ``batch`` x num_envs finished episodes
  the level goes up by ``step`` if at least ``raise_at`` of them mounted, down
  if fewer than ``lower_at`` did. Episodes that end in the first
  max_episode_length steps are not counted: training starts the envs at random
  episode times, so those end before the motion does.
  """

  def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRlEnv):
    del cfg, env
    self.level = 0.0
    self.episodes = 0
    self.mounted = 0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | slice,
    start: dict[str, float],
    end: dict[str, float],
    step: float,
    raise_at: float,
    lower_at: float,
    batch: float,
    max_board_x: float,
    max_angular_speed: float,
  ) -> float:
    if env.common_step_counter > env.max_episode_length:
      m = mount.mount_metrics(env)
      ready = mount._stable_at_angular_speed(m, max_angular_speed)
      ready &= m["offset_error"][:, 0].abs() < max_board_x
      ready &= env.termination_manager.time_outs
      self.episodes += int(ready[env_ids].numel())
      self.mounted += int(ready[env_ids].sum())
      if self.episodes >= batch * env.num_envs:
        self.level = next_level(
          self.level, self.mounted, self.episodes, step, raise_at, lower_at
        )
        self.episodes = self.mounted = 0
    apply_envelope(env, envelope_at(self.level, start, end))
    return self.level


def pupper_skate_mount_residual_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """The mount tracking task for playback plus corrections (module docstring)."""
  cfg = pupper_skate_mount_tracking_env_cfg(play=play)

  motion = cfg.commands["motion"]
  assert isinstance(motion, MotionCommandCfg)
  if not play:
    motion.joint_position_range = RESET_JOINT_RANGE
  first = ENVELOPE_START
  board = cfg.events["reset_board"].params
  for key in ("x", "y", "yaw"):
    board[f"{key}_range"] = (-first[key], first[key])
  cfg.events["reset_caster_swivel"].params["position_range"] = (
    -first["caster"],
    first["caster"],
  )
  drag = cfg.events["wheel_drag"]
  # Redrawn at every reset, so the envelope's current ranges apply.
  cfg.events["wheel_drag"] = dataclasses.replace(
    drag,
    mode="reset",
    params={**drag.params, "scale_range": (WHEEL_DRAG_MIN, first["drag_max"])},
  )
  height = cfg.events["deck_height"]
  cfg.events["deck_height"] = dataclasses.replace(
    height,
    mode="reset",
    params={**height.params, "ranges": (-first["deck"], first["deck"])},
  )
  gains = cfg.events["pd_gains"]
  cfg.events["pd_gains"] = dataclasses.replace(
    gains,
    mode="reset",
    params={
      **gains.params,
      "kp_range": (first["kp_min"], first["kp_max"]),
      "kd_range": (first["kd_min"], first["kd_max"]),
    },
  )
  com = cfg.events["base_com"]
  cfg.events["base_com"] = dataclasses.replace(
    com,
    params={
      **com.params,
      "ranges": {axis: (-BASE_COM_RANGE, BASE_COM_RANGE) for axis in range(3)},
    },
  )
  inertial = cfg.events["inertial"]
  cfg.events["inertial"] = dataclasses.replace(
    inertial, params={**inertial.params, "alpha_range": INERTIAL_ALPHA_RANGE}
  )
  bias = cfg.events["encoder_bias"]
  cfg.events["encoder_bias"] = dataclasses.replace(
    bias, params={**bias.params, "bias_range": ENCODER_BIAS_RANGE}
  )
  if not play:
    cfg.events["push_robot"].params["velocity_range"] = {
      k: (first["push"] * lo, first["push"] * hi)
      for k, (lo, hi) in PUSH_VELOCITY_RANGE.items()
    }
    mounted = cfg.rewards["mounted"].params
    cfg.curriculum["mount_envelope"] = CurriculumTermCfg(
      func=mount_envelope,
      params={
        "start": ENVELOPE_START,
        "end": ENVELOPE_END,
        "step": ENVELOPE_STEP,
        "raise_at": ENVELOPE_RAISE_AT,
        "lower_at": ENVELOPE_LOWER_AT,
        "batch": ENVELOPE_BATCH,
        "max_board_x": mounted["max_board_x"],
        "max_angular_speed": mounted["max_angular_speed"],
      },
    )

  for name in _TRACKING_TERMS:
    cfg.rewards[name].weight *= TRACKING_SCALE
  cfg.rewards["playback_deviation"] = RewardTermCfg(
    func=playback_deviation,
    weight=PLAYBACK_DEVIATION_WEIGHT,
    params={"command_name": "motion"},
  )
  cfg.rewards["deck_feet_on_time"] = RewardTermCfg(
    func=deck_feet_on_time,
    weight=DECK_FEET_WEIGHT,
    params={
      "command_name": "motion",
      "front_down_s": FRONT_LEFT_DOWN_S,
      "back_down_s": BACK_LEFT_DOWN_S,
    },
  )
  cfg.rewards["board_path"] = RewardTermCfg(
    func=board_path, weight=BOARD_PATH_WEIGHT, params={"yaw_arm": BOARD_YAW_ARM}
  )
  cfg.rewards["mount_settled"] = RewardTermCfg(
    func=mount_settled,
    weight=SETTLED_WEIGHT,
    params={
      "command_name": "motion",
      "start_s": BACK_LEFT_DOWN_S,
      "offset_std": SETTLED_OFFSET_STD,
      "yaw_std": SETTLED_YAW_STD,
      "tilt_std": SETTLED_TILT_STD,
    },
  )
  cfg.rewards["mounted"].weight = MOUNTED_WEIGHT
  assert cfg.rewards["mounted"].params["settle_start_s"] == SETTLE_S
  return cfg
