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
* The setup envelope starts where a careful driver puts the board
  (ENVELOPE_NARROW) and widens to ENVELOPE_WIDE between WIDEN_START_ITER and
  WIDEN_END_ITER (``mount_envelope`` curriculum). The wheel drag covers a hard
  floor to carpet (WHEEL_DRAG_SCALE_RANGE) from the start: it is drawn once
  per env.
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
from mjlab.tasks.tracking.mdp import MotionCommand

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

# Half-widths of the setup envelope: board placement (m, m, rad) and the
# caster's swivel angle at the start (rad).
ENVELOPE_NARROW = {"x": 0.01, "y": 0.01, "yaw": 0.05, "caster": 0.3}
ENVELOPE_WIDE = {"x": 0.02, "y": 0.02, "yaw": 0.1, "caster": 1.0}
STEPS_PER_ITER = 24  # the runner's num_steps_per_env
WIDEN_START_ITER = 150
WIDEN_END_ITER = 900
# Hard floor (x1) to the ride tasks' mid carpet (x6), log-uniform.
WHEEL_DRAG_SCALE_RANGE = (1.0, 6.0)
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
  progress: float, narrow: dict[str, float], wide: dict[str, float]
) -> dict[str, float]:
  """The envelope's half-widths ``progress`` (0 to 1) of the way to ``wide``."""
  p = min(max(progress, 0.0), 1.0)
  return {k: narrow[k] + p * (wide[k] - narrow[k]) for k in narrow}


def mount_envelope(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | slice,
  start_step: int,
  end_step: int,
  narrow: dict[str, float],
  wide: dict[str, float],
) -> float:
  """Widen the board placement and caster angle ranges with training steps.

  Linear from ``narrow`` at ``start_step`` to ``wide`` at ``end_step`` (env
  steps), written into the ``reset_board`` and ``reset_caster_swivel`` events.
  Returns the progress, 0 to 1.
  """
  del env_ids
  progress = (env.common_step_counter - start_step) / max(end_step - start_step, 1)
  progress = min(max(progress, 0.0), 1.0)
  half = envelope_at(progress, narrow, wide)
  board = env.event_manager.get_term_cfg("reset_board").params
  for key in ("x", "y", "yaw"):
    board[f"{key}_range"] = (-half[key], half[key])
  caster = env.event_manager.get_term_cfg("reset_caster_swivel").params
  caster["position_range"] = (-half["caster"], half["caster"])
  return progress


def pupper_skate_mount_residual_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """The mount tracking task for playback plus corrections (module docstring)."""
  cfg = pupper_skate_mount_tracking_env_cfg(play=play)

  board = cfg.events["reset_board"].params
  for key in ("x", "y", "yaw"):
    board[f"{key}_range"] = (-ENVELOPE_NARROW[key], ENVELOPE_NARROW[key])
  cfg.events["reset_caster_swivel"].params["position_range"] = (
    -ENVELOPE_NARROW["caster"],
    ENVELOPE_NARROW["caster"],
  )
  drag = cfg.events["wheel_drag"]
  cfg.events["wheel_drag"] = dataclasses.replace(
    drag, params={**drag.params, "scale_range": WHEEL_DRAG_SCALE_RANGE}
  )
  if "push_robot" in cfg.events:  # training only
    cfg.events["push_robot"].params["velocity_range"] = PUSH_VELOCITY_RANGE
  if not play:
    cfg.curriculum["mount_envelope"] = CurriculumTermCfg(
      func=mount_envelope,
      params={
        "start_step": WIDEN_START_ITER * STEPS_PER_ITER,
        "end_step": WIDEN_END_ITER * STEPS_PER_ITER,
        "narrow": ENVELOPE_NARROW,
        "wide": ENVELOPE_WIDE,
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
