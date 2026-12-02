"""MDP terms for the skateboard-mount trick: the board's reset and the end reward.

The trick's reference (``tricks/skate_mount.py``) is written in the frame of the
robot's stand at the start, with the board's centre at ``BOARD_START`` in that
frame. Every episode starts at the reference's first frame, so the board is
placed at ``BOARD_START`` from the env origin, plus a placement error.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.asset_zoo.robots.mini_cruiser.skateboard_constants import (
  CASTER_SINGLE_PARAMS,
)
from mjlab.tasks.pupper_skate.mdp import mount
from mjlab.tasks.tracking.mdp import MotionCommand
from mjlab.utils.lab_api.math import (
  quat_from_euler_xyz,
  sample_uniform,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def reset_board_beside_robot(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  board_offset: tuple[float, float],
  x_range: tuple[float, float] = (0.0, 0.0),
  y_range: tuple[float, float] = (0.0, 0.0),
  yaw_range: tuple[float, float] = (0.0, 0.0),
  stop_name: str | None = None,
  stop_x: float = 0.0,
  stop_height_range: tuple[float, float] = (0.0, 0.0),
  stop_slack: float = 0.0,
) -> None:
  """Put the board at ``board_offset`` from the env origin, level and at rest.

  ``x_range``, ``y_range`` and ``yaw_range`` are the placement error (m, m,
  rad), drawn uniformly per env. Every board joint is zeroed; a caster-angle
  event that runs after this one sets the swivel.

  With ``stop_name`` (a fixed entity whose origin is the wheel stop's notch,
  top faces at its z), the stop goes under the board's rear axle (``stop_x``
  along the board from its centre), turned with the board, off by up to
  ``stop_slack`` along it, at a height drawn from ``stop_height_range``. A
  height at or below zero leaves a bare floor.
  """
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  board = env.scene["board"]
  n = len(env_ids)
  lo = torch.tensor((x_range[0], y_range[0], yaw_range[0]), device=env.device)
  hi = torch.tensor((x_range[1], y_range[1], yaw_range[1]), device=env.device)
  noise = sample_uniform(lo, hi, (n, 3), env.device)
  pos = env.scene.env_origins[env_ids].clone()
  pos[:, 0] += board_offset[0] + noise[:, 0]
  pos[:, 1] += board_offset[1] + noise[:, 1]
  pos[:, 2] += CASTER_SINGLE_PARAMS.wheel_radius
  zeros = torch.zeros(n, device=env.device)
  quat = quat_from_euler_xyz(zeros, zeros, noise[:, 2])
  board.write_root_link_pose_to_sim(torch.cat((pos, quat), dim=1), env_ids=env_ids)
  board.write_root_link_velocity_to_sim(
    torch.zeros(n, 6, device=env.device), env_ids=env_ids
  )
  joints = torch.zeros_like(board.data.joint_pos[env_ids])
  board.write_joint_state_to_sim(joints, joints, env_ids=env_ids)
  if stop_name is None:
    return
  along = stop_x + sample_uniform(-stop_slack, stop_slack, (n,), env.device)
  stop = pos.clone()
  stop[:, 0] += along * torch.cos(noise[:, 2])
  stop[:, 1] += along * torch.sin(noise[:, 2])
  stop[:, 2] = env.scene.env_origins[env_ids, 2] + sample_uniform(
    stop_height_range[0], stop_height_range[1], (n,), env.device
  )
  env.scene[stop_name].write_mocap_pose_to_sim(
    torch.cat((stop, quat), dim=1), env_ids=env_ids
  )


def mounted_while_settling(
  env: ManagerBasedRlEnv,
  command_name: str,
  settle_start_s: float,
  max_board_x: float,
  max_angular_speed: float,
) -> torch.Tensor:
  """1 while the reference is in its settle phase and the robot is mounted.

  Mounted is the Caster1 mount task's readiness test (``mount_success_within``
  without the dwell): both left feet load the deck inside its inset, both
  right feet load the floor, the board within the split stance's offset
  (fore-aft ``max_board_x``) and yaw, the pose near the split stance, and
  robot and board nearly still (angular speeds under ``max_angular_speed``).
  """
  cmd = env.command_manager.get_term(command_name)
  assert isinstance(cmd, MotionCommand)
  settling = cmd.time_steps >= round(settle_start_s / env.step_dt)
  m = mount.mount_metrics(env)
  ready = mount._stable_at_angular_speed(m, max_angular_speed)
  ready &= m["offset_error"][:, 0].abs() < max_board_x
  return (settling & ready).float()
