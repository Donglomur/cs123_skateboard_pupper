"""Reset and randomization events for the Pupper skateboard tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
import warp as wp

from mjlab.asset_zoo.robots.mini_cruiser.skateboard_constants import SkateboardParams
from mjlab.entity import Entity
from mjlab.envs.mdp.events import resolve_env_ids
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sim.sim_data import WarpBridge
from mjlab.utils.lab_api.math import (
  quat_apply,
  quat_from_euler_xyz,
  quat_mul,
  sample_log_uniform,
  sample_uniform,
  yaw_quat,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_ROBOT = SceneEntityCfg("robot")


def _interp_rows(x: torch.Tensor, xp: torch.Tensor, fp: torch.Tensor) -> torch.Tensor:
  """Row-wise linear interpolation of ``fp`` (len(xp), D) at ``x`` (N,), clamped."""
  x = x.clamp(xp[0], xp[-1])
  i = torch.clamp(torch.searchsorted(xp, x, right=True) - 1, 0, len(xp) - 2)
  w = ((x - xp[i]) / (xp[i + 1] - xp[i])).unsqueeze(1)
  return fp[i] + w * (fp[i + 1] - fp[i])


def reset_tripod_layout(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  deck_tops: tuple[float, ...],
  base_poses: tuple[tuple[float, ...], ...],
  joint_poses: tuple[tuple[float, ...], ...],
  speed_range: tuple[float, float],
  deck_cfg: SceneEntityCfg,
  xy_noise: float = 0.0,
  yaw_noise: float = 0.0,
  deck_half_thickness: float = SkateboardParams().deck_thickness / 2,
  asset_cfg: SceneEntityCfg = _ROBOT,
) -> None:
  """Place the robot in a pose solved per deck height, on its env's own board.

  Runs after the board's own reset. ``base_poses`` rows are (x, y) of the base
  from the board centre in the board's heading frame, base height above the
  deck top, roll and pitch; ``joint_poses`` rows are joint angles. Both are
  interpolated linearly on that env's deck top (the deck geom's height, which
  the deck height event moves per env) between the ``deck_tops`` they were
  solved at. The board and the robot then roll forward together at a speed
  drawn from ``speed_range`` [m/s]. The base is shifted by up to ``xy_noise``
  [m] along each board axis and turned by up to ``yaw_noise`` [rad] from the
  board's heading, uniformly; the joints are placed exactly.
  """
  env_ids = resolve_env_ids(env, env_ids)
  robot: Entity = env.scene[asset_cfg.name]
  board: Entity = env.scene[deck_cfg.name]
  # The board was just written: bring its derived poses up to date.
  env.sim.forward()
  dev = env.device
  xp = torch.tensor(deck_tops, device=dev)
  deck_z = board.data.geom_pos_w[env_ids][:, deck_cfg.geom_ids, 2]
  deck_top = deck_z.reshape(len(env_ids), -1)[:, 0] + deck_half_thickness
  base = _interp_rows(deck_top, xp, torch.tensor(base_poses, device=dev))
  joints = _interp_rows(deck_top, xp, torch.tensor(joint_poses, device=dev))

  heading = yaw_quat(board.data.root_link_quat_w[env_ids])
  offset = torch.zeros(len(env_ids), 3, device=dev)
  offset[:, :2] = base[:, :2] + sample_uniform(
    -xy_noise, xy_noise, (len(env_ids), 2), dev
  )
  pos = board.data.root_link_pos_w[env_ids] + quat_apply(heading, offset)
  pos[:, 2] = deck_top + base[:, 2]
  zeros = torch.zeros(len(env_ids), device=dev)
  yaw = sample_uniform(-yaw_noise, yaw_noise, (len(env_ids),), dev)
  turned = quat_mul(heading, quat_from_euler_xyz(zeros, zeros, yaw))
  quat = quat_mul(turned, quat_from_euler_xyz(base[:, 3], base[:, 4], zeros))

  speed = sample_uniform(*speed_range, (len(env_ids),), dev)
  forward = torch.zeros(len(env_ids), 3, device=dev)
  forward[:, 0] = speed
  vel = torch.zeros(len(env_ids), 6, device=dev)
  vel[:, :3] = quat_apply(heading, forward)

  robot.write_root_link_pose_to_sim(torch.cat([pos, quat], dim=-1), env_ids=env_ids)
  robot.write_root_link_velocity_to_sim(vel, env_ids=env_ids)
  robot.write_joint_state_to_sim(joints, torch.zeros_like(joints), env_ids=env_ids)
  board.write_root_link_velocity_to_sim(vel, env_ids=env_ids)


@requires_model_fields("dof_damping", "dof_frictionloss")
def scale_joint_drag(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  scale_range: tuple[float, float],
  asset_cfg: SceneEntityCfg,
  log_uniform: bool = False,
) -> None:
  """Scale the joints' damping and frictionloss by one factor per env.

  The factor is drawn from ``scale_range``, uniformly, or uniformly in its log
  when ``log_uniform`` is set (for a range that spans orders of magnitude). It
  applies to every joint of ``asset_cfg`` and to both fields, so a board's
  wheels all roll as freely as each other. It multiplies the model's compiled
  values, so the event can run again without compounding.
  """
  env_ids = resolve_env_ids(env, env_ids)
  asset: Entity = env.scene[asset_cfg.name]
  dofs = asset.indexing.joint_v_adr[asset_cfg.joint_ids]
  sample = sample_log_uniform if log_uniform else sample_uniform
  scale = sample(*scale_range, (len(env_ids), 1), env.device)
  for field in ("dof_damping", "dof_frictionloss"):
    default = env.sim.get_default_field(field)[dofs]
    getattr(env.sim.model, field)[env_ids[:, None], dofs[None, :]] = default * scale


def slope_gravity(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  pitch_range_deg: tuple[float, float],
  cross_range_deg: tuple[float, float] = (0.0, 0.0),
  flat_share: float = 0.0,
  asset_cfg: SceneEntityCfg = _ROBOT,
) -> None:
  """Give each env its own uniform slope by tilting gravity. Startup only.

  A pitch of +p degrees is uphill for a board facing world +x: gravity
  gains a -x part of g sin(p). The cross slope tilts it along y. A
  ``flat_share`` of envs stay flat. The robot's gravity vector is tilted
  to match, so its projected gravity reads what the IMU reads on a ramp.
  The board's stays at the floor normal, so board terms still measure
  against the floor. MuJoCo Warp reads ``opt.gravity`` per world, so the
  model's one vector is replaced by one per env and the graph rebuilt.
  Nothing rewrites either afterwards: resets leave the model and
  ``gravity_vec_w`` alone. Each env's pitch [rad], shape (num_envs,), is kept
  in ``env.extras["skate_slope_pitch_rad"]`` for tools.
  """
  del env_ids  # Every env, once.
  n, device = env.num_envs, env.device
  pitch = torch.deg2rad(sample_uniform(*pitch_range_deg, (n,), device))
  cross = torch.deg2rad(sample_uniform(*cross_range_deg, (n,), device))
  flat = torch.rand(n, device=device) < flat_share
  pitch[flat], cross[flat] = 0.0, 0.0
  x, y = -torch.sin(pitch), torch.sin(cross)
  unit = torch.stack([x, y, -torch.sqrt(1.0 - x * x - y * y)], dim=1)
  size = float(np.linalg.norm(env.sim.mj_model.opt.gravity))
  old = env.sim.wp_model.opt.gravity
  env.sim.wp_model.opt.gravity = wp.array(
    (unit * size).cpu().numpy().astype(np.float32),
    dtype=wp.vec3,
    device=old.device,
  )
  bridge = env.sim.model
  assert isinstance(bridge, WarpBridge)
  bridge.clear_cache()  # Drop the cached wrapper of the old gravity array.
  env.sim.create_graph()  # CUDA graphs hold the old array's address.
  robot: Entity = env.scene[asset_cfg.name]
  robot.data.gravity_vec_w[:] = unit
  env.extras["skate_slope_pitch_rad"] = pitch
