"""Mounting a manually aligned board without changing the deployable actor.

The board measurements here are privileged training/evaluation quantities.
They must not be appended to the actor observation. A foot touching the side
of the deck is never counted as a mounted foot.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal, TypedDict, cast

import torch

from mjlab.asset_zoo.robots.mini_cruiser.skateboard_constants import (
  DECK_GEOM_NAME,
  DECK_STATIONS_HALF_WIDTH,
  DECK_STATIONS_X,
  SkateboardParams,
)
from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import (
  JOINT_NAMES,
  SKATE_SPLIT_BOARD_OFFSET,
  SKATE_SPLIT_POSE,
  SKATE_SPLIT_ROLL,
)
from mjlab.envs.mdp.events import resolve_env_ids
from mjlab.utils.lab_api.math import (
  euler_xyz_from_quat,
  quat_apply,
  quat_apply_inverse,
  quat_from_euler_xyz,
  quat_mul,
  sample_uniform,
  wrap_to_pi,
  yaw_quat,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.termination_manager import TerminationTermCfg
  from mjlab.sensor import ContactSensor

_LEFT_SITES = ("leg_front_l_3_foot_site", "leg_back_l_3_foot_site")
_RIGHT_SITES = ("leg_front_r_3_foot_site", "leg_back_r_3_foot_site")
_LEFT_BODIES = ("leg_front_l_3", "leg_back_l_3")
_RIGHT_BODIES = ("leg_front_r_3", "leg_back_r_3")
_FOOT_RADIUS = 0.01995
MOUNT_DECK_INSET = _FOOT_RADIUS + 0.005
MOUNT_MIN_SUPPORT_FORCE = 1.0  # N along the supporting surface normal.
MOUNT_JOINT_LIMIT_TOLERANCE = 1e-4  # Radians; identical to the first-episode audit.


class MountTrainingContract(TypedDict):
  """Training failure semantics; these do not change the deployment interface."""

  schema_version: int
  scope: Literal["training_only"]
  task_id: str
  termination: str
  position_source: str
  limits_source: str
  tolerance_rad: float
  predicate: str
  time_out: bool
  before_termination: str
  failure_reward_weight: float
  evaluation_config_changed: bool


def mount_training_contract_metadata(
  task_id: str, failure_reward_weight: float
) -> MountTrainingContract:
  return {
    "schema_version": 1,
    "scope": "training_only",
    "task_id": task_id,
    "termination": "mount_joint_limit_violation",
    "position_source": "robot.data.joint_pos",
    "limits_source": "robot.data.joint_pos_limits",
    "tolerance_rad": MOUNT_JOINT_LIMIT_TOLERANCE,
    "predicate": "any(q < lower - tolerance or q > upper + tolerance)",
    "time_out": False,
    "before_termination": "mount_success",
    "failure_reward_weight": float(failure_reward_weight),
    "evaluation_config_changed": False,
  }


def validate_mount_training_contract(value: object) -> MountTrainingContract | None:
  """Validate saved objective provenance without applying it to evaluation."""
  if value is None:
    return None
  if not isinstance(value, dict):
    raise ValueError("Mount training contract must be a mapping")
  fields = cast(dict[object, object], value)
  task, weight = fields.get("task_id"), fields.get("failure_reward_weight")
  if not isinstance(task, str) or not task or type(weight) is not float:
    raise ValueError("Invalid mount training contract task or failure weight")
  if not math.isfinite(weight) or weight >= 0:
    raise ValueError("Mount training failure weight must be finite and negative")
  expected = mount_training_contract_metadata(task, weight)
  if fields != expected or any(
    type(fields.get(key)) is not type(item) for key, item in expected.items()
  ):
    raise ValueError("Mount training contract does not match the joint-limit objective")
  return cast(MountTrainingContract, dict(fields))


def reset_mount_layout(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  robot_pos: tuple[float, float, float],
  robot_quat: tuple[float, float, float, float],
  joint_pos: tuple[float, ...],
  board_offset: tuple[float, float],
  xy_noise: float = 0.003,
  yaw_noise: float = 0.02,
  relative_yaw_noise: float = 0.02,
) -> None:
  """Reset selected envs to an actual pose, preserving HOME joint defaults.

  Both ``robot_pos`` and the board's ``board_offset`` are env-local positions;
  the latter is not added to ``robot_pos``. Quaternion order is wxyz and joint
  angles follow ``JOINT_NAMES``. A common yaw rotates the whole layout; the
  robot also receives xy and relative-yaw placement noise. The board starts
  level, at rest, at the measured axle height.
  """
  ids = resolve_env_ids(env, env_ids)
  robot, board = env.scene["robot"], env.scene["board"]
  n = len(ids)
  origin = env.scene.env_origins[ids]
  zeros = torch.zeros(n, device=env.device)
  yaw = sample_uniform(-yaw_noise, yaw_noise, (n,), env.device)
  scene_quat = quat_from_euler_xyz(zeros, zeros, yaw)
  local_pos = torch.tensor(robot_pos, device=env.device).expand(n, -1).clone()
  local_pos[:, :2] += sample_uniform(-xy_noise, xy_noise, (n, 2), env.device)
  pos = origin + quat_apply(scene_quat, local_pos)
  placement_yaw = sample_uniform(
    -relative_yaw_noise, relative_yaw_noise, (n,), env.device
  )
  quat = quat_mul(
    quat_mul(scene_quat, quat_from_euler_xyz(zeros, zeros, placement_yaw)),
    torch.tensor(robot_quat, device=env.device).expand(n, -1),
  )
  robot.write_root_link_pose_to_sim(torch.cat((pos, quat), dim=1), env_ids=ids)
  velocity = torch.zeros(n, 6, device=env.device)
  robot.write_root_link_velocity_to_sim(velocity, env_ids=ids)
  joint_ids, _ = robot.find_joints(JOINT_NAMES, preserve_order=True)
  joints = torch.tensor(joint_pos, device=env.device).expand(n, -1)
  robot.write_joint_state_to_sim(
    joints,
    torch.zeros_like(joints),
    joint_ids=torch.tensor(joint_ids, device=env.device),
    env_ids=ids,
  )
  board_pos = origin + quat_apply(
    scene_quat,
    torch.tensor(
      (*board_offset, SkateboardParams().wheel_radius), device=env.device
    ).expand(n, -1),
  )
  board.write_root_link_pose_to_sim(
    torch.cat((board_pos, scene_quat), dim=1), env_ids=ids
  )
  board.write_root_link_velocity_to_sim(velocity, env_ids=ids)
  board_joints = torch.zeros_like(board.data.joint_pos[ids])
  board.write_joint_state_to_sim(board_joints, board_joints, env_ids=ids)


def _half_width(x: torch.Tensor) -> torch.Tensor:
  """Interpolate the actual traced outline in deck-body coordinates."""
  stations = torch.as_tensor(DECK_STATIONS_X, device=x.device, dtype=x.dtype)
  widths = torch.as_tensor(DECK_STATIONS_HALF_WIDTH, device=x.device, dtype=x.dtype)
  index = (torch.searchsorted(stations, x.contiguous(), right=True) - 1).clamp(
    0, len(DECK_STATIONS_X) - 2
  )
  fraction = ((x - stations[index]) / (stations[index + 1] - stations[index])).clamp(
    0.0, 1.0
  )
  width = widths[index] + fraction * (widths[index + 1] - widths[index])
  return torch.where((x >= stations[0]) & (x <= stations[-1]), width, 0.0)


def _support_contacts(
  sensor: ContactSensor, names: tuple[str, str], normal: torch.Tensor
) -> torch.Tensor:
  """Load-bearing foot assemblies, ordered front/back, in world coordinates.

  Each lower-leg body aggregates its sphere and mesh contacts. The foot's
  spatial checks in ``mount_metrics`` decide whether this load is support.
  """
  if sensor.cfg.reduce != "netforce" and not sensor.cfg.global_frame:
    raise ValueError("Mount contact sensors must report forces in the world frame")
  primary = [name.split("/")[-1] for name in sensor.primary_names]
  slots = [primary.index(name) for name in names]
  found, force = sensor.data.found, sensor.data.force
  if found is None or force is None:
    raise ValueError("Mount contact sensors require found and force fields")
  # Contact force sign depends on primary/secondary convention. Its projection
  # magnitude is used; top-surface geometry separately rules out side contact.
  load = (force[:, slots] * normal[:, None, :]).sum(dim=-1).abs()
  return (found[:, slots] > 0) & (load >= MOUNT_MIN_SUPPORT_FORCE)


def mount_metrics(env: ManagerBasedRlEnv) -> dict[str, torch.Tensor]:
  """Current contact/pose metrics; no hidden clock and no actor-side features.

  ``body_tilt`` is signed roll/pitch error against the split stance. Contact
  columns are front/back. Speeds are planar magnitudes; angular speeds use
  all three axes. Deck geometry uses the deck body's axes, never the mesh's
  principal-axis frame. Soft foot contacts permit a centre up to 1 cm below
  the top, but an underside/edge contact cannot earn a mounted contact.
  """
  robot, board = env.scene["robot"], env.scene["board"]
  site_ids, _ = robot.find_sites(_LEFT_SITES, preserve_order=True)
  body_ids, _ = board.find_bodies("deck")
  geom_ids, _ = board.find_geoms(DECK_GEOM_NAME)
  deck_pos = board.data.body_link_pos_w[:, body_ids[0]]
  deck_quat = board.data.body_link_quat_w[:, body_ids[0]]
  foot_world = robot.data.site_pos_w[:, site_ids]
  foot_deck = quat_apply_inverse(
    deck_quat[:, None, :].expand(-1, 2, -1), foot_world - deck_pos[:, None, :]
  )
  geom_deck = quat_apply_inverse(
    deck_quat, board.data.geom_pos_w[:, geom_ids[0]] - deck_pos
  )
  deck_top = geom_deck[:, 2] + SkateboardParams().deck_thickness / 2
  normal = torch.zeros_like(deck_pos)
  normal[:, 2] = 1.0
  deck_normal = quat_apply(deck_quat, normal)
  contact = _support_contacts(env.scene["deck_feet_contact"], _LEFT_BODIES, deck_normal)
  half_width = _half_width(foot_deck[..., 0])
  inset = (
    (foot_deck[..., 1].abs() <= half_width - MOUNT_DECK_INSET)
    & (foot_deck[..., 0] >= float(DECK_STATIONS_X[0]) + MOUNT_DECK_INSET)
    & (foot_deck[..., 0] <= float(DECK_STATIONS_X[-1]) - MOUNT_DECK_INSET)
  )
  above_top = foot_deck[..., 2] - deck_top[:, None]
  near_top = (above_top >= -0.01) & (above_top <= _FOOT_RADIUS + 0.015)
  deck_contacts = contact & inset & near_top
  ground_contacts = _support_contacts(
    env.scene["ground_feet_contact"], _RIGHT_BODIES, normal
  )
  right_ids, _ = robot.find_sites(_RIGHT_SITES, preserve_order=True)
  right_height = (
    robot.data.site_pos_w[:, right_ids, 2] - env.scene.env_origins[:, None, 2]
  )
  ground_contacts &= (right_height >= -0.01) & (right_height <= _FOOT_RADIUS + 0.015)
  offset = quat_apply_inverse(
    yaw_quat(robot.data.root_link_quat_w),
    board.data.root_link_pos_w - robot.data.root_link_pos_w,
  )[:, :2]
  offset_error = offset - torch.tensor(SKATE_SPLIT_BOARD_OFFSET, device=env.device)
  roll, pitch, robot_yaw = euler_xyz_from_quat(robot.data.root_link_quat_w)
  yaw_error = wrap_to_pi(board.data.heading_w - robot_yaw)
  tilt = torch.stack((wrap_to_pi(roll - SKATE_SPLIT_ROLL), wrap_to_pi(pitch)), dim=1)
  joint_ids, _ = robot.find_joints(JOINT_NAMES, preserve_order=True)
  joint_error = robot.data.joint_pos[:, joint_ids] - torch.tensor(
    SKATE_SPLIT_POSE, device=env.device
  )
  joint_rms = torch.sqrt(joint_error.square().mean(dim=1))
  robot_speed = robot.data.root_link_lin_vel_w[:, :2].norm(dim=1)
  board_speed = board.data.root_link_lin_vel_w[:, :2].norm(dim=1)
  robot_angular_speed = robot.data.root_link_ang_vel_w.norm(dim=1)
  board_angular_speed = board.data.root_link_ang_vel_w.norm(dim=1)
  body_collision = mount_body_collision(env).bool()
  stable = (
    deck_contacts.all(dim=1)
    & ground_contacts.all(dim=1)
    & (yaw_error.abs() < 0.08)
    & (offset_error[:, 0].abs() < 0.04)
    & (offset_error[:, 1].abs() < 0.025)
    & (joint_rms < 0.3)
    & (tilt.abs().amax(dim=1) < 0.15)
    & (board_speed < 0.08)
    & (robot_speed < 0.10)
    & (robot_angular_speed < 0.3)
    & (board_angular_speed < 0.3)
    & ~body_collision
  )
  return {
    "deck_contacts": deck_contacts,
    "ground_contacts": ground_contacts,
    "offset_error": offset_error,
    "yaw_error": yaw_error,
    "joint_error": joint_error,
    "joint_rms": joint_rms,
    "robot_speed": robot_speed,
    "board_speed": board_speed,
    "robot_angular_speed": robot_angular_speed,
    "board_angular_speed": board_angular_speed,
    "body_tilt": tilt,
    "left_foot_deck_pos": foot_deck,
    "deck_top": deck_top,
    "body_collision": body_collision,
    "stable": stable,
  }


def mount_ready(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Instantaneous readiness; use ``mount_success`` for a continuous dwell."""
  return mount_metrics(env)["stable"]


def mount_body_collision(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Any physical body/upper-leg shell touching the deck or ground.

  The mount task must install both named shell sensors. Refusing a missing
  sensor prevents a misconfigured task from silently claiming safe support.
  """
  collision = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
  for name in ("mount_shell_on_deck", "mount_shell_on_ground"):
    found = env.scene[name].data.found
    if found is None:
      raise ValueError(f"Mount collision sensor {name!r} requires found")
    collision |= (found > 0).any(dim=1)
  return collision


def mount_observations(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Privileged contact/goal state for the critic only, never the actor."""
  m = mount_metrics(env)
  return torch.cat(
    (
      m["deck_contacts"].float(),
      m["ground_contacts"].float(),
      m["offset_error"],
      m["yaw_error"][:, None],
      m["joint_error"],
      m["body_tilt"],
      m["stable"].float()[:, None],
    ),
    dim=1,
  )


def mount_out_of_reach(
  env: ManagerBasedRlEnv, max_distance: float = 0.45
) -> torch.Tensor:
  """End the bounded skill when robot and board have separated too far."""
  delta = (
    env.scene["board"].data.root_link_pos_w[:, :2]
    - env.scene["robot"].data.root_link_pos_w[:, :2]
  )
  return delta.norm(dim=1) > max_distance


def mount_joint_limit_violation(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Actual-position hard-limit crossing, with the audit's exact tolerance.

  A clipped target can still produce a physical overshoot. Read the measured
  joint position and per-world hard limits, never the action or target. This
  predicate is installed only by the mounting training entrypoint; registered
  evaluation configurations keep their existing first-episode evolution.
  """
  robot = env.scene["robot"]
  position = robot.data.joint_pos
  limits = robot.data.joint_pos_limits
  return (
    (position < limits[..., 0] - MOUNT_JOINT_LIMIT_TOLERANCE)
    | (position > limits[..., 1] + MOUNT_JOINT_LIMIT_TOLERANCE)
  ).any(dim=1)


def _failed(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Current failure terms, with success and timeouts excluded."""
  manager = env.termination_manager
  failed = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
  for name in manager.active_terms:
    if name != "mount_success" and not manager.get_term_cfg(name).time_out:
      failed |= manager.get_term(name)
  return failed


def mount_completion(env: ManagerBasedRlEnv) -> torch.Tensor:
  """An unscaled terminal bonus; concurrent failure always beats success."""
  success = env.termination_manager.get_term("mount_success") & ~_failed(env)
  return success.float() / env.step_dt


def mount_failure(env: ManagerBasedRlEnv) -> torch.Tensor:
  """An unscaled terminal cost; excludes ordinary time-limit truncation."""
  return _failed(env).float() / env.step_dt


class mount_success:
  """Success after uninterrupted readiness; ``stable_time`` is audit-readable.

  Configure this termination last so other failures computed on this step can
  veto success, including a failure that coincides with the dwell boundary.
  """

  def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRlEnv):
    del cfg
    self.stable_time = torch.zeros(env.num_envs, device=env.device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self.stable_time[slice(None) if env_ids is None else env_ids] = 0.0

  def __call__(self, env: ManagerBasedRlEnv, dwell_s: float = 0.5) -> torch.Tensor:
    if dwell_s <= 0:
      raise ValueError("mount success dwell_s must be positive")
    self.stable_time = torch.where(
      mount_ready(env) & ~_failed(env), self.stable_time + env.step_dt, 0.0
    )
    return self.stable_time >= dwell_s - 1e-6


def mount_progress(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Acquire left deck contacts via raised waypoints, one foot at a time.

  Each acquired contact earns one. An unmounted foot earns at most 0.5 for
  approaching a waypoint: outside the near edge until its sole clears the
  deck, then over the deck centre. A touch without a valid top contact earns
  no waypoint reward. The terminal split pose is rewarded only after both
  feet have acquired top contacts; no time-based reference is needed.
  """
  metrics = mount_metrics(env)
  foot = metrics["left_foot_deck_pos"]
  top = metrics["deck_top"][:, None]
  mounted = metrics["deck_contacts"]
  # Existing split-stance foot x values relative to the board: its centre is
  # -0.01 m from the root, and the solved feet preserve HOME x=.066,-.084.
  target_x = torch.tensor((0.076, -0.074), device=env.device).expand(env.num_envs, -1)
  near_edge = -_half_width(target_x) - _FOOT_RADIUS - 0.008
  clear = foot[..., 2] >= top + _FOOT_RADIUS + 0.008
  target_y = torch.where(clear, torch.zeros_like(near_edge), near_edge)
  target_z = top + _FOOT_RADIUS + 0.025
  # Keep a useful learning signal from the floor, then refine the landing
  # height after the sole has crossed the deck clearance threshold.
  height_scale = torch.where(clear, 0.04, 0.08)
  distance = (
    ((foot[..., 0] - target_x) / 0.08).square()
    + ((foot[..., 1] - target_y) / 0.06).square()
    + ((foot[..., 2] - target_z) / height_scale).square()
  )
  sensor = env.scene["deck_feet_contact"]
  names = [name.split("/")[-1] for name in sensor.primary_names]
  slots = [names.index(name) for name in _LEFT_BODIES]
  touching = sensor.data.found[:, slots] > 0
  # Crossing the clearance threshold must not abruptly lose reward when the
  # waypoint moves over the deck. The clear-height bonus bridges that change.
  approach = 0.25 * (clear.float() + torch.exp(-distance))
  approach *= (~mounted & ~touching).float()
  pose = torch.exp(-(metrics["joint_rms"] / 0.3).square())
  return mounted.float().sum(dim=1) + approach.sum(dim=1) + mounted.all(dim=1) * pose


def mount_stability(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Smooth terminal score, gated by four valid supporting contacts."""
  m = mount_metrics(env)
  support = m["deck_contacts"].all(dim=1) & m["ground_contacts"].all(dim=1)
  error = (
    (m["offset_error"] / torch.tensor((0.04, 0.025), device=env.device))
    .square()
    .sum(dim=1)
    + (m["yaw_error"] / 0.08).square()
    + (m["joint_rms"] / 0.3).square()
    + (m["body_tilt"] / 0.15).square().sum(dim=1)
    + (m["board_speed"] / 0.08).square()
    + (m["robot_speed"] / 0.10).square()
    + (m["robot_angular_speed"] / 0.3).square()
    + (m["board_angular_speed"] / 0.3).square()
  )
  return support.float() * torch.exp(-error)


##
# Caster1 (our branch, not PR #1): the mount tasks on the single front caster.
##


# ``mount_metrics``' bound on the robot's and the board's angular speed.
MOUNT_STABLE_ANGULAR_SPEED = 0.3


def _stable_at_angular_speed(
  m: dict[str, torch.Tensor], max_angular_speed: float
) -> torch.Tensor:
  """``m["stable"]`` with ``max_angular_speed`` for both angular-speed bounds.

  The other bounds are ``mount_metrics``' own, restated from its fields.
  """
  return (
    m["deck_contacts"].all(dim=1)
    & m["ground_contacts"].all(dim=1)
    & (m["yaw_error"].abs() < 0.08)
    & (m["offset_error"][:, 0].abs() < 0.04)
    & (m["offset_error"][:, 1].abs() < 0.025)
    & (m["joint_rms"] < 0.3)
    & (m["body_tilt"].abs().amax(dim=1) < 0.15)
    & (m["board_speed"] < 0.08)
    & (m["robot_speed"] < 0.10)
    & (m["robot_angular_speed"] < max_angular_speed)
    & (m["board_angular_speed"] < max_angular_speed)
    & ~m["body_collision"]
  )


def mount_yaw(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Robot-to-board yaw alignment, gated by four valid supporting contacts.

  ``exp(-(yaw_error / 0.08)^2)``: 1 aligned, exp(-1) at the success bound.
  ``mount_progress`` has no yaw term and ``mount_stability`` is one product
  that any large error zeroes, so nothing else pulls on the yaw alone.
  """
  m = mount_metrics(env)
  support = m["deck_contacts"].all(dim=1) & m["ground_contacts"].all(dim=1)
  return support.float() * torch.exp(-(m["yaw_error"] / 0.08).square())


def reset_mount_mixed(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  starts: tuple[dict, ...],
  shares: tuple[float, ...],
) -> None:
  """``reset_mount_layout`` from one of ``starts``, drawn per env by ``shares``.

  Each start is a full ``reset_mount_layout`` parameter set; ``shares`` are
  relative weights. Every selected env is reset by exactly one start.
  """
  if len(starts) != len(shares) or not starts or min(shares) < 0 or sum(shares) <= 0:
    raise ValueError("reset_mount_mixed needs one non-negative share per start")
  ids = resolve_env_ids(env, env_ids)
  weights = torch.tensor(shares, device=env.device, dtype=torch.float)
  pick = torch.multinomial(weights, len(ids), replacement=True)
  for index, params in enumerate(starts):
    chosen = ids[pick == index]
    if len(chosen):
      reset_mount_layout(env, chosen, **params)


class mount_success_within(mount_success):
  """``mount_success`` with the board's fore-aft offset within ``max_board_x``.

  ``mount_metrics`` bounds the offset to 4 cm fore-aft; the Caster1 ride
  starts its board within 3 cm, so a mount that ends between 3 and 4 cm would
  hand the ride a start it never trained on. Everything else is
  ``mount_success``: the same readiness, the same veto by a failure on the
  same step, and the same ``stable_time``. Register it as "mount_success" so
  ``mount_completion`` and ``_failed`` find it.

  ``max_angular_speed`` replaces the 0.3 rad/s robot and board angular-speed
  bounds (training: sampled actions spin the torso past 0.3 on most steps,
  so the unbroken dwell would never complete). At 0.3 the check is
  ``mount_metrics``' own ``stable``, unchanged.
  """

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    dwell_s: float = 0.5,
    max_board_x: float = 0.04,
    max_angular_speed: float = MOUNT_STABLE_ANGULAR_SPEED,
  ) -> torch.Tensor:
    if dwell_s <= 0:
      raise ValueError("mount success dwell_s must be positive")
    m = mount_metrics(env)
    if max_angular_speed == MOUNT_STABLE_ANGULAR_SPEED:
      stable = m["stable"]
    else:
      stable = _stable_at_angular_speed(m, max_angular_speed)
    ready = stable & (m["offset_error"][:, 0].abs() < max_board_x)
    self.stable_time = torch.where(
      ready & ~_failed(env), self.stable_time + env.step_dt, 0.0
    )
    return self.stable_time >= dwell_s - 1e-6
