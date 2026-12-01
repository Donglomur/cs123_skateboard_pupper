"""Versioned board-aware mounting observations and direct joint targets.

This simulation policy observes the deck body pose and geometry-qualified
support. Those signals are not an implemented camera/contact estimator. One
67-value frame is stacked four times, oldest first, by ObservationManager.
There is no motion reference, phase clock, or command generator in this actor.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import torch

from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import DEFAULT_POSE, JOINT_NAMES
from mjlab.envs.mdp.actions.actions import JointPositionAction, JointPositionActionCfg
from mjlab.tasks.pupper.mdp.observations import _uniform, get_imu_latency_buffer
from mjlab.tasks.pupper_skate.mdp.mount import mount_metrics
from mjlab.utils.lab_api.math import (
  quat_apply,
  quat_apply_inverse,
  quat_conjugate,
  quat_from_euler_xyz,
  quat_mul,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

BOARD_AWARE_FRAME_DIM = 67
BOARD_AWARE_HISTORY = 4
BOARD_AWARE_DT = 0.02
BOARD_AWARE_ACTION_SCALE = 0.75
BOARD_AWARE_OBS_COMPONENTS = (
  ("body_angular_velocity", 3),
  ("projected_gravity", 3),
  ("joint_position_relative_home", 12),
  ("joint_velocity", 12),
  ("previous_issued_action", 12),
  ("deck_position_body", 3),
  ("deck_rotation_columns", 6),
  ("foot_positions_body", 12),
  ("support_flags", 4),
)
BOARD_AWARE_FOOT_SITES = (
  "leg_front_r_3_foot_site",
  "leg_front_l_3_foot_site",
  "leg_back_r_3_foot_site",
  "leg_back_l_3_foot_site",
)
BOARD_AWARE_SUPPORT_ORDER = (
  "front_left_deck",
  "back_left_deck",
  "front_right_ground",
  "back_right_ground",
)


@dataclass(frozen=True)
class BoardAwareMountNoise:
  """Uniform sensor half-widths before feature scaling, in SI units.

  Board orientation is perturbed by a small local XYZ rotation, preserving a
  valid rotation matrix. Contact flags remain simulator-derived in this schema.
  """

  angular_velocity: float = 0.1
  gravity: float = 0.05
  joint_position: float = 0.05
  joint_velocity: float = 0.25
  deck_position: float = 0.005
  deck_rotation: float = 0.02
  foot_position: float = 0.003


_DEFAULT_NOISE = BoardAwareMountNoise()


def board_aware_mount_metadata(env: ManagerBasedRlEnv | None = None) -> dict[str, Any]:
  """Return a fresh exact interface description for Python/C++ export checks."""
  if env is not None:
    if not isinstance(env.action_manager.get_term("joint_pos"), BoardAwareMountAction):
      raise ValueError("Board-aware export requires BoardAwareMountAction")
    if abs(env.step_dt - BOARD_AWARE_DT) > 1e-12:
      raise ValueError("Board-aware policy requires 50 Hz control")
  offset = 0
  components = []
  for name, size in BOARD_AWARE_OBS_COMPONENTS:
    scale = 0.25 if name == "body_angular_velocity" else 1.0
    if name == "joint_velocity":
      scale = 0.05
    components.append({"name": name, "offset": offset, "size": size, "scale": scale})
    offset += size
  return {
    "version": 1,
    "frame_size": BOARD_AWARE_FRAME_DIM,
    "history_length": BOARD_AWARE_HISTORY,
    "frame_order": "oldest_first",
    "history_reset": "repeat_first",
    "sample_period_s": BOARD_AWARE_DT,
    "frame_clip": [-100.0, 100.0],
    "components": components,
    "joint_names": list(JOINT_NAMES),
    "foot_site_names": list(BOARD_AWARE_FOOT_SITES),
    "support_order": list(BOARD_AWARE_SUPPORT_ORDER),
    "robot_frame": "root_link_body",
    "board_frame": "deck_body",
    "rotation_encoding": "first_two_columns_column_major",
    "quaternion_order": "wxyz",
    "joint_position_source": "simulator_unbiased_joint_position",
    "board_pose_source": "simulator_deck_body_pose",
    "foot_position_source": "simulator_link_kinematics",
    "support_source": "simulator_load_bearing_and_surface_geometry",
    "action_type": "direct_joint_position_home_offset",
    "action_scale": BOARD_AWARE_ACTION_SCALE,
    "action_feedback": "issued_clipped_target_before_encoder_bias_and_motor_delay",
    "reset_action_feedback": "zero_home_command",
    "hardware_qualified": False,
  }


def validate_board_aware_mount_metadata(value: object) -> None:
  """Reject missing fields, changed semantics and numeric type substitutions."""
  expected = board_aware_mount_metadata()

  def same(actual: object, wanted: object) -> bool:
    if type(actual) is not type(wanted):
      return False
    if isinstance(wanted, dict):
      assert isinstance(actual, dict)
      actual_fields = cast(dict[object, object], actual)
      wanted_fields = cast(dict[object, object], wanted)
      return actual_fields.keys() == wanted_fields.keys() and all(
        same(actual_fields[key], item) for key, item in wanted_fields.items()
      )
    if isinstance(wanted, list):
      assert isinstance(actual, list)
      return len(actual) == len(wanted) and all(
        same(a, b) for a, b in zip(actual, wanted, strict=True)
      )
    return actual == wanted

  if not same(value, expected):
    raise ValueError("Invalid board-aware mounting observation/action contract")


def board_pose_features(
  robot_position_world: torch.Tensor,
  robot_quaternion_world: torch.Tensor,
  deck_position_world: torch.Tensor,
  deck_quaternion_world: torch.Tensor,
  foot_positions_world: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Correct rigid transforms, independent of any simulator or observation state.

  Foot input is (N,4,3), ordered FR/FL/BR/BL. The returned orientation is a
  six-dimensional representation: the deck X axis followed by its Y axis,
  each expressed in the robot's full body frame, not its yaw-only frame.
  """
  deck_position = quat_apply_inverse(
    robot_quaternion_world, deck_position_world - robot_position_world
  )
  relative = quat_mul(quat_conjugate(robot_quaternion_world), deck_quaternion_world)
  axes = relative.new_tensor(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))
  rotation = quat_apply(
    relative[:, None, :].expand(-1, 2, -1), axes[None].expand(relative.shape[0], -1, -1)
  ).flatten(start_dim=1)
  feet = quat_apply_inverse(
    robot_quaternion_world[:, None, :].expand(-1, 4, -1),
    foot_positions_world - robot_position_world[:, None, :],
  ).flatten(start_dim=1)
  return deck_position, rotation, feet


def assemble_board_aware_frame(
  angular_velocity_body: torch.Tensor,
  projected_gravity_body: torch.Tensor,
  joint_position_relative_home: torch.Tensor,
  joint_velocity: torch.Tensor,
  previous_issued_action: torch.Tensor,
  deck_position_body: torch.Tensor,
  deck_rotation_columns: torch.Tensor,
  foot_positions_body: torch.Tensor,
  support_flags: torch.Tensor,
) -> torch.Tensor:
  """Pure frame assembly; dimensions/scales are the version-1 export contract."""
  values = (
    angular_velocity_body * 0.25,
    projected_gravity_body,
    joint_position_relative_home,
    joint_velocity * 0.05,
    previous_issued_action,
    deck_position_body,
    deck_rotation_columns,
    foot_positions_body,
    support_flags.to(dtype=angular_velocity_body.dtype),
  )
  for value, (_, size) in zip(values, BOARD_AWARE_OBS_COMPONENTS, strict=True):
    if value.ndim != 2 or value.shape != (angular_velocity_body.shape[0], size):
      raise ValueError(f"Invalid board-aware feature shape {tuple(value.shape)}")
  frame = torch.cat(values, dim=-1)
  # Preserve every nonfinite input for the observation/inference fault gate;
  # a positive infinity must not become an apparently valid +100 measurement.
  return torch.where(torch.isfinite(frame), frame.clip(-100.0, 100.0), frame)


class BoardAwareMountAction(JointPositionAction):
  """Direct HOME-relative commands with observable clipped-command feedback.

  The inherited native actuator still supplies its existing motor delay. The
  feedback describes the issued target before simulated encoder-bias compensation
  and delay; it does not expose the realized delayed actuator command.
  """

  def __init__(self, cfg: BoardAwareMountActionCfg, env: ManagerBasedRlEnv):
    if not cfg.use_default_offset:
      raise ValueError("Board-aware mounting requires the canonical HOME offset")
    super().__init__(cfg, env)
    if tuple(self.target_names) != JOINT_NAMES:
      raise ValueError("Board-aware mounting requires canonical joint order")
    if not torch.all(torch.as_tensor(self.scale) == BOARD_AWARE_ACTION_SCALE):
      raise ValueError("Board-aware mounting requires HOME/0.75 action coordinates")
    if abs(env.step_dt - BOARD_AWARE_DT) > 1e-12:
      raise ValueError("Board-aware mounting requires 50 Hz control")
    if cfg.clip is not None:
      raise ValueError("Board-aware mounting applies physical target bounds itself")
    home = self._entity.data.default_joint_pos[:, self._target_ids]
    if not torch.equal(home, home.new_tensor(DEFAULT_POSE).expand_as(home)):
      raise ValueError("Board-aware mounting requires the canonical HOME defaults")
    self.total_action = torch.zeros_like(self._raw_actions)
    self.previous_total_action = torch.zeros_like(self._raw_actions)

  def process_actions(self, actions: torch.Tensor) -> None:
    self.previous_total_action.copy_(self.total_action)
    super().process_actions(actions)
    limits = self._entity.data.joint_pos_limits[:, self._target_ids]
    self._processed_actions.clamp_(min=limits[..., 0], max=limits[..., 1])
    home = self._entity.data.default_joint_pos[:, self._target_ids]
    self.total_action.copy_((self._processed_actions - home) / BOARD_AWARE_ACTION_SCALE)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    ids = slice(None) if env_ids is None else env_ids
    home = self._entity.data.default_joint_pos[:, self._target_ids]
    self._processed_actions[ids] = home[ids]
    self.total_action[ids] = 0.0
    self.previous_total_action[ids] = 0.0


@dataclass(kw_only=True)
class BoardAwareMountActionCfg(JointPositionActionCfg):
  def build(self, env: ManagerBasedRlEnv) -> BoardAwareMountAction:
    return BoardAwareMountAction(self, env)


def mount_board_aware_action_rate_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
  action = env.action_manager.get_term("joint_pos")
  if not isinstance(action, BoardAwareMountAction):
    raise ValueError("Board-aware action-rate reward requires BoardAwareMountAction")
  return (action.total_action - action.previous_total_action).square().sum(dim=-1)


def mount_board_aware_actor_obs(
  env: ManagerBasedRlEnv,
  add_noise: bool = True,
  noise: BoardAwareMountNoise = _DEFAULT_NOISE,
  imu_latency_distribution: Sequence[float] | None = None,
  board_aware_mount: bool = True,
) -> torch.Tensor:
  """Build one frame; ObservationManager owns history and reset backfilling.

  Call only once per policy observation when IMU latency is enabled. A critic or
  exporter should use the cached actor observation rather than calling again.
  """
  if not board_aware_mount:
    raise ValueError("The board-aware actor cannot silently use another interface")
  action = env.action_manager.get_term("joint_pos")
  if not isinstance(action, BoardAwareMountAction):
    raise ValueError("Board-aware actor requires BoardAwareMountAction")
  robot, board = env.scene["robot"], env.scene["board"]
  joint_ids, _ = robot.find_joints(JOINT_NAMES, preserve_order=True)
  site_ids, _ = robot.find_sites(BOARD_AWARE_FOOT_SITES, preserve_order=True)
  deck_ids, _ = board.find_bodies("deck")
  deck_quat = board.data.body_link_quat_w[:, deck_ids[0]]
  if add_noise and noise.deck_rotation:
    perturb = _uniform((env.num_envs, 3), noise.deck_rotation, env.device)
    deck_quat = quat_mul(
      deck_quat, quat_from_euler_xyz(perturb[:, 0], perturb[:, 1], perturb[:, 2])
    )
  position, rotation, feet = board_pose_features(
    robot.data.root_link_pos_w,
    robot.data.root_link_quat_w,
    board.data.body_link_pos_w[:, deck_ids[0]],
    deck_quat,
    robot.data.site_pos_w[:, site_ids],
  )
  angular = robot.data.root_link_ang_vel_b
  gravity = robot.data.projected_gravity_b
  joint_position = (
    robot.data.joint_pos[:, joint_ids] - robot.data.default_joint_pos[:, joint_ids]
  )
  joint_velocity = robot.data.joint_vel[:, joint_ids]
  if add_noise:
    angular = angular + _uniform(angular.shape, noise.angular_velocity, env.device)
    gravity = gravity + _uniform(gravity.shape, noise.gravity, env.device)
    gravity = gravity / gravity.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    joint_position = joint_position + _uniform(
      joint_position.shape, noise.joint_position, env.device
    )
    joint_velocity = joint_velocity + _uniform(
      joint_velocity.shape, noise.joint_velocity, env.device
    )
    position = position + _uniform(position.shape, noise.deck_position, env.device)
    feet = feet + _uniform(feet.shape, noise.foot_position, env.device)
  if imu_latency_distribution is not None and len(imu_latency_distribution) > 1:
    imu = get_imu_latency_buffer(env, imu_latency_distribution).step(
      torch.cat((angular, gravity), dim=-1)
    )
    angular, gravity = imu[:, :3], imu[:, 3:]
  metrics = mount_metrics(env)
  supports = torch.cat((metrics["deck_contacts"], metrics["ground_contacts"]), dim=-1)
  return assemble_board_aware_frame(
    angular,
    gravity,
    joint_position,
    joint_velocity,
    action.total_action,
    position,
    rotation,
    feet,
    supports,
  )
