"""Explicit starting-state stages for board-aware split-stance mounting.

The fixed stages constrain the skateboard's root at model construction. Resets
place that fixed articulated model once; policy steps never teleport the board.
The seed poses are initialization hypotheses, not recorded executed motions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import mujoco
import torch

from mjlab.asset_zoo.robots.mini_cruiser.skateboard_constants import (
  SkateboardParams,
  get_skateboard_cfg,
  get_skateboard_spec,
)
from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import (
  DEFAULT_POSE,
  HOME_KEYFRAME,
  JOINT_NAMES,
  SKATE_SPLIT_BOARD_OFFSET,
  SKATE_SPLIT_KEYFRAME,
  SKATE_SPLIT_POSE,
)
from mjlab.envs.mdp.events import resolve_env_ids
from mjlab.tasks.pupper_skate.board_reset_profile import (
  validate_reset_profile as _validate_reset_profile,
)
from mjlab.tasks.pupper_skate.mdp.mount import mount_metrics
from mjlab.tasks.pupper_skate.pupper_skate_mount_env_cfg import (
  MOUNT_GROUND_BOARD_OFFSET,
  MOUNT_ONE_FOOT_BOARD_OFFSET,
  MOUNT_ONE_FOOT_POSE,
)
from mjlab.utils.lab_api.math import (
  quat_apply,
  quat_from_euler_xyz,
  quat_mul,
  sample_uniform,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg

BoardMountStageName = Literal[
  "settle_fixed", "one_foot_fixed", "floor_fixed", "floor_free"
]


@dataclass(frozen=True)
class BoardMountStage:
  name: BoardMountStageName
  reset_stage: int
  fixed_board: bool
  full_floor_start: bool


BOARD_MOUNT_STAGES: tuple[BoardMountStage, ...] = (
  BoardMountStage("settle_fixed", 0, True, False),
  BoardMountStage("one_foot_fixed", 1, True, False),
  BoardMountStage("floor_fixed", 2, True, True),
  BoardMountStage("floor_free", 2, False, True),
)


def get_board_mount_stage(name: str) -> BoardMountStage:
  for stage in BOARD_MOUNT_STAGES:
    if stage.name == name:
      return stage
  raise ValueError(f"Unknown board mounting stage: {name!r}")


def get_fixed_mount_board_spec() -> mujoco.MjSpec:
  """Remove six root DOFs while retaining the actual passive articulation.

  Mark the existing root as movable-on-reset mocap; its children retain their
  passive joints. This avoids adding a massless wrapper body to the inherited
  inertial randomization. Wheel spins, truck yaw, deck roll, body frames and
  their physical parameters are retained.
  """
  spec = get_skateboard_spec()
  spec.delete(spec.joint("board_free"))
  spec.body("board").mocap = True
  return spec


def board_mount_seed(
  reset_stage: int,
) -> tuple[
  tuple[float, float, float],
  tuple[float, float, float, float],
  tuple[float, ...],
  tuple[float, float],
]:
  """Return the named legacy kinematic seed without changing HOME coordinates."""
  if reset_stage == 0:
    return (
      (*SKATE_SPLIT_KEYFRAME.pos[:2], SKATE_SPLIT_KEYFRAME.pos[2] + 0.014),
      SKATE_SPLIT_KEYFRAME.rot,
      SKATE_SPLIT_POSE,
      SKATE_SPLIT_BOARD_OFFSET,
    )
  if reset_stage == 1:
    return (
      (0.0, 0.0, 0.163),
      (math.cos(0.03), math.sin(0.03), 0.0, 0.0),
      MOUNT_ONE_FOOT_POSE,
      MOUNT_ONE_FOOT_BOARD_OFFSET,
    )
  if reset_stage == 2:
    return (
      HOME_KEYFRAME.pos,
      HOME_KEYFRAME.rot,
      DEFAULT_POSE,
      MOUNT_GROUND_BOARD_OFFSET,
    )
  raise ValueError(f"Reset stage must be 0, 1 or 2, got {reset_stage}")


def board_mount_start_distribution(
  curriculum_stage: str,
  easier_start_fraction: float = 0.0,
  xy_noise: float | None = None,
  yaw_noise: float = 0.02,
  relative_yaw_noise: float | None = None,
  reset_profile: dict | None = None,
) -> dict[str, Any]:
  """Resolve the exact reset mixture as JSON-compatible audit metadata."""
  stage = get_board_mount_stage(curriculum_stage)
  if not math.isfinite(easier_start_fraction) or not 0 <= easier_start_fraction <= 1:
    raise ValueError("easier_start_fraction must be finite and in [0, 1]")
  for value in (xy_noise, yaw_noise, relative_yaw_noise):
    if value is not None and (not math.isfinite(value) or value < 0):
      raise ValueError("Reset noise widths must be finite and nonnegative")
  profile = _validate_reset_profile(reset_profile)
  if profile is not None and (
    stage.name != "floor_free" or stage.fixed_board or easier_start_fraction != 0.0
  ):
    raise ValueError(
      "Explicit reset profile requires floor_free and easier_start_fraction=0"
    )
  if profile is not None and (
    xy_noise is not None or yaw_noise != 0.02 or relative_yaw_noise is not None
  ):
    raise ValueError("Explicit reset profile retains the original stage perturbations")
  components = []
  for reset_stage in range(stage.reset_stage + 1):
    pos, quat, joints, board_offset = board_mount_seed(reset_stage)
    components.append(
      {
        "reset_stage": reset_stage,
        "probability": (
          profile["probabilities"][reset_stage]
          if profile is not None
          else 1.0
          if stage.reset_stage == 0
          else 1.0 - easier_start_fraction
          if reset_stage == stage.reset_stage
          else easier_start_fraction / stage.reset_stage
        ),
        "robot_pos": list(pos),
        "robot_quat": list(quat),
        "joint_pos": list(joints),
        "board_offset": list(board_offset),
        "xy_noise": (0.01 if reset_stage == 2 else 0.003)
        if xy_noise is None
        else xy_noise,
        "yaw_noise": yaw_noise,
        "relative_yaw_noise": (0.05 if reset_stage == 2 else 0.02)
        if relative_yaw_noise is None
        else relative_yaw_noise,
      }
    )
  distribution = {
    **components[-1],
    "curriculum_stage": stage.name,
    "fixed_board": stage.fixed_board,
    "full_floor_start": (
      stage.full_floor_start and easier_start_fraction == 0.0 and profile is None
    ),
    "easier_start_fraction": easier_start_fraction,
    "components": components,
  }
  if profile is not None:
    distribution["reset_profile"] = profile
  return distribution


def _reset_seed(
  env: ManagerBasedRlEnv,
  ids: torch.Tensor,
  reset_stage: int,
  xy_noise: float,
  yaw_noise: float,
  relative_yaw_noise: float,
) -> None:
  if ids.numel() == 0:
    return
  robot_pos, robot_quat, joint_pos, board_offset = board_mount_seed(reset_stage)
  robot, board = env.scene["robot"], env.scene["board"]
  count = len(ids)
  zeros = torch.zeros(count, device=env.device)
  common_yaw = sample_uniform(-yaw_noise, yaw_noise, (count,), env.device)
  common_quat = quat_from_euler_xyz(zeros, zeros, common_yaw)
  root_pos = torch.tensor(robot_pos, device=env.device).expand(count, -1).clone()
  root_pos[:, :2] += sample_uniform(-xy_noise, xy_noise, (count, 2), env.device)
  root_pos = env.scene.env_origins[ids] + quat_apply(common_quat, root_pos)
  relative_yaw = sample_uniform(
    -relative_yaw_noise, relative_yaw_noise, (count,), env.device
  )
  root_quat = quat_mul(
    quat_mul(common_quat, quat_from_euler_xyz(zeros, zeros, relative_yaw)),
    torch.tensor(robot_quat, device=env.device).expand(count, -1),
  )
  velocity = torch.zeros(count, 6, device=env.device)
  robot.write_root_link_pose_to_sim(torch.cat((root_pos, root_quat), dim=1), ids)
  robot.write_root_link_velocity_to_sim(velocity, ids)
  joint_ids, _ = robot.find_joints(JOINT_NAMES, preserve_order=True)
  positions = torch.tensor(joint_pos, device=env.device).expand(count, -1)
  robot.write_joint_state_to_sim(
    positions,
    torch.zeros_like(positions),
    joint_ids=torch.tensor(joint_ids, device=env.device),
    env_ids=ids,
  )
  board_pos = env.scene.env_origins[ids] + quat_apply(
    common_quat,
    torch.tensor(
      (*board_offset, SkateboardParams().wheel_radius), device=env.device
    ).expand(count, -1),
  )
  board_pose = torch.cat((board_pos, common_quat), dim=1)
  if board.is_fixed_base:
    if not board.is_mocap:
      raise ValueError("Fixed mounting board requires a mocap root")
    board.write_mocap_pose_to_sim(board_pose, ids)
  else:
    board.write_root_link_pose_to_sim(board_pose, ids)
    board.write_root_link_velocity_to_sim(velocity, ids)
  joint_zeros = torch.zeros_like(board.data.joint_pos[ids])
  board.write_joint_state_to_sim(joint_zeros, joint_zeros, env_ids=ids)


def reset_board_mount_layout(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  curriculum_stage: str,
  easier_start_fraction: float = 0.0,
  xy_noise: float | None = None,
  yaw_noise: float = 0.02,
  relative_yaw_noise: float | None = None,
  reset_profile: dict | None = None,
) -> None:
  """Reset the selected stage, optionally retaining earlier starting poses.

  Easier starts are sampled uniformly among earlier pose stages. They inherit
  the current stage's fixed/free model; this function never changes physics.
  Final floor evaluation must use floor_free with easier_start_fraction=0.
  An explicit versioned profile selects a separately named training mixture;
  it cannot be combined with easier_start_fraction and never changes the model.
  """
  stage = get_board_mount_stage(curriculum_stage)
  distribution = board_mount_start_distribution(
    curriculum_stage,
    easier_start_fraction,
    xy_noise,
    yaw_noise,
    relative_yaw_noise,
    reset_profile=reset_profile,
  )
  if env.scene["board"].is_fixed_base != stage.fixed_board:
    raise ValueError("Curriculum stage and board root constraint disagree")
  ids = resolve_env_ids(env, env_ids)
  chosen = torch.full((len(ids),), stage.reset_stage, device=env.device)
  profile = distribution.get("reset_profile")
  if profile is not None:
    draws = torch.rand(len(ids), device=env.device)
    # Sum in Python, then cast once. A float32 tensor cumsum would move the
    # existing near-goal second boundary from float32(0.9) to the next float.
    probabilities = profile["probabilities"]
    boundaries = tuple(sum(probabilities[:i]) for i in range(1, len(probabilities)))
    chosen = torch.bucketize(draws, draws.new_tensor(boundaries), right=True)
    if not hasattr(env, "_board_mount_reset_stage"):
      env._board_mount_reset_stage = torch.full(  # type: ignore[attr-defined]
        (env.num_envs,), -1, dtype=torch.int64, device=env.device
      )
      env._board_mount_reset_counts = torch.zeros(  # type: ignore[attr-defined]
        3, dtype=torch.int64, device=env.device
      )
  elif stage.reset_stage and easier_start_fraction:
    # Preserve the historical branch, including both draws and their ordering.
    easier = torch.rand(len(ids), device=env.device) < easier_start_fraction
    samples = torch.randint(stage.reset_stage, (len(ids),), device=env.device)
    chosen = torch.where(easier, samples, chosen)
  for reset_stage in range(stage.reset_stage + 1):
    selected = ids[chosen == reset_stage]
    component = distribution["components"][reset_stage]
    _reset_seed(
      env,
      selected,
      reset_stage,
      component["xy_noise"],
      component["yaw_noise"],
      component["relative_yaw_noise"],
    )
    if profile is not None:
      # Record only completed reset writes. Counts accumulate across ordinary
      # episode resets; no extra random draw or state update is involved.
      env._board_mount_reset_stage[selected] = reset_stage  # type: ignore[attr-defined]
      env._board_mount_reset_counts[reset_stage] += selected.numel()  # type: ignore[attr-defined]


def validate_reset_profile_configuration(
  cfg: ManagerBasedRlEnvCfg, profile: object
) -> None:
  """Bind profile metadata to the live reset event without constructing a model."""
  value = _validate_reset_profile(profile)
  event = cfg.events.get("reset_mount")
  installed = None if event is None else event.params.get("reset_profile")
  if value is None:
    if installed is not None:
      raise ValueError("Installed reset profile requires explicit matching metadata")
    return
  if (
    event is None
    or event.func is not reset_board_mount_layout
    or event.mode != "reset"
    or _validate_reset_profile(installed) != value
    or event.params.get("curriculum_stage") != "floor_free"
    or event.params.get("easier_start_fraction", 0.0) != 0.0
    or event.params.get("xy_noise") is not None
    or event.params.get("yaw_noise", 0.02) != 0.02
    or event.params.get("relative_yaw_noise") is not None
  ):
    raise ValueError("Reset profile metadata does not match the live reset event")
  board = cfg.scene.entities.get("board")
  # The registered free-board factory is a closure created by get_skateboard_cfg;
  # compare its code rather than invoking it (which would construct a model).
  free_factory = get_skateboard_cfg().spec_fn
  factory = None if board is None else board.spec_fn
  if (
    getattr(factory, "__code__", None) is not free_factory.__code__
    or getattr(factory, "__globals__", None) is not free_factory.__globals__
    or tuple(
      cell.cell_contents for cell in (getattr(factory, "__closure__", None) or ())
    )
    != tuple(cell.cell_contents for cell in (free_factory.__closure__ or ()))
  ):
    raise ValueError(
      "Explicit reset profile requires the registered free-board factory"
    )


def board_mount_alignment(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Bounded alignment guidance before the four-contact success gate opens."""
  metrics = mount_metrics(env)
  error = (
    metrics["offset_error"] / torch.tensor((0.04, 0.025), device=env.device)
  ).square().sum(dim=1) + (metrics["yaw_error"] / 0.08).square()
  upright = (-env.scene["robot"].data.projected_gravity_b[:, 2]).clamp(0.0, 1.0)
  return upright * torch.exp(-error)


def board_mount_joint_margin(
  env: ManagerBasedRlEnv, margin_rad: float = 0.02
) -> torch.Tensor:
  """Squared normalized intrusion into an interior hard-limit margin.

  This is anticipatory training guidance, not a replacement for measured-q
  hard-limit failure or the independent audit's unchanged physical tolerance.
  """
  if not math.isfinite(margin_rad) or margin_rad <= 0:
    raise ValueError("Joint margin must be finite and positive")
  robot = env.scene["robot"]
  position, limits = robot.data.joint_pos, robot.data.joint_pos_limits
  clearance = torch.minimum(position - limits[..., 0], limits[..., 1] - position)
  return ((margin_rad - clearance).clamp_min(0.0) / margin_rad).square().sum(dim=1)
