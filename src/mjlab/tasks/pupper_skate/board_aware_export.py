"""Contract-4 export for direct board-aware mounting, with native history order.

Unlike the legacy controller interface, both native and JSON inputs contain four
67-value frames oldest first. Normalization is folded without column reversal.
These simulator board/contact features do not qualify an onboard estimator.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from rsl_rl.modules import EmpiricalNormalization
from torch import nn

from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import DEFAULT_POSE, JOINT_NAMES
from mjlab.tasks.pupper.export import _normalizer_mean_std, command_clip_from_env
from mjlab.tasks.pupper_skate.mdp.mount_board_aware import (
  BOARD_AWARE_ACTION_SCALE,
  BOARD_AWARE_FRAME_DIM,
  BOARD_AWARE_HISTORY,
  BoardAwareMountAction,
  board_aware_mount_metadata,
  mount_board_aware_actor_obs,
  validate_board_aware_mount_metadata,
)
from mjlab.tasks.pupper_skate.mdp.mount_curriculum import get_board_mount_stage

BOARD_AWARE_CONTRACT_VERSION = 4
_INPUT_DIM = BOARD_AWARE_FRAME_DIM * BOARD_AWARE_HISTORY
_ZERO_COMMANDS = {axis: (0.0, 0.0) for axis in ("vx", "vy", "wz")}


def board_aware_export_metadata(env: Any) -> dict[str, Any] | None:
  """Recognize this family only when its live action and observations agree."""
  observation = env.observation_manager.get_term_cfg("actor", "policy")
  manager = env.action_manager
  action = (
    manager.get_term("joint_pos") if "joint_pos" in manager.active_terms else None
  )
  marked = observation.params.get("board_aware_mount") is True
  provider = observation.func is mount_board_aware_actor_obs
  direct = isinstance(action, BoardAwareMountAction)
  if not (marked or provider or direct):
    return None
  if not (marked and provider and direct):
    raise ValueError("Board-aware action, observation provider and marker must match")
  if manager.active_terms != ["joint_pos"]:
    raise ValueError("Board-aware export requires one joint-position action")
  assert isinstance(action, BoardAwareMountAction)
  allowed = {"board_aware_mount", "add_noise", "noise", "imu_latency_distribution"}
  if set(observation.params) - allowed:
    raise ValueError("Board-aware observation has legacy or unsupported parameters")
  if (
    observation.history_length != BOARD_AWARE_HISTORY
    or not observation.flatten_history_dim
    or env.observation_manager.active_terms["actor"] != ["policy"]
    or not env.observation_manager.group_obs_concatenate["actor"]
    or tuple(env.observation_manager.group_obs_dim["actor"]) != (_INPUT_DIM,)
  ):
    raise ValueError("Board-aware observation must be one flattened 67 x 4 history")
  if observation.scale is not None or observation.clip is not None:
    raise ValueError("Board-aware frame scaling and clipping belong to its provider")
  robot = env.scene["robot"]
  if (
    tuple(robot.joint_names) != JOINT_NAMES
    or tuple(action.target_names) != JOINT_NAMES
    or not torch.equal(action.target_ids.cpu(), torch.arange(12))
    or action.cfg.entity_name != "robot"
    or action.cfg.clip is not None
  ):
    raise ValueError(
      "Board-aware action requires canonical robot joints and target clamp"
    )
  home = robot.data.default_joint_pos.detach().cpu().numpy()
  offset = torch.as_tensor(action.offset).detach().cpu().numpy()
  scale = torch.as_tensor(action.scale).detach().cpu().numpy()
  if (
    home.ndim != 2
    or home.shape != (env.num_envs, 12)
    or not np.isfinite(home).all()
    or not np.allclose(home, DEFAULT_POSE, rtol=0, atol=1e-7)
    or offset.shape != home.shape
    or not np.isfinite(offset).all()
    or not np.allclose(offset, home, rtol=0, atol=1e-7)
  ):
    raise ValueError("Board-aware action requires live HOME defaults and offset")
  if (
    scale.shape not in ((), (12,), home.shape)
    or not np.isfinite(scale).all()
    or not np.all(scale == BOARD_AWARE_ACTION_SCALE)
  ):
    raise ValueError("Board-aware action scale must remain 0.75")
  metadata = board_aware_mount_metadata(env)
  validate_board_aware_mount_metadata(metadata)
  return metadata


def _dense_layers(actor: nn.Module) -> list[dict[str, Any]]:
  """Fold an actual dense ELU actor without reordering its native inputs."""
  mlp = getattr(actor, "mlp", None)
  normalizer = getattr(actor, "obs_normalizer", None)
  if not isinstance(mlp, nn.Sequential):
    raise ValueError("Board-aware export requires a sequential dense ELU actor")
  if not isinstance(normalizer, (nn.Identity, EmpiricalNormalization)):
    raise ValueError("Board-aware export requires empirical or identity normalization")
  modules = list(mlp)
  if not modules or len(modules) % 2 != 1:
    raise ValueError("Board-aware actor requires linear outputs and ELU hidden layers")
  linears: list[nn.Linear] = []
  for index, module in enumerate(modules):
    if index % 2:
      if not isinstance(module, nn.ELU) or module.alpha != 1.0:
        raise ValueError("Board-aware hidden activations must be ELU with alpha 1")
    elif isinstance(module, nn.Linear) and module.bias is not None:
      linears.append(module)
    else:
      raise ValueError("Board-aware actor requires biased dense layers")
  if linears[0].in_features != _INPUT_DIM or linears[-1].out_features != 12:
    raise ValueError("Board-aware actor must map 268 inputs to 12 outputs")
  mean, denominator = _normalizer_mean_std(normalizer, _INPUT_DIM)
  if (
    mean.shape != (_INPUT_DIM,)
    or denominator.shape != (_INPUT_DIM,)
    or not np.isfinite(mean).all()
    or not np.isfinite(denominator).all()
    or np.any(denominator <= 0)
  ):
    raise ValueError("Board-aware observation normalization is invalid")
  layers = []
  previous_width = _INPUT_DIM
  for index, linear in enumerate(linears):
    if linear.in_features != previous_width:
      raise ValueError("Board-aware dense layer dimensions do not connect")
    assert linear.bias is not None
    weight = linear.weight.detach().cpu().numpy().astype(np.float64)
    bias = linear.bias.detach().cpu().numpy().astype(np.float64)
    if not np.isfinite(weight).all() or not np.isfinite(bias).all():
      raise ValueError("Board-aware actor weights must be finite")
    if index == 0:
      bias = bias - weight @ (mean / denominator)
      weight = weight / denominator[None, :]
    if not np.isfinite(weight).all() or not np.isfinite(bias).all():
      raise ValueError("Board-aware folded actor weights must be finite")
    layers.append(
      {
        "type": "dense",
        "activation": "" if index == len(linears) - 1 else "elu",
        "shape": [None, linear.out_features],
        "weights": [weight.T.tolist(), bias.tolist()],
      }
    )
    previous_width = linear.out_features
  return layers


def export_board_aware_policy_from_env(
  actor: nn.Module,
  env: Any,
  *,
  use_imu: bool = True,
  command_clip: Mapping[str, tuple[float, float]] | None = None,
) -> dict[str, Any]:
  """Export contract 4 with live gains/limits and explicit curriculum provenance."""
  metadata = board_aware_export_metadata(env)
  if metadata is None:
    raise ValueError("Environment is not a board-aware mounting task")
  if use_imu is not True:
    raise ValueError("Board-aware mounting requires IMU observations")
  for commands in (command_clip_from_env(env), command_clip):
    if commands is not None and (
      set(commands) != set(_ZERO_COMMANDS)
      or any(tuple(bounds) != (0.0, 0.0) for bounds in commands.values())
    ):
      raise ValueError("Board-aware mounting commands must remain zero")
  stage = get_board_mount_stage(
    env.cfg.events["reset_mount"].params["curriculum_stage"]
  )
  if env.scene["board"].is_fixed_base != stage.fixed_board:
    raise ValueError("Board-aware stage and live board root constraint disagree")
  robot = env.scene["robot"]
  limits = robot.data.joint_pos_limits.detach().cpu().numpy()
  if (
    limits.shape != (env.num_envs, 12, 2)
    or not np.isfinite(limits).all()
    or np.any(limits[..., 0] >= limits[..., 1])
    or not np.allclose(limits, limits[0], rtol=0, atol=1e-7)
  ):
    raise ValueError("Board-aware export requires consistent finite physical limits")
  home = robot.data.default_joint_pos[0].detach().cpu().numpy()
  if np.any(home < limits[0, :, 0]) or np.any(home > limits[0, :, 1]):
    raise ValueError("Board-aware HOME pose lies outside physical joint limits")
  actuator_ids = robot.indexing.ctrl_ids.detach().cpu().numpy()
  model = env.sim.mj_model
  kp = np.asarray(model.actuator_gainprm[actuator_ids, 0])
  kd = -np.asarray(model.actuator_biasprm[actuator_ids, 2])
  if (
    kp.shape != (12,)
    or kd.shape != (12,)
    or not np.isfinite(kp).all()
    or not np.isfinite(kd).all()
    or np.any(kp <= 0)
    or np.any(kd < 0)
    or not np.allclose(kp, kp[0])
    or not np.allclose(kd, kd[0])
  ):
    raise ValueError("Board-aware export requires finite uniform scalar kp/kd")
  return {
    "contract_version": BOARD_AWARE_CONTRACT_VERSION,
    "board_aware_mount": metadata,
    "mount_skill": {
      "schema_version": 3,
      "stage": stage.name,
      "entry": (
        "manually_aligned_floor_stand"
        if stage.full_floor_start
        else "curriculum_partial_start"
      ),
      "full_floor_start": stage.full_floor_start,
      "fixed_board": stage.fixed_board,
      "hardware_qualified": False,
      "board_center_offset_m": [-0.01, 0.23],
      "deck_top_m": 0.103,
    },
    "use_imu": True,
    "control_orientation": False,
    "observation_history": BOARD_AWARE_HISTORY,
    "single_observation_size": BOARD_AWARE_FRAME_DIM,
    "obs_spec": {
      "frame_order": metadata["frame_order"],
      "history": metadata["history_length"],
      "components": [
        {"name": component["name"], "size": component["size"]}
        for component in metadata["components"]
      ],
    },
    "action_scale": BOARD_AWARE_ACTION_SCALE,
    "kp": float(kp[0]),
    "kd": float(kd[0]),
    "default_joint_pos": home.tolist(),
    "joint_lower_limits": limits[0, :, 0].tolist(),
    "joint_upper_limits": limits[0, :, 1].tolist(),
    "in_shape": [None, _INPUT_DIM],
    "layers": _dense_layers(actor),
  }
