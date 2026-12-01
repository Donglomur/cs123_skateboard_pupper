"""Optional initialization and checkpoint fine-tuning controls for mounting.

Split-mean initialization changes a fresh actor's output layer to command the
known settling pose while keeping HOME deployment coordinates. Loading a
checkpoint replaces that initialization. Separate opt-in controls can set
Gaussian exploration or freeze actor normalization for fine-tuning; neither
changes the actor mean weights, critic, or restored optimizer state. An
explicit learning-rate override updates the optimizer rate while preserving
its accumulated moments.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from rsl_rl.env import VecEnv
from rsl_rl.models import MLPModel
from rsl_rl.modules import EmpiricalNormalization, GaussianDistribution
from torch import nn

from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import (
  JOINT_NAMES,
  SKATE_SPLIT_POSE,
)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions.actions import JointPositionAction
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.pupper.rl import PupperOnPolicyRunner


@dataclass
class MountRunnerCfg(RslRlOnPolicyRunnerCfg):
  initialize_split_mean: bool = False
  """Initialize a fresh actor to hold the split pose; default keeps the baseline."""
  action_std: float | None = None
  """Override Gaussian exploration, also after loading a fine-tuning checkpoint.

  None preserves the configured initialization or checkpoint variance. A
  positive value sets the initial standard deviation in action units; PPO
  can still learn it. Actor means and optimizer state are unchanged.
  """
  freeze_actor_normalizer: bool = False
  """Keep a cloned actor's observation statistics fixed during PPO fine-tuning.

  The critic continues updating its own statistics. Default False retains
  ordinary PPO normalization updates.
  """
  learning_rate_override: float | None = None
  """Set both PPO's scheduler rate and optimizer rates, including after resume.

  None retains existing loading behavior. Checkpoint optimizer groups contain
  their own rates, so changing algorithm.learning_rate alone cannot reliably
  configure fine-tuning, especially with a fixed schedule.
  """


def freeze_mount_actor_normalizer(actor: MLPModel) -> None:
  """Freeze actor statistics without disabling training or critic updates."""
  if not isinstance(actor.obs_normalizer, EmpiricalNormalization):
    raise ValueError("Freezing mount normalization requires EmpiricalNormalization")
  # PPO.train_mode() would undo normalizer.eval(). The supported `until=0`
  # update limit survives mode changes. A 2048-env batch would otherwise give
  # new observations 60.8% weight over the clone's 1322 demonstration frames,
  # changing the actor's mapping before its first PPO optimizer step.
  actor.obs_normalizer.until = 0


def set_mount_action_std(actor: MLPModel, std: float) -> None:
  """Set Gaussian exploration without replacing its learnable parameter."""
  if not math.isfinite(std) or std <= 0:
    raise ValueError("Mount action_std must be finite and positive")
  distribution = actor.distribution
  if not isinstance(distribution, GaussianDistribution):
    raise ValueError("Mount action_std requires a Gaussian actor")
  lower, upper = distribution.std_range
  if not lower <= std <= upper:
    raise ValueError(f"Mount action_std must be within [{lower}, {upper}]")
  with torch.no_grad():
    if distribution.std_type == "scalar":
      distribution.std_param.fill_(std)
    elif distribution.std_type == "log":
      distribution.log_std_param.fill_(math.log(std))
    else:
      raise ValueError(f"Unsupported Gaussian std_type: {distribution.std_type}")


def initialize_split_action_mean(
  actor: MLPModel,
  env: ManagerBasedRlEnv,
  clip_actions: float | None = None,
) -> torch.Tensor:
  """Set a constant action mean using the live action's order and coordinates.

  Hidden weights, normalization, exploration variance, robot defaults and
  environment resets are preserved. The returned vector is in action order.
  Domain-randomized encoder bias remains part of the environment; this sets
  nominal position commands, without privileged per-environment compensation.
  """
  if env.action_manager.active_terms != ["joint_pos"]:
    raise ValueError("Split initialization requires only the joint_pos action")
  action = env.action_manager.get_term("joint_pos")
  if not isinstance(action, JointPositionAction) or action.cfg.entity_name != "robot":
    raise ValueError("Split initialization requires robot joint-position targets")
  names = action.target_names
  if len(names) != len(JOINT_NAMES) or set(names) != set(JOINT_NAMES):
    raise ValueError("Split initialization requires all Pupper joints exactly once")
  if action.cfg.clip is not None:
    raise ValueError("Split initialization does not support clipped position targets")
  if not isinstance(actor.distribution, GaussianDistribution):
    raise ValueError("Split initialization requires an unsquashed Gaussian actor")
  final = actor.mlp[-1]
  if not isinstance(final, nn.Linear) or final.out_features != action.action_dim:
    raise ValueError("Split initialization requires a final linear action layer")
  if final.bias is None:
    raise ValueError("Split initialization requires an output bias")

  pose = dict(zip(JOINT_NAMES, SKATE_SPLIT_POSE, strict=True))
  target = torch.tensor(
    [pose[name] for name in names], device=final.weight.device, dtype=final.weight.dtype
  )
  shape = (env.num_envs, action.action_dim)
  scale = torch.as_tensor(action.scale, device=target.device, dtype=target.dtype)
  offset = torch.as_tensor(action.offset, device=target.device, dtype=target.dtype)
  scale, offset = scale.expand(shape), offset.expand(shape)
  if not torch.isfinite(scale).all() or not torch.isfinite(offset).all():
    raise ValueError("Split initialization requires finite action coordinates")
  if (scale == 0).any():
    raise ValueError("Split initialization requires nonzero action scales")
  means = (target - offset) / scale
  mean = means[0]
  if not torch.allclose(means, mean.expand_as(means)):
    raise ValueError("Split initialization requires the same coordinates in every env")
  if clip_actions is not None and (mean.abs() > clip_actions).any():
    raise ValueError("Action clipping would prevent the initial split target")
  with torch.no_grad():
    final.weight.zero_()
    final.bias.copy_(mean)
  return mean.detach().clone()


class MountOnPolicyRunner(PupperOnPolicyRunner):
  """Mount runner with explicit initialization and fine-tuning overrides."""

  def __init__(
    self,
    env: VecEnv,
    train_cfg: dict,
    log_dir: str | None = None,
    device: str = "cpu",
  ) -> None:
    initialize = train_cfg.get("initialize_split_mean", False)
    self._mount_action_std = train_cfg.get("action_std")
    self._freeze_actor_normalizer = train_cfg.get("freeze_actor_normalizer", False)
    self._mount_learning_rate = train_cfg.get("learning_rate_override")
    if self._mount_action_std is not None and (
      not math.isfinite(self._mount_action_std) or self._mount_action_std <= 0
    ):
      raise ValueError("Mount action_std must be finite and positive")
    if self._mount_learning_rate is not None and (
      not math.isfinite(self._mount_learning_rate) or self._mount_learning_rate <= 0
    ):
      raise ValueError("Mount learning_rate_override must be finite and positive")
    super().__init__(env, train_cfg, log_dir, device)
    if initialize:
      initialize_split_action_mean(
        self.alg.get_policy(), self.env.unwrapped, train_cfg.get("clip_actions")
      )
    self._apply_mount_overrides()

  def _apply_mount_overrides(self) -> None:
    actor = self.alg.get_policy()
    if self._mount_action_std is not None:
      set_mount_action_std(actor, self._mount_action_std)
    if self._freeze_actor_normalizer:
      freeze_mount_actor_normalizer(actor)
    if self._mount_learning_rate is not None:
      self.alg.learning_rate = self._mount_learning_rate
      for group in self.alg.optimizer.param_groups:
        group["lr"] = self._mount_learning_rate

  def load(
    self,
    path: str,
    load_cfg: dict | None = None,
    strict: bool = True,
    map_location: str | None = None,
  ) -> dict:
    infos = super().load(path, load_cfg, strict, map_location)
    # Deliberate overrides survive saved variance and optimizer learning rates;
    # the normalizer's `until` attribute is not serialized in state_dict.
    # Do not replace parameters or clear the restored optimizer.
    self._apply_mount_overrides()
    return infos
