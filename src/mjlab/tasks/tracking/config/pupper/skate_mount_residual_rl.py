"""PPO setup for the mount's playback-plus-corrections task.

The actor of ``Mjlab-Tracking-SkateMount-Residual-Caster1-Pupper-v3`` starts
as exact playback: ``init_playback_actor`` writes an identity path for the
reference joint angles through the first PLAYBACK_UNITS units of every hidden
layer (kept in ELU's linear half by a gain and an offset), and zeroes the
output weights of every other unit. So at iteration 0 the joint targets are the
reference's, the other units carry ordinary random features of the whole
observation, and learning grows corrections from zero on top. It is still a
plain MLP, so ``export_trick`` and the robot's trick loader take it as is.

``SkateMountResidualRunner`` applies that init on a fresh run (a resume loads
over it) and guards it: the actor is frozen for CRITIC_WARMUP_ITERS iterations
while the critic learns the values, and the adaptive learning rate is capped at
MAX_LEARNING_RATE afterwards. Exploration is small and bounded (INIT_STD,
STD_RANGE), with no entropy bonus.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import (
  DEFAULT_POSE,
  PUPPER_ACTION_SCALE,
)
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.tasks.tracking.config.pupper.rl_cfg import pupper_tracking_ppo_runner_cfg
from mjlab.tasks.tracking.config.pupper.runner import PupperTrickRunner

# The reference joint angles are the first 12 entries of the trick observation.
PLAYBACK_UNITS = 12
# Hidden value of the identity path: gain * angle + offset, positive (ELU's
# linear half) for any angle above -offset / gain = -4 rad.
PLAYBACK_GAIN = 0.25
PLAYBACK_OFFSET = 1.0
# Exploration noise on the action (joint target noise is 0.75 of it, in rad).
INIT_STD = 0.03
STD_RANGE = (0.01, 0.06)
CRITIC_WARMUP_ITERS = 40
LEARNING_RATE = 1.0e-4
MAX_LEARNING_RATE = 3.0e-4


def init_playback_actor(
  mlp: nn.Module,
  default_pose: Sequence[float] = DEFAULT_POSE,
  action_scale: float = PUPPER_ACTION_SCALE,
) -> None:
  """Make ``mlp`` output the playback action, with zeroed correction weights.

  ``mlp`` is the actor's ``nn.Sequential`` of Linear and ELU layers whose
  input starts with the reference joint angles. After this, for any input,
  ``default_pose + action_scale * mlp(x) == x[:PLAYBACK_UNITS]``.
  """
  layers = [m for m in mlp.modules() if isinstance(m, nn.Linear)]
  first, hidden, last = layers[0], layers[1:-1], layers[-1]
  n = PLAYBACK_UNITS
  assert all(layer.out_features > n for layer in layers[:-1]), "hidden layer too small"
  assert last.out_features == n == len(default_pose)
  eye = torch.eye(n, dtype=first.weight.dtype, device=first.weight.device)
  default = torch.tensor(default_pose, dtype=eye.dtype, device=eye.device)
  with torch.no_grad():
    first.weight[:n] = 0.0
    first.weight[:n, :n] = PLAYBACK_GAIN * eye
    first.bias[:n] = PLAYBACK_OFFSET
    for layer in hidden:
      layer.weight[:n] = 0.0
      layer.weight[:n, :n] = eye
      layer.bias[:n] = 0.0
    last.weight.zero_()
    last.weight[:, :n] = eye / (PLAYBACK_GAIN * action_scale)
    last.bias.copy_((-PLAYBACK_OFFSET / PLAYBACK_GAIN - default) / action_scale)


def pupper_skate_mount_residual_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """The course trick's PPO, made conservative around the playback init.

  The actor's architecture is the course trick's; its observations are not
  normalised (a running normaliser would move the identity path). Small
  bounded noise, no entropy bonus, a low capped learning rate, a tight clip,
  and a longer horizon (gamma 0.995: the mount pays at 13 s for what the feet
  do from 4 s).
  """
  cfg = pupper_tracking_ppo_runner_cfg()
  cfg.actor = RslRlModelCfg(
    hidden_dims=(256, 128, 128),
    activation="elu",
    obs_normalization=False,
    distribution_cfg={
      "class_name": "GaussianDistribution",
      "init_std": INIT_STD,
      "std_range": STD_RANGE,
      "std_type": "scalar",
    },
  )
  cfg.algorithm = RslRlPpoAlgorithmCfg(
    value_loss_coef=1.0,
    use_clipped_value_loss=True,
    clip_param=0.1,
    entropy_coef=0.0,
    num_learning_epochs=5,
    num_mini_batches=4,
    learning_rate=LEARNING_RATE,
    schedule="adaptive",
    gamma=0.995,
    lam=0.95,
    desired_kl=0.01,
    max_grad_norm=0.5,
  )
  cfg.experiment_name = "pupper_skate_mount_residual"
  cfg.save_interval = 100
  cfg.max_iterations = 3_000
  return cfg


class SkateMountResidualRunner(PupperTrickRunner):
  """Trick runner that starts the actor as playback and guards that start."""

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    init_playback_actor(self.alg.get_policy().mlp)
    self._ppo_update = self.alg.update
    self.alg.update = self._guarded_update  # type: ignore[method-assign]

  def _guarded_update(self) -> dict[str, float]:
    actor = self.alg.get_policy()
    warmup = self.current_learning_iteration < CRITIC_WARMUP_ITERS
    if warmup:
      trainable = [p for p in actor.parameters() if p.requires_grad]
      for p in trainable:
        p.requires_grad_(False)
      try:
        out = self._ppo_update()
      finally:
        for p in trainable:
          p.requires_grad_(True)
    else:
      out = self._ppo_update()
    lr = min(self.alg.learning_rate, LEARNING_RATE if warmup else MAX_LEARNING_RATE)
    self.alg.learning_rate = lr
    for group in self.alg.optimizer.param_groups:
      group["lr"] = lr
    return out
