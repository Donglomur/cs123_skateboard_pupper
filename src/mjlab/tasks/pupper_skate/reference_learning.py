"""Opt-in value warmup around the frozen, zero-residual mounting reference.

This is critic fitting on real reference-controlled transitions, not actor PPO
or evidence of learned mounting. It changes neither rewards nor return rules.
The caller owns experiment budgets, checkpoint callbacks, and phase provenance.
"""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from rsl_rl.modules import EmpiricalNormalization, GaussianDistribution
from tensordict import TensorDict
from torch import nn

from mjlab.tasks.pupper_skate.mdp.mount_reference import MountReferenceAction

if TYPE_CHECKING:
  from rsl_rl.runners import OnPolicyRunner


class ReferenceWarmupError(RuntimeError):
  """A failed warmup with accounting; reload a valid checkpoint before retrying."""

  def __init__(self, message: str, report: dict[str, Any]) -> None:
    super().__init__(message)
    self.report = copy.deepcopy(report)


def _finite(values: TensorDict | torch.Tensor | None, label: str) -> None:
  tensors = (
    [values[key] for key in values.keys()]
    if isinstance(values, TensorDict)
    else [values]
  )
  for value in tensors:
    if not isinstance(value, torch.Tensor):
      raise TypeError(f"Missing or non-tensor {label} during reference critic warmup")
    if not bool(torch.isfinite(value).all()):
      raise FloatingPointError(f"Non-finite {label} during reference critic warmup")


def _explained_variance(prediction: torch.Tensor, target: torch.Tensor) -> float | None:
  variance = target.var(unbiased=False)
  if float(variance) <= 1e-12:
    return None
  return float(1.0 - (target - prediction).var(unbiased=False) / variance)


def _validate(runner: OnPolicyRunner, iterations: int, completed: int) -> PPO:
  if type(iterations) is not int or iterations < 1:
    raise ValueError("Warmup iterations must be a positive integer")
  if type(completed) is not int or completed < 0:
    raise ValueError("Completed warmup iterations must be a nonnegative integer")
  alg = runner.alg
  if not isinstance(alg, PPO) or alg.rnd is not None or alg.symmetry is not None:
    raise ValueError("Reference value warmup requires plain RSL PPO without extensions")
  if alg.is_multi_gpu or getattr(runner, "is_distributed", False):
    raise ValueError("Reference value warmup currently supports one device only")
  actor, critic = alg.actor, alg.critic
  if not isinstance(actor, MLPModel) or not isinstance(critic, MLPModel):
    raise ValueError("Reference value warmup requires uncompiled MLP models")
  if actor.is_recurrent or critic.is_recurrent:
    raise ValueError("Reference value warmup does not support recurrent models")
  if not isinstance(actor.distribution, GaussianDistribution):
    raise ValueError("Reference value warmup requires a Gaussian residual actor")
  head = actor.mlp[-1]
  if (
    not isinstance(head, nn.Linear)
    or head.bias is None
    or bool(torch.count_nonzero(head.weight))
    or bool(torch.count_nonzero(head.bias))
  ):
    raise ValueError(
      "Reference value warmup requires an exactly zero actor output head"
    )
  actor_ids = {id(parameter) for parameter in actor.parameters()}
  if any(id(parameter) in actor_ids for parameter in critic.parameters()):
    raise ValueError("Actor and critic must not share parameters")
  if not any(parameter.requires_grad for parameter in critic.parameters()):
    raise ValueError("The critic has no trainable parameters")
  for model in (actor, critic):
    if not isinstance(model.obs_normalizer, (EmpiricalNormalization, nn.Identity)):
      raise ValueError("Unsupported observation normalizer for reference warmup")
    for value in model.state_dict().values():
      _finite(value, "initial model state")
  raw = getattr(runner.env, "unwrapped", None)
  if raw is None:
    raise ValueError("Reference warmup requires a wrapped mounting environment")
  if raw.cfg.is_finite_horizon is not True:
    raise ValueError("Reference warmup requires the finite 15-second task")
  if (
    raw.cfg.episode_length_s != 15.0
    or abs(raw.step_dt - 0.02) > 1e-12
    or runner.env.max_episode_length != 750
  ):
    raise ValueError("Reference warmup requires 750 policy steps at 50 Hz")
  action = raw.action_manager.get_term("joint_pos")
  if not isinstance(action, MountReferenceAction):
    raise ValueError("Reference warmup requires the versioned reference action")
  if bool((action.reference_tick != 0).any()) or not bool(
    action.reference_active.all()
  ):
    raise ValueError(
      "Reference warmup must start with every reference active at tick zero"
    )
  if bool((runner.env.episode_length_buf != 0).any()):
    raise ValueError("Reference warmup cannot start at randomized episode lengths")
  storage = alg.storage
  if storage.num_envs < 1 or storage.num_transitions_per_env < 1:
    raise ValueError("Reference warmup requires nonempty environment and step counts")
  if storage.training_type != "rl" or storage.step != 0:
    raise ValueError("Reference warmup requires empty RL rollout storage")
  if alg.transition.observations is not None or alg.transition.actions is not None:
    raise ValueError("Reference warmup requires an empty pending transition")
  if storage.num_transitions_per_env != runner.cfg["num_steps_per_env"]:
    raise ValueError("Runner and rollout storage disagree on warmup step count")
  if storage.num_envs != runner.env.num_envs:
    raise ValueError("Runner and rollout storage disagree on environment count")
  return alg


def run_reference_critic_warmup(
  runner: OnPolicyRunner,
  iterations: int,
  *,
  freeze_normalizers: bool = True,
  completed_iterations: int = 0,
  on_iteration: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
  """Fit only the critic using exactly zero applied/stored residual actions.

  Call before ``runner.learn`` on a fresh phase-zero environment. ``iterations``
  is additional work; ``completed_iterations`` is checkpoint accounting, not a
  request to restore a physical trajectory. The callback runs after each full
  update and receives cumulative warmup progress for caller-owned checkpointing.
  Neither the runner's PPO iteration nor its periodic model filenames advance.
  Warmup scalars use their own writer namespace and do not enter ordinary PPO
  episode buffers. An episode spanning the phase boundary is consequently only
  counted from actor activation by the later PPO logger.

  Existing PPO ``process_env_step``, ``compute_returns`` and ``update`` supply
  finite-horizon returns and value optimization. Actor parameters (including
  exploration variance) have no gradients; no actor policy update is performed.
  Normalization buffers deliberately calibrate and may then be frozen. The
  discarded Gaussian samples consume RNG, so sensor-noise replay is not bitwise
  identical to a separate scripted audit.

  On failure, flags and learning rates are restored and pending rollout storage
  is cleared. Physical state, critic/optimizer updates and normalization are NOT
  rolled back. ``ReferenceWarmupError.report`` distinguishes partial collection
  and possible partial optimizer updates. Abort/reload before retrying; do not
  continue ordinary PPO from a failed warmup. KeyboardInterrupt/SystemExit retain
  their type and receive the same ``reference_warmup_report`` attribute.
  """
  if type(freeze_normalizers) is not bool:
    raise ValueError("freeze_normalizers must be a boolean")
  alg = _validate(runner, iterations, completed_iterations)
  actor, critic = alg.actor, alg.critic
  parameters = list(actor.parameters())
  snapshots = [parameter.detach().clone() for parameter in parameters]
  requires_grad = [parameter.requires_grad for parameter in parameters]
  modes = [
    (module, module.training) for model in (actor, critic) for module in model.modules()
  ]
  normalizers = [
    model.obs_normalizer
    for model in (actor, critic)
    if isinstance(model.obs_normalizer, EmpiricalNormalization)
  ]
  original_until = [normalizer.until for normalizer in normalizers]
  schedule, learning_rate, entropy = alg.schedule, alg.learning_rate, alg.entropy_coef
  group_rates = [group["lr"] for group in alg.optimizer.param_groups]
  steps = alg.storage.num_transitions_per_env
  started = time.monotonic()
  report: dict[str, Any] = {
    "status": "running",
    "method": "zero_residual_reference_critic_only",
    "requested_additional_iterations": iterations,
    "completed_iterations_before": completed_iterations,
    "completed_additional_iterations": 0,
    "completed_iterations": completed_iterations,
    "num_envs": runner.env.num_envs,
    "steps_per_iteration": steps,
    "collected_transitions": 0,
    "ppo_actor_updates": 0,
    "optimizer_update_attempts": 0,
    "optimizer_updates_returned": 0,
    "unvalidated_optimizer_update": False,
    "partial_update_possible": False,
    "normalizers_frozen": False,
    "actor_parameters_unchanged": True,
    "history": [],
    "scope": "Critic fitting only; no learned mounting or qualification claim",
  }
  succeeded = False
  update_in_progress = False
  try:
    for parameter in parameters:
      parameter.grad = None
      parameter.requires_grad_(False)
    alg.train_mode()
    for normalizer in normalizers:
      normalizer.until = None
    alg.schedule = "fixed"
    alg.entropy_coef = 0.0
    obs = runner.env.get_observations().to(runner.device)
    _finite(obs, "observations")
    for index in range(iterations):
      collect_started = time.monotonic()
      reward_sum = 0.0
      completed_episodes = 0
      with torch.inference_mode():
        for _ in range(steps):
          sampled = alg.act(obs)
          _finite(alg.actor.output_mean, "actor mean")
          if bool(torch.count_nonzero(alg.actor.output_mean)):
            raise RuntimeError(
              "The reference warmup actor mean stopped being exactly zero"
            )
          action = torch.zeros_like(sampled)
          alg.transition.actions = action
          alg.transition.actions_log_prob = actor.get_output_log_prob(action).detach()
          _finite(alg.transition.values, "critic values")
          _finite(alg.transition.actions_log_prob, "action log probabilities")
          obs, rewards, dones, extras = runner.env.step(action.to(runner.env.device))
          report["collected_transitions"] += runner.env.num_envs
          _finite(obs, "observations")
          _finite(rewards, "rewards")
          _finite(dones, "termination flags")
          if "time_outs" in extras:
            raise ValueError(
              "Finite-horizon warmup must not receive timeout bootstrapping"
            )
          obs, rewards, dones = (
            obs.to(runner.device),
            rewards.to(runner.device),
            dones.to(runner.device),
          )
          alg.process_env_step(obs, rewards, dones, extras)
          reward_sum += float(rewards.sum())
          completed_episodes += int((dones > 0).sum())
        alg.compute_returns(obs)
        _finite(alg.storage.returns, "returns")
        _finite(alg.storage.advantages, "advantages")
        target = alg.storage.returns.flatten().clone()
        before = alg.storage.values.flatten().clone()
      collect_seconds = time.monotonic() - collect_started
      update_started = time.monotonic()
      update_in_progress = True
      report["optimizer_update_attempts"] += 1
      report["unvalidated_optimizer_update"] = True
      losses = alg.update()
      report["optimizer_updates_returned"] += 1
      if not all(math.isfinite(float(value)) for value in losses.values()):
        raise FloatingPointError("Non-finite critic warmup loss")
      if not all(
        torch.equal(parameter, saved)
        for parameter, saved in zip(parameters, snapshots, strict=True)
      ):
        report["actor_parameters_unchanged"] = False
        raise RuntimeError("Critic warmup changed frozen actor parameters")
      with torch.inference_mode():
        after = critic(alg.storage.observations.flatten(0, 1)).flatten()
        _finite(after, "updated critic values")
      completed = completed_iterations + index + 1
      row = {
        "warmup_iteration": completed,
        "value_loss": float(losses["value"]),
        "return_mean": float(target.mean()),
        "return_min": float(target.min()),
        "return_max": float(target.max()),
        "reward_mean": reward_sum / (steps * runner.env.num_envs),
        "completed_episodes": completed_episodes,
        "explained_variance_before": _explained_variance(before, target),
        "explained_variance_after": _explained_variance(after, target),
        "collection_seconds": collect_seconds,
        "update_seconds": time.monotonic() - update_started,
      }
      report["history"].append(row)
      report["completed_additional_iterations"] = index + 1
      report["completed_iterations"] = completed
      report["unvalidated_optimizer_update"] = False
      update_in_progress = False
      report["runtime_seconds"] = time.monotonic() - started
      writer = runner.logger.writer
      if writer is not None:
        for name in (
          "value_loss",
          "return_mean",
          "explained_variance_before",
          "explained_variance_after",
        ):
          scalar = row[name]
          if scalar is not None:
            writer.add_scalar(f"ReferenceCriticWarmup/{name}", scalar, completed)
      if on_iteration is not None:
        on_iteration(copy.deepcopy(report))
    succeeded = True
    report["status"] = "completed"
    report["normalizers_frozen"] = freeze_normalizers
  except BaseException as error:
    report.update(
      status="failed",
      error=f"{type(error).__name__}: {error}",
      partial_update_possible=update_in_progress,
      runtime_seconds=time.monotonic() - started,
      recovery="Abort or reload a completed checkpoint; physical/critic state was not rolled back",
    )
    if isinstance(error, (KeyboardInterrupt, SystemExit)):
      error.__dict__["reference_warmup_report"] = copy.deepcopy(report)
      raise
    raise ReferenceWarmupError(str(error), report) from error
  finally:
    alg.storage.clear()
    alg.transition.clear()
    for parameter, flag in zip(parameters, requires_grad, strict=True):
      parameter.grad = None
      parameter.requires_grad_(flag)
    for module, training in modes:
      module.training = training
    for normalizer, until in zip(normalizers, original_until, strict=True):
      normalizer.until = 0 if succeeded and freeze_normalizers else until
    alg.schedule, alg.learning_rate, alg.entropy_coef = schedule, learning_rate, entropy
    for group, rate in zip(alg.optimizer.param_groups, group_rates, strict=True):
      group["lr"] = rate
  report["runtime_seconds"] = time.monotonic() - started
  return report
