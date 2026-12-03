"""RSL 5.4 PPO with a frozen qualified base and an explicit replay loss.

The update equations follow rsl_rl.algorithms.PPO (BSD-3-Clause). Unsupported
extensions are rejected, rather than silently changing their objectives.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
from rsl_rl.algorithms import PPO
from skateboard.caster_mount.train import file_sha256
from tensordict import TensorDict

CONTRACT = "caster_constrained_residual_ppo_v1"
ACTOR_LR = 2e-6
CRITIC_LR = 1e-3
WARMUP_UPDATES = 40
MAX_UPDATES = 200
FIXED_STD = 0.005
SELECTED_RECIPES = ("partial_reverse_v1", "exploratory_early_v1")
STRATIFIED_RECIPES = ("goal_reverse_v2", *SELECTED_RECIPES)
ADAM_SETTINGS: dict[str, Any] = {
  "betas": (0.9, 0.999),
  "eps": 1e-8,
  "weight_decay": 0.0,
  "amsgrad": False,
  "maximize": False,
  "capturable": False,
  "differentiable": False,
  "foreach": None,
  "fused": None,
}


def tensor_sha(value: torch.Tensor) -> str:
  return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def load_anchor_observations(path: Path, device: str) -> torch.Tensor:
  with np.load(path, allow_pickle=False) as data:
    values = np.array(data["observations"], dtype=np.float32, copy=True)
  if (
    values.ndim != 2
    or values.shape[1] != 69
    or len(values) == 0
    or not np.isfinite(values).all()
  ):
    raise ValueError("Replay anchors must be finite nonempty raw69 observations")
  return torch.from_numpy(values).to(device)


def replay_indices(
  generator: torch.Generator,
  *,
  recipe: str,
  rows: int,
  batch_size: int,
  critical_indices: torch.Tensor | None = None,
) -> torch.Tensor:
  """Draw CPU replay indices; v1 retains its original single RNG operation."""
  if recipe == "paired_v1":
    return torch.randint(rows, (batch_size,), generator=generator)
  if recipe not in STRATIFIED_RECIPES or (rows, batch_size) != (
    6720,
    256,
  ):
    raise ValueError("V2 replay requires6720 rows and the selected96/96/64 batch")
  if (
    critical_indices is None
    or critical_indices.device.type != "cpu"
    or critical_indices.dtype != torch.long
    or critical_indices.ndim != 1
    or len(critical_indices) == 0
    or bool(((critical_indices < 5680) | (critical_indices >= 6720)).any())
  ):
    raise ValueError("V2 replay requires nonempty nominal critical indices")
  return torch.cat(
    (
      torch.randint(1040, (96,), generator=generator) + 5680,
      critical_indices[
        torch.randint(len(critical_indices), (96,), generator=generator)
      ],
      torch.randint(5680, (64,), generator=generator),
    )
  )


class RobustPPO(PPO):
  """Fixed actor/critic groups; critic-only warmup then PPO + replay MSE."""

  def __init__(
    self,
    actor: Any,
    critic: Any,
    storage: Any,
    *,
    base_checkpoint: str,
    anchor_path: str,
    anchor_coefficient: float = 100.0,
    anchor_batch_size: int = 256,
    residual_seed: int = 42,
    anchor_seed: int = 4401,
    resume_state_path: str | None = None,
    critic_warmup_updates: int = WARMUP_UPDATES,
    integration_preflight: bool = False,
    training_recipe: str = "paired_v1",
    maximum_updates: int | None = None,
    partial_selection: dict | None = None,
    partial_mode: str | None = None,
    workload_selection: dict | None = None,
    selected_mode: str | None = None,
    **kwargs: Any,
  ) -> None:
    from skateboard.caster_mount.robust_actor import initialize

    v2_metadata = None
    partial_configuration = None
    self.critical_anchor_indices = None
    if workload_selection is not None or selected_mode is not None:
      if partial_selection is not None or partial_mode is not None:
        raise ValueError(
          "Do not combine legacy partial and generic selection arguments"
        )
      partial_selection, partial_mode = workload_selection, selected_mode
    if training_recipe in SELECTED_RECIPES:
      from skateboard.caster_mount.robust_partial_recipe import (
        selected_mode_configuration,
        validate_training_selection,
      )

      if partial_selection is None or partial_mode is None:
        raise ValueError("Partial PPO requires an explicit selection and mode")
      partial_selection = validate_training_selection(partial_selection)
      if partial_selection["recipe"] != training_recipe:
        raise ValueError("PPO recipe differs from its selected workload")
      partial_configuration = selected_mode_configuration(
        partial_selection, partial_mode
      )
      if (
        maximum_updates != partial_configuration["total_updates"]
        or critic_warmup_updates != partial_configuration["critic_warmup_updates"]
        or integration_preflight != (partial_mode == "preflight")
        or residual_seed != partial_selection["seed"]
        or anchor_seed != partial_selection["anchor_seed"]
        or anchor_batch_size != 256
        or file_sha256(Path(base_checkpoint))
        != partial_selection["inputs"]["base_checkpoint_sha256"]
        or file_sha256(Path(anchor_path))
        != partial_selection["inputs"]["anchor_sha256"]
      ):
        raise ValueError("Partial PPO settings/inputs differ from explicit selection")
    elif partial_selection is not None or partial_mode is not None:
      raise ValueError("Partial selection cannot alter a legacy PPO recipe")
    if training_recipe == "goal_reverse_v2":
      from skateboard.caster_mount.robust_train import (
        selected_goal_reverse_v2_configuration,
      )

      selection = selected_goal_reverse_v2_configuration()
      if maximum_updates != selection["max_updates"] or anchor_batch_size != 256:
        raise ValueError("V2 dose/replay differs from explicit selected configuration")
    if training_recipe in STRATIFIED_RECIPES:
      from skateboard.caster_mount.robust_train import validate_anchor_bank

      v2_metadata = validate_anchor_bank(Path(anchor_path), recipe=training_recipe)
      with np.load(anchor_path, allow_pickle=False) as data:
        self.critical_anchor_indices = torch.from_numpy(
          np.flatnonzero(data["critical_nominal_mask"]).astype(np.int64) + 5680
        )
    elif training_recipe != "paired_v1" or maximum_updates is not None:
      raise ValueError("V1 recipe does not accept a changed update budget")
    self.training_recipe = training_recipe
    if actor.is_recurrent or critic.is_recurrent:
      raise ValueError("Selected robust PPO requires feedforward models")
    for key in ("rnd_cfg", "symmetry_cfg", "multi_gpu_cfg"):
      if kwargs.get(key) is not None:
        raise ValueError(f"Selected robust PPO does not support {key}")
    fixed = dict(
      clip_param=0.1,
      gamma=0.995,
      entropy_coef=0.0,
      learning_rate=CRITIC_LR,
      schedule="fixed",
      max_grad_norm=0.5,
    )
    for key, expected in fixed.items():
      if key in kwargs and kwargs[key] != expected:
        raise ValueError(f"Selected robust PPO fixes {key}={expected}")
      kwargs[key] = expected
    if anchor_coefficient != 100.0 or anchor_batch_size <= 0:
      raise ValueError(
        "Selected pilot uses anchor coefficient100 and positive replay batch"
      )
    if partial_configuration is None and critic_warmup_updates != (
      1 if integration_preflight else WARMUP_UPDATES
    ):
      raise ValueError("Selected production/preflight warmup contract changed")
    super().__init__(actor, critic, storage, **kwargs)
    self.guard = initialize(actor, Path(base_checkpoint), residual_seed=residual_seed)
    self.optimizer = torch.optim.Adam(
      [
        {
          "params": self.guard.trainable_parameters(),
          "lr": ACTOR_LR,
          "name": "residual_actor",
        },
        {"params": list(critic.parameters()), "lr": CRITIC_LR, "name": "critic"},
      ],
      **ADAM_SETTINGS,
    )
    self.guard.install_optimizer_guards(self.optimizer)
    self.completed_updates = 0
    self.warmup_updates = critic_warmup_updates
    self.max_updates = (
      partial_configuration["total_updates"]
      if partial_configuration is not None
      else 2
      if integration_preflight
      else (maximum_updates or MAX_UPDATES)
    )
    self.anchor_coefficient = anchor_coefficient
    self.anchor_batch_size = anchor_batch_size
    self.anchor_generator = torch.Generator(device="cpu").manual_seed(anchor_seed)
    self.anchors = load_anchor_observations(Path(anchor_path), self.device)
    self.identity = {
      "contract": CONTRACT,
      "base_checkpoint_sha256": file_sha256(Path(base_checkpoint)),
      "anchor_sha256": file_sha256(Path(anchor_path)),
      "anchor_rows": len(self.anchors),
      "anchor_coefficient": anchor_coefficient,
      "anchor_batch_size": anchor_batch_size,
      "anchor_seed": anchor_seed,
      "residual_seed": residual_seed,
      "actor_lr": ACTOR_LR,
      "critic_lr": CRITIC_LR,
      "warmup_updates": self.warmup_updates,
      "max_updates": self.max_updates,
      "integration_preflight": integration_preflight,
      "fixed_raw_std": FIXED_STD,
      "num_learning_epochs": self.num_learning_epochs,
      "num_mini_batches": self.num_mini_batches,
      "clip_param": self.clip_param,
      "gamma": self.gamma,
      "lam": self.lam,
      "entropy_coef": self.entropy_coef,
      "max_grad_norm": self.max_grad_norm,
      "use_clipped_value_loss": self.use_clipped_value_loss,
      "value_loss_coef": self.value_loss_coef,
      "normalize_advantage_per_mini_batch": self.normalize_advantage_per_mini_batch,
      "desired_kl": self.desired_kl,
      "adam_settings": ADAM_SETTINGS,
    }
    if v2_metadata is not None:
      self.identity.update(
        contract="caster_constrained_residual_ppo_v2",
        recipe=training_recipe,
        selected_maximum_updates=maximum_updates,
        replay_strata=v2_metadata["replay_strata"],
        critical_nominal=v2_metadata["critical_nominal"],
      )
    if partial_configuration is not None:
      self.identity.update(
        contract=(
          "caster_constrained_partial_reverse_ppo_v1"
          if training_recipe == "partial_reverse_v1"
          else "caster_constrained_exploratory_early_ppo_v1"
        ),
        workload_selection=partial_selection,
        selected_mode=partial_mode,
      )
    self.costs = {
      name: 0
      for name in (
        "rollout_actor_samples",
        "rollout_critic_samples",
        "return_critic_samples",
        "ppo_actor_samples",
        "ppo_critic_samples",
        "anchor_actor_samples",
        "anchor_base_samples",
        "adam_steps",
        "critic_warmup_updates",
        "residual_updates",
      )
    }
    if resume_state_path is not None:
      prepared = torch.load(resume_state_path, map_location="cpu", weights_only=False)
      metadata = prepared.get("robust_ppo", {})
      if metadata.get("identity") != self.identity:
        raise ValueError("Resume algorithm recipe changed before construction")
      targets = prepared["robust_anchor_targets"]
      if tensor_sha(targets) != metadata["anchor_targets_sha256"]:
        raise ValueError("Resume replay-target cache changed")
      self.anchor_targets = targets.to(self.device)
      del prepared
    else:
      # Evaluate the qualified base once over every selected replay row. The
      # exact cache is serialized; resume neither reconstructs targets nor
      # silently changes them across GPU models or batch shapes.
      with torch.no_grad():
        self.anchor_targets = torch.cat(
          [
            self.guard.frozen_base_mean(self.anchors[start : start + 256])
            for start in range(0, len(self.anchors), 256)
          ]
        ).detach()
      self.costs["anchor_base_samples"] = len(self.anchors)
    if (
      self.anchor_targets.shape != (len(self.anchors), 12)
      or not torch.isfinite(self.anchor_targets).all()
    ):
      raise ValueError("Invalid fixed replay-target cache")
    self.validate_invariants()

  def validate_invariants(self) -> None:
    groups = self.optimizer.param_groups
    if len(groups) != 2 or [(g.get("name"), g["lr"]) for g in groups] != [
      ("residual_actor", ACTOR_LR),
      ("critic", CRITIC_LR),
    ]:
      raise ValueError("Actor/critic optimizer groups or fixed rates changed")
    if self.schedule != "fixed" or self.entropy_coef != 0:
      raise ValueError("Selected PPO schedule/entropy changed")
    for group in groups:
      if any(group.get(key) != value for key, value in ADAM_SETTINGS.items()):
        raise ValueError("Fixed Adam optimizer hyperparameters changed")
    self.guard.validate(self.optimizer)

  def train_mode(self) -> None:
    super().train_mode()
    # EmpiricalNormalization.until is a plain attribute, not state_dict data.
    # The guard validates its exact frozen count/limit after every update/load.
    self.guard.validate(self.optimizer)

  def act(self, obs: TensorDict) -> torch.Tensor:
    actions = super().act(obs)
    self.costs["rollout_actor_samples"] += int(obs.batch_size[0])
    self.costs["rollout_critic_samples"] += int(obs.batch_size[0])
    return actions

  def compute_returns(self, obs: TensorDict) -> None:
    super().compute_returns(obs)
    self.costs["return_critic_samples"] += int(obs.batch_size[0])

  def update(self) -> dict[str, float]:
    if self.completed_updates >= self.max_updates:
      raise RuntimeError(f"Selected{self.max_updates}-update dose exhausted")
    self.validate_invariants()
    warming = self.completed_updates < self.warmup_updates
    losses = {
      name: 0.0
      for name in (
        "value",
        "surrogate",
        "entropy",
        "anchor",
        "anchor_rms",
        "anchor_max",
      )
    }
    batches = 0
    for batch in self.storage.mini_batch_generator(
      self.num_mini_batches, self.num_learning_epochs
    ):
      if (
        batch.observations is None
        or batch.advantages is None
        or batch.actions is None
        or batch.old_actions_log_prob is None
      ):
        raise RuntimeError("PPO storage yielded an incomplete rollout batch")
      n = int(batch.observations.batch_size[0])
      batch_advantages = batch.advantages
      if self.normalize_advantage_per_mini_batch:
        with torch.no_grad():
          batch_advantages = (batch_advantages - batch_advantages.mean()) / (
            batch_advantages.std() + 1e-8
          )
      values = self.critic(
        batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1]
      )
      self.costs["ppo_critic_samples"] += n
      if self.use_clipped_value_loss:
        clipped = batch.values + (values - batch.values).clamp(
          -self.clip_param, self.clip_param
        )
        value_loss = torch.maximum(
          (values - batch.returns).square(), (clipped - batch.returns).square()
        ).mean()
      else:
        value_loss = (values - batch.returns).square().mean()
      loss = self.value_loss_coef * value_loss
      surrogate = torch.zeros((), device=self.device)
      entropy = torch.zeros((), device=self.device)
      anchor_loss = torch.zeros((), device=self.device)
      anchor_max = torch.zeros((), device=self.device)
      if not warming:
        self.actor(
          batch.observations,
          masks=batch.masks,
          hidden_state=batch.hidden_states[0],
          stochastic_output=True,
        )
        self.costs["ppo_actor_samples"] += n
        log_prob = self.actor.get_output_log_prob(batch.actions)
        ratio = torch.exp(log_prob - batch.old_actions_log_prob.squeeze(-1))
        advantages = batch_advantages.squeeze(-1)
        surrogate = torch.maximum(
          -advantages * ratio,
          -advantages * ratio.clamp(1 - self.clip_param, 1 + self.clip_param),
        ).mean()
        entropy = self.actor.output_entropy.mean()
        indices = replay_indices(
          self.anchor_generator,
          recipe=self.training_recipe,
          rows=len(self.anchors),
          batch_size=self.anchor_batch_size,
          critical_indices=self.critical_anchor_indices,
        ).to(self.device)
        replay = self.anchors[indices]
        # Direct mean forward preserves the PPO distribution computed above.
        prediction = self.actor.mlp(self.actor.obs_normalizer(replay))
        delta = prediction - self.anchor_targets[indices]
        anchor_loss = delta.square().mean()
        anchor_max = delta.detach().abs().max()
        if self.training_recipe in STRATIFIED_RECIPES:
          for name, part in (
            ("anchor_nominal_uniform_mse", delta[:96]),
            ("anchor_nominal_critical_mse", delta[96:192]),
            ("anchor_legacy_mse", delta[192:]),
          ):
            losses[name] = losses.get(name, 0.0) + float(part.detach().square().mean())
        self.costs["anchor_actor_samples"] += self.anchor_batch_size
        loss = loss + surrogate + self.anchor_coefficient * anchor_loss
      self.optimizer.zero_grad(set_to_none=True)
      loss.backward()
      self.guard.mask_gradients()
      torch.nn.utils.clip_grad_norm_(
        self.guard.trainable_parameters(), self.max_grad_norm
      )
      torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
      self.optimizer.step()  # Guard hooks project/validate frozen slices and moments.
      self.costs["adam_steps"] += 1
      batches += 1
      for name, value in (
        ("value", value_loss),
        ("surrogate", surrogate),
        ("entropy", entropy),
        ("anchor", anchor_loss),
        ("anchor_rms", anchor_loss.sqrt()),
      ):
        losses[name] += float(value.detach())
      losses["anchor_max"] = max(losses["anchor_max"], float(anchor_max))
    if batches != self.num_learning_epochs * self.num_mini_batches:
      raise RuntimeError("PPO mini-batch count changed")
    self.storage.clear()
    self.completed_updates += 1
    self.costs["critic_warmup_updates" if warming else "residual_updates"] += 1
    self.validate_invariants()
    return {
      **{
        name: value / batches for name, value in losses.items() if name != "anchor_max"
      },
      "anchor_max": losses["anchor_max"],
      "critic_warmup": float(warming),
    }

  def save(self) -> dict[str, Any]:
    self.validate_invariants()
    saved = super().save()
    saved["robust_anchor_targets"] = self.anchor_targets.detach().cpu().clone()
    saved["robust_ppo"] = {
      "identity": self.identity,
      "completed_updates": self.completed_updates,
      "guard": self.guard.state_dict(self.optimizer),
      "anchor_generator_state": self.anchor_generator.get_state(),
      "anchor_targets_sha256": tensor_sha(self.anchor_targets),
      "costs": dict(self.costs),
    }
    return saved

  def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
    if load_cfg is not None or not strict:
      raise ValueError(
        "Robust training resume requires complete strict state; use ordinary actor loader for evaluation"
      )
    metadata = loaded_dict.get("robust_ppo", {})
    if metadata.get("identity") != self.identity:
      raise ValueError("Robust PPO checkpoint recipe mismatch")
    completed = metadata.get("completed_updates")
    if type(completed) is not int or not 0 <= completed <= self.max_updates:
      raise ValueError("Invalid completed PPO update counter")
    targets = loaded_dict["robust_anchor_targets"]
    if tensor_sha(targets) != metadata["anchor_targets_sha256"]:
      raise ValueError("Replay cache hash mismatch")
    super().load(loaded_dict, None, True)
    self.anchor_targets = targets.to(self.device)
    self.guard.load_state_dict(metadata["guard"], self.optimizer)
    self.completed_updates = completed
    self.anchor_generator.set_state(metadata["anchor_generator_state"].cpu())
    self.costs = dict(metadata["costs"])
    if self.costs["critic_warmup_updates"] != min(
      completed, self.warmup_updates
    ) or self.costs["residual_updates"] != max(0, completed - self.warmup_updates):
      raise ValueError("Warmup/residual counters disagree with completed updates")
    self.validate_invariants()
    return True
