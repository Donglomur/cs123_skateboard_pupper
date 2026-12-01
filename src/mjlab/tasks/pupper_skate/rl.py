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

import copy
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from rsl_rl.env import VecEnv
from rsl_rl.models import MLPModel
from rsl_rl.modules import EmpiricalNormalization, GaussianDistribution
from torch import nn

from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import (
  JOINT_NAMES,
  SKATE_SPLIT_POSE,
)
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions.actions import JointPositionAction
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.pupper.rl import PupperOnPolicyRunner
from mjlab.tasks.pupper_skate.mdp.mount import (
  MountTrainingContract,
  mount_failure,
  mount_joint_limit_violation,
  mount_training_contract_metadata,
  validate_mount_training_contract,
)


@dataclass
class MountRunnerCfg(RslRlOnPolicyRunnerCfg):
  initialize_split_mean: bool = False
  """Initialize a fresh actor to hold the split pose; default keeps the baseline."""
  initialize_zero_residual: bool = False
  """Initialize the reference task's fresh actor to exactly zero residual.

  Only the final mean layer is zeroed. A later checkpoint load replaces this
  fresh initialization; restored learned residual weights are never zeroed.
  """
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
  reference_critic_warmup_iterations: int = 0
  """Opt-in total critic-only iterations before the first residual PPO update."""
  reference_freeze_normalizers_after_warmup: bool = True
  """Freeze both calibrated normalizers after successful reference warmup."""
  mount_training_contract: MountTrainingContract | None = None
  """Current training objective, installed by train_mount only, never by audit."""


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


def mount_reference_checkpoint_contract(env: ManagerBasedRlEnv) -> dict | None:
  """Bind residual weights to the task, observation provider and frozen table."""
  from mjlab.tasks.pupper_skate.mdp.mount_reference import (
    MountReferenceAction,
    mount_reference_metadata,
  )

  action = env.action_manager.get_term("joint_pos")
  if not isinstance(action, MountReferenceAction):
    return None
  observation = env.observation_manager.get_term_cfg("actor", "policy")
  metadata = mount_reference_metadata(env)
  return {
    "task_id": "Mjlab-SkateSplit-MountReference-Pupper-v3",
    "provider": f"{type(action).__module__}.{type(action).__qualname__}",
    "observation_provider": f"{observation.func.__module__}.{observation.func.__qualname__}",
    "contract_version": 3,
    "reference_version": metadata["version"],
    "source_trajectory_sha256": metadata["source_trajectory_sha256"],
    "target_table_sha256": metadata["target_table_sha256"],
  }


def validate_mount_checkpoint_contract(checkpoint: dict, expected: dict | None) -> None:
  """Reject cross-family or different-reference weights before model mutation."""
  infos = checkpoint.get("infos") or {}
  if not isinstance(infos, dict):
    raise ValueError("Mount checkpoint infos must be a mapping")
  actual = infos.get("mount_reference_contract")
  if actual is None and expected is None:
    return
  if expected is None:
    raise ValueError("Reference residual checkpoint cannot load into a legacy task")
  if (
    not isinstance(actual, dict)
    or actual != expected
    or any(type(actual.get(key)) is not type(value) for key, value in expected.items())
  ):
    raise ValueError(
      "Mount reference checkpoint task/provider/reference contract does not match; "
      "legacy full-action weights are not a residual warm start"
    )


def initialize_zero_residual_mean(actor: MLPModel, env: ManagerBasedRlEnv) -> None:
  """Zero only the residual mean head, preserving hidden state and variance."""
  if mount_reference_checkpoint_contract(env) is None:
    raise ValueError("Zero residual initialization requires the reference mount task")
  if not isinstance(actor.distribution, GaussianDistribution):
    raise ValueError("Zero residual initialization requires a Gaussian actor")
  final = actor.mlp[-1]
  if not isinstance(final, nn.Linear) or final.out_features != len(JOINT_NAMES):
    raise ValueError(
      "Zero residual initialization requires a final 12-output linear layer"
    )
  if final.bias is None:
    raise ValueError("Zero residual initialization requires an output bias")
  with torch.no_grad():
    final.weight.zero_()
    final.bias.zero_()


def reference_training_metadata(infos: dict) -> dict:
  """Portable phase provenance; critic calibration is never labeled actor PPO."""
  state = infos.get("reference_training_state", {})
  warmup = infos.get("reference_critic_warmup", {})
  updates = state.get("actor_updates_completed", 0)
  completed = warmup.get("completed_iterations", 0)
  if updates:
    method, status = "ppo", "trained_unaudited"
  elif completed:
    method, status = (
      "zero_residual_critic_warmup",
      "scripted_reference_critic_calibrated"
      if warmup.get("complete")
      else "scripted_reference_critic_warmup_incomplete",
    )
  else:
    method, status = (
      "zero_residual_initialization",
      "untrained_scripted_reference_baseline",
    )
  return {
    "method": method,
    "status": status,
    "ppo_updates": updates,
    "critic_warmup_iterations": completed,
    "optimizer_updates": updates + completed,
    "critic_trained": bool(updates or completed),
    "normalizers_frozen": warmup.get("normalizers_frozen", False),
  }


def _validate_reference_progress(infos: dict) -> None:
  warmup = infos.get("reference_critic_warmup")
  if warmup is not None:
    if (
      not isinstance(warmup, dict)
      or type(warmup.get("schema_version")) is not int
      or warmup["schema_version"] != 1
    ):
      raise ValueError("Invalid reference critic warmup schema")
    for key in ("requested_iterations", "completed_iterations"):
      if type(warmup.get(key)) is not int or warmup[key] < 0:
        raise ValueError(f"Invalid reference critic warmup {key}")
    for key in ("complete", "normalizers_frozen"):
      if type(warmup.get(key)) is not bool:
        raise ValueError(f"Invalid reference critic warmup {key}")
    if (
      "freeze_normalizers_after_warmup" in warmup
      and type(warmup["freeze_normalizers_after_warmup"]) is not bool
    ):
      raise ValueError("Invalid reference critic warmup normalizer freeze plan")
    requested, completed = (
      warmup["requested_iterations"],
      warmup["completed_iterations"],
    )
    if (
      completed > requested
      or (warmup["complete"] and (not requested or completed != requested))
      or (warmup["normalizers_frozen"] and not warmup["complete"])
    ):
      raise ValueError("Inconsistent reference critic warmup progress")
  state = infos.get("reference_training_state")
  if state is not None:
    if (
      not isinstance(state, dict)
      or type(state.get("schema_version")) is not int
      or state["schema_version"] != 1
    ):
      raise ValueError("Invalid reference training state schema")
    if state.get("phase") not in {
      "initialized",
      "critic_warmup",
      "critic_calibrated",
      "actor_ppo",
    }:
      raise ValueError("Invalid reference training phase")
    updates = state.get("actor_updates_completed")
    rate = state.get("scheduler_learning_rate")
    if type(updates) is not int or updates < 0:
      raise ValueError("Invalid reference actor update count")
    if type(rate) is not int and type(rate) is not float:
      raise ValueError("Invalid reference scheduler learning rate")
    if not math.isfinite(rate) or rate <= 0:
      raise ValueError("Invalid reference scheduler learning rate")
    if (updates > 0) != (state["phase"] == "actor_ppo"):
      raise ValueError("Inconsistent reference actor phase/count")
    if updates and warmup and warmup["requested_iterations"] and not warmup["complete"]:
      raise ValueError("Actor PPO cannot precede completed reference warmup")


def _saved_mount_training_infos(infos: dict) -> dict:
  contract = validate_mount_training_contract(infos.get("mount_training_contract"))
  provenance = infos.get("mount_training_contract_provenance")
  if contract is None:
    if provenance is not None:
      raise ValueError("Mount training provenance requires its contract")
    return {}
  if not isinstance(provenance, dict) or set(provenance) != {
    "schema_version",
    "assignment",
    "source_checkpoint_sha256",
    "source_checkpoint_contract",
    "actor_updates_since_load",
    "critic_warmup_updates_since_load",
  }:
    raise ValueError("Invalid mount training contract provenance")
  if (
    type(provenance["schema_version"]) is not int
    or provenance["schema_version"] != 1
    or provenance["assignment"] != "configured_training_objective_not_retroactive"
  ):
    raise ValueError("Invalid mount training provenance version or assignment")
  for key in ("actor_updates_since_load", "critic_warmup_updates_since_load"):
    if type(provenance[key]) is not int or provenance[key] < 0:
      raise ValueError("Invalid mount training provenance update count")
  source_hash = provenance["source_checkpoint_sha256"]
  if source_hash is not None and (
    not isinstance(source_hash, str)
    or len(source_hash) != 64
    or any(character not in "0123456789abcdef" for character in source_hash)
  ):
    raise ValueError("Invalid mount training provenance checkpoint SHA")
  validate_mount_training_contract(provenance["source_checkpoint_contract"])
  return copy.deepcopy(
    {
      "mount_training_contract": contract,
      "mount_training_contract_provenance": provenance,
    }
  )


class MountOnPolicyRunner(PupperOnPolicyRunner):
  """Mount runner with explicit initialization and fine-tuning overrides."""

  def __init__(
    self,
    env: VecEnv,
    train_cfg: dict,
    log_dir: str | None = None,
    device: str = "cpu",
  ) -> None:
    self._configured_mount_training_contract = validate_mount_training_contract(
      train_cfg.get("mount_training_contract")
    )
    self._loaded_mount_training_infos: dict = {}
    self._mount_training_source_sha: str | None = None
    self._mount_contract_actor_updates = 0
    self._mount_contract_warmup_at_load = 0
    if self._configured_mount_training_contract is not None:
      objective = self._configured_mount_training_contract
      raw_cfg = getattr(getattr(env, "unwrapped", None), "cfg", None)
      if not isinstance(raw_cfg, ManagerBasedRlEnvCfg):
        raise ValueError(
          "Mount training contract requires a mounting environment config"
        )
      term = raw_cfg.terminations.get(objective["termination"])
      failure = raw_cfg.rewards.get("mount_failure")
      names = list(raw_cfg.terminations)
      expected_tail = [objective["termination"], "mount_success"]
      expected_failure = mount_failure
      # Only the exact, independently validated v2 training adapter may add an
      # incompatible landing terminal without charging a physical-failure cost.
      from mjlab.tasks.pupper_skate.board_ground_landing import ground_landing_objective

      if train_cfg.get("board_mount_readiness_objective") == ground_landing_objective():
        from mjlab.tasks.pupper_skate.mdp.mount_ground_landing import (
          physical_failure_cost,
          validate_ground_landing_configuration,
        )

        validate_ground_landing_configuration(
          raw_cfg,
          train_cfg["board_mount_readiness_objective"],
          gamma=train_cfg["algorithm"]["gamma"],
        )
        expected_tail = [
          objective["termination"],
          "incompatible_first_handoff",
          "mount_success",
        ]
        expected_failure = physical_failure_cost
      if (
        term is None
        or term.func is not mount_joint_limit_violation
        or term.time_out
        or term.params
        or names[-len(expected_tail) :] != expected_tail
        or failure is None
        or failure.func is not expected_failure
        or objective
        != mount_training_contract_metadata(objective["task_id"], float(failure.weight))
      ):
        raise ValueError(
          "Current mount training contract does not match the installed environment"
        )
    initialize = train_cfg.get("initialize_split_mean", False)
    initialize_residual = train_cfg.get("initialize_zero_residual", False)
    if initialize and initialize_residual:
      raise ValueError(
        "Split-mean and zero-residual initialization are mutually exclusive"
      )
    self._mount_action_std = train_cfg.get("action_std")
    self._freeze_actor_normalizer = train_cfg.get("freeze_actor_normalizer", False)
    self._mount_learning_rate = train_cfg.get("learning_rate_override")
    requested = train_cfg.get("reference_critic_warmup_iterations", 0)
    freeze = train_cfg.get("reference_freeze_normalizers_after_warmup", True)
    if type(requested) is not int or requested < 0:
      raise ValueError(
        "Reference critic warmup iterations must be a nonnegative integer"
      )
    if type(freeze) is not bool:
      raise ValueError("Reference normalizer freeze must be a boolean")
    if requested and self._freeze_actor_normalizer:
      raise ValueError("Reference critic warmup calibrates both normalizers")
    self._reference_warmup_requested = requested
    self._reference_freeze_normalizers = freeze
    self._reference_warmup = {
      "schema_version": 1,
      "requested_iterations": requested,
      "completed_iterations": 0,
      "complete": False,
      "normalizers_frozen": False,
      "freeze_normalizers_after_warmup": freeze,
    }
    self._reference_actor_updates = 0
    self._reference_actor_learning = False
    self._reference_warmup_failed = False
    self._reference_partial_load = False
    if self._mount_action_std is not None and (
      not math.isfinite(self._mount_action_std) or self._mount_action_std <= 0
    ):
      raise ValueError("Mount action_std must be finite and positive")
    if self._mount_learning_rate is not None and (
      not math.isfinite(self._mount_learning_rate) or self._mount_learning_rate <= 0
    ):
      raise ValueError("Mount learning_rate_override must be finite and positive")
    super().__init__(env, train_cfg, log_dir, device)
    self._reference_normalizer_defaults = [
      getattr(model.obs_normalizer, "until", None)
      for model in (self.alg.actor, self.alg.critic)
    ]
    self._mount_reference_contract = mount_reference_checkpoint_contract(
      self.env.unwrapped
    )
    if self._mount_reference_contract is not None and not initialize_residual:
      raise ValueError("Fresh reference task actors must initialize_zero_residual")
    if requested and self._mount_reference_contract is None:
      raise ValueError("Critic warmup requires the reference mounting task")
    if initialize:
      initialize_split_action_mean(
        self.alg.get_policy(), self.env.unwrapped, train_cfg.get("clip_actions")
      )
    if initialize_residual:
      initialize_zero_residual_mean(self.alg.get_policy(), self.env.unwrapped)
    self._apply_mount_overrides()

  def save(self, path: str, infos=None):
    training_infos = self.mount_training_contract_infos()
    if not training_infos and any(
      key in (infos or {})
      for key in ("mount_training_contract", "mount_training_contract_provenance")
    ):
      raise ValueError("Cannot stamp an unconfigured mount training objective")
    infos = {**(infos or {}), **training_infos}
    if self._mount_reference_contract is not None:
      if self._reference_warmup_failed:
        raise RuntimeError("Failed reference warmup cannot be checkpointed; reload")
      infos = {
        **(infos or {}),
        "mount_reference_contract": dict(self._mount_reference_contract),
        "reference_critic_warmup": copy.deepcopy(self._reference_warmup),
        "reference_training_state": self._reference_training_state(),
      }
    super().save(path, infos)

  def mount_training_contract_infos(self) -> dict:
    """Objective provenance without attributing old updates to a new repair."""
    current = self._configured_mount_training_contract
    if current is None:
      return copy.deepcopy(self._loaded_mount_training_infos)
    return copy.deepcopy(
      {
        "mount_training_contract": current,
        "mount_training_contract_provenance": {
          "schema_version": 1,
          "assignment": "configured_training_objective_not_retroactive",
          "source_checkpoint_sha256": self._mount_training_source_sha,
          "source_checkpoint_contract": self._loaded_mount_training_infos.get(
            "mount_training_contract"
          ),
          "actor_updates_since_load": self._mount_contract_actor_updates,
          "critic_warmup_updates_since_load": self._reference_warmup[
            "completed_iterations"
          ]
          - self._mount_contract_warmup_at_load,
        },
      }
    )

  def _reference_training_state(self) -> dict:
    updates = self._reference_actor_updates
    warmup = self._reference_warmup
    phase = "initialized"
    if warmup["completed_iterations"]:
      phase = "critic_calibrated" if warmup["complete"] else "critic_warmup"
    if updates:
      phase = "actor_ppo"
    return {
      "schema_version": 1,
      "phase": phase,
      "actor_updates_completed": updates,
      "scheduler_learning_rate": float(self.alg.learning_rate),
    }

  def _export_deploy_json(self, out_dir: Path) -> None:
    super()._export_deploy_json(out_dir)
    if self._mount_reference_contract is not None:
      path = out_dir / "policy.json"
      policy = json.loads(path.read_text())
      training = reference_training_metadata(
        {
          "reference_training_state": self._reference_training_state(),
          "reference_critic_warmup": self._reference_warmup,
        }
      )
      if not training["ppo_updates"]:
        head = self.alg.get_policy().mlp[-1]
        if not isinstance(head, nn.Linear) or head.bias is None:
          raise ValueError("Reference actor requires a final biased linear layer")
        if bool(torch.count_nonzero(head.weight)) or bool(
          torch.count_nonzero(head.bias)
        ):
          raise ValueError(
            "Checkpoint claims no residual actor updates but has nonzero output"
          )
      policy["mount_training"] = training
      path.write_text(json.dumps(policy, indent=2) + "\n")
    training_infos = self.mount_training_contract_infos()
    if training_infos:
      path = out_dir / "policy.json"
      policy = json.loads(path.read_text())
      policy.update(training_infos)
      path.write_text(json.dumps(policy, indent=2) + "\n")

  def _write_warmup_report(self, report: dict) -> None:
    log_dir = getattr(self.logger, "log_dir", None)
    if log_dir is not None:
      path = Path(log_dir) / "reference_warmup.json"
      temporary = path.with_suffix(".json.tmp")
      temporary.write_text(json.dumps(report, indent=2) + "\n")
      temporary.replace(path)

  def _run_reference_warmup(self) -> None:
    from mjlab.tasks.pupper_skate.reference_learning import run_reference_critic_warmup

    progress = self._reference_warmup
    if progress["complete"] or not progress["requested_iterations"]:
      return
    if self._reference_actor_updates:
      raise ValueError("Cannot warm up the critic after actor PPO has begun")
    before = progress["completed_iterations"]
    remaining = progress["requested_iterations"] - before
    if remaining <= 0:
      raise ValueError("Incomplete warmup checkpoint has no remaining iterations")
    log_dir = getattr(self.logger, "log_dir", None)

    def record(report: dict) -> None:
      progress["completed_iterations"] = report["completed_iterations"]
      self._write_warmup_report(report)
      # Do not save the last callback as complete: normalizers are frozen only
      # after the helper returns successfully and restores the optimizer rates.
      completed = progress["completed_iterations"]
      if (
        log_dir
        and completed < progress["requested_iterations"]
        and completed % self.cfg["save_interval"] == 0
      ):
        self.save(str(Path(log_dir) / f"reference_warmup_{completed}.pt"))

    try:
      report = run_reference_critic_warmup(
        self,
        remaining,
        freeze_normalizers=self._reference_freeze_normalizers,
        completed_iterations=before,
        on_iteration=record,
      )
    except BaseException as exc:
      self._reference_warmup_failed = True
      report = getattr(
        exc,
        "report",
        getattr(
          exc, "reference_warmup_report", {"status": "failed", "error": str(exc)}
        ),
      )
      self._write_warmup_report(report)
      raise
    progress.update(
      completed_iterations=report["completed_iterations"],
      complete=True,
      normalizers_frozen=report["normalizers_frozen"],
    )
    self._write_warmup_report(report)
    if log_dir:
      self.save(str(Path(log_dir) / "reference_warmup_complete.pt"))

  def learn(
    self, num_learning_iterations: int, init_at_random_ep_len: bool = False
  ) -> None:
    # The generic trainer requests random episode ages. A finite reference
    # skill must keep its complete horizon aligned with reference tick zero.
    if (
      self._configured_mount_training_contract is None
      and self._loaded_mount_training_infos
    ):
      raise RuntimeError(
        "Resuming constrained mount training requires the mount training entrypoint"
      )
    reference = self._mount_reference_contract is not None
    if not reference and self._configured_mount_training_contract is None:
      return super().learn(num_learning_iterations, init_at_random_ep_len)
    if self._reference_warmup_failed:
      raise RuntimeError("Reference warmup failed; reload a valid checkpoint")
    if self._reference_partial_load:
      raise RuntimeError(
        "Reference learning requires a full actor/critic/optimizer/iteration load"
      )
    if reference:
      self._run_reference_warmup()
    self._reference_actor_learning = True
    original_update = self.alg.update

    def counted_update():
      result = original_update()
      # RSL's checkpoint iteration is a zero-based label and is reused on
      # resume. Count actual returned PPO updates independently of that label.
      if reference:
        self._reference_actor_updates += 1
      if self._configured_mount_training_contract is not None:
        self._mount_contract_actor_updates += 1
      return result

    setattr(self.alg, "update", counted_update)  # noqa: B010 -- temporary bound-method wrapper
    try:
      return super().learn(
        num_learning_iterations, False if reference else init_at_random_ep_len
      )
    finally:
      setattr(self.alg, "update", original_update)  # noqa: B010
      self._reference_actor_learning = False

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
    # Check before super.load mutates actor, critic, optimizer or environment
    # counters. The same 960/12 tensor shapes do not imply compatible semantics.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    validate_mount_checkpoint_contract(checkpoint, self._mount_reference_contract)
    saved_infos = checkpoint.get("infos") or {}
    training_infos = _saved_mount_training_infos(saved_infos)
    if self._mount_reference_contract is not None:
      _validate_reference_progress(saved_infos)
      progress = saved_infos.get("reference_critic_warmup")
      if (
        progress
        and progress["requested_iterations"] > progress["completed_iterations"]
        and self._freeze_actor_normalizer
      ):
        raise ValueError("Resumed reference warmup calibrates both normalizers")
      if (
        progress
        and progress["completed_iterations"]
        and self._reference_warmup_requested
        not in (0, progress["requested_iterations"])
      ):
        raise ValueError("Cannot change a checkpoint's reference warmup target")
    infos = super().load(path, load_cfg, strict, map_location)
    if self._mount_reference_contract is not None:
      self._reference_partial_load = load_cfg is not None and not all(
        load_cfg.get(key, False)
        for key in ("actor", "critic", "optimizer", "iteration")
      )
      progress = saved_infos.get("reference_critic_warmup")
      if progress:
        self._reference_warmup = copy.deepcopy(progress)
        if not progress["completed_iterations"] and self._reference_warmup_requested:
          self._reference_warmup["requested_iterations"] = (
            self._reference_warmup_requested
          )
          self._reference_warmup["freeze_normalizers_after_warmup"] = (
            self._reference_freeze_normalizers
          )
      else:
        self._reference_warmup = {
          "schema_version": 1,
          "requested_iterations": self._reference_warmup_requested,
          "completed_iterations": 0,
          "complete": False,
          "normalizers_frozen": False,
          "freeze_normalizers_after_warmup": self._reference_freeze_normalizers,
        }
      self._reference_freeze_normalizers = self._reference_warmup.get(
        "freeze_normalizers_after_warmup", self._reference_freeze_normalizers
      )
      for model, default_until in zip(
        (self.alg.actor, self.alg.critic),
        self._reference_normalizer_defaults,
        strict=True,
      ):
        if isinstance(model.obs_normalizer, EmpiricalNormalization):
          model.obs_normalizer.until = (
            0 if self._reference_warmup["normalizers_frozen"] else default_until
          )
      state = saved_infos.get("reference_training_state", {})
      self._reference_actor_updates = state.get("actor_updates_completed", 0)
      if self._mount_learning_rate is None and "scheduler_learning_rate" in state:
        self.alg.learning_rate = state["scheduler_learning_rate"]
      self._reference_warmup_failed = False
    self._loaded_mount_training_infos = training_infos
    self._mount_training_source_sha = hashlib.sha256(
      Path(path).read_bytes()
    ).hexdigest()
    self._mount_contract_actor_updates = 0
    self._mount_contract_warmup_at_load = self._reference_warmup["completed_iterations"]
    # Deliberate overrides survive saved variance and optimizer learning rates;
    # the normalizer's `until` attribute is not serialized in state_dict.
    # Do not replace parameters or clear the restored optimizer.
    self._apply_mount_overrides()
    return infos
