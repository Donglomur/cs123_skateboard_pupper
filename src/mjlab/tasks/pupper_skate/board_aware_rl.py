"""Board-aware mounting PPO, versioned checkpoints, and native-order export.

The fresh actor holds the canonical split target. That initialized comparator
is not a learned mounting skill. All four curriculum stages share one actor
interface, while checkpoint provenance records the source and current stages.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import torch
from packaging.version import parse
from rsl_rl.env import VecEnv
from rsl_rl.models import MLPModel
from rsl_rl.modules import GaussianDistribution
from torch import nn

from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import (
  DEFAULT_POSE,
  JOINT_NAMES,
  SKATE_SPLIT_POSE,
)
from mjlab.rl import RslRlModelCfg, RslRlPpoAlgorithmCfg
from mjlab.rl.runner import MjlabOnPolicyRunner
from mjlab.tasks.pupper.export import json_forward
from mjlab.tasks.pupper_skate.board_aware_objective import (
  READINESS_KEY,
  ReadinessObjectiveProvenance,
)
from mjlab.tasks.pupper_skate.board_aware_provenance import (
  BOARD_MOUNT_STAGES,
  board_training_status,
  validate_board_training_state,
)
from mjlab.tasks.pupper_skate.board_aware_provenance import (
  record_supervised_initialization as record_supervised_provenance,
)
from mjlab.tasks.pupper_skate.mdp.mount_board_aware import (
  BOARD_AWARE_ACTION_SCALE,
  BOARD_AWARE_FRAME_DIM,
  BOARD_AWARE_HISTORY,
  BoardAwareMountAction,
  mount_board_aware_actor_obs,
  validate_board_aware_mount_metadata,
)
from mjlab.tasks.pupper_skate.rl import MountOnPolicyRunner, MountRunnerCfg


class _PrecisionBackend(Protocol):
  fp32_precision: str
  allow_tf32: bool


@dataclass
class BoardAwareMountRunnerCfg(MountRunnerCfg):
  initialize_board_stance: bool = True
  """Initialize only a fresh output head; checkpoint loading replaces its values."""
  checkpoint_archive_dir: str | None = None
  """Owned run directory for atomic durable copies; no checkpoints are deleted."""
  board_mount_readiness_objective: dict | None = None
  """Explicit opt-in training recipe. No readiness coefficient is selected by default."""
  allow_readiness_v1_migration: bool = False
  """One explicit full-native v1 λ2 to first-event landing transition."""
  readiness_checkpoint_sha256: str | None = None
  """Expected bytes of the full native input, checked before loading parameters."""
  board_mount_reset_profile: dict | None = None
  allow_reset_profile_migration: bool = False
  allow_reset_profile_transition: bool = False
  reset_profile_transition_proof: dict | None = None
  reset_profile_transition_proof_sha256: str | None = None
  board_mount_frozen_probe: bool = False
  """Full native diagnostic load with original v1 termination; cannot learn/save."""
  board_mount_exposure_path: str | None = None


def board_aware_mount_runner_cfg(stage: str) -> BoardAwareMountRunnerCfg:
  if stage not in BOARD_MOUNT_STAGES:
    raise ValueError(f"Unknown board-aware mounting stage: {stage!r}")
  return BoardAwareMountRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      # Keep physical actor coordinates fixed when transferring curriculum stages.
      obs_normalization=False,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 0.1,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      gamma=0.99,
      lam=0.95,
      learning_rate=3e-4,
      entropy_coef=0.005,
      num_learning_epochs=5,
      num_mini_batches=4,
      desired_kl=0.01,
      schedule="adaptive",
    ),
    experiment_name=f"pupper_board_mount_{stage}",
    num_steps_per_env=32,
    save_interval=50,
    max_iterations=500,
  )


def board_aware_curriculum_stage(env) -> str:
  event = env.cfg.events.get("reset_mount")
  stage = event.params.get("curriculum_stage") if event is not None else None
  if stage not in BOARD_MOUNT_STAGES:
    raise ValueError("Board-aware environment must declare its curriculum stage")
  return stage


def board_aware_checkpoint_contract(env) -> dict:
  from mjlab.tasks.pupper_skate.board_aware_export import board_aware_export_metadata

  metadata = board_aware_export_metadata(env)
  if metadata is None:
    raise ValueError("Board-aware runner requires its observation/action providers")
  validate_board_aware_mount_metadata(metadata)
  limits = env.scene["robot"].data.joint_pos_limits[0].detach().cpu().tolist()
  return {
    "schema_version": 1,
    "contract_version": 4,
    "mount_skill_schema_version": 3,
    "task_family": "pupper_board_aware_mount",
    "action_provider": f"{BoardAwareMountAction.__module__}.{BoardAwareMountAction.__qualname__}",
    "observation_provider": f"{mount_board_aware_actor_obs.__module__}.{mount_board_aware_actor_obs.__qualname__}",
    "observation_action_metadata": metadata,
    "default_joint_pos": list(DEFAULT_POSE),
    "joint_pos_limits": limits,
  }


def _exact(actual: object, expected: object) -> bool:
  if type(actual) is not type(expected):
    return False
  if isinstance(expected, dict):
    assert isinstance(actual, dict)
    actual_fields = cast(dict[object, object], actual)
    expected_fields = cast(dict[object, object], expected)
    return actual_fields.keys() == expected_fields.keys() and all(
      _exact(actual_fields[key], value) for key, value in expected_fields.items()
    )
  if isinstance(expected, list):
    assert isinstance(actual, list)
    return len(actual) == len(expected) and all(
      _exact(a, b) for a, b in zip(actual, expected, strict=True)
    )
  return actual == expected


def initialize_board_stance_mean(actor: MLPModel) -> None:
  if not isinstance(actor.distribution, GaussianDistribution):
    raise ValueError("Board-aware mounting requires an unsquashed Gaussian actor")
  head = actor.mlp[-1]
  if (
    not isinstance(head, nn.Linear)
    or head.out_features != len(JOINT_NAMES)
    or head.bias is None
  ):
    raise ValueError("Board-aware actor requires a final biased 12-output linear layer")
  mean = (
    head.weight.new_tensor(SKATE_SPLIT_POSE) - head.weight.new_tensor(DEFAULT_POSE)
  ) / BOARD_AWARE_ACTION_SCALE
  with torch.no_grad():
    head.weight.zero_()
    head.bias.copy_(mean)


class BoardAwareMountOnPolicyRunner(MountOnPolicyRunner):
  """Separate family: stage transfer is allowed, legacy actor loading is not."""

  def __init__(
    self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device: str = "cpu"
  ) -> None:
    if train_cfg.get("initialize_board_stance", True) is not True:
      raise ValueError(
        "Fresh board-aware actors require canonical stance initialization"
      )
    if (
      train_cfg.get("initialize_split_mean")
      or train_cfg.get("initialize_zero_residual")
      or train_cfg.get("reference_critic_warmup_iterations", 0)
    ):
      raise ValueError(
        "Board-aware mounting cannot use legacy/reference initialization"
      )
    raw = getattr(env, "unwrapped", None)
    if (
      raw is None
      or raw.cfg.is_finite_horizon is not True
      or raw.cfg.episode_length_s != 15.0
    ):
      raise ValueError("Board-aware mounting requires the finite 15-second task")
    from mjlab.tasks.pupper_skate.board_aware_objective import readiness_objective
    from mjlab.tasks.pupper_skate.board_reset_provenance import ResetProfileProvenance
    from mjlab.tasks.pupper_skate.mdp.mount_curriculum import (
      validate_reset_profile_configuration,
    )
    from mjlab.tasks.pupper_skate.mdp.mount_readiness import (
      validate_readiness_configuration,
    )

    self._board_frozen_probe = train_cfg.get("board_mount_frozen_probe", False)
    if type(self._board_frozen_probe) is not bool:
      raise ValueError("Frozen probe selection must be boolean")
    self._board_reset_profile = ResetProfileProvenance(
      train_cfg.get("board_mount_reset_profile"),
      allow_profile_migration=train_cfg.get("allow_reset_profile_migration", False),
      checkpoint_sha256=train_cfg.get("readiness_checkpoint_sha256"),
      readonly_probe=self._board_frozen_probe,
      allow_profile_transition=train_cfg.get("allow_reset_profile_transition", False),
      transition_proof=train_cfg.get("reset_profile_transition_proof"),
      transition_proof_sha256=train_cfg.get("reset_profile_transition_proof_sha256"),
    )
    validate_reset_profile_configuration(raw.cfg, self._board_reset_profile.configured)
    self._board_exposure_path = train_cfg.get("board_mount_exposure_path")
    self._board_exposure = None
    if self._board_exposure_path is not None and (
      type(self._board_exposure_path) is not str
      or not self._board_exposure_path
      or self._board_reset_profile.configured is None
      or self._board_frozen_probe
    ):
      raise ValueError("Training exposure requires an explicit training reset profile")
    if self._board_frozen_probe and (
      train_cfg.get("board_mount_readiness_objective") != readiness_objective(2.0)
      or train_cfg.get("readiness_checkpoint_sha256") is None
      or self._board_reset_profile.configured is None
      or train_cfg.get("allow_readiness_v1_migration", False)
      or train_cfg.get("allow_reset_profile_migration", False)
      or train_cfg.get("allow_reset_profile_transition", False)
      or train_cfg.get("action_std") is not None
      or train_cfg.get("learning_rate_override") is not None
    ):
      raise ValueError(
        "Frozen probes require pinned full native input and unchanged v1 diagnostic objective"
      )

    self._board_readiness = ReadinessObjectiveProvenance(
      train_cfg.get("board_mount_readiness_objective"),
      allow_v1_migration=train_cfg.get("allow_readiness_v1_migration", False),
      checkpoint_sha256=train_cfg.get("readiness_checkpoint_sha256"),
    )
    from mjlab.tasks.pupper_skate.board_ground_landing import ground_landing_objective
    from mjlab.tasks.pupper_skate.mdp.mount_ground_landing import (
      validate_ground_landing_configuration,
    )

    validator = (
      validate_ground_landing_configuration
      if self._board_readiness.configured == ground_landing_objective()
      else validate_readiness_configuration
    )
    validator(
      raw.cfg, self._board_readiness.configured, gamma=train_cfg["algorithm"]["gamma"]
    )
    if self._board_readiness.configured == ground_landing_objective() and (
      train_cfg.get("action_std") is not None
      or train_cfg.get("learning_rate_override") is not None
    ):
      raise ValueError(
        "Ground landing preserves the full native distribution and learning rate"
      )
    if (
      self._board_reset_profile.configured is not None and not self._board_frozen_probe
    ):
      if self._board_readiness.configured != ground_landing_objective():
        raise ValueError("Near-goal acquisition requires the exact v2 objective")
    if self._board_readiness.configured is not None and not train_cfg.get(
      "mount_training_contract"
    ):
      raise ValueError("Readiness training requires the validated hard-limit contract")
    self._board_contract = board_aware_checkpoint_contract(raw)
    self._board_stage = board_aware_curriculum_stage(raw)
    self._board_policy_stage = self._board_stage
    self._board_actor_updates = 0
    self._board_updates_since_load = 0
    self._board_source_stage: str | None = None
    self._board_source_sha: str | None = None
    self._board_partial_load = False
    self._board_last_update_method = "baseline"
    self._board_bc_steps = 0
    self._board_bc_steps_since_load = 0
    self._board_supervised_initialization: dict | None = None
    self._board_archive_dir = train_cfg.get("checkpoint_archive_dir")
    if self._board_archive_dir is not None and (
      not isinstance(self._board_archive_dir, str) or not self._board_archive_dir
    ):
      raise ValueError("checkpoint_archive_dir must be a nonempty path string or None")
    super().__init__(env, train_cfg, log_dir, device)
    actor = self.alg.get_policy()
    first = next(
      module for module in actor.mlp.modules() if isinstance(module, nn.Linear)
    )
    if first.in_features != BOARD_AWARE_FRAME_DIM * BOARD_AWARE_HISTORY:
      raise ValueError("Board-aware actor requires exactly 67 x 4 inputs")
    initialize_board_stance_mean(actor)

  def board_aware_training_infos(self) -> dict:
    method = self._board_last_update_method
    if self._board_supervised_initialization is None:
      method = "baseline" if self._board_actor_updates == 0 else "ppo"
    state = {
      "schema_version": 2,
      "curriculum_stage": self._board_stage,
      "policy_stage": self._board_policy_stage,
      "source_checkpoint_stage": self._board_source_stage,
      "source_checkpoint_sha256": self._board_source_sha,
      "actor_updates_completed": self._board_actor_updates,
      "actor_updates_since_load": self._board_updates_since_load,
      "scheduler_learning_rate": float(self.alg.learning_rate),
      "status": board_training_status(method),
      "hardware_qualified": False,
      "last_update_method": method,
      "bc_optimizer_steps_completed": self._board_bc_steps,
      "bc_optimizer_steps_since_load": self._board_bc_steps_since_load,
      "supervised_initialization": self._board_supervised_initialization,
    }
    state = validate_board_training_state(state)
    values = {
      "board_aware_mount_contract": copy.deepcopy(self._board_contract),
      "board_aware_training_state": state,
    }
    values.update(self._board_readiness.infos(state))
    reset_profile = getattr(self, "_board_reset_profile", None)
    if reset_profile is not None:
      values.update(reset_profile.infos(state))
    return values

  def record_supervised_initialization(
    self, provenance: dict, optimizer_steps: int
  ) -> None:
    """Record a completed actor-MLP-only fit; do not fit or change PPO state.

    The caller verifies unchanged critic/distribution/normalizer/optimizer state.
    All PPO Adam moments are deliberately preserved, despite potential staleness.
    A full native load is required; this cannot promote a partial curriculum stage.
    """
    if getattr(self, "_board_frozen_probe", False):
      raise RuntimeError("Frozen probes cannot record training updates")
    if self._board_partial_load:
      raise RuntimeError("Supervised initialization requires a full checkpoint load")
    state = record_supervised_provenance(
      self.board_aware_training_infos()["board_aware_training_state"],
      provenance,
      optimizer_steps,
    )
    self._board_last_update_method = state["last_update_method"]
    self._board_bc_steps = state["bc_optimizer_steps_completed"]
    self._board_bc_steps_since_load = state["bc_optimizer_steps_since_load"]
    self._board_supervised_initialization = state["supervised_initialization"]

  def stamp_board_aware_policy(self, policy: dict) -> None:
    """Use the weights' actual stage, never relabel via an export task argument."""
    if policy.get("contract_version") != 4:
      raise ValueError("Board-aware provenance requires export contract 4")
    stage = self._board_policy_stage
    full_floor = stage in ("floor_fixed", "floor_free")
    policy["mount_skill"].update(
      stage=stage,
      full_floor_start=full_floor,
      fixed_board=stage != "floor_free",
      entry="manually_aligned_floor_stand"
      if full_floor
      else "curriculum_partial_start",
    )
    policy.update(self.board_aware_training_infos())

  def save(self, path: str, infos=None) -> None:
    if getattr(self, "_board_frozen_probe", False):
      raise RuntimeError("Frozen probes cannot save training checkpoints")
    if self._board_partial_load:
      raise RuntimeError(
        "Cannot save a partial board-aware checkpoint as a full training state"
      )
    training_infos = self.mount_training_contract_infos()
    if not training_infos and any(
      key in (infos or {})
      for key in ("mount_training_contract", "mount_training_contract_provenance")
    ):
      raise ValueError("Cannot stamp an unconfigured mount training objective")
    board_infos = self.board_aware_training_infos()
    if READINESS_KEY in (infos or {}) and READINESS_KEY not in board_infos:
      raise ValueError("Cannot stamp an unconfigured readiness objective")
    from mjlab.tasks.pupper_skate.board_reset_provenance import PROFILE_KEY

    if PROFILE_KEY in (infos or {}) and PROFILE_KEY not in board_infos:
      raise ValueError("Cannot stamp an unconfigured reset profile")
    values = {**(infos or {}), **training_infos, **board_infos}
    # Write native weights first, then the durable copy before optional exports.
    MjlabOnPolicyRunner.save(self, path, values)
    from mjlab.tasks.pupper_skate.board_reset_profile import REHEARSAL_PROFILE_NAMES

    rehearsal = (
      board_infos.get(PROFILE_KEY, {}).get("configured_profile", {}).get("name")
      in REHEARSAL_PROFILE_NAMES
    )
    durable_native = None
    if rehearsal and self._board_archive_dir is not None:
      from mjlab.tasks.pupper_skate.board_rehearsal_archive import archive_native

      durable_native = archive_native(path, self._board_archive_dir)
    proof = None
    if board_infos.get(READINESS_KEY, {}).get("schema_version") == 2:
      from mjlab.tasks.pupper_skate.board_ground_native_proof import native_state_proof

      proof = native_state_proof(
        training_state=board_infos["board_aware_training_state"],
        readiness_state=board_infos[READINESS_KEY],
        optimizer_state=self.alg.optimizer.state_dict(),
        common_step_counter=self.env.unwrapped.common_step_counter,
        native_iteration=self.current_learning_iteration,
        checkpoint_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        reset_profile_state=board_infos.get(PROFILE_KEY),
      )
      proof_path = Path(path).with_suffix(".proof.json")
      temporary_proof = proof_path.with_suffix(".json.tmp")
      temporary_proof.write_text(json.dumps(proof, indent=2) + "\n")
      temporary_proof.replace(proof_path)
    exposure = getattr(self, "_board_exposure", None)
    exposure_snapshot = None
    if exposure is not None:
      exposure_snapshot = exposure.flush()
    if durable_native is not None:
      from mjlab.tasks.pupper_skate.board_rehearsal_archive import archive_metadata

      archive_metadata(durable_native, proof, exposure_snapshot)
    if self._board_archive_dir is not None and not rehearsal:
      directory = Path(self._board_archive_dir)
      directory.mkdir(parents=True, exist_ok=True)
      target = directory / Path(path).name
      if target.resolve() != Path(path).resolve():
        descriptor, temporary = tempfile.mkstemp(
          prefix=f".{target.name}.", suffix=".tmp", dir=directory
        )
        os.close(descriptor)
        try:
          shutil.copyfile(path, temporary)
          with open(temporary, "rb") as stream:
            os.fsync(stream.fileno())
          os.replace(temporary, target)
        finally:
          Path(temporary).unlink(missing_ok=True)
    self._try_export()

  def load(
    self,
    path: str,
    load_cfg: dict | None = None,
    strict: bool = True,
    map_location: str | None = None,
  ) -> dict:
    actual_sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    expected_sha = self._board_readiness.checkpoint_sha256
    if expected_sha is not None and actual_sha != expected_sha:
      raise ValueError("Native checkpoint SHA does not match pinned input")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    infos = checkpoint.get("infos")
    if not isinstance(infos, dict) or not _exact(
      infos.get("board_aware_mount_contract"), self._board_contract
    ):
      raise ValueError(
        "Board-aware checkpoint observation/action/provider contract does not match"
      )
    state = validate_board_training_state(infos.get("board_aware_training_state"))
    partial = load_cfg is not None and not all(
      load_cfg.get(key, False) for key in ("actor", "critic", "optimizer", "iteration")
    )
    frozen_probe = getattr(self, "_board_frozen_probe", False)
    if frozen_probe and partial:
      raise ValueError("Frozen probes require a complete native load")
    readiness = self._board_readiness.prepare_load(
      infos, state, partial or frozen_probe, actual_sha256=actual_sha
    )
    from mjlab.tasks.pupper_skate.board_reset_provenance import ResetProfileProvenance

    reset_adapter = getattr(self, "_board_reset_profile", None)
    if reset_adapter is None:
      reset_adapter = self._board_reset_profile = ResetProfileProvenance()
    reset_profile = reset_adapter.prepare_load(
      infos, state, partial, actual_sha256=actual_sha
    )
    if frozen_probe or (
      self._board_readiness.configured is not None
      and self._board_readiness.configured["version"]
      != "physical_and_rider_readiness_v1"
    ):
      # Validate the already-deserialized native optimizer/counters without
      # constructing a replacement optimizer or editing any checkpoint state.
      from mjlab.tasks.pupper_skate.board_ground_native_proof import (
        validate_optimizer_counters,
      )

      census = validate_optimizer_counters(
        state,
        checkpoint["optimizer_state_dict"],
        infos.get("env_state", {}).get("common_step_counter"),
      )
      if reset_adapter.allow_profile_transition:
        from mjlab.tasks.pupper_skate.board_profile_source_proof import (
          validate_independent_profile_proof,
        )
        from mjlab.tasks.pupper_skate.board_reset_provenance import PROFILE_KEY

        validate_independent_profile_proof(
          reset_adapter.transition_proof,
          checkpoint_sha256=actual_sha,
          training_state=state,
          readiness_state=infos[READINESS_KEY],
          reset_profile_state=infos[PROFILE_KEY],
          optimizer_census=census,
          native_iteration=checkpoint["iter"],
        )
    loaded = super().load(path, load_cfg, strict, map_location)
    self._board_actor_updates = state["actor_updates_completed"]
    self._board_policy_stage = state["policy_stage"]
    self._board_updates_since_load = 0
    self._board_source_stage = state["policy_stage"]
    self._board_source_sha = actual_sha
    self._board_last_update_method = state["last_update_method"]
    self._board_bc_steps = state["bc_optimizer_steps_completed"]
    self._board_bc_steps_since_load = 0
    self._board_supervised_initialization = state["supervised_initialization"]
    self._board_partial_load = partial
    self._board_readiness.accept_load(readiness, partial or frozen_probe)
    reset_adapter.accept_load(reset_profile, partial)
    if self._mount_learning_rate is None:
      self.alg.learning_rate = state["scheduler_learning_rate"]
    return loaded

  def learn(
    self, num_learning_iterations: int, init_at_random_ep_len: bool = False
  ) -> None:
    del init_at_random_ep_len
    if getattr(self, "_board_frozen_probe", False):
      raise RuntimeError("Frozen probes cannot learn")
    if self._board_partial_load:
      raise RuntimeError(
        "Board-aware learning requires a full training checkpoint load"
      )
    if (
      self._board_readiness.configured is not None
      and self._board_readiness.configured["version"]
      != "physical_and_rider_readiness_v1"
      and self._board_readiness.loaded is None
    ):
      raise RuntimeError("Ground learning requires the selected full native load first")
    profile = getattr(self, "_board_reset_profile", None)
    if profile is not None and profile.configured is not None:
      if self._board_source_sha is None:
        raise RuntimeError(
          "Near-goal acquisition requires a full native checkpoint load"
        )
      if self._board_exposure_path is None:
        raise RuntimeError(
          "Near-goal acquisition requires bounded training exposure output"
        )
      from mjlab.tasks.pupper_skate.board_training_exposure import (
        TrainingExposureObserver,
      )

      self._board_exposure = TrainingExposureObserver(
        self.env.unwrapped, self._board_actor_updates, self._board_exposure_path
      )
      self._board_exposure.install()
    original = self.alg.update

    def counted_update():
      result = original()
      self._board_actor_updates += 1
      self._board_updates_since_load += 1
      self._board_policy_stage = self._board_stage
      self._board_last_update_method = "ppo"
      if getattr(self, "_board_exposure", None) is not None:
        self._board_exposure.completed_update(self._board_actor_updates)
      return result

    setattr(self.alg, "update", counted_update)  # noqa: B010 -- temporary method wrapper
    try:
      return super().learn(num_learning_iterations, False)
    finally:
      setattr(self.alg, "update", original)  # noqa: B010
      if getattr(self, "_board_exposure", None) is not None:
        self._board_exposure.close()

  def _export_deploy_json(self, out_dir: Path) -> None:
    from mjlab.tasks.pupper_skate.board_aware_export import (
      export_board_aware_policy_from_env,
    )

    raw = self.env.unwrapped
    cached = raw.obs_buf.get("actor")
    if not isinstance(cached, torch.Tensor):
      raise ValueError("Board-aware export requires cached actor observations")
    modes = [
      (module, module.training)
      for model in (self.alg.actor, self.alg.critic)
      for module in model.modules()
    ]
    modern = parse(torch.__version__.split("+")[0]) >= parse("2.9.0")
    precision_matmul = cast(_PrecisionBackend, torch.backends.cuda.matmul)
    precision_cudnn = cast(_PrecisionBackend, torch.backends.cudnn)
    modern_precision: tuple[str, str] | None = None
    legacy_precision: tuple[bool, bool] | None = None
    if modern:
      modern_precision = (
        precision_matmul.fp32_precision,
        precision_cudnn.fp32_precision,
      )
      precision_matmul.fp32_precision = "ieee"
      precision_cudnn.fp32_precision = "ieee"
    else:
      legacy_precision = (
        precision_matmul.allow_tf32,
        precision_cudnn.allow_tf32,
      )
      precision_matmul.allow_tf32 = False
      precision_cudnn.allow_tf32 = False
    try:
      self.alg.eval_mode()
      actor = self.alg.get_policy()
      policy = export_board_aware_policy_from_env(actor, raw)
      observations = cached[:512]
      with torch.no_grad():
        expected = actor.mlp(actor.obs_normalizer(observations)).detach().cpu().numpy()
      actual = json_forward(policy, observations.detach().cpu().numpy())
      error = float(np.abs(actual - expected).max())
      if not math.isfinite(error) or error >= 1e-3:
        raise RuntimeError(f"Board-aware export parity failed ({error:.2e})")
      policy.update(self.mount_training_contract_infos())
      self.stamp_board_aware_policy(policy)
    finally:
      for module, training in modes:
        module.training = training
      if modern:
        assert modern_precision is not None
        precision_matmul.fp32_precision = modern_precision[0]
        precision_cudnn.fp32_precision = modern_precision[1]
      else:
        assert legacy_precision is not None
        precision_matmul.allow_tf32 = legacy_precision[0]
        precision_cudnn.allow_tf32 = legacy_precision[1]
    out_dir.mkdir(parents=True, exist_ok=True)
    temporary = out_dir / "policy.json.tmp"
    temporary.write_text(json.dumps(policy) + "\n")
    temporary.replace(out_dir / "policy.json")
