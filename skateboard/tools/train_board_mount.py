"""Train one explicit stage of board-aware Pupper mounting, entirely in simulation.

Later stages require an exact checkpoint. Stage advancement and full-floor
qualification belong to the separate first-episode audit, never training return.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import time
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnvCfg
  from mjlab.tasks.pupper_skate.mdp.mount import MountTrainingContract

STAGES = {
  "settle_fixed": "Mjlab-SkateSplit-MountBoardSettle-Pupper-v3",
  "one_foot_fixed": "Mjlab-SkateSplit-MountBoardOneFoot-Pupper-v3",
  "floor_fixed": "Mjlab-SkateSplit-MountBoardFixed-Pupper-v3",
  "floor_free": "Mjlab-SkateSplit-MountBoard-Pupper-v3",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--stage", choices=STAGES, required=True)
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--checkpoint", type=Path)
  parser.add_argument("--checkpoint-sha256")
  parser.add_argument("--checkpoint-archive-dir", type=Path)
  parser.add_argument("--iterations", type=int)
  parser.add_argument("--num-envs", type=int, default=2048)
  parser.add_argument("--seed", type=int, default=10)
  parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
  parser.add_argument("--save-interval", type=int, default=50)
  parser.add_argument("--easier-start-fraction", type=float, default=0.0)
  parser.add_argument(
    "--reset-profile",
    choices=(
      "near_goal_80_10_10_v1",
      "floor_rehearsal_10_10_80_v1",
      "floor_rehearsal_20_10_70_v1",
    ),
  )
  parser.add_argument("--allow-reset-profile-migration", action="store_true")
  parser.add_argument("--allow-reset-profile-transition", action="store_true")
  parser.add_argument("--reset-profile-transition-proof", type=Path)
  parser.add_argument("--reset-profile-transition-proof-sha256")
  parser.add_argument("--action-std", type=float)
  parser.add_argument("--learning-rate", type=float)
  parser.add_argument("--readiness-objective", action="store_true")
  parser.add_argument("--ground-landing-objective", action="store_true")
  parser.add_argument("--allow-readiness-v1-migration", action="store_true")
  parser.add_argument(
    "--readiness-pose-lambda",
    type=float,
    help="Required with --readiness-objective; finite [0,11), including explicit 0",
  )
  modes = parser.add_mutually_exclusive_group()
  modes.add_argument("--smoke-test", action="store_true")
  modes.add_argument("--initialize-only", action="store_true")
  parser.add_argument("--from-scratch", action="store_true")
  args = parser.parse_args(argv)
  rehearsal = args.reset_profile in (
    "floor_rehearsal_10_10_80_v1",
    "floor_rehearsal_20_10_70_v1",
  )
  transition_fields = (
    args.allow_reset_profile_transition,
    args.reset_profile_transition_proof is not None,
    args.reset_profile_transition_proof_sha256 is not None,
  )
  if any(transition_fields) and not all(transition_fields):
    parser.error(
      "Profile transition requires explicit flag, independent proof path and proof SHA"
    )
  if args.allow_reset_profile_transition and not rehearsal:
    parser.error("Profile transition requires an explicit floor-rehearsal target")
  if rehearsal and (
    args.allow_reset_profile_migration or args.allow_readiness_v1_migration
  ):
    parser.error(
      "Floor rehearsal retains the v2 objective and cannot repeat legacy migrations"
    )
  if rehearsal and args.iterations is None and not args.smoke_test:
    parser.error("Floor rehearsal requires an explicitly selected --iterations count")
  if args.iterations is None:
    args.iterations = 500
  if args.reset_profile_transition_proof is not None:
    proof_path = args.reset_profile_transition_proof.resolve()
    proof_sha = args.reset_profile_transition_proof_sha256
    if not proof_path.is_file() or re.fullmatch(r"[0-9a-f]{64}", proof_sha) is None:
      parser.error("Transition proof requires an existing file and lowercase SHA256")
    if hashlib.sha256(proof_path.read_bytes()).hexdigest() != proof_sha:
      parser.error("Transition proof SHA does not match input bytes")
    args.reset_profile_transition_proof = proof_path
  if args.allow_reset_profile_migration and args.reset_profile is None:
    parser.error("--allow-reset-profile-migration requires --reset-profile")
  if args.reset_profile is not None and (
    args.stage != "floor_free"
    or args.easier_start_fraction != 0.0
    or not args.ground_landing_objective
    or args.checkpoint is None
    or args.checkpoint_sha256 is None
  ):
    parser.error(
      "Near-goal profile requires SHA-pinned floor_free v2 training with easier-start-fraction 0"
    )
  if args.checkpoint_sha256 is not None and (
    args.checkpoint is None
    or re.fullmatch(r"[0-9a-f]{64}", args.checkpoint_sha256) is None
  ):
    parser.error("--checkpoint-sha256 requires a checkpoint and lowercase SHA256")
  if args.allow_readiness_v1_migration and not (
    args.ground_landing_objective and args.checkpoint_sha256
  ):
    parser.error(
      "--allow-readiness-v1-migration requires ground objective and pinned SHA"
    )
  if args.ground_landing_objective and (
    not args.readiness_objective
    or args.readiness_pose_lambda != 2.0
    or args.checkpoint is None
    or args.checkpoint_sha256 is None
    or args.initialize_only
    or args.from_scratch
    or args.action_std is not None
    or args.learning_rate is not None
  ):
    parser.error(
      "Ground landing requires readiness lambda 2 and SHA-pinned full native input; "
      "fresh initialization and optimizer/distribution overrides are forbidden"
    )
  if args.readiness_objective != (args.readiness_pose_lambda is not None):
    parser.error(
      "--readiness-objective and --readiness-pose-lambda are required together"
    )
  if args.readiness_pose_lambda is not None and (
    not math.isfinite(args.readiness_pose_lambda)
    or not 0 <= args.readiness_pose_lambda < 11
  ):
    parser.error("--readiness-pose-lambda must be finite in [0,11)")
  for name in ("iterations", "num_envs", "save_interval"):
    if getattr(args, name) < 1:
      parser.error(f"--{name.replace('_', '-')} must be positive")
  for name in ("action_std", "learning_rate"):
    value = getattr(args, name)
    if value is not None and (not math.isfinite(value) or value <= 0):
      parser.error(f"--{name.replace('_', '-')} must be finite and positive")
  if not math.isfinite(args.easier_start_fraction) or not (
    0 <= args.easier_start_fraction < 1
  ):
    parser.error("--easier-start-fraction must be finite in [0, 1)")
  if args.stage == "settle_fixed" and args.easier_start_fraction:
    parser.error("settle_fixed has no earlier curriculum stage")
  if args.initialize_only and args.checkpoint:
    parser.error("--initialize-only creates a fresh constant-stance comparator")
  if args.checkpoint:
    args.checkpoint = args.checkpoint.resolve()
    if not args.checkpoint.is_file():
      parser.error("--checkpoint must name an existing exact file")
    if args.checkpoint_sha256 is not None and (
      hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != args.checkpoint_sha256
    ):
      parser.error("--checkpoint-sha256 does not match the input bytes")
  if (
    args.stage != "settle_fixed"
    and not args.checkpoint
    and not args.smoke_test
    and not args.initialize_only
    and not args.from_scratch
  ):
    parser.error("later stages require --checkpoint or explicit --from-scratch")
  args.output_dir = args.output_dir.resolve()
  if args.checkpoint_archive_dir:
    args.checkpoint_archive_dir = args.checkpoint_archive_dir.resolve()
  return args


def write_json(path: Path, value: dict) -> None:
  temporary = path.with_suffix(path.suffix + ".tmp")
  temporary.write_text(json.dumps(value, indent=2) + "\n")
  temporary.replace(path)


def configure_training_constraints(
  cfg: ManagerBasedRlEnvCfg, task_id: str
) -> tuple[ManagerBasedRlEnvCfg, MountTrainingContract]:
  """Install the unchanged measured-q failure before the success decision."""
  from copy import deepcopy

  from mjlab.managers.termination_manager import TerminationTermCfg
  from mjlab.tasks.pupper_skate.mdp import mount

  if task_id not in STAGES.values():
    raise ValueError("Expected a board-aware mounting task")
  name = "mount_joint_limit_violation"
  if name in cfg.terminations or list(cfg.terminations)[-1] != "mount_success":
    raise ValueError("Expected an unconstrained task with success ordered last")
  configured = deepcopy(cfg)
  success = configured.terminations.pop("mount_success")
  if success.func is not mount.mount_success or success.time_out:
    raise ValueError("Unexpected mount success semantics")
  configured.terminations[name] = TerminationTermCfg(
    func=mount.mount_joint_limit_violation, time_out=False
  )
  configured.terminations["mount_success"] = success
  metadata = mount.mount_training_contract_metadata(
    task_id, float(configured.rewards["mount_failure"].weight)
  )
  return configured, metadata


def source_fingerprint() -> str:
  root = Path(__file__).resolve().parents[2]
  files = [Path(__file__).resolve()]
  files += list((root / "src/mjlab/tasks/pupper_skate").rglob("*.py"))
  files += [root / "src/mjlab/scripts/export_pupper_policy.py"]
  digest = hashlib.sha256()
  for path in sorted(files):
    digest.update(path.relative_to(root).as_posix().encode() + b"\0")
    digest.update(path.read_bytes())
  return digest.hexdigest()


def readiness_smoke_evidence(env, objective: dict, policy_steps: int) -> dict:
  """Check the installed live term without taking additional environment steps."""
  import torch

  from mjlab.tasks.pupper_skate.board_ground_landing import ground_landing_objective
  from mjlab.tasks.pupper_skate.mdp.mount_ground_landing import (
    mount_ground_landing_success,
    validate_ground_landing_configuration,
  )
  from mjlab.tasks.pupper_skate.mdp.mount_readiness import (
    mount_readiness_success,
    validate_readiness_configuration,
  )

  is_ground = objective == ground_landing_objective()
  validator = (
    validate_ground_landing_configuration
    if is_ground
    else validate_readiness_configuration
  )
  validator(env.cfg, objective, gamma=objective["gamma"])
  term = env.termination_manager.get_term_cfg("mount_success").func
  expected_class = (
    mount_ground_landing_success if is_ground else mount_readiness_success
  )
  if not isinstance(term, expected_class) or policy_steps != 10:
    raise RuntimeError(
      "Readiness smoke requires the live dual-dwell term and 10 controls"
    )
  timers = (
    (term.stable_time, term.guard_time, term.foot_time)
    if is_ground
    else (term.stable_time, term.guard_time)
  )
  for timer in timers:
    if timer.shape != (env.num_envs,) or not torch.isfinite(timer).all():
      raise RuntimeError("Readiness smoke found invalid live dwell timers")
  return {
    "installed_success_class": f"{type(term).__module__}.{type(term).__name__}",
    "physical_dwell_s": objective["physical_dwell_s"],
    "guard_dwell_s": objective["guard_dwell_s"],
    "pose_lambda": objective["pose_lambda"],
    "objective_version": objective["version"],
    "foot_dwell_s": objective.get("ground_foot_dwell_s"),
    "num_envs": env.num_envs,
    "policy_steps": policy_steps,
    "ppo_updates": 0,
    "scope": "runtime_installation_check_not_learning_or_qualification",
  }


def main(argv: list[str] | None = None) -> None:
  args = parse_args(argv)
  if args.device == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["FORCE_CPU"] = "1"
  transition_proof = None
  if args.allow_reset_profile_transition:
    from mjlab.tasks.pupper_skate.board_profile_source_proof import (
      load_independent_profile_proof,
    )

    transition_proof = load_independent_profile_proof(
      args.reset_profile_transition_proof, args.reset_profile_transition_proof_sha256
    )
  import torch

  import mjlab.tasks  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.scripts.export_pupper_policy import ExportConfig, run_export
  from mjlab.scripts.train import TrainConfig, run_train
  from mjlab.tasks.pupper_skate.board_aware_rl import BoardAwareMountRunnerCfg
  from mjlab.tasks.registry import load_runner_cls
  from mjlab.utils.os import dump_yaml

  if args.device == "cpu":
    torch.set_num_threads(2)
  elif not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable; use a Slurm GPU allocation")
  elif not os.environ.get("CUDA_VISIBLE_DEVICES"):
    if os.environ.get("SLURM_JOB_ID"):
      raise RuntimeError("Slurm did not provide CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

  output = args.output_dir
  output.mkdir(parents=True, exist_ok=True)
  if any(output.iterdir()):
    raise FileExistsError("Use a fresh output directory for each stage or resume")
  task = STAGES[args.stage]
  cfg = TrainConfig.from_task(task)
  env_cfg, constraint = configure_training_constraints(cfg.env, task)
  readiness = None
  if args.ground_landing_objective:
    from mjlab.tasks.pupper_skate.mdp.mount_ground_landing import (
      configure_ground_landing_objective,
    )

    env_cfg, readiness = configure_ground_landing_objective(
      env_cfg, gamma=cfg.agent.algorithm.gamma
    )
  elif args.readiness_objective:
    from mjlab.tasks.pupper_skate.mdp.mount_readiness import (
      configure_readiness_objective,
    )

    env_cfg, readiness = configure_readiness_objective(
      env_cfg, pose_lambda=args.readiness_pose_lambda, gamma=cfg.agent.algorithm.gamma
    )
  cfg = replace(cfg, env=env_cfg)
  cfg.env.scene.num_envs = args.num_envs
  cfg.env.seed = cfg.agent.seed = args.seed
  cfg.env.events["reset_mount"].params["easier_start_fraction"] = (
    args.easier_start_fraction
  )
  profile = None
  if args.reset_profile is not None:
    from mjlab.tasks.pupper_skate.board_reset_profile import reset_profile
    from mjlab.tasks.pupper_skate.mdp.mount_curriculum import (
      validate_reset_profile_configuration,
    )

    profile = reset_profile(args.reset_profile)
    cfg.env.events["reset_mount"].params["reset_profile"] = profile
    validate_reset_profile_configuration(cfg.env, profile)
  agent = cfg.agent
  if not isinstance(agent, BoardAwareMountRunnerCfg):
    raise TypeError("Board-aware task requires its versioned runner")
  agent.max_iterations = args.iterations
  agent.save_interval = min(args.save_interval, args.iterations)
  agent.logger = "tensorboard"
  agent.upload_model = False
  agent.mount_training_contract = constraint
  if readiness is not None:
    agent.board_mount_readiness_objective = readiness
  if args.ground_landing_objective:
    agent.allow_readiness_v1_migration = args.allow_readiness_v1_migration
  if args.checkpoint_sha256 is not None:
    agent.readiness_checkpoint_sha256 = args.checkpoint_sha256
  if profile is not None:
    agent.board_mount_reset_profile = profile
    agent.allow_reset_profile_migration = args.allow_reset_profile_migration
    agent.allow_reset_profile_transition = args.allow_reset_profile_transition
    agent.reset_profile_transition_proof = transition_proof
    agent.reset_profile_transition_proof_sha256 = (
      args.reset_profile_transition_proof_sha256
    )
    agent.board_mount_exposure_path = str(output / "training_exposure.json")
  agent.checkpoint_archive_dir = (
    str(args.checkpoint_archive_dir) if args.checkpoint_archive_dir else None
  )
  if args.action_std is not None:
    agent.action_std = args.action_std
  if args.learning_rate is not None:
    agent.algorithm.learning_rate = args.learning_rate
    agent.learning_rate_override = args.learning_rate
  if args.checkpoint:
    resume = output / "resume_input.pt"
    shutil.copy2(args.checkpoint, resume)
    agent.resume = True
    agent.load_run = re.escape(output.name) + "$"
    agent.load_checkpoint = re.escape(resume.name) + "$"

  metadata = {
    "task": task,
    "stage": args.stage,
    "method": "board_aware_direct_feedback_reverse_curriculum",
    "status": "initializing",
    "learning_iterations_requested": (
      0 if args.initialize_only or args.smoke_test else args.iterations
    ),
    "num_envs": args.num_envs,
    "num_steps_per_env": agent.num_steps_per_env,
    "seed": args.seed,
    "easier_start_fraction": args.easier_start_fraction,
    "checkpoint_input": str(args.checkpoint) if args.checkpoint else None,
    "checkpoint_input_sha256": (
      hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
      if args.checkpoint
      else None
    ),
    "source_sha256": source_fingerprint(),
    "mount_training_contract": constraint,
    "actor_measurement_source": "simulated_board_pose_kinematics_and_contacts",
    "hardware_qualified": False,
    "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    "started_utc": datetime.now(timezone.utc).isoformat(),
  }
  if readiness is not None:
    metadata["board_mount_readiness_objective"] = readiness
  if args.ground_landing_objective:
    metadata["objective_migration"] = {
      "allow_readiness_v1_migration": args.allow_readiness_v1_migration,
      "checkpoint_sha256_required": args.checkpoint_sha256,
      "load_mode": "full_native_actor_critic_optimizer_iteration_normalizers",
      "optimizer_and_distribution_overrides": False,
    }
  if profile is not None:
    metadata["reset_profile"] = profile
    metadata["reset_profile_migration"] = {
      "allowed": args.allow_reset_profile_migration,
      "checkpoint_sha256_required": args.checkpoint_sha256,
      "training_exposure_window_updates": 100,
    }
  if transition_proof is not None:
    metadata["reset_profile_transition"] = {
      "allowed": True,
      "checkpoint_sha256_required": args.checkpoint_sha256,
      "independent_proof_sha256": args.reset_profile_transition_proof_sha256,
      "source_profile": "near_goal_80_10_10_v1",
      "target_profile": args.reset_profile,
    }
  write_json(output / "run.json", metadata)
  started, cpu_started = time.perf_counter(), time.process_time()
  env = None
  try:
    if args.smoke_test or args.initialize_only:
      cfg.env.scene.num_envs = min(args.num_envs, 2) if args.smoke_test else 1
      metadata["effective_num_envs"] = cfg.env.scene.num_envs
      raw = ManagerBasedRlEnv(cfg.env, device=args.device)
      env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
      runner_cls = load_runner_cls(task)
      if runner_cls is None:
        raise TypeError("Missing board-aware runner registration")
      dump_yaml(output / "params/env.yaml", asdict(cfg.env))
      dump_yaml(output / "params/agent.yaml", asdict(agent))
      runner = runner_cls(env, asdict(agent), str(output), args.device)
      if args.checkpoint:
        runner.load(str(output / "resume_input.pt"))
      policy = runner.get_inference_policy(device=args.device)
      observations = env.get_observations()
      if observations["actor"].shape != (raw.num_envs, 268):
        raise RuntimeError("Board-aware actor contract must be 67 x 4")
      if args.smoke_test:
        with torch.no_grad():
          for _ in range(10):
            actions = policy(observations)
            observations, rewards, _, _ = env.step(actions)
            actor_frame = observations["actor"]
            if not isinstance(actor_frame, torch.Tensor):
              raise RuntimeError("Board-aware actor observations must be tensors")
            if not torch.isfinite(actor_frame).all() or not (
              torch.isfinite(rewards).all()
            ):
              raise RuntimeError("Nonfinite board-aware smoke-test state")
        metadata.update(
          status="smoke_passed",
          policy_steps=10,
          physics_substeps_per_environment=10 * cfg.env.decimation,
          transitions=10 * raw.num_envs,
          ppo_updates=0,
        )
        if readiness is not None:
          metadata["readiness_runtime_smoke"] = readiness_smoke_evidence(
            raw, readiness, policy_steps=10
          )
        if profile is not None:
          labels = raw._board_mount_reset_stage
          counts = raw._board_mount_reset_counts
          if (
            labels.shape != (raw.num_envs,)
            or not torch.isin(labels, labels.new_tensor([0, 1, 2])).all()
          ):
            raise RuntimeError("Invalid actual near-goal smoke reset labels")
          if raw.scene["board"].is_fixed_base:
            raise RuntimeError("Near-goal smoke requires the actual free board")
          metadata["reset_profile_runtime_smoke"] = {
            "reset_stage_per_world": labels.cpu().tolist(),
            "reset_counts_by_stage": counts.cpu().tolist(),
            "board_is_fixed_base": False,
            "scope": "sampler_installation_check_not_distribution_or_behavioral_proof",
          }
        write_json(output / "smoke.json", dict(metadata))
      else:
        checkpoint = output / "model_0.pt"
        runner.save(str(checkpoint), infos=dict(metadata))
        metadata.update(
          status="initialized_untrained_constant_stance",
          ppo_updates=0,
          physics_steps=0,
          checkpoint_output=str(checkpoint),
          checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        )
      env.close()
      env = None
      if args.initialize_only:
        run_export(
          task,
          ExportConfig(
            checkpoint_file=str(output / "model_0.pt"),
            output=str(output / "policy.json"),
            device=args.device,
          ),
        )
    else:
      metadata["status"] = "training"
      write_json(output / "run.json", metadata)
      run_train(task, cfg, output)
      checkpoints = sorted(
        output.glob("model_*.pt"), key=lambda p: int(p.stem.removeprefix("model_"))
      )
      if not checkpoints:
        raise RuntimeError("Training produced no native checkpoint")
      if args.ground_landing_objective:
        proof = json.loads(checkpoints[-1].with_suffix(".proof.json").read_text())
        if (
          proof["checkpoint_sha256"]
          != hashlib.sha256(checkpoints[-1].read_bytes()).hexdigest()
        ):
          raise RuntimeError("Final native proof does not match saved checkpoint bytes")
        metadata["final_native_state"] = proof
        if args.reset_profile in (
          "floor_rehearsal_10_10_80_v1",
          "floor_rehearsal_20_10_70_v1",
        ):
          native_proof_path = checkpoints[-1].with_suffix(".proof.json")
          metadata["native_proof"] = {
            "path": str(native_proof_path),
            "sha256": hashlib.sha256(native_proof_path.read_bytes()).hexdigest(),
          }
        if profile is not None:
          if proof.get("reset_profile_state", {}).get("configured_profile") != profile:
            raise RuntimeError("Final native proof lost the selected reset profile")
          exposure_path = output / "training_exposure.json"
          metadata["training_exposure"] = {
            "path": str(exposure_path),
            "sha256": hashlib.sha256(exposure_path.read_bytes()).hexdigest(),
          }
      run_export(
        task,
        ExportConfig(
          checkpoint_file=str(checkpoints[-1]),
          output=str(output / "policy.json"),
          device=args.device,
        ),
      )
      metadata.update(
        status="trained_unaudited",
        checkpoint_output=str(checkpoints[-1]),
        checkpoint_sha256=hashlib.sha256(checkpoints[-1].read_bytes()).hexdigest(),
      )
    if (output / "policy.json").exists():
      exported = json.loads((output / "policy.json").read_text())
      if (
        exported.get("contract_version") != 4
        or exported.get("mount_skill", {}).get("schema_version") != 3
      ):
        raise RuntimeError("Export lost the board-aware policy contract")
      metadata["policy_sha256"] = hashlib.sha256(
        (output / "policy.json").read_bytes()
      ).hexdigest()
  except BaseException as exc:
    metadata.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    raise
  finally:
    if env is not None:
      env.close()
    metadata.update(
      wall_s=time.perf_counter() - started,
      process_cpu_s=time.process_time() - cpu_started,
      finished_utc=datetime.now(timezone.utc).isoformat(),
    )
    write_json(output / "run.json", metadata)
  print(json.dumps({"status": metadata["status"], "output": str(output)}), flush=True)


if __name__ == "__main__":
  main()
