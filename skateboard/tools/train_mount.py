"""Train one explicit stage of the teleoperated skateboard mounting curriculum.

Run from the repository root. Training is offline: this never connects to a
robot. A later stage resumes a mounting checkpoint, not a v6/v13 riding export.
Use --smoke-test to check the environment before committing a GPU allocation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnvCfg
  from mjlab.tasks.pupper_skate.mdp.mount import MountTrainingContract

STAGES = {
  "settle": "Mjlab-SkateSplit-MountSettle-Pupper-v3",
  "one-foot": "Mjlab-SkateSplit-MountOneFoot-Pupper-v3",
  "mount": "Mjlab-SkateSplit-Mount-Pupper-v3",
  "mount-reference": "Mjlab-SkateSplit-MountReference-Pupper-v3",
}


def configure_mount_training_constraints(
  cfg: ManagerBasedRlEnvCfg, *, task_id: str, training: bool
) -> tuple[ManagerBasedRlEnvCfg, MountTrainingContract]:
  """Copy a mount training config and make audit-invalid crossings terminal.

  Every mounting curriculum stage uses the same actual hard-limit audit. Apply
  its absorbing failure consistently to all four training stages, retaining
  existing rewards, physics, action targets, success dwell and evaluation
  configurations. Success must remain last so the current failure veto sees
  a crossing on the very step that would otherwise complete the dwell.
  """
  from copy import deepcopy

  from mjlab.managers.termination_manager import TerminationTermCfg
  from mjlab.tasks.pupper_skate.mdp import mount

  if training is not True:
    raise ValueError("Mount joint-limit constraints are training only")
  if task_id not in STAGES.values():
    raise ValueError("Joint-limit training constraints require a mounting task")
  name = "mount_joint_limit_violation"
  if name in cfg.terminations:
    raise ValueError("Mount joint-limit training constraints already configured")
  success = cfg.terminations.get("mount_success")
  failure = cfg.rewards.get("mount_failure")
  if (
    success is None
    or success.func is not mount.mount_success
    or success.time_out
    or list(cfg.terminations)[-1] != "mount_success"
  ):
    raise ValueError("Mount success must be the final non-timeout termination")
  if failure is None or failure.func is not mount.mount_failure:
    raise ValueError("Mount training requires its existing failure reward")
  configured = deepcopy(cfg)
  success = configured.terminations.pop("mount_success")
  configured.terminations[name] = TerminationTermCfg(
    func=mount.mount_joint_limit_violation, time_out=False
  )
  configured.terminations["mount_success"] = success
  metadata = mount.mount_training_contract_metadata(task_id, float(failure.weight))
  return configured, metadata


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--stage", choices=STAGES, required=True)
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--checkpoint", type=Path)
  parser.add_argument("--iterations", type=int, default=1500)
  parser.add_argument("--num-envs", type=int, default=2048)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
  parser.add_argument("--smoke-test", action="store_true")
  parser.add_argument(
    "--initialize-only",
    action="store_true",
    help="Reference task only: save/export the untrained zero-residual baseline; no PPO or rollout",
  )
  parser.add_argument("--from-scratch", action="store_true")
  parser.add_argument(
    "--initialize-split-mean",
    action="store_true",
    help="Start a fresh settle actor at the known split joint targets",
  )
  parser.add_argument(
    "--action-std",
    type=float,
    help="Reset exploration standard deviation, including after loading a checkpoint",
  )
  parser.add_argument(
    "--freeze-actor-normalizer",
    action="store_true",
    help="Keep a checkpoint's actor observation statistics fixed during fine-tuning",
  )
  parser.add_argument("--learning-rate", type=float)
  parser.add_argument("--learning-rate-schedule", choices=("fixed", "adaptive"))
  parser.add_argument("--learning-epochs", type=int)
  parser.add_argument("--num-steps-per-env", type=int)
  parser.add_argument("--num-mini-batches", type=int)
  parser.add_argument("--save-interval", type=int)
  parser.add_argument("--discount-factor", type=float)
  parser.add_argument("--entropy-coefficient", type=float)
  parser.add_argument("--desired-kl", type=float)
  parser.add_argument("--reference-critic-warmup-iterations", type=int, default=0)
  parser.add_argument(
    "--freeze-normalizers-after-warmup",
    action=argparse.BooleanOptionalAction,
    default=None,
    help="Reference training only: freeze actor and critic statistics after calibration",
  )
  parser.add_argument("--nominal-anchor-fraction", type=float, default=0.0)
  args = parser.parse_args(argv)
  if args.iterations < 1 or args.num_envs < 1:
    parser.error("--iterations and --num-envs must be positive")
  if args.initialize_only and (
    args.stage != "mount-reference" or args.checkpoint or args.smoke_test
  ):
    parser.error(
      "--initialize-only requires mount-reference, no checkpoint or smoke test"
    )
  if args.initialize_split_mean and (args.stage != "settle" or args.checkpoint):
    parser.error("--initialize-split-mean requires settle with no checkpoint")
  if args.action_std is not None and (
    not math.isfinite(args.action_std) or args.action_std <= 0
  ):
    parser.error("--action-std must be finite and positive")
  if args.freeze_actor_normalizer and args.checkpoint is None:
    parser.error("--freeze-actor-normalizer requires --checkpoint")
  if args.learning_rate is not None and (
    not math.isfinite(args.learning_rate) or args.learning_rate <= 0
  ):
    parser.error("--learning-rate must be finite and positive")
  if args.learning_epochs is not None and args.learning_epochs < 1:
    parser.error("--learning-epochs must be positive")
  for name in ("num_steps_per_env", "num_mini_batches", "save_interval"):
    value = getattr(args, name)
    if value is not None and value < 1:
      parser.error(f"--{name.replace('_', '-')} must be positive")
  if args.discount_factor is not None and not (
    math.isfinite(args.discount_factor) and 0 < args.discount_factor <= 1
  ):
    parser.error("--discount-factor must be finite and in (0, 1]")
  if args.entropy_coefficient is not None and not (
    math.isfinite(args.entropy_coefficient) and args.entropy_coefficient >= 0
  ):
    parser.error("--entropy-coefficient must be finite and nonnegative")
  if args.desired_kl is not None and not (
    math.isfinite(args.desired_kl) and args.desired_kl > 0
  ):
    parser.error("--desired-kl must be finite and positive")
  if args.reference_critic_warmup_iterations < 0:
    parser.error("--reference-critic-warmup-iterations must be nonnegative")
  if not (
    math.isfinite(args.nominal_anchor_fraction)
    and 0 <= args.nominal_anchor_fraction < 1
  ):
    parser.error("--nominal-anchor-fraction must be finite and in [0, 1)")
  if (args.reference_critic_warmup_iterations or args.nominal_anchor_fraction) and (
    args.stage != "mount-reference" or args.initialize_only or args.smoke_test
  ):
    parser.error("reference warmup/anchors are opt-in reference training only")
  if args.freeze_normalizers_after_warmup is not None and (
    args.stage != "mount-reference" or args.initialize_only or args.smoke_test
  ):
    parser.error("normalizer calibration options require reference training")
  if args.reference_critic_warmup_iterations and args.freeze_actor_normalizer:
    parser.error(
      "critic warmup calibrates both normalizers; use --freeze-normalizers-after-warmup"
    )
  if args.freeze_normalizers_after_warmup is None:
    args.freeze_normalizers_after_warmup = True
  if args.checkpoint is not None:
    args.checkpoint = args.checkpoint.resolve()
    if not args.checkpoint.is_file() or args.checkpoint.suffix != ".pt":
      parser.error("--checkpoint must be an existing mounting .pt checkpoint")
  if (
    args.stage != "settle"
    and args.checkpoint is None
    and not args.smoke_test
    and not args.initialize_only
    and not args.from_scratch
  ):
    parser.error("later stages need --checkpoint; use --from-scratch intentionally")
  args.output_dir = args.output_dir.resolve()
  return args


def write_json(path: Path, value: dict) -> None:
  temporary = path.with_suffix(path.suffix + ".tmp")
  temporary.write_text(json.dumps(value, indent=2) + "\n")
  temporary.replace(path)


def source_revision() -> str | None:
  try:
    return subprocess.check_output(
      ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
    ).strip()
  except (OSError, subprocess.CalledProcessError):
    return None


def source_fingerprint() -> str:
  """Identify the actual mounting code, including uncommitted new files."""
  root = Path(__file__).resolve().parents[2]
  files = [Path(__file__).resolve()]
  files.extend((root / "src/mjlab/tasks/pupper_skate").rglob("*.py"))
  data = root / "src/mjlab/tasks/pupper_skate/data"
  if data.is_dir():
    files.extend(path for path in data.iterdir() if path.suffix in (".json", ".npz"))
  digest = hashlib.sha256()
  for path in sorted(files):
    digest.update(str(path.relative_to(root)).encode())
    digest.update(b"\0")
    digest.update(path.read_bytes())
  return digest.hexdigest()


def initialize_reference_baseline(args: argparse.Namespace, task: str) -> None:
  """Create a portable scripted comparator without optimizer or physics steps."""
  from dataclasses import asdict

  import numpy as np
  import torch

  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.scripts.export_pupper_policy import ExportConfig, run_export
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

  if args.device == "cpu":
    torch.set_num_threads(2)
  checkpoint = args.output_dir / "model_0.pt"
  policy_path = args.output_dir / "policy.json"
  run_file = args.output_dir / "run.json"
  if any(path.exists() for path in (checkpoint, policy_path, run_file)):
    raise FileExistsError("Choose a fresh initialization output directory")
  cfg = load_env_cfg(task, play=True)
  cfg.scene.num_envs, cfg.seed = 1, args.seed
  # Construction only: use the same nominal configuration as the zero-policy
  # comparator so randomization does not change parameter initialization RNG.
  cfg.events = {
    name: term for name, term in cfg.events.items() if term.mode != "startup"
  }
  cfg.events["reset_mount"].params.update(
    xy_noise=0.0, yaw_noise=0.0, relative_yaw_noise=0.0
  )
  agent = load_rl_cfg(task)
  agent.seed, agent.logger, agent.upload_model = args.seed, "tensorboard", False
  from mjlab.tasks.pupper_skate.rl import MountRunnerCfg

  if not isinstance(agent, MountRunnerCfg):
    raise TypeError("Reference task requires MountRunnerCfg")
  if args.action_std is not None:
    agent.action_std = args.action_std
  metadata = {
    "task": task,
    "stage": "mount-reference",
    "status": "initializing",
    "method": "zero_residual_initialization",
    "training_status": "untrained_scripted_reference_baseline",
    "optimizer_updates": 0,
    "ppo_updates": 0,
    "critic_trained": False,
    "hardware_qualified": False,
    "seed": args.seed,
    "construction_nominal": True,
    "action_std": agent.action_std,
    "mount_source_sha256": source_fingerprint(),
    "started_utc": datetime.now(timezone.utc).isoformat(),
  }
  write_json(run_file, metadata)
  env = None
  try:
    raw = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
    runner_cls = load_runner_cls(task)
    if runner_cls is None:
      raise TypeError("Reference task must register its reference-aware runner")
    runner = runner_cls(env, asdict(agent), device=args.device)
    runner.alg.eval_mode()
    actor = runner.alg.get_policy()
    obs = env.get_observations()["actor"]
    with torch.no_grad():
      mean = actor.mlp(actor.obs_normalizer(obs))
    if torch.count_nonzero(mean).item() or runner.alg.optimizer.state:
      raise RuntimeError("Initialization must have exact zero mean and fresh optimizer")
    metadata["mount_reference_contract"] = runner._mount_reference_contract
    runner.save(str(checkpoint), infos=dict(metadata))
    env.close()
    env = None
    run_export(
      task,
      ExportConfig(
        checkpoint_file=str(checkpoint), output=str(policy_path), device=args.device
      ),
    )
    policy = json.loads(policy_path.read_text())
    output = policy["layers"][-1]["weights"]
    if np.any(np.asarray(output[0])) or np.any(np.asarray(output[1])):
      raise RuntimeError("Export changed the exact zero-residual output layer")
    policy["mount_training"] = {
      "method": "zero_residual_initialization",
      "status": "untrained_scripted_reference_baseline",
      "optimizer_updates": 0,
      "ppo_updates": 0,
      "critic_trained": False,
    }
    write_json(policy_path, policy)
    metadata.update(
      status="initialized_scripted_reference",
      checkpoint_output=str(checkpoint),
      checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
      policy_sha256=hashlib.sha256(policy_path.read_bytes()).hexdigest(),
      physics_steps=0,
      residual_mean_exactly_zero=True,
    )
  except BaseException as exc:
    metadata.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    raise
  finally:
    if env is not None:
      env.close()
    metadata["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(run_file, metadata)
  print(f"SCRIPTED ZERO-RESIDUAL BASELINE (untrained): {policy_path}", flush=True)


def main(argv: list[str] | None = None) -> None:
  args = parse_args(argv)
  # CUDA visibility belongs to Slurm. Never replace its allocation with a
  # physical device number or discover/use GPUs outside that allocation.
  if args.device == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["FORCE_CPU"] = "1"

  import torch

  import mjlab.tasks  # noqa: F401 -- populate registry
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.scripts.train import TrainConfig, run_train
  from mjlab.tasks.pupper_skate.rl import MountRunnerCfg
  from mjlab.tasks.registry import load_env_cfg

  if args.device != "cpu" and not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable. Run inside a Slurm GPU allocation.")
  if args.device != "cpu" and not os.environ.get("CUDA_VISIBLE_DEVICES"):
    # Standalone Linux workstation; a Slurm allocation should already set it.
    if os.environ.get("SLURM_JOB_ID"):
      raise RuntimeError("Slurm job has no CUDA_VISIBLE_DEVICES allocation")
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

  task = STAGES[args.stage]
  args.output_dir.mkdir(parents=True, exist_ok=True)
  if args.initialize_only:
    initialize_reference_baseline(args, task)
    return
  if args.smoke_test:
    cfg = load_env_cfg(task)
    cfg.scene.num_envs = min(args.num_envs, 4)
    cfg.seed = args.seed
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    try:
      obs, _ = env.reset()
      actor = obs["actor"]
      if not isinstance(actor, torch.Tensor):
        raise RuntimeError("Mount actor observation must be a flattened tensor")
      if actor.shape[-1] != 960 or env.action_manager.total_action_dim != 12:
        raise RuntimeError("Mount task changed the deployed 48 x 20 / 12 contract")
      for _ in range(10):
        obs, reward, _, _, _ = env.step(
          torch.zeros((env.num_envs, 12), device=env.device)
        )
        next_actor = obs["actor"]
        if not isinstance(next_actor, torch.Tensor):
          raise RuntimeError("Mount actor observation must be a flattened tensor")
        if not torch.isfinite(next_actor).all() or not torch.isfinite(reward).all():
          raise RuntimeError("Non-finite observations/rewards in mount preflight")
      report = {
        "task": task,
        "device": str(env.device),
        "num_envs": env.num_envs,
        "actor_shape": list(actor.shape),
        "action_dim": 12,
        "steps": 10,
        "status": "passed",
        "meaning": "Construction/finite-step check only; no mounting skill trained.",
      }
      write_json(args.output_dir / "smoke.json", report)
      print(json.dumps(report), flush=True)
    finally:
      env.close()
    return

  run_file = args.output_dir / "run.json"
  if run_file.exists() or list(args.output_dir.glob("model_*.pt")):
    raise FileExistsError("Choose a fresh output directory; resume with --checkpoint")
  cfg = TrainConfig.from_task(task)
  from dataclasses import replace

  constrained, training_contract = configure_mount_training_constraints(
    cfg.env, task_id=task, training=True
  )
  cfg = replace(cfg, env=constrained)
  cfg.env.scene.num_envs = args.num_envs
  cfg.env.seed = args.seed
  cfg.agent.seed = args.seed
  cfg.agent.max_iterations = args.iterations
  cfg.agent.logger = "tensorboard"
  cfg.agent.save_interval = min(args.save_interval or 100, args.iterations)
  if not isinstance(cfg.agent, MountRunnerCfg):
    raise TypeError("Mount task did not register its mounting runner configuration")
  cfg.agent.mount_training_contract = training_contract
  cfg.agent.initialize_split_mean = args.initialize_split_mean
  cfg.agent.initialize_zero_residual = args.stage == "mount-reference"
  if args.action_std is not None:
    cfg.agent.action_std = args.action_std
  cfg.agent.freeze_actor_normalizer = args.freeze_actor_normalizer
  if args.learning_rate is not None:
    cfg.agent.algorithm.learning_rate = args.learning_rate
  cfg.agent.learning_rate_override = args.learning_rate
  if args.learning_rate_schedule is not None:
    cfg.agent.algorithm.schedule = args.learning_rate_schedule
  if args.learning_epochs is not None:
    cfg.agent.algorithm.num_learning_epochs = args.learning_epochs
  if args.num_steps_per_env is not None:
    cfg.agent.num_steps_per_env = args.num_steps_per_env
  if args.num_mini_batches is not None:
    cfg.agent.algorithm.num_mini_batches = args.num_mini_batches
  if args.discount_factor is not None:
    cfg.agent.algorithm.gamma = args.discount_factor
  if args.entropy_coefficient is not None:
    cfg.agent.algorithm.entropy_coef = args.entropy_coefficient
  if args.desired_kl is not None:
    cfg.agent.algorithm.desired_kl = args.desired_kl
  anchor_metadata = None
  if args.nominal_anchor_fraction:
    from mjlab.tasks.pupper_skate.reference_training_mixture import (
      with_nominal_mount_anchors,
    )

    mixed, anchor_metadata = with_nominal_mount_anchors(
      cfg.env, args.nominal_anchor_fraction, training=True
    )
    cfg = replace(cfg, env=mixed)
  if not isinstance(cfg.agent, MountRunnerCfg):
    raise TypeError("Reference mixture must preserve MountRunnerCfg")
  cfg.agent.reference_critic_warmup_iterations = args.reference_critic_warmup_iterations
  cfg.agent.reference_freeze_normalizers_after_warmup = (
    args.freeze_normalizers_after_warmup
  )
  if args.checkpoint:
    # run_train resolves a checkpoint as log_dir.parent / run / checkpoint.
    # Copy the exact requested input into this run; never select "latest" from
    # an unrelated experiment or overwrite the source checkpoint.
    resume_file = args.output_dir / "resume_input.pt"
    shutil.copy2(args.checkpoint, resume_file)
    cfg.agent.resume = True
    cfg.agent.load_run = re.escape(args.output_dir.name) + "$"
    cfg.agent.load_checkpoint = re.escape(resume_file.name) + "$"

  metadata = {
    "task": task,
    "stage": args.stage,
    "iterations_requested": args.iterations,
    "num_envs": args.num_envs,
    "seed": args.seed,
    "checkpoint": str(args.checkpoint) if args.checkpoint else None,
    "checkpoint_sha256": (
      hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
      if args.checkpoint
      else None
    ),
    "initialize_split_mean": args.initialize_split_mean,
    "initialize_zero_residual": args.stage == "mount-reference",
    "action_std_override": args.action_std,
    "freeze_actor_normalizer": args.freeze_actor_normalizer,
    "learning_rate_override": args.learning_rate,
    "learning_rate_schedule": cfg.agent.algorithm.schedule,
    "learning_epochs": cfg.agent.algorithm.num_learning_epochs,
    "num_steps_per_env": cfg.agent.num_steps_per_env,
    "num_mini_batches": cfg.agent.algorithm.num_mini_batches,
    "save_interval": cfg.agent.save_interval,
    "discount_factor": cfg.agent.algorithm.gamma,
    "entropy_coefficient": cfg.agent.algorithm.entropy_coef,
    "desired_kl": cfg.agent.algorithm.desired_kl,
    "reference_critic_warmup_iterations": args.reference_critic_warmup_iterations,
    "freeze_normalizers_after_warmup": args.freeze_normalizers_after_warmup,
    "nominal_anchor_fraction": args.nominal_anchor_fraction,
    "nominal_anchor_configuration": anchor_metadata,
    "mount_training_contract": training_contract,
    "source_revision": source_revision(),
    "mount_source_sha256": source_fingerprint(),
    "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    "started_utc": datetime.now(timezone.utc).isoformat(),
    "status": "running",
    "hardware_qualified": False,
  }
  write_json(run_file, metadata)
  try:
    run_train(task, cfg, args.output_dir)
    checkpoints = sorted(
      args.output_dir.glob("model_*.pt"),
      key=lambda p: int(p.stem.removeprefix("model_")),
    )
    if not checkpoints:
      raise RuntimeError("Training did not produce a checkpoint")
    # Periodic exports deliberately swallow errors in the generic runner. A
    # failed final export must not leave an older policy looking like this run's
    # final result, so explicitly export and parity-check the last checkpoint.
    from mjlab.scripts.export_pupper_policy import ExportConfig, run_export

    run_export(
      task,
      ExportConfig(
        checkpoint_file=str(checkpoints[-1]),
        output=str(args.output_dir / "policy.json"),
        device=args.device,
      ),
    )
    # The controller refuses partial-curriculum artifacts. This is provenance,
    # not a success claim: the separate audit must still evaluate the skill.
    policy_path = args.output_dir / "policy.json"
    policy = json.loads(policy_path.read_text())
    if args.stage == "mount-reference":
      if (
        policy.get("contract_version") != 3
        or policy.get("mount_skill", {}).get("schema_version") != 2
      ):
        raise RuntimeError("Reference export lost its versioned mounting contract")
      policy["mount_skill"]["mount_source_sha256"] = metadata["mount_source_sha256"]
      policy["mount_training"]["iterations_requested"] = args.iterations
    else:
      policy["mount_skill"] = {
        "schema_version": 1,
        "stage": args.stage,
        "entry": "manually_aligned_floor_stand",
        "hardware_qualified": False,
        "board_center_offset_m": [-0.01, 0.23],
        "deck_top_m": 0.103,
        "mount_source_sha256": metadata["mount_source_sha256"],
      }
    if policy.get("mount_training_contract") != training_contract:
      raise RuntimeError(
        "Standalone export lost the actual mounting training objective"
      )
    write_json(policy_path, policy)
    metadata.update(status="trained_unaudited", checkpoint_output=str(checkpoints[-1]))
  except BaseException as exc:
    metadata.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    raise
  finally:
    metadata["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(run_file, metadata)
  print(f"TRAINED (not yet qualified): {args.output_dir / 'policy.json'}", flush=True)


if __name__ == "__main__":
  main()
