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

STAGES = {
  "settle": "Mjlab-SkateSplit-MountSettle-Pupper-v3",
  "one-foot": "Mjlab-SkateSplit-MountOneFoot-Pupper-v3",
  "mount": "Mjlab-SkateSplit-Mount-Pupper-v3",
}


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
  args = parser.parse_args(argv)
  if args.iterations < 1 or args.num_envs < 1:
    parser.error("--iterations and --num-envs must be positive")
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
  if args.checkpoint is not None:
    args.checkpoint = args.checkpoint.resolve()
    if not args.checkpoint.is_file() or args.checkpoint.suffix != ".pt":
      parser.error("--checkpoint must be an existing mounting .pt checkpoint")
  if (
    args.stage != "settle"
    and args.checkpoint is None
    and not args.smoke_test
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
  digest = hashlib.sha256()
  for path in sorted(files):
    digest.update(str(path.relative_to(root)).encode())
    digest.update(b"\0")
    digest.update(path.read_bytes())
  return digest.hexdigest()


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
  cfg.env.scene.num_envs = args.num_envs
  cfg.env.seed = args.seed
  cfg.agent.seed = args.seed
  cfg.agent.max_iterations = args.iterations
  cfg.agent.logger = "tensorboard"
  cfg.agent.save_interval = min(100, args.iterations)
  if not isinstance(cfg.agent, MountRunnerCfg):
    raise TypeError("Mount task did not register its mounting runner configuration")
  cfg.agent.initialize_split_mean = args.initialize_split_mean
  cfg.agent.action_std = args.action_std
  cfg.agent.freeze_actor_normalizer = args.freeze_actor_normalizer
  if args.learning_rate is not None:
    cfg.agent.algorithm.learning_rate = args.learning_rate
  cfg.agent.learning_rate_override = args.learning_rate
  if args.learning_rate_schedule is not None:
    cfg.agent.algorithm.schedule = args.learning_rate_schedule
  if args.learning_epochs is not None:
    cfg.agent.algorithm.num_learning_epochs = args.learning_epochs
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
    "action_std_override": args.action_std,
    "freeze_actor_normalizer": args.freeze_actor_normalizer,
    "learning_rate_override": args.learning_rate,
    "learning_rate_schedule": cfg.agent.algorithm.schedule,
    "learning_epochs": cfg.agent.algorithm.num_learning_epochs,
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
    policy["mount_skill"] = {
      "schema_version": 1,
      "stage": args.stage,
      "entry": "manually_aligned_floor_stand",
      "hardware_qualified": False,
      "board_center_offset_m": [-0.01, 0.23],
      "deck_top_m": 0.103,
      "mount_source_sha256": metadata["mount_source_sha256"],
    }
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
