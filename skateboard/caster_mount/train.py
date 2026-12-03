"""Bounded, checkpointed PPO for the corrected single-caster mount reference.

Run inside a GPU allocation, for example::

  python skateboard/caster_mount/train.py --run-dir /results/run1 \
      --total-iterations 1000 --num-envs 2048 --seed 42 \
      --checkpoint-every 50 --profile prepared --device cuda:0

SIGTERM, SIGINT and SIGUSR1 request a checkpoint at the next completed PPO
update. Resume preserves the network, normalizers, optimizer, adaptive learning
rate and curriculum counter, and deliberately starts fresh physics episodes.
No incomplete rollout is resumed. The total-iterations argument is a cumulative
target, including updates in the checkpoint, not an additional training dose.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import signal
import socket
import sys
import time
from pathlib import Path
from typing import Any, cast

if __package__ in (None, ""):
  # Support both `python path/to/train.py` and `python -m ...train`.
  sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


TASK = "Mjlab-Tracking-SkateMount-Caster1-Pupper-v3"
CONTRACT = "caster_tracking_ppo_v1"


def file_sha256(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as stream:
    for chunk in iter(lambda: stream.read(1 << 20), b""):
      digest.update(chunk)
  return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
  with temporary.open("w") as stream:
    json.dump(value, stream, indent=2, allow_nan=False)
    stream.write("\n")
    stream.flush()
    os.fsync(stream.fileno())
  os.replace(temporary, path)


def append_event(path: Path, value: dict[str, Any]) -> None:
  with path.open("a") as stream:
    stream.write(json.dumps(value, allow_nan=False) + "\n")
    stream.flush()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--run-dir", type=Path, required=True)
  parser.add_argument("--total-iterations", type=int, required=True)
  parser.add_argument("--num-envs", type=int, default=2048)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--checkpoint-every", type=int, default=50)
  parser.add_argument("--device", default="cuda:0")
  initialization = parser.add_mutually_exclusive_group()
  initialization.add_argument("--resume", type=Path)
  initialization.add_argument(
    "--bootstrap",
    type=Path,
    help="Initialize actor from a BC/distilled checkpoint; fresh critic and PPO optimizer",
  )
  parser.add_argument(
    "--profile", choices=("upstream", "prepared", "nominal"), default="prepared"
  )
  parser.add_argument(
    "--prepared-entry-bank",
    type=Path,
    help="Restore recorded controller-prepared starts; requires --profile nominal",
  )
  parser.add_argument("--max-seconds", type=float, default=None)
  args = parser.parse_args(argv)
  for key in ("total_iterations", "num_envs", "checkpoint_every"):
    if getattr(args, key) <= 0:
      parser.error(f"--{key.replace('_', '-')} must be positive")
  if args.max_seconds is not None and args.max_seconds <= 0:
    parser.error("--max-seconds must be positive")
  if args.prepared_entry_bank is not None and args.profile != "nominal":
    parser.error("--prepared-entry-bank requires --profile nominal")
  return args


def configure_training_profile(cfg: Any, profile: str) -> None:
  """Change initialization/physics spread without removing the PPO objective."""
  if profile == "prepared":
    cfg.events["reset_board"].params.update(
      x_range=(-0.005, 0.005),
      y_range=(-0.005, 0.005),
      yaw_range=(-0.025, 0.025),
    )
    cfg.events["reset_caster_swivel"].params["position_range"] = (
      -math.pi / 12,
      math.pi / 12,
    )
  elif profile == "nominal":
    # Keep the training task's rewards/terminations, actor corruption and motor
    # delay. Only remove physics randomization and shove/reset perturbations.
    cfg.events = {
      name: cfg.events[name]
      for name in ("reset_board", "reset_caster_swivel", "pd_gains")
    }
    cfg.events["pd_gains"].params.update(kp_range=(1.0, 1.0), kd_range=(1.0, 1.0))
    cfg.events["reset_board"].params.update(
      x_range=(0.0, 0.0),
      y_range=(0.0, 0.0),
      yaw_range=(0.0, 0.0),
    )
    cfg.events["reset_caster_swivel"].params.update(
      position_range=(0.0, 0.0),
      velocity_range=(0.0, 0.0),
    )
    motion = cfg.commands["motion"]
    motion.pose_range = {}
    motion.velocity_range = {}
    motion.joint_position_range = (0.0, 0.0)
  elif profile != "upstream":
    raise ValueError(f"unknown training profile {profile!r}")


class StopRequested(Exception):
  """A controlled stop at a completed PPO update, never inside an update."""


def main(argv: list[str] | None = None) -> int:
  args = parse_args(argv)
  started_wall = time.monotonic()
  started_cpu = time.process_time()
  run_dir = args.run_dir.expanduser().resolve()
  run_dir.mkdir(parents=True, exist_ok=True)
  if (run_dir / "latest.pt").exists() and args.resume is None:
    raise ValueError("run-dir already has a checkpoint; pass --resume explicitly")

  # Imports are delayed so --help and argument validation need no simulator.
  import dataclasses

  import numpy as np
  import torch

  import mjlab.tasks  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.rl.config import RslRlOnPolicyRunnerCfg
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
  from mjlab.tasks.tracking.config.pupper.native_actor import (
    DEFAULT_HIDDEN_DIMS,
    configure_native_actor,
  )
  from mjlab.tasks.tracking.config.pupper.runner import PupperTrickRunner
  from mjlab.tasks.tracking.mdp.commands import MotionCommandCfg
  from mjlab.utils.os import dump_yaml
  from mjlab.utils.torch import configure_torch_backends

  if args.device.startswith("cuda") and not torch.cuda.is_available():
    raise RuntimeError("CUDA requested but unavailable; refusing a silent CPU run")
  if args.device.startswith("cuda"):
    torch.cuda.set_device(args.device)
  threads = int(
    os.environ.get("SLURM_CPUS_PER_TASK", os.environ.get("OMP_NUM_THREADS", "4"))
  )
  torch.set_num_threads(max(1, threads))
  configure_torch_backends()
  random.seed(args.seed)
  np.random.seed(args.seed)
  torch.manual_seed(args.seed)
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.seed)

  env_cfg = load_env_cfg(TASK)
  agent_cfg = cast(RslRlOnPolicyRunnerCfg, load_rl_cfg(TASK))
  env_cfg.scene.num_envs = args.num_envs
  env_cfg.seed = args.seed
  agent_cfg.seed = args.seed
  agent_cfg.logger = "tensorboard"
  agent_cfg.upload_model = False
  agent_cfg.save_interval = args.checkpoint_every
  agent_cfg.max_iterations = args.total_iterations
  # A prepared caster matches the physical runbook. This is a declared training
  # curriculum, not evidence for arbitrary-caster or wide-placement success.
  configure_training_profile(env_cfg, args.profile)
  prepared_entry_provenance = None
  if args.prepared_entry_bank is not None:
    from skateboard.caster_mount import prepared_entry

    bank_path = args.prepared_entry_bank.expanduser().resolve()
    prepared_entry_provenance = {
      **prepared_entry.configure_prepared_entry(env_cfg, bank_path),
      "bank_sha256": file_sha256(bank_path),
      "reset_source_sha256": file_sha256(Path(prepared_entry.__file__)),
      "training_profile": args.profile,
    }
  motion_file = Path(cast(MotionCommandCfg, env_cfg.commands["motion"]).motion_file)
  motion_hash = file_sha256(motion_file)
  bootstrap_provenance = None
  bootstrap_hash = None
  bootstrap_is_residual = False
  resume_info = None
  if args.bootstrap is not None:
    bootstrap_path = args.bootstrap.expanduser().resolve()
    bootstrap_hash = file_sha256(bootstrap_path)
    bootstrap_saved = torch.load(bootstrap_path, map_location="cpu", weights_only=False)
    configure_native_actor(agent_cfg, bootstrap_saved)
    bootstrap_is_residual = "caster_residual_distillation" in (
      bootstrap_saved.get("infos") or {}
    )
    del bootstrap_saved
  if args.resume is not None:
    # Read metadata before writing the recipe. The full state is loaded by the
    # runner later; a resumed BC-initialized run need not retain the BC file.
    resume_saved = torch.load(
      args.resume.expanduser().resolve(), map_location="cpu", weights_only=False
    )
    resume_info = resume_saved.get("infos", {}).get("caster_training", {})
    if resume_info.get("contract") != CONTRACT:
      raise ValueError("resume checkpoint lacks this training pipeline's contract")
    configure_native_actor(agent_cfg, resume_saved)
    if (
      resume_info.get("prepared_entry") is not None
      and prepared_entry_provenance is None
    ):
      raise ValueError(
        "resume requires the original --prepared-entry-bank and --profile nominal"
      )
    bootstrap_provenance = resume_info.get("bootstrap")
    if bootstrap_provenance is not None:
      bootstrap_hash = bootstrap_provenance["checkpoint_sha256"]
    del resume_saved
  recipe = {
    "contract": CONTRACT,
    "task": TASK,
    "profile": args.profile,
    "motion_sha256": motion_hash,
    "seed": args.seed,
    "num_envs": args.num_envs,
    "steps_per_update": agent_cfg.num_steps_per_env,
    "actor_input_size": 69,
    "history_length": 1,
    "board_reset": {
      key: value
      for key, value in env_cfg.events["reset_board"].params.items()
      if key
      in (
        "board_offset",
        "x_range",
        "y_range",
        "yaw_range",
        "stop_name",
        "stop_x",
        "stop_height_range",
        "stop_slack",
      )
    },
    "caster_angle_range": env_cfg.events["reset_caster_swivel"].params[
      "position_range"
    ],
    "episode_length_s": env_cfg.episode_length_s,
    "init_at_random_ep_len": False,
    "resume_physics": "fresh episodes; no physics or partial rollout restoration",
  }
  if bootstrap_hash is not None:
    recipe["bootstrap_checkpoint_sha256"] = bootstrap_hash
  if prepared_entry_provenance is not None:
    recipe["prepared_entry"] = prepared_entry_provenance
  if tuple(agent_cfg.actor.hidden_dims) != DEFAULT_HIDDEN_DIMS:
    recipe["actor_hidden_dims"] = list(agent_cfg.actor.hidden_dims)
    recipe["actor_activation"] = agent_cfg.actor.activation
  recipe_hash = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
  recipe["sha256"] = recipe_hash
  if (run_dir / "recipe.json").exists():
    previous_recipe = json.loads((run_dir / "recipe.json").read_text())
    if previous_recipe.get("sha256") != recipe_hash:
      raise ValueError("run-dir belongs to a different recipe; use a new directory")
  atomic_json(run_dir / "recipe.json", recipe)
  dump_yaml(run_dir / "params" / "env.yaml", dataclasses.asdict(env_cfg))
  dump_yaml(run_dir / "params" / "agent.yaml", dataclasses.asdict(agent_cfg))

  stop_reason: list[str] = []

  def request_stop(signum: int, _frame: Any) -> None:
    if not stop_reason:
      stop_reason.append(signal.Signals(signum).name)
      print(
        f"[CHECKPOINT] {stop_reason[0]}: stopping after this PPO update", flush=True
      )

  for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
    signal.signal(sig, request_stop)

  class CheckpointedRunner(PupperTrickRunner):
    completed_updates = 0
    start_updates = 0
    start_common_step = 0

    def save(self, path: str, infos: dict | None = None) -> None:
      # Keep the base checkpoint format, including optimizer and normalizers,
      # but write atomically and name by completed update count. Export directly:
      # _try_export intentionally swallows errors, unsuitable for a candidate.
      # RSL saves at zero-based indices 0,50,... . Our update-boundary callback
      # instead saves at completed counts 50,100,..., plus baseline/final/stop.
      if (
        self.completed_updates % args.checkpoint_every
        and self.completed_updates < args.total_iterations
        and not stop_reason
      ):
        return
      checkpoint = run_dir / f"model_{self.completed_updates}.pt"
      candidate_checkpoint = run_dir / f"candidate_{self.completed_updates}.pt"
      candidate_policy = run_dir / f"policy_{self.completed_updates}.json"
      candidate_manifest = run_dir / f"candidate_{self.completed_updates}.json"
      saved = self.alg.save()
      saved["iter"] = self.completed_updates - 1
      training_info = {
        "contract": CONTRACT,
        "completed_updates": self.completed_updates,
        "learning_rate": self.alg.learning_rate,
        "recipe_sha256": recipe_hash,
        "motion_sha256": motion_hash,
        "seed": args.seed,
        "profile": args.profile,
        "checkpoint_resume": recipe["resume_physics"],
        "bootstrap": bootstrap_provenance,
        "actor_normalizer_until": self.alg.get_policy().obs_normalizer.until,
        "prepared_entry": prepared_entry_provenance,
        "actor_hidden_dims": list(agent_cfg.actor.hidden_dims),
        "actor_activation": agent_cfg.actor.activation,
      }
      saved["infos"] = {
        **(infos or {}),
        "caster_training": training_info,
        "actor_hidden_dims": list(agent_cfg.actor.hidden_dims),
        "actor_activation": agent_cfg.actor.activation,
        "env_state": {"common_step_counter": self.env.unwrapped.common_step_counter},
      }
      saved["rng_state"] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all()
        if torch.cuda.is_available()
        else [],
      }
      temporary = checkpoint.with_name(f".{checkpoint.name}.{os.getpid()}.tmp")
      with temporary.open("wb") as stream:
        torch.save(saved, stream)
        stream.flush()
        os.fsync(stream.fileno())
      os.replace(temporary, checkpoint)
      latest_temp = run_dir / f".latest.{os.getpid()}.pt"
      latest_temp.unlink(missing_ok=True)
      os.link(checkpoint, latest_temp)
      os.replace(latest_temp, run_dir / "latest.pt")
      # Export to a temporary directory to avoid leaving a truncated policy.json
      # if preemption arrives during the JSON write.
      export_dir = run_dir / ".export"
      export_dir.mkdir(exist_ok=True)
      self._export(export_dir)
      current_export = export_dir / "policy.json"
      first_publication = not candidate_manifest.exists()
      if first_publication:
        # model_N/latest may be rewritten by repeated final saves or an exact
        # resume with fresh RNG state. Keep a separate native snapshot for this
        # first published actor/export pair without changing resume semantics.
        candidate_temp = run_dir / f".candidate.{os.getpid()}.pt"
        candidate_temp.unlink(missing_ok=True)
        os.link(checkpoint, candidate_temp)
        os.replace(candidate_temp, candidate_checkpoint)
        policy_temp = run_dir / f".candidate_policy.{os.getpid()}.json"
        policy_temp.unlink(missing_ok=True)
        os.link(current_export, policy_temp)
        os.replace(policy_temp, candidate_policy)
      else:
        previous = json.loads(candidate_manifest.read_text())
        if (
          file_sha256(candidate_checkpoint) != previous["checkpoint_sha256"]
          or file_sha256(candidate_policy) != previous["policy_sha256"]
        ):
          raise ValueError(
            "published candidate hash mismatch; refusing to overwrite evidence"
          )
        if file_sha256(current_export) != previous["policy_sha256"]:
          raise ValueError(
            "actor export changed at an already published update; use a new run-dir"
          )
      os.replace(current_export, run_dir / "policy.json")
      metadata = {
        **training_info,
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": file_sha256(checkpoint),
        "policy": candidate_policy.name,
        "policy_sha256": file_sha256(candidate_policy),
        "candidate_manifest": candidate_manifest.name,
        "candidate_checkpoint": candidate_checkpoint.name,
        "qualified": False,
        "qualification_scope": "export parity only; physical and controller evaluation pending",
        "common_step_counter": self.env.unwrapped.common_step_counter,
        "elapsed_wall_s": time.monotonic() - started_wall,
        "elapsed_cpu_s": time.process_time() - started_cpu,
        "export_parity_max_error_limit": 1e-3,
      }
      # Publish this manifest last: its existence identifies a complete pair.
      if first_publication:
        atomic_json(
          candidate_manifest,
          {
            **metadata,
            "checkpoint": candidate_checkpoint.name,
            "checkpoint_sha256": file_sha256(candidate_checkpoint),
            "native_source_checkpoint": checkpoint.name,
            "snapshot_semantics": "first complete save at this completed update; later RNG-only native saves may differ",
          },
        )
      atomic_json(run_dir / "latest.json", metadata)
      append_event(run_dir / "events.jsonl", {"event": "checkpoint", **metadata})
      print(
        f"[CHECKPOINT] {checkpoint.name}, {self.completed_updates} updates", flush=True
      )

  env = None
  runner = None
  state = "initializing"
  error = None
  try:
    env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = CheckpointedRunner(
      wrapped,
      dataclasses.asdict(agent_cfg),
      str(run_dir),
      args.device,
      registry_name=None,
    )
    if args.bootstrap is not None:
      if bootstrap_is_residual:
        from skateboard.caster_mount.residual_distill import load_actor_initialization
      else:
        from skateboard.caster_mount.bootstrap import load_actor_initialization
      bootstrap_provenance = load_actor_initialization(
        runner,
        args.bootstrap.expanduser().resolve(),
        motion_sha256=motion_hash,
        device=args.device,
      )
      if bootstrap_provenance["checkpoint_sha256"] != bootstrap_hash:
        raise ValueError("BC checkpoint changed during initialization")
      print(f"[BOOTSTRAP] actor-only initialization from {bootstrap_hash}", flush=True)
    if args.resume is not None:
      resume_path = args.resume.expanduser().resolve()
      saved = torch.load(resume_path, map_location=args.device, weights_only=False)
      info = saved.get("infos", {}).get("caster_training", {})
      if info.get("contract") != CONTRACT:
        raise ValueError("resume checkpoint lacks this training pipeline's contract")
      if info.get("recipe_sha256") != recipe_hash:
        raise ValueError(
          "resume recipe differs; prepare an explicit transfer experiment"
        )
      runner.load(str(resume_path), map_location=args.device)
      normalizer_until = info.get("actor_normalizer_until")
      if bootstrap_provenance is not None:
        expected_count = bootstrap_provenance["normalizer_until_count"]
        if normalizer_until != expected_count:
          raise ValueError("PPO checkpoint lost BC normalizer freeze metadata")
        if (
          int(cast(torch.Tensor, runner.alg.get_policy().obs_normalizer.count).item())
          != expected_count
        ):
          raise ValueError("PPO checkpoint normalizer count changed despite BC freeze")
      runner.alg.get_policy().obs_normalizer.until = normalizer_until
      runner.completed_updates = int(info["completed_updates"])
      runner.current_learning_iteration = runner.completed_updates
      runner.alg.learning_rate = float(info["learning_rate"])
      for group in runner.alg.optimizer.param_groups:
        group["lr"] = runner.alg.learning_rate
      rng = saved.get("rng_state")
      if rng is not None:
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch_cpu"].cpu())
        if torch.cuda.is_available() and rng["torch_cuda"]:
          torch.cuda.set_rng_state_all([value.cpu() for value in rng["torch_cuda"]])
      del saved
      print(
        f"[RESUME] {runner.completed_updates} completed updates; fresh episodes",
        flush=True,
      )
    runner.start_updates = runner.completed_updates
    runner.start_common_step = env.common_step_counter
    if runner.completed_updates > args.total_iterations:
      raise ValueError("checkpoint already exceeds requested total-iterations")

    original_log = runner.logger.log

    def log_update_boundary(*log_args: Any, **log_kwargs: Any) -> None:
      runner.completed_updates = runner.current_learning_iteration + 1
      original_log(*log_args, **log_kwargs)
      if (
        args.max_seconds is not None
        and time.monotonic() - started_wall >= args.max_seconds
      ):
        if not stop_reason:
          stop_reason.append("wall_time_budget")
      if stop_reason:
        raise StopRequested(stop_reason[0])
      if runner.completed_updates % args.checkpoint_every == 0:
        runner.save(str(run_dir / "latest.pt"))

    cast(Any, runner.logger).log = log_update_boundary
    append_event(
      run_dir / "events.jsonl",
      {
        "event": "start",
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "device": args.device,
        "torch_version": torch.__version__,
        "recipe_sha256": recipe_hash,
        "start_updates": runner.start_updates,
        "target_updates": args.total_iterations,
        "resume": str(args.resume) if args.resume else None,
        "bootstrap_checkpoint_sha256": bootstrap_hash,
        "prepared_entry": prepared_entry_provenance,
      },
    )
    if args.resume is None:
      runner.save(str(run_dir / "model_0.pt"))
    state = "training"
    remaining = args.total_iterations - runner.completed_updates
    if stop_reason:
      raise StopRequested(stop_reason[0])
    if remaining:
      runner.learn(num_learning_iterations=remaining, init_at_random_ep_len=False)
    state = "completed"
    runner.save(str(run_dir / "latest.pt"))
  except StopRequested:
    state = "checkpointed_stop"
    assert runner is not None
    runner.save(str(run_dir / "latest.pt"))
  except BaseException as exc:
    state = "failed"
    error = f"{type(exc).__name__}: {exc}"
    raise
  finally:
    if runner is not None and runner.logger.writer is not None:
      runner.logger.stop_logging_writer()
      if hasattr(runner.logger.writer, "flush"):
        cast(Any, runner.logger.writer).flush()
      if hasattr(runner.logger.writer, "close"):
        cast(Any, runner.logger.writer).close()
    steps = (
      max(0, int(env.common_step_counter - runner.start_common_step))
      if env is not None and runner is not None
      else 0
    )
    result = {
      "state": state,
      "error": error,
      "stop_reason": stop_reason,
      "recipe_sha256": recipe_hash,
      "motion_sha256": motion_hash,
      "bootstrap_checkpoint_sha256": bootstrap_hash,
      "prepared_entry": prepared_entry_provenance,
      "completed_updates": runner.completed_updates if runner is not None else 0,
      "updates_this_invocation": runner.completed_updates - runner.start_updates
      if runner is not None
      else 0,
      "vector_control_steps_this_invocation": steps,
      "environment_control_transitions_this_invocation": steps * args.num_envs,
      "physics_substeps_this_invocation": steps * args.num_envs * env_cfg.decimation,
      "wall_s": time.monotonic() - started_wall,
      "cpu_s": time.process_time() - started_cpu,
      "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    atomic_json(run_dir / "result.json", result)
    append_event(run_dir / "events.jsonl", {"event": "exit", **result})
    if env is not None:
      env.close()
  return 75 if state == "checkpointed_stop" else 0


if __name__ == "__main__":
  sys.exit(main())
