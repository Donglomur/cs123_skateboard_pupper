"""Prepare a native tracking actor by imitating measured reference rollouts.

This is an optional, explicitly selected initialization experiment, not a hidden
reference residual in deployment. The exported actor alone predicts all twelve
actions. Rollouts use the real caster scene, gravity, contacts and actuator delay;
only episode-boundary resets are allowed. No computation runs on import.

Example (inside an approved allocation, after selecting this experiment)::

  python -m skateboard.caster_mount.bootstrap --output /results/bc1 \
      --num-envs 16 --episodes 2 --seed 44 --profile prepared \
      --bc-steps 2000 --batch-size 1024 --exploration-std 0.15 --device cuda:0

Outputs include the actual demonstration observations/actions, physical trace,
per-episode physical outcomes, native model_0.pt and parity-checked policy.json.
The model's PPO optimizer and critic remain fresh. BC fit is not mount or
controller-sequence qualification; run the independent evaluators afterward.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import os
import random
import signal
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
from skateboard.caster_mount.train import atomic_json, file_sha256

CONTRACT = "caster_tracking_bc_v1"
OBS_DIM = 69
ACTION_DIM = 12


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--output", type=Path, required=True)
  p.add_argument("--num-envs", type=int, default=16)
  p.add_argument("--episodes", type=int, default=2)
  p.add_argument("--seed", type=int, default=44)
  p.add_argument("--profile", choices=("nominal", "prepared"), default="prepared")
  p.add_argument("--hold-s", type=float, default=3.0)
  p.add_argument("--bc-steps", type=int, default=2000)
  p.add_argument("--batch-size", type=int, default=1024)
  p.add_argument("--eval-every", type=int, default=100)
  p.add_argument("--learning-rate", type=float, default=1e-3)
  p.add_argument("--exploration-std", type=float, default=0.15)
  p.add_argument("--target-max-action-error", type=float, default=0.01)
  p.add_argument("--validation-fraction", type=float, default=0.2)
  p.add_argument("--minimum-teacher-passes", type=int, default=1)
  p.add_argument("--device", default="cuda:0")
  p.add_argument("--max-seconds", type=float)
  a = p.parse_args(argv)
  for key in ("num_envs", "episodes", "bc_steps", "batch_size", "eval_every"):
    if getattr(a, key) <= 0:
      p.error(f"--{key.replace('_', '-')} must be positive")
  for key in ("hold_s", "learning_rate", "exploration_std", "target_max_action_error"):
    if not math.isfinite(getattr(a, key)) or getattr(a, key) <= 0:
      p.error(f"--{key.replace('_', '-')} must be finite and positive")
  if a.hold_s < 3.0:
    p.error("--hold-s must be at least 3 seconds")
  if a.num_envs * a.episodes < 2:
    p.error(
      "at least two trajectories are required for a trajectory-held-out BC fit check"
    )
  if not 0 < a.validation_fraction < 1:
    p.error("--validation-fraction must be strictly between zero and one")
  if not 0 <= a.minimum_teacher_passes <= a.num_envs * a.episodes:
    p.error("--minimum-teacher-passes is outside the trajectory count")
  if a.max_seconds is not None and (
    not math.isfinite(a.max_seconds) or a.max_seconds <= 0
  ):
    p.error("--max-seconds must be finite and positive")
  return a


def teacher_actions(observations: Any, offset: Any, scale: Any) -> Any:
  """Raw actions for the corrected *current* reference, preserving array type."""
  if observations.shape[-1] != OBS_DIM:
    raise ValueError("the teacher requires the exact 69-input tracking contract")
  return (observations[..., :ACTION_DIM] - offset) / scale


def phase_ids(time_s: np.ndarray, phase_starts: np.ndarray) -> np.ndarray:
  if phase_starts.ndim != 1 or len(phase_starts) == 0 or phase_starts[0] != 0:
    raise ValueError("phase starts must begin at zero")
  if not np.all(np.diff(phase_starts) > 0) or np.any(time_s < 0):
    raise ValueError("phase starts must increase and sample times must be nonnegative")
  return np.searchsorted(phase_starts, time_s, side="right") - 1


def trajectory_split(
  ids: np.ndarray, fraction: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
  """Keep entire measured trajectories out of BC, never interleaved rows."""
  unique = np.unique(ids)
  if len(unique) < 2 or not 0 < fraction < 1:
    raise ValueError("need at least two trajectories and a fraction in (0,1)")
  n_val = max(1, min(len(unique) - 1, round(len(unique) * fraction)))
  validation_ids = rng.permutation(unique)[:n_val]
  validation = np.isin(ids, validation_ids)
  return np.flatnonzero(~validation), np.flatnonzero(validation)


def balanced_indices(
  groups: list[np.ndarray], batch_size: int, rng: np.random.Generator
) -> np.ndarray:
  """Give every motion phase equal expected mass, regardless of dwell length."""
  if not groups or any(len(group) == 0 for group in groups) or batch_size <= 0:
    raise ValueError("every phase needs samples and batch_size must be positive")
  phase = rng.integers(len(groups), size=batch_size)
  selected = np.empty(batch_size, dtype=np.int64)
  for i, group in enumerate(groups):
    locations = np.flatnonzero(phase == i)
    selected[locations] = rng.choice(group, size=len(locations), replace=True)
  return selected


class Interrupted(Exception):
  pass


def inference_environment_io(wrapped: Any) -> Any:
  """Keep every environment read/reset in the rollout's inference context.

  Observation delay buffers allocate tensors lazily during inference rollouts.
  Their later reset/read must also run in inference mode, including reads made
  inside the PPO runner constructor. Wrap only environment I/O: constructing the
  runner/actor itself in inference mode would make BC parameters untrainable.
  """
  import torch

  for name in ("get_observations", "reset", "step"):
    setattr(wrapped, name, torch.inference_mode()(getattr(wrapped, name)))
  return wrapped


def load_actor_initialization(
  runner: Any,
  checkpoint: Path,
  *,
  motion_sha256: str,
  device: str,
) -> dict[str, Any]:
  """Explicit BC-to-PPO transfer; never reinterpret this as a PPO resume.

  The caller must create a fresh PPO runner/scene first. Critic, PPO optimizer,
  iteration counters and environment state are not loaded from the BC artifact.
  """
  import torch

  if runner.current_learning_iteration != 0 or runner.alg.optimizer.state:
    raise ValueError("BC initialization requires a fresh PPO runner and optimizer")
  saved = torch.load(checkpoint, map_location=device, weights_only=False)
  info = saved.get("infos", {}).get("caster_bootstrap", {})
  if (
    info.get("contract") != CONTRACT
    or info.get("actor_input_size") != OBS_DIM
    or info.get("completed_ppo_updates") != 0
  ):
    raise ValueError("checkpoint does not have the native BC initialization contract")
  if info.get("motion_sha256") != motion_sha256:
    raise ValueError("BC checkpoint was fitted to a different motion reference")
  count = info.get("normalizer_until_count")
  if type(count) is not int or count <= 0:
    raise ValueError("BC checkpoint lacks valid normalization freeze metadata")
  runner.alg.load(
    saved,
    {
      "actor": True,
      "critic": False,
      "optimizer": False,
      "iteration": False,
      "rnd": False,
    },
    strict=True,
  )
  actor = runner.alg.get_policy()
  if int(actor.obs_normalizer.count.item()) != count:
    raise ValueError("normalizer count differs from BC metadata")
  actor.obs_normalizer.until = count
  return {
    **info,
    "checkpoint_sha256": file_sha256(checkpoint),
    "transfer": "actor only; fresh critic, PPO optimizer, counters and physics",
  }


def run(args: argparse.Namespace) -> dict[str, Any]:
  start_wall, start_cpu = time.monotonic(), time.process_time()
  output = args.output.expanduser().resolve()
  output.mkdir(parents=True, exist_ok=False)
  report: dict[str, Any] = {
    "contract": CONTRACT,
    "qualified": False,
    "state": "initializing",
    "arguments": {
      k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
    },
    "cost": {
      "environment_control_steps": 0,
      "environment_physics_steps": 0,
      "teacher_nn_samples": 0,
      "bc_updates": 0,
      "bc_training_sample_exposures": 0,
      "actor_validation_samples": 0,
      "export_parity_samples": 0,
    },
    "scope": "reference-imitation initialization; no student physical qualification",
  }
  stop: list[str] = []
  previous_handlers: dict[int, Any] = {}

  def handle(signum: int, _frame: Any) -> None:
    if not stop:
      stop.append(signal.Signals(signum).name)

  def check_stop() -> None:
    if (
      args.max_seconds is not None and time.monotonic() - start_wall >= args.max_seconds
    ):
      if not stop:
        stop.append("wall_time_budget")
    if stop:
      raise Interrupted(stop[0])

  for sig in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
    previous_handlers[sig] = signal.signal(sig, handle)
  env = None
  xs, ys, labels, trajectories, frames = [], [], [], [], []
  trace: dict[str, list[np.ndarray]] = {}
  try:
    import torch
    from rsl_rl.modules.normalization import EmpiricalNormalization
    from skateboard.caster_mount.evaluate import (
      build_eval_env_cfg,
      install_clamped_motion_clock,
    )
    from skateboard.caster_mount.metrics import (
      SequenceAccumulator,
      install_physics_monitor,
      snapshot_env,
    )

    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.envs.mdp.actions.actions import JointPositionAction
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.pupper.export import json_forward
    from mjlab.tasks.tracking.config.pupper.export_trick import (
      export_trick_policy_from_env,
    )
    from mjlab.tasks.tracking.config.pupper.rl_cfg import pupper_tracking_ppo_runner_cfg
    from mjlab.tasks.tracking.config.pupper.runner import PupperTrickRunner
    from mjlab.tasks.tracking.config.pupper.tricks.skate_mount import PHASES
    from mjlab.utils.torch import configure_torch_backends

    if args.device.startswith("cuda") and not torch.cuda.is_available():
      raise RuntimeError("CUDA requested but unavailable; refusing a silent CPU run")
    torch.set_num_threads(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
      torch.cuda.manual_seed_all(args.seed)
    configure_torch_backends(allow_tf32=False)
    rng = np.random.default_rng(args.seed)
    cfg = build_eval_env_cfg(
      num_envs=args.num_envs, seed=args.seed, profile=args.profile
    )
    if args.profile == "prepared":
      cfg.events["reset_board"].params.update(
        x_range=(-0.005, 0.005),
        y_range=(-0.005, 0.005),
        yaw_range=(-0.025, 0.025),
      )
    # Use the actual noisy/lagged actor observation pipeline for demonstrations.
    cfg.observations["actor"].enable_corruption = True
    motion_path = Path(cfg.commands["motion"].motion_file)
    report.update(
      motion_sha256=file_sha256(motion_path),
      source_sha256=file_sha256(Path(__file__)),
      seed=args.seed,
      profile=args.profile,
      control_hz=50,
      actor_input_size=OBS_DIM,
      phase_names=[name for _, name in PHASES],
      no_midtrajectory_resets=True,
    )
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    rl_cfg = pupper_tracking_ppo_runner_cfg()
    rl_cfg.logger, rl_cfg.upload_model = "tensorboard", False
    cast(dict[str, Any], rl_cfg.actor.distribution_cfg)["init_std"] = (
      args.exploration_std
    )
    # The wrapper constructor performs the first reset itself.
    with torch.inference_mode():
      wrapped = RslRlVecEnvWrapper(env, clip_actions=rl_cfg.clip_actions)
    wrapped = inference_environment_io(wrapped)
    cmd = install_clamped_motion_clock(env)
    install_physics_monitor(env)
    term = cast(JointPositionAction, env.action_manager.get_term("joint_pos"))
    phase_starts = np.asarray([t for t, _ in PHASES])
    steps = cmd.motion.time_step_total - 1 + round(args.hold_s / env.step_dt)
    physical_results = []
    report["state"] = "collecting_teacher"
    for episode in range(args.episodes):
      check_stop()
      with torch.inference_mode():
        if episode:
          wrapped.reset()  # only episode-boundary reset
        monitor = cast(Any, env)._caster_physics_monitor
        monitor["samples"] = 0
        for key, value in monitor.items():
          if key != "samples":
            value.zero_()
        obs = wrapped.get_observations()
      acc = SequenceAccumulator(args.num_envs, env.step_dt)
      with torch.inference_mode():
        for step in range(steps):
          check_stop()
          x = obs["actor"]
          a = teacher_actions(x, term.offset, term.scale)
          xs.append(x.detach().cpu().numpy().copy())
          ys.append(a.detach().cpu().numpy().copy())
          phase = int(phase_ids(np.asarray([step * env.step_dt]), phase_starts)[0])
          labels.append(np.full(args.num_envs, phase, dtype=np.int64))
          trajectories.append(episode * args.num_envs + np.arange(args.num_envs))
          frames.append(cmd.time_steps.detach().cpu().numpy().copy())
          obs, _, done, _ = wrapped.step(a)
          report["cost"]["environment_control_steps"] += args.num_envs
          report["cost"]["environment_physics_steps"] += args.num_envs * cfg.decimation
          measured = snapshot_env(env)
          acc.add(
            (step + 1) * env.step_dt,
            "mount" if step < cmd.motion.time_step_total - 1 else "hold",
            measured,
            reset=done.detach().cpu().numpy().astype(bool),
          )
          for key in (
            "qpos",
            "qvel",
            "board_position",
            "robot_position",
            "deck_contacts",
            "ground_contacts",
            "body_collision",
            "offset_error",
            "yaw_error",
            "joint_rms",
            "body_tilt",
            "torque_use",
            "board_tilt",
            "robot_tilt",
          ):
            trace.setdefault(key, []).append(measured[key])
          trace.setdefault("episode", []).append(np.full(args.num_envs, episode))
          trace.setdefault("time_s", []).append(
            np.full(args.num_envs, (step + 1) * env.step_dt)
          )
          if acc.nonfinite_ever.any() or done.any():
            raise RuntimeError(
              "teacher rollout became nonfinite or reset; refusing hidden recovery"
            )
      physical_results.append(acc.summarize())
      atomic_json(output / "teacher_physical.json", physical_results)
    x_data, y_data = np.concatenate(xs), np.concatenate(ys)
    phase_data, trajectory_data, frame_data = map(
      np.concatenate, (labels, trajectories, frames)
    )
    if not np.isfinite(x_data).all() or not np.isfinite(y_data).all():
      raise RuntimeError("nonfinite demonstration data")
    np.savez_compressed(
      output / "teacher_data.npz",
      observations=x_data,
      actions=y_data,
      phase_id=phase_data,
      trajectory_id=trajectory_data,
      reference_frame=frame_data,
    )
    np.savez_compressed(
      output / "teacher_trace.npz",
      **cast(dict[str, Any], {k: np.stack(v) for k, v in trace.items()}),
    )
    xs.clear()
    ys.clear()
    trace.clear()
    report["teacher_passes"] = sum(r["passed"] for r in physical_results)
    report["teacher_trials"] = args.num_envs * args.episodes
    report["teacher_phase_samples"] = np.bincount(
      phase_data, minlength=len(PHASES)
    ).tolist()
    if report["teacher_passes"] < args.minimum_teacher_passes:
      raise RuntimeError(
        "teacher physical pass count below selected minimum; data preserved, no BC run"
      )

    train_ids, val_ids = trajectory_split(
      trajectory_data, args.validation_fraction, rng
    )
    groups = [train_ids[phase_data[train_ids] == i] for i in range(len(PHASES))]
    if any(len(g) == 0 for g in groups) or any(
      not np.any(phase_data[val_ids] == i) for i in range(len(PHASES))
    ):
      raise RuntimeError("training or validation lacks a motion phase")
    report["training_trajectory_ids"] = np.unique(trajectory_data[train_ids]).tolist()
    report["validation_trajectory_ids"] = np.unique(trajectory_data[val_ids]).tolist()
    report["training_phase_samples"] = [len(g) for g in groups]
    np.savez_compressed(
      output / "fit_split.npz", train_rows=train_ids, validation_rows=val_ids
    )
    runner = PupperTrickRunner(
      wrapped, dataclasses.asdict(rl_cfg), str(output), args.device
    )
    actor = runner.alg.get_policy()
    normalizer = cast(EmpiricalNormalization, actor.obs_normalizer)
    x = torch.as_tensor(x_data, device=args.device)
    y = torch.as_tensor(y_data, device=args.device)
    train_idx = torch.as_tensor(train_ids, device=args.device)
    val_idx = torch.as_tensor(val_ids, device=args.device)
    normalizer.train()
    with torch.no_grad():
      for chunk in train_idx.split(8192):
        normalizer.update(x[chunk])
    normalizer_count = int(cast(torch.Tensor, normalizer.count).item())
    normalizer.until = normalizer_count  # persist explicitly below
    normalizer.eval()
    optimizer = torch.optim.Adam(actor.mlp.parameters(), lr=args.learning_rate)
    best: dict[str, Any] | None = None
    best_state = None
    report["state"] = "fitting"
    report["fit_history"] = []

    def save_candidate(completed: int, fit: dict[str, Any]) -> None:
      info = {
        "contract": CONTRACT,
        "completed_ppo_updates": 0,
        "completed_bc_updates": completed,
        "motion_sha256": report["motion_sha256"],
        "actor_input_size": OBS_DIM,
        "normalizer_until_count": normalizer_count,
        "exploration_std": args.exploration_std,
        "teacher_dataset_sha256": file_sha256(output / "teacher_data.npz"),
        "teacher_physical_sha256": file_sha256(output / "teacher_physical.json"),
        "seed": args.seed,
        "profile": args.profile,
        "fit": fit,
        "initialization_only": True,
        "qualified": False,
      }
      saved = runner.alg.save()
      saved.update(
        iter=-1,
        infos={"caster_bootstrap": info, "env_state": {"common_step_counter": 0}},
      )
      # Native PPO optimizer is fresh; separate BC optimizer is diagnostic only.
      saved["bc_optimizer_state_dict"] = optimizer.state_dict()
      temporary = output / ".model_0.pt.tmp"
      torch.save(saved, temporary)
      os.replace(temporary, output / "model_0.pt")
      actor.eval()
      policy = export_trick_policy_from_env(actor, env, "skate_mount")
      parity_idx = val_idx[: min(512, len(val_ids))]
      with torch.no_grad():
        expected = actor.mlp(actor.obs_normalizer(x[parity_idx])).cpu().numpy()
      actual = json_forward(policy, x[parity_idx].cpu().numpy())
      error = float(np.abs(actual - expected).max())
      report["cost"]["export_parity_samples"] += len(parity_idx)
      if not math.isfinite(error) or error >= 1e-3:
        raise RuntimeError(f"BC export parity failed: {error}")
      atomic_json(output / "policy.json", policy)
      atomic_json(
        output / "bootstrap.json",
        {
          **info,
          "parity_max_error": error,
          "checkpoint_sha256": file_sha256(output / "model_0.pt"),
          "policy_sha256": file_sha256(output / "policy.json"),
        },
      )

    for update in range(1, args.bc_steps + 1):
      check_stop()
      idx = torch.as_tensor(
        balanced_indices(groups, args.batch_size, rng), device=args.device
      )
      actor.mlp.train()
      mean = actor.mlp(actor.obs_normalizer(x[idx]))
      loss = (mean - y[idx]).square().mean()
      if not torch.isfinite(loss):
        raise RuntimeError("nonfinite BC loss")
      optimizer.zero_grad(set_to_none=True)
      loss.backward()
      optimizer.step()
      report["cost"]["bc_updates"] = update
      report["cost"]["bc_training_sample_exposures"] += args.batch_size
      if update % args.eval_every and update != args.bc_steps:
        continue
      actor.eval()
      errors = []
      with torch.no_grad():
        for chunk in val_idx.split(8192):
          errors.append(
            (actor.mlp(actor.obs_normalizer(x[chunk])) - y[chunk]).cpu().numpy()
          )
      errors_array = np.concatenate(errors)
      report["cost"]["actor_validation_samples"] += len(val_ids)
      fit = {
        "bc_updates": update,
        "validation_mse": float(np.square(errors_array).mean()),
        "validation_max_abs_action_error": float(np.abs(errors_array).max()),
        "phase_max_abs_action_error": [
          float(np.abs(errors_array[phase_data[val_ids] == i]).max())
          for i in range(len(PHASES))
        ],
      }
      report["fit_history"].append(fit)
      if best is None or (
        fit["validation_max_abs_action_error"],
        fit["validation_mse"],
      ) < (best["validation_max_abs_action_error"], best["validation_mse"]):
        best, best_state = (
          fit,
          {k: v.detach().clone() for k, v in actor.state_dict().items()},
        )
        save_candidate(update, fit)
      atomic_json(output / "fit_progress.json", {"latest": fit, "best": best})
      print(
        f"[BC] {update}: held-out mse={fit['validation_mse']:.6g}, max={fit['validation_max_abs_action_error']:.6g}",
        flush=True,
      )
      if fit["validation_max_abs_action_error"] <= args.target_max_action_error:
        break
    if best is None or best_state is None:
      raise RuntimeError("no BC candidate was evaluated")
    actor.load_state_dict(best_state)
    # The best checkpoint was already saved alongside the matching BC optimizer
    # state. Do not overwrite it with optimizer moments from a later update.
    report.update(
      state="completed",
      selected_fit=best,
      fit_target_met=best["validation_max_abs_action_error"]
      <= args.target_max_action_error,
      normalizer_until_count=normalizer_count,
    )
  except Interrupted as exc:
    report.update(state="interrupted", error=str(exc))
  except BaseException as exc:
    report.update(state="failed", error=f"{type(exc).__name__}: {exc}")
    raise
  finally:
    if report["state"] in {"failed", "interrupted"} and xs:
      # Preserve interrupted/nonfinite demonstrations too. Their labels precede
      # physics and their trace rows follow physics, so row counts can differ
      # by one failed control step; these are diagnostic, never silently fit.
      np.savez_compressed(
        output / "teacher_data_partial.npz",
        observations=np.concatenate(xs),
        actions=np.concatenate(ys),
        phase_id=np.concatenate(labels),
        trajectory_id=np.concatenate(trajectories),
        reference_frame=np.concatenate(frames),
      )
      if trace:
        np.savez_compressed(
          output / "teacher_trace_partial.npz",
          **cast(dict[str, Any], {k: np.stack(v) for k, v in trace.items()}),
        )
    if env is not None:
      try:
        env.close()
      except Exception as exc:
        report["close_error"] = f"{type(exc).__name__}: {exc}"
    report["artifacts"] = {
      str(p.relative_to(output)): file_sha256(p)
      for p in output.iterdir()
      if p.is_file() and p.name != "report.json"
    }
    report["cost"].update(
      wall_seconds=time.monotonic() - start_wall,
      cpu_seconds=time.process_time() - start_cpu,
    )
    atomic_json(output / "report.json", report)
    for sig, handler in previous_handlers.items():
      signal.signal(sig, handler)
  return report


def main(argv: list[str] | None = None) -> int:
  result = run(parse_args(argv))
  return 0 if result["state"] == "completed" else 75


if __name__ == "__main__":
  raise SystemExit(main())
