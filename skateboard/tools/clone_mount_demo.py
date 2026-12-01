"""Fit a prototype mounting actor from recorded demonstrations, without PPO.

Run from the repository root:
  uv run python skateboard/tools/clone_mount_demo.py --output-dir out/mount_demo

The bundled data includes failed actor states labeled by a clock-driven teacher.
Small reconstruction error does not establish successful mounting or recovery.
The checkpoint retains an untrained critic and a fresh PPO optimizer. The JSON
is an unaudited prototype; this tool does not stamp mounting qualification,
connect to hardware, launch PPO, or run a mounting evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tensordict import TensorDict

import mjlab.tasks  # noqa: F401 -- populate the task registry
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.scripts.export_pupper_policy import ExportConfig, run_export
from mjlab.tasks.pupper.export import json_forward, to_robot_order
from mjlab.tasks.pupper_skate.rl import MountOnPolicyRunner
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASK = "Mjlab-SkateSplit-Mount-Pupper-v3"
DEFAULT_DATASET = Path(__file__).resolve().parents[1] / "mount_demos" / "demo.npz"


@dataclass(frozen=True)
class Demonstrations:
  observations: np.ndarray
  actions: np.ndarray
  source_shape: tuple[int, ...]
  excluded_samples: int
  sha256: str


@dataclass(frozen=True)
class CloneConfig:
  dataset: Path
  output_dir: Path
  steps: int = 2500
  batch_size: int = 128
  learning_rate: float = 1e-3
  seed: int = 10
  device: str = "cpu"
  threads: int = 2


def load_demonstrations(path: Path) -> Demonstrations:
  """Select only active pre-action samples; never learn from masked reset rows."""
  with np.load(path, allow_pickle=False) as archive:
    required = {"observations", "actions", "active_mask"}
    if missing := required.difference(archive.files):
      raise ValueError(f"Dataset is missing arrays: {sorted(missing)}")
    observations = archive["observations"]
    actions = archive["actions"]
    mask = archive["active_mask"]
    if observations.ndim != 3 or observations.shape[-1] != 960:
      raise ValueError("observations must have shape [time, env, 960]")
    if actions.shape != (*observations.shape[:2], 12):
      raise ValueError("actions must have shape [time, env, 12]")
    if mask.shape != observations.shape[:2] or mask.dtype != np.bool_:
      raise ValueError("active_mask must be boolean with shape [time, env]")
    if not mask.any():
      raise ValueError("Dataset contains no active samples")
    if not all(np.issubdtype(x.dtype, np.floating) for x in (observations, actions)):
      raise ValueError("observations and actions must be floating-point arrays")
    selected_obs, selected_actions = observations[mask], actions[mask]
    if not np.isfinite(selected_obs).all() or not np.isfinite(selected_actions).all():
      raise ValueError("Active observations and actions must be finite")
    # Inactive rows may contain invalid terminal/reset data; they are excluded
    # before both normalization and fitting, rather than sanitized into examples.
    return Demonstrations(
      observations=selected_obs.astype(np.float32, copy=True),
      actions=selected_actions.astype(np.float32, copy=True),
      source_shape=observations.shape,
      excluded_samples=int(mask.size - mask.sum()),
      sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def state_hash(state: dict[str, torch.Tensor]) -> str:
  digest = hashlib.sha256()
  for name, value in state.items():
    digest.update(name.encode())
    digest.update(value.detach().cpu().contiguous().numpy().tobytes())
  return digest.hexdigest()


def build_runner(config: CloneConfig) -> tuple[RslRlVecEnvWrapper, MountOnPolicyRunner]:
  """Build the registered actor and native checkpoint schema without stepping."""
  cfg = load_env_cfg(TASK, play=True)
  cfg.scene.num_envs, cfg.seed = 1, config.seed
  # Match the original fitting recipe's construction and initialization. This
  # environment supplies dimensions/export metadata; no rollout is performed.
  for name in tuple(cfg.events):
    if cfg.events[name].mode == "startup":
      del cfg.events[name]
  cfg.events["reset_mount"].params.update(
    xy_noise=0.0, yaw_noise=0.0, relative_yaw_noise=0.0
  )
  agent_cfg = load_rl_cfg(TASK)
  agent_cfg.seed = config.seed
  agent_cfg.logger = "tensorboard"
  agent_cfg.upload_model = False
  runner_cls = load_runner_cls(TASK)
  if runner_cls is None or not issubclass(runner_cls, MountOnPolicyRunner):
    raise TypeError("Mount task must register MountOnPolicyRunner")
  raw = ManagerBasedRlEnv(cfg=cfg, device=config.device)
  env = RslRlVecEnvWrapper(raw, clip_actions=agent_cfg.clip_actions)
  try:
    runner = runner_cls(env, asdict(agent_cfg), device=config.device)
    return env, runner
  except BaseException:
    env.close()
    raise


def _observations(values: torch.Tensor) -> TensorDict:
  return TensorDict({"actor": values}, batch_size=[len(values)])


def _write_json(path: Path, value: Any) -> None:
  path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def clone_demo(config: CloneConfig) -> dict[str, Any]:
  if config.steps < 1 or config.batch_size < 1 or config.threads < 1:
    raise ValueError("steps, batch_size and threads must be positive")
  if not math.isfinite(config.learning_rate) or config.learning_rate <= 0:
    raise ValueError("learning_rate must be finite and positive")
  data = load_demonstrations(config.dataset)
  config.output_dir.mkdir(parents=True, exist_ok=False)
  report: dict[str, Any] = {
    "status": "running",
    "method": "pure_behavioral_cloning",
    "prototype": True,
    "critic_status": "random_untrained",
    "ppo_optimizer_status": "fresh_unstepped",
    "ppo_updates": 0,
    "configuration": {
      **asdict(config),
      "dataset": str(config.dataset),
      "output_dir": str(config.output_dir),
    },
    "dataset_sha256": data.sha256,
    "source_shape": list(data.source_shape),
    "active_samples": len(data.observations),
    "excluded_samples": data.excluded_samples,
    "reconstruction_scope": "training data only; no held-out performance claim",
    "evaluation": "not_run; use mount_audit.py separately",
  }
  started = time.monotonic()
  try:
    _fit_and_export(config, data, report)
    report["status"] = "prototype_fitted_unaudited"
  except BaseException as error:
    report.update(status="failed", error=f"{type(error).__name__}: {error}")
    raise
  finally:
    report["runtime_seconds"] = time.monotonic() - started
    _write_json(config.output_dir / "report.json", report)
  return report


def _fit_and_export(
  config: CloneConfig, data: Demonstrations, report: dict[str, Any]
) -> None:
  torch.set_num_threads(config.threads)
  torch.manual_seed(config.seed)
  env, runner = build_runner(config)
  checkpoint = config.output_dir / "model_bc.pt"
  x = torch.as_tensor(data.observations, device=config.device)
  y = torch.as_tensor(data.actions, device=config.device)
  actor = runner.alg.get_policy()
  if actor.distribution is None:
    env.close()
    raise TypeError("The registered mounting actor must have a distribution")
  critic_before = state_hash(runner.alg._raw_critic.state_dict())
  distribution_before = state_hash(actor.distribution.state_dict())
  try:
    if actor.obs_dim != 960 or env.num_actions != 12:
      raise ValueError(
        "Mount actor must preserve the 48 x 20 observation / 12 action contract"
      )
    # Preserve the original recipe: shuffle once, fit normalization once, then
    # keep it fixed. Only the MLP belongs to the supervised optimizer.
    indices = torch.as_tensor(
      np.random.default_rng(config.seed).permutation(len(x)), device=config.device
    )
    actor.train()
    with torch.no_grad():
      actor.update_normalization(_observations(x[indices]))
    actor.obs_normalizer.eval()
    optimizer = torch.optim.Adam(actor.mlp.parameters(), lr=config.learning_rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
      optimizer, T_max=config.steps, eta_min=1e-5
    )
    generator = torch.Generator().manual_seed(config.seed)
    best_loss = math.inf
    best_state = None
    history = []
    for step in range(config.steps):
      selection = torch.randint(len(x), (config.batch_size,), generator=generator)
      batch = indices[selection.to(config.device)]
      prediction = actor(_observations(x[batch]), stochastic_output=False)
      loss = (prediction - y[batch]).square().mean()
      if not torch.isfinite(loss):
        raise RuntimeError("Nonfinite imitation loss")
      optimizer.zero_grad()
      loss.backward()
      torch.nn.utils.clip_grad_norm_(actor.mlp.parameters(), 1.0)
      optimizer.step()
      schedule.step()
      if step % 100 == 0 or step == config.steps - 1:
        actor.eval()
        with torch.no_grad():
          mse = float((actor(_observations(x[indices])) - y[indices]).square().mean())
        if mse < best_loss:
          best_loss = mse
          best_state = {
            name: value.detach().clone() for name, value in actor.state_dict().items()
          }
        history.append({"step": step + 1, "training_mse": mse})
        print(f"BC step {step + 1}/{config.steps}: training MSE {mse:.6g}", flush=True)
        actor.train()
        actor.obs_normalizer.eval()
    if best_state is None:
      raise RuntimeError("No finite fitting snapshot")
    actor.load_state_dict(best_state)
    actor.eval()
    if state_hash(runner.alg._raw_critic.state_dict()) != critic_before:
      raise RuntimeError("Actor fitting unexpectedly changed the critic")
    if state_hash(actor.distribution.state_dict()) != distribution_before:
      raise RuntimeError("Actor fitting unexpectedly changed exploration variance")
    with torch.no_grad():
      source_prediction = actor(_observations(x)).cpu().numpy().copy()
    error = source_prediction - data.actions
    report.update(
      actor_optimizer_steps=config.steps,
      critic_state_sha256=critic_before,
      distribution_state_sha256=distribution_before,
      reconstruction={
        "rmse_action": float(np.sqrt(np.mean(error**2))),
        "max_abs_action": float(np.max(np.abs(error))),
      },
    )
    _write_json(config.output_dir / "training_history.json", history)
    with torch.no_grad():
      before_reload = actor(_observations(x[:8])).cpu().numpy().copy()
    # The separate BC optimizer never replaces the fresh actor+critic PPO
    # optimizer. The native schema remains loadable by train_mount.py.
    MjlabOnPolicyRunner.save(
      runner,
      str(checkpoint),
      infos={
        "method": "pure_behavioral_cloning",
        "prototype": True,
        "critic_trained": False,
        "ppo_updates": 0,
        "dataset_sha256": data.sha256,
        "actor_optimizer_steps": config.steps,
      },
    )
    runner.load(str(checkpoint), strict=True, map_location=config.device)
    with torch.no_grad():
      reloaded = actor(_observations(x[:8])).cpu().numpy()
    np.testing.assert_array_equal(reloaded, before_reload)
    report["full_checkpoint_reload"] = "passed"
  finally:
    env.close()

  output = config.output_dir / "policy.json"
  run_export(
    TASK,
    ExportConfig(
      checkpoint_file=str(checkpoint), output=str(output), device=config.device
    ),
  )
  exported = json.loads(output.read_text())
  exported["imitation_diagnostic"] = {
    "prototype": True,
    "method": "pure_behavioral_cloning",
    "critic_status": "random_untrained",
    "ppo_updates": 0,
    "dataset_sha256": data.sha256,
  }
  parity = json_forward(exported, to_robot_order(x, 20, 48)) - source_prediction
  maximum = float(np.max(np.abs(parity)))
  if not math.isfinite(maximum) or maximum >= 1e-3:
    raise RuntimeError(f"JSON export parity failed: max absolute error {maximum}")
  _write_json(output, exported)
  report.update(
    export_parity_max_abs=maximum,
    checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    policy_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
  )


def parse_args(argv: list[str] | None = None) -> CloneConfig:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--steps", type=int, default=2500)
  parser.add_argument("--batch-size", type=int, default=128)
  parser.add_argument("--learning-rate", type=float, default=1e-3)
  parser.add_argument("--seed", type=int, default=10)
  parser.add_argument("--device", default="cpu", help="cpu, auto, or cuda:N")
  parser.add_argument("--threads", type=int, default=2)
  args = parser.parse_args(argv)
  if min(args.steps, args.batch_size, args.threads) < 1:
    parser.error("--steps, --batch-size and --threads must be positive")
  if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
    parser.error("--learning-rate must be finite and positive")
  if args.device == "auto":
    args.device = (
      "cuda:0" if torch.cuda.is_available() and os.getenv("FORCE_CPU") != "1" else "cpu"
    )
  if args.device != "cpu" and not (
    args.device.startswith("cuda:") and args.device[5:].isdigit()
  ):
    parser.error("--device must be cpu, auto, or cuda:N")
  if args.device.startswith("cuda:") and not torch.cuda.is_available():
    parser.error("CUDA is unavailable; use --device cpu")
  if not args.dataset.is_file():
    parser.error(f"Dataset does not exist: {args.dataset}")
  if args.output_dir.exists():
    parser.error("Choose a fresh --output-dir; existing artifacts are preserved")
  return CloneConfig(**vars(args))


def main(argv: list[str] | None = None) -> None:
  report = clone_demo(parse_args(argv))
  print(json.dumps(report, indent=2, allow_nan=False))
  print("PROTOTYPE FITTED: critic untrained; mounting and rider handoff not evaluated")


if __name__ == "__main__":
  main()
