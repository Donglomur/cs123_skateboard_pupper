"""Frozen, stochastic first-episode feasibility calibration; never runs PPO.

This is a separate process from training. It loads the complete native v1
readiness checkpoint and observes its original termination decision before
automatic reset. Finished worlds still consume batch inference and physics,
but their later episodes never enter the score. A passing gate establishes one
compatible near-goal first event, not coverage or actual rider qualification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROTOCOL_VERSION = "frozen_native_ground_landing_calibration_v1"
PROTOCOL = {
  "num_envs": 2048,
  "seed": 10,
  "easier_start_fraction": 0.2,
  "max_global_controls": 750,
  "step_dt": 0.02,
  "physics_substeps_per_control": 5,
  "expected_reset_stages": [0, 1, 2],
  "first_episode_only": True,
  "stochastic_policy": True,
}


class CalibrationProtocolError(RuntimeError):
  pass


class CalibrationNumericalError(RuntimeError):
  pass


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", required=True, type=Path)
  parser.add_argument("--checkpoint-sha256", required=True)
  parser.add_argument("--output-dir", required=True, type=Path)
  parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
  args = parser.parse_args(argv)
  if re.fullmatch(r"[0-9a-f]{64}", args.checkpoint_sha256) is None:
    parser.error("--checkpoint-sha256 must be a lowercase SHA256")
  return args


def sha256_file(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as stream:
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
      digest.update(chunk)
  return digest.hexdigest()


def state_digest(value: object) -> str:
  """Hash exact tensor bytes and typed metadata without serializing a model."""
  import torch

  digest = hashlib.sha256()

  def visit(item: object) -> None:
    if isinstance(item, torch.Tensor):
      tensor = item.detach().cpu().contiguous()
      if (tensor.is_floating_point() or tensor.is_complex()) and not torch.isfinite(
        tensor
      ).all():
        raise CalibrationNumericalError("Nonfinite frozen native state")
      digest.update(f"tensor:{tensor.dtype}:{tuple(tensor.shape)}:".encode())
      # Viewing flattened storage also handles scalar tensors and bfloat16.
      digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    elif isinstance(item, dict):
      digest.update(b"dict{")
      for key in sorted(item, key=lambda key: (type(key).__name__, repr(key))):
        visit(key)
        visit(item[key])
      digest.update(b"}")
    elif isinstance(item, (list, tuple)):
      digest.update(type(item).__name__.encode() + b"[")
      for child in item:
        visit(child)
      digest.update(b"]")
    elif item is None or isinstance(item, (bool, int, float, str)):
      digest.update(type(item).__name__.encode() + b":")
      digest.update(json.dumps(item, allow_nan=False).encode() + b"\0")
    else:
      raise TypeError(f"Unsupported frozen-state value {type(item).__name__}")

  visit(value)
  return digest.hexdigest()


def frozen_components(runner) -> dict[str, str]:
  saved = runner.alg.save()
  if set(saved) != {"actor_state_dict", "critic_state_dict", "optimizer_state_dict"}:
    raise CalibrationProtocolError("Unexpected native algorithm state components")
  result = {key: state_digest(value) for key, value in saved.items()}
  result["training_provenance"] = state_digest(
    {
      "infos": runner.board_aware_training_infos(),
      "native_iteration": runner.current_learning_iteration,
      "scheduler_learning_rate": float(runner.alg.learning_rate),
    }
  )
  return result


def sample_frozen_actions(runner, observations):
  """The exact PPO sampling call, without critic inference or state updates."""
  return runner.alg.actor(observations, stochastic_output=True)


def require_finite_tensors(values: dict, label: str) -> None:
  """Inspect raw values before readiness booleans or reset can mask a NaN."""
  import torch

  for name, value in values.items():
    if not torch.isfinite(value).all():
      raise CalibrationNumericalError(f"Nonfinite {label}: {name}")


def count_actor_batch(work: dict, active: np.ndarray) -> None:
  """Account exposure before any later measurement can fail validation."""
  work["actor_forward_calls"] += 1
  work["actor_forward_rows"] += len(active)
  work["scored_first_episode_rows"] += int(active.sum())
  work["unscored_postreset_rows"] += int((~active).sum())


@contextmanager
def observe_reset_stages(module, num_envs: int):
  """Observe actual sampled reset labels; preserve every original RNG draw."""
  original = module._reset_seed
  labels = np.full(num_envs, -1, dtype=np.int64)
  reset_counts = np.zeros(num_envs, dtype=np.int64)

  def observed(env, ids, reset_stage, *args, **kwargs):
    result = original(env, ids, reset_stage, *args, **kwargs)
    selected = ids.detach().cpu().numpy()
    first = selected[reset_counts[selected] == 0]
    labels[first] = reset_stage
    reset_counts[selected] += 1
    return result

  module._reset_seed = observed
  try:
    yield labels, reset_counts
  finally:
    module._reset_seed = original


class FirstEpisodeCollector:
  """Pure measurement accounting; no environment, policy, reset, or RNG calls."""

  def __init__(self, stages: np.ndarray, step_dt: float = 0.02):
    self.stages = np.asarray(stages, dtype=np.int64).copy()
    if self.stages.ndim != 1 or not np.isin(self.stages, [0, 1, 2]).all():
      raise CalibrationProtocolError("Missing or unexpected initial reset-stage labels")
    self.step_dt = step_dt
    self.active = np.ones(len(stages), dtype=bool)
    self.foot_dwell = np.zeros(len(stages), dtype=np.float64)
    self.scored_rows = 0
    self.unscored_rows = 0
    self.controls = 0
    self.trials = [
      {
        "world": i,
        "reset_stage": int(stage),
        "first_event": None,
        "terminal": None,
        "scored_controls": 0,
        "maximum_foot_dwell_s": 0.0,
      }
      for i, stage in enumerate(stages)
    ]

  def update(
    self,
    *,
    stable,
    guard,
    current_failure,
    original_eligible,
    done,
    timeout,
    errors_xy,
    norm_errors,
    foot_dwell,
    compatible_first_event,
    ground_original_eligible,
    physical_dwell,
    guard_dwell,
    failure_terms: dict[str, np.ndarray],
  ) -> None:
    n = len(self.stages)
    vectors = (
      stable,
      guard,
      current_failure,
      original_eligible,
      done,
      timeout,
      physical_dwell,
      guard_dwell,
      foot_dwell,
      compatible_first_event,
      ground_original_eligible,
    )
    if any(np.asarray(value).shape != (n,) for value in vectors):
      raise CalibrationProtocolError("First-episode vector shape mismatch")
    errors_xy = np.asarray(errors_xy)
    norm_errors = np.asarray(norm_errors)
    if errors_xy.shape != (n, 2, 2) or norm_errors.shape != (n, 2):
      raise CalibrationProtocolError("Expected FR/BR signed XY errors")
    if not np.isfinite(errors_xy).all() or not all(
      np.isfinite(value).all()
      for value in (physical_dwell, guard_dwell, foot_dwell, norm_errors)
    ):
      raise CalibrationNumericalError("Nonfinite first-event measurements")
    stable, guard, current_failure, original_eligible, done, timeout = (
      np.asarray(value, dtype=bool) for value in vectors[:6]
    )
    reconstructed = (
      (np.asarray(physical_dwell) >= 1.5 - 1e-6)
      & (np.asarray(guard_dwell) >= 1.0 - 1e-6)
      & ~current_failure
    )
    if np.any(self.active & (original_eligible != reconstructed)):
      raise CalibrationProtocolError(
        "Native original first-event reconstruction differs"
      )
    if np.any(self.active & (original_eligible != ground_original_eligible)):
      raise CalibrationProtocolError(
        "Shared v2 clock disagrees with the native v1 event"
      )
    if np.any(
      self.active & compatible_first_event & (~original_eligible | current_failure)
    ):
      raise CalibrationProtocolError(
        "Compatible event lacks native eligibility or has a current failure"
      )
    if np.any(self.active & done & ~(current_failure | original_eligible | timeout)):
      raise CalibrationProtocolError("Unattributed original termination")
    self.controls += 1
    self.scored_rows += int(self.active.sum())
    self.unscored_rows += int((~self.active).sum())
    # All arithmetic and thresholds come from the exact shared v2 tensor
    # state. This collector does not recompute norms or dwell in NumPy.
    self.foot_dwell[self.active] = np.asarray(foot_dwell)[self.active]
    for i in np.flatnonzero(self.active):
      trial = self.trials[i]
      trial["scored_controls"] += 1
      trial["maximum_foot_dwell_s"] = max(
        trial["maximum_foot_dwell_s"], float(self.foot_dwell[i])
      )
      if original_eligible[i]:
        if not done[i]:
          raise CalibrationProtocolError("Original v1 eligibility must terminate")
        trial["first_event"] = {
          "global_control": self.controls,
          "time_s": self.controls * self.step_dt,
          "errors_xy_m": errors_xy[i].tolist(),
          "norm_errors_m": norm_errors[i].tolist(),
          "physical_dwell_s": float(physical_dwell[i]),
          "readiness_dwell_s": float(guard_dwell[i]),
          "foot_dwell_s": float(self.foot_dwell[i]),
          "current_failure": bool(current_failure[i]),
          "compatible": bool(compatible_first_event[i]),
        }
      if done[i]:
        trial["terminal"] = {
          "global_control": self.controls,
          "physical_failure": bool(current_failure[i]),
          "failure_terms": [name for name, value in failure_terms.items() if value[i]],
          "timeout": bool(timeout[i]),
          "original_success": bool(original_eligible[i]),
        }
    self.active &= ~done

  def summary(self) -> dict:
    stages = {}
    for stage in (0, 1, 2):
      trials = [trial for trial in self.trials if trial["reset_stage"] == stage]
      stages[str(stage)] = {
        "worlds": len(trials),
        "first_events": sum(trial["first_event"] is not None for trial in trials),
        "compatible_first_events": sum(
          trial["first_event"] is not None and trial["first_event"]["compatible"]
          for trial in trials
        ),
        "physical_failures": sum(
          trial["terminal"] is not None and trial["terminal"]["physical_failure"]
          for trial in trials
        ),
        "timeouts": sum(
          trial["terminal"] is not None and trial["terminal"]["timeout"]
          for trial in trials
        ),
        "unfinished": sum(trial["terminal"] is None for trial in trials),
      }
    return {
      "trials": self.trials,
      "by_stage": stages,
      "meaning": "First physical episode only; no later episode is scored",
    }


def calibration_gate(
  first_episodes: dict, errors: dict, frozen_unchanged: bool
) -> dict:
  stages = first_episodes["by_stage"]
  counts = {str(stage): int(stages[str(stage)]["worlds"]) for stage in (0, 1, 2)}
  compatible = int(stages["0"]["compatible_first_events"])
  result = {
    "compatible_stage0_first_events": compatible,
    "expected_stage_counts": counts,
    "protocol_error_count": len(errors["protocol"]),
    "configuration_error_count": len(errors["configuration"]),
    "numerical_error_count": len(errors["numerical"]),
    "frozen_state_unchanged": frozen_unchanged,
  }
  result["passed"] = bool(
    compatible >= 1
    and all(count > 0 for count in counts.values())
    and not any(errors.values())
    and frozen_unchanged
  )
  result["meaning"] = "Possibility gate only; not coverage or rider qualification"
  return result


def validate_work(work: dict, num_envs: int = 2048, maximum: int = 750) -> None:
  """Reject missing work or hidden post-reset rows before emitting a valid gate."""
  ticks = work["global_controls"]
  if not 0 < ticks <= maximum or any(type(value) is not int for value in work.values()):
    raise CalibrationProtocolError("Invalid calibration work counters")
  if (
    work["actor_forward_calls"] != ticks
    or work["actor_forward_rows"] != num_envs * ticks
    or work["critic_forward_calls"] != 0
    or work["scored_first_episode_rows"] + work["unscored_postreset_rows"]
    != num_envs * ticks
    or work["physics_substeps"] != num_envs * ticks * 5
    or work["common_step_counter_after"] - work["common_step_counter_before"] != ticks
  ):
    raise CalibrationProtocolError("Calibration work accounting is inconsistent")


def main(argv: list[str] | None = None) -> int:
  args = parse_args(argv)
  for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "2")
  output = args.output_dir.resolve()
  output.mkdir(parents=True, exist_ok=False)
  started, cpu_started = time.perf_counter(), time.process_time()
  report = {
    "schema_version": 1,
    "protocol_version": PROTOCOL_VERSION,
    "checkpoint_sha256": args.checkpoint_sha256,
    "protocol": dict(PROTOCOL),
    "status": "failed",
    "ppo_updates": 0,
    "started_utc": datetime.now(timezone.utc).isoformat(),
    "errors": {"protocol": [], "configuration": [], "numerical": []},
    "work": {
      "global_controls": 0,
      "actor_forward_calls": 0,
      "actor_forward_rows": 0,
      "critic_forward_calls": 0,
      "scored_first_episode_rows": 0,
      "unscored_postreset_rows": 0,
      "physics_substeps": 0,
    },
  }
  env = raw = runner = collector = None
  before = after = None
  try:
    if sha256_file(args.checkpoint) != args.checkpoint_sha256:
      raise ValueError("Input checkpoint does not match its pinned SHA256")
    import torch
    from skateboard.tools.train_board_mount import (
      STAGES,
      configure_training_constraints,
      source_fingerprint,
    )

    import mjlab.tasks  # noqa: F401 -- task registration
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.pupper_skate.board_ground_landing import ground_landing_objective
    from mjlab.tasks.pupper_skate.mdp import mount, mount_curriculum
    from mjlab.tasks.pupper_skate.mdp.mount_ground_landing import GroundLandingState
    from mjlab.tasks.pupper_skate.mdp.mount_readiness import (
      configure_readiness_objective,
      guard_measurements,
      guard_ready,
      mount_readiness_success,
    )
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    from mjlab.utils.torch import configure_torch_backends

    torch.set_num_threads(2)
    configure_torch_backends()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
      raise ValueError("Requested CUDA calibration device is unavailable")
    task = STAGES["floor_free"]
    cfg, contract = configure_training_constraints(load_env_cfg(task), task)
    cfg, recipe = configure_readiness_objective(cfg, pose_lambda=2.0, gamma=0.99)
    cfg.scene.num_envs, cfg.seed = PROTOCOL["num_envs"], PROTOCOL["seed"]
    cfg.events["reset_mount"].params["easier_start_fraction"] = 0.2
    agent = load_rl_cfg(task)
    agent.seed, agent.logger = PROTOCOL["seed"], "tensorboard"
    agent.mount_training_contract = contract
    agent.board_mount_readiness_objective = recipe
    agent.readiness_checkpoint_sha256 = args.checkpoint_sha256
    report.update(
      ground_landing_objective=ground_landing_objective(),
      native_readiness_objective=recipe,
      source_sha256=source_fingerprint(),
      calibration_source_sha256=sha256_file(Path(__file__)),
    )
    if cfg.decimation != 5 or cfg.sim.mujoco.timestep * cfg.decimation != 0.02:
      raise ValueError(
        "Calibration requires the selected 20 ms / five substeps protocol"
      )

    class CachedObservationWrapper(RslRlVecEnvWrapper):
      def get_observations(self):
        self.last_observations = super().get_observations()
        return self.last_observations

    # Installed before constructing/wrapping the environment, including its
    # initial reset. The wrapper records the chosen labels, never resamples.
    with observe_reset_stages(mount_curriculum, cfg.scene.num_envs) as (stages, resets):
      raw = ManagerBasedRlEnv(cfg, device=args.device)
      env = CachedObservationWrapper(raw, clip_actions=agent.clip_actions)
      runner_cls = load_runner_cls(task)
      if runner_cls is None:
        raise ValueError("No native board-aware runner registered")
      runner = runner_cls(env, asdict(agent), None, args.device)
      runner.load(str(args.checkpoint), load_cfg=None)
      native = runner.board_aware_training_infos()["board_aware_training_state"]
      if (
        native["actor_updates_completed"] != 2000
        or native["bc_optimizer_steps_completed"] != 2000
        or raw.common_step_counter != 64000
        or runner.current_learning_iteration != 1993
      ):
        raise ValueError(
          "Calibration requires the selected complete PPO2000/BC2000 native input"
        )
      optimizer = runner.alg.optimizer.state_dict()
      adam_steps = [float(state["step"]) for state in optimizer["state"].values()]
      if len(adam_steps) != 17 or any(step != 40000 for step in adam_steps):
        raise ValueError("Calibration requires all 17 native Adam states at step40000")
      if not np.all(resets == 1):
        raise CalibrationProtocolError(
          "Exactly one initial reset per world is required"
        )
      collector = FirstEpisodeCollector(stages, raw.step_dt)
      foot_state = GroundLandingState(raw)
      term = raw.termination_manager.get_term_cfg("mount_success").func
      if not isinstance(term, mount_readiness_success):
        raise ValueError(
          "Calibration must retain the original v1 readiness termination"
        )
      observations = env.last_observations
      if observations["actor"].shape != (2048, 268) or observations["critic"].shape != (
        2048,
        113,
      ):
        raise ValueError("Native observation contract changed")
      runner.alg.eval_mode()
      before = frozen_components(runner)
      report["work"]["common_step_counter_before"] = raw.common_step_counter
      sim_start = raw._sim_step_counter
      original_compute = raw.termination_manager.compute

      def to_numpy(value):
        return value.detach().cpu().numpy()

      def capture_before_reset():
        done = original_compute()
        metrics = mount.mount_metrics(raw)
        require_finite_tensors(metrics, "pre-reset mount metrics")
        require_finite_tensors(
          guard_measurements(raw, metrics), "pre-reset readiness measurements"
        )
        for entity_name in ("robot", "board"):
          data = raw.scene[entity_name].data
          require_finite_tensors(
            {
              name: getattr(data, name)
              for name in (
                "joint_pos",
                "joint_vel",
                "root_link_pos_w",
                "root_link_quat_w",
                "root_link_lin_vel_w",
                "root_link_ang_vel_w",
              )
            },
            f"pre-reset {entity_name} state",
          )
        foot_state.update(raw, metrics)
        failed = mount._failed(raw)
        collector.update(
          stable=to_numpy(metrics["stable"]),
          guard=to_numpy(guard_ready(raw, metrics)),
          current_failure=to_numpy(failed),
          original_eligible=to_numpy(raw.termination_manager.get_term("mount_success")),
          done=to_numpy(done),
          timeout=to_numpy(raw.termination_manager.time_outs),
          errors_xy=to_numpy(foot_state.errors_xy),
          norm_errors=to_numpy(foot_state.norm_errors),
          foot_dwell=to_numpy(foot_state.foot_time),
          compatible_first_event=to_numpy(foot_state.compatible_first_event),
          ground_original_eligible=to_numpy(foot_state.original_eligible),
          physical_dwell=to_numpy(term.stable_time),
          guard_dwell=to_numpy(term.guard_time),
          failure_terms={
            name: to_numpy(raw.termination_manager.get_term(name))
            for name in raw.termination_manager.active_terms
            if name != "mount_success"
            and not raw.termination_manager.get_term_cfg(name).time_out
          },
        )
        # Only the observer's clocks reset here; the environment's original
        # automatic reset follows normally after reward computation.
        foot_state.reset(done.nonzero(as_tuple=False).squeeze(-1))
        return done

      raw.termination_manager.compute = capture_before_reset
      try:
        with torch.inference_mode():
          for _ in range(PROTOCOL["max_global_controls"]):
            if not collector.active.any():
              break
            require_finite_tensors(observations, "full inference observations")
            actions = sample_frozen_actions(runner, observations)
            # Count every inferred row even if validation or physics later
            # fails. Successful measurement rows remain separately observable.
            count_actor_batch(report["work"], collector.active)
            if not torch.isfinite(actions).all():
              raise CalibrationNumericalError(
                "Nonfinite stochastic actions in full batch"
              )
            observations, rewards, _, _ = env.step(actions)
            require_finite_tensors(observations, "returned full-batch observations")
            if not torch.isfinite(rewards).all():
              raise CalibrationNumericalError("Nonfinite rewards in full physics batch")
      finally:
        raw.termination_manager.compute = original_compute
        report["work"].update(
          global_controls=raw.common_step_counter
          - report["work"]["common_step_counter_before"],
          common_step_counter_after=raw.common_step_counter,
          physics_substeps=(raw._sim_step_counter - sim_start) * raw.num_envs,
        )
        report["successfully_measured_first_episode_rows"] = collector.scored_rows
      after = frozen_components(runner)
      validate_work(report["work"])
      if before != after:
        raise CalibrationProtocolError(
          "Frozen native learning state changed during calibration"
        )
      if sha256_file(args.checkpoint) != args.checkpoint_sha256:
        raise CalibrationProtocolError("Input checkpoint changed during calibration")
      report["status"] = "completed"
  except BaseException as exc:
    category = (
      "numerical"
      if isinstance(exc, CalibrationNumericalError)
      else "protocol"
      if isinstance(exc, CalibrationProtocolError)
      else "configuration"
    )
    report["errors"][category].append(f"{type(exc).__name__}: {exc}")
  finally:
    if runner is not None and before is not None and after is None:
      try:
        after = frozen_components(runner)
      except Exception as exc:
        report["errors"]["protocol"].append(f"Frozen-state proof failed: {exc}")
    report["frozen_state"] = {
      "before_sha256": state_digest(before) if before is not None else None,
      "after_sha256": state_digest(after) if after is not None else None,
      "before_components": before,
      "after_components": after,
      "unchanged": before is not None and before == after,
      "covered": [
        "actor_including_distribution_and_normalizer",
        "critic_including_normalizer",
        "optimizer_including_Adam_and_param_groups",
        "scheduler_learning_rate",
        "native_iteration_and_PPO_BC_lineage",
      ],
      "excludes": [
        "environment_common_step_counter",
        "sampling_RNG",
        "ephemeral_action_distribution_cache",
      ],
    }
    if collector is None:
      report["first_episodes"] = FirstEpisodeCollector(
        np.array([], dtype=int)
      ).summary()
    else:
      report["first_episodes"] = collector.summary()
    try:
      if env is not None:
        env.close()
      elif raw is not None:
        raw.close()
    except Exception as exc:
      report["errors"]["protocol"].append(f"Environment close failed: {exc}")
      report["status"] = "failed"
    report["gate"] = calibration_gate(
      report["first_episodes"], report["errors"], report["frozen_state"]["unchanged"]
    )
    report.update(
      wall_s=time.perf_counter() - started,
      process_cpu_s=time.process_time() - cpu_started,
      finished_utc=datetime.now(timezone.utc).isoformat(),
    )
    (output / "calibration.json").write_text(
      json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
  print(
    json.dumps(
      {"status": report["status"], "gate": report["gate"], "output": str(output)}
    )
  )
  return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
  raise SystemExit(main())
