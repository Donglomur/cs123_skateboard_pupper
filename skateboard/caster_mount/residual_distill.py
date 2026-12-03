"""Fit an encoder correction while preserving the successful BC actor exactly.

The residual is trained on actual saved observations and explicitly mathematical
encoder augmentation. A block-diagonal compilation produces one conventional
69-input dense ELU MLP. Neither the correction law nor a second Python policy
runs in deployment. This module constructs no environment and performs no physics.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import resource
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
from skateboard.caster_mount.distill import (
  BASE_JSON_SHA,
  BASE_NATIVE_SHA,
  LAW_ACCEPTED_SOURCE_SHA,
  LAW_SHA,
  TEACHER_DATA_SHA,
  VALIDATOR_SHA,
  augment_measured_encoders,
  load_teacher_trajectories,
  replace_network_layers,
)
from skateboard.caster_mount.limit_teacher import (
  COMPONENTS,
  CONFIG,
  encoder_limit_delta,
)
from skateboard.caster_mount.train import atomic_json, file_sha256

CONTRACT = "caster_encoder_residual_distillation_v1"
HIDDEN_DIMS = (320, 192, 192)
BASE_DIMS = (256, 128, 128)
RESIDUAL_DIMS = (64, 64, 64)
ENCODER_COLUMNS = tuple(range(33, 57))
SECOND_TEACHER_SHA = "652848710ef4da7b91b011239019c37e47fc1e2d5472f8e04f1697bafdfc9b9c"
ANCHOR_SHA = "a3b28d5aa6aa26d18b70b0fb50d91694001eb32df68807650e322b6cefc0d63b"


def merge_dense_layers(
  base_layers: list[tuple[np.ndarray, np.ndarray]],
  residual_layers: list[tuple[np.ndarray, np.ndarray]],
  *,
  encoder_columns: tuple[int, ...] = ENCODER_COLUMNS,
  output_scale: float = 0.05 / 0.75,
) -> list[tuple[np.ndarray, np.ndarray]]:
  """Compile two equal-depth ELU stacks into one sequential dense network."""
  if len(base_layers) != 4 or len(residual_layers) != 4:
    raise ValueError("both stacks require four linear layers and three ELU activations")
  for layers in (base_layers, residual_layers):
    previous = None
    for weight, bias in layers:
      if weight.ndim != 2 or bias.shape != (weight.shape[0],):
        raise ValueError("invalid dense weight or bias shape")
      if previous is not None and weight.shape[1] != previous:
        raise ValueError("dense layer chain is inconsistent")
      if not np.isfinite(weight).all() or not np.isfinite(bias).all():
        raise ValueError("nonfinite dense parameters")
      previous = weight.shape[0]
  input_size = base_layers[0][0].shape[1]
  if (
    len(encoder_columns) != residual_layers[0][0].shape[1]
    or len(set(encoder_columns)) != len(encoder_columns)
    or any(type(i) is not int or not 0 <= i < input_size for i in encoder_columns)
  ):
    raise ValueError("invalid encoder input columns")
  if base_layers[-1][0].shape[0] != residual_layers[-1][0].shape[0]:
    raise ValueError("base and residual output sizes differ")
  if not math.isfinite(output_scale) or output_scale <= 0:
    raise ValueError("positive finite residual output scale required")
  merged = []
  for i, ((bw, bb), (rw, rb)) in enumerate(
    zip(base_layers, residual_layers, strict=True)
  ):
    dtype = np.result_type(bw, bb, rw, rb)
    if i == 0:
      weight = np.zeros((len(bb) + len(rb), input_size), dtype=dtype)
      weight[: len(bb)] = bw
      weight[len(bb) :, list(encoder_columns)] = rw
      bias = np.concatenate((bb, rb))
    elif i == 3:
      weight = np.concatenate((bw, rw * output_scale), axis=1)
      bias = bb + rb * output_scale
    else:
      weight = np.zeros((len(bb) + len(rb), bw.shape[1] + rw.shape[1]), dtype=dtype)
      weight[: len(bb), : bw.shape[1]] = bw
      weight[len(bb) :, bw.shape[1] :] = rw
      bias = np.concatenate((bb, rb))
    merged.append((weight, bias))
  return merged


def load_actor_initialization(
  runner: Any,
  checkpoint: Path,
  *,
  motion_sha256: str,
  device: str,
) -> dict[str, Any]:
  """Strict actor-only transfer after constructing the declared wide actor."""
  import torch

  if runner.current_learning_iteration != 0 or runner.alg.optimizer.state:
    raise ValueError(
      "residual initialization requires fresh PPO counters and optimizer"
    )
  saved = torch.load(checkpoint, map_location=device, weights_only=False)
  infos = saved.get("infos", {})
  info = infos.get("caster_residual_distillation", {})
  if (
    info.get("contract") != CONTRACT
    or info.get("actor_input_size") != 69
    or info.get("actor_output_size") != 12
    or info.get("completed_ppo_updates") != 0
    or info.get("actor_hidden_dims") != list(HIDDEN_DIMS)
    or infos.get("actor_hidden_dims") != list(HIDDEN_DIMS)
    or info.get("actor_activation") != "elu"
    or infos.get("actor_activation") != "elu"
  ):
    raise ValueError("native checkpoint lacks the declared residual actor contract")
  if info.get("motion_sha256") != motion_sha256:
    raise ValueError("residual actor uses a different motion reference")
  count = info.get("normalizer_until_count")
  if type(count) is not int or count <= 0:
    raise ValueError("invalid residual normalization freeze metadata")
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
    raise ValueError("residual normalizer count mismatch")
  actor.obs_normalizer.until = count
  return {
    **info,
    "checkpoint_sha256": file_sha256(checkpoint),
    "transfer": "compiled actor only; fresh critic, PPO optimizer, counters and physics",
  }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  for name in ("checkpoint", "template", "anchor-data", "validator", "output"):
    parser.add_argument("--" + name, type=Path, required=True)
  parser.add_argument("--teacher-data", type=Path, nargs=2, required=True)
  parser.add_argument("--max-updates", type=int, default=20000)
  parser.add_argument("--batch-size", type=int, default=1024)
  parser.add_argument("--max-cpu-seconds", type=float, default=600)
  parser.add_argument("--learning-rate", type=float, default=1e-3)
  parser.add_argument("--target-error", type=float, default=0.002)
  parser.add_argument("--eval-every", type=int, default=200)
  parser.add_argument("--seed", type=int, default=4401)
  parser.add_argument("--augmentation-seed", type=int, default=4402)
  parser.add_argument("--validation-seed", type=int, default=4403)
  args = parser.parse_args(argv)
  if not 0 < args.max_updates <= 20000 or not 4 <= args.batch_size <= 1024:
    parser.error("selected ceiling is 20000 updates and 1024 samples per batch")
  if not 45 < args.max_cpu_seconds <= 600 or args.eval_every <= 0:
    parser.error("CPU budget must be in (45,600] and eval-every positive")
  if not 0 < args.learning_rate <= 1e-3 or not 0 < args.target_error <= 0.002:
    parser.error("learning rate or fit target exceeds selected recipe")
  if args.augmentation_seed == args.validation_seed:
    parser.error("function-fit and validation augmentation seeds must differ")
  return args


def run(args: argparse.Namespace) -> dict[str, Any]:
  output = args.output.expanduser().resolve()
  output.mkdir(parents=True, exist_ok=False)
  wall0, cpu0 = time.monotonic(), time.process_time()
  children0 = resource.getrusage(resource.RUSAGE_CHILDREN)

  def cpu_used():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return (
      time.process_time()
      - cpu0
      + usage.ru_utime
      + usage.ru_stime
      - children0.ru_utime
      - children0.ru_stime
    )

  report: dict[str, Any] = {
    "contract": CONTRACT,
    "state": "initializing",
    "qualified": False,
    "learned_goal_pass": False,
    "scope": "frozen-base residual function fitting; no simulator or new physical qualification",
    "prediction": "preserve base outside correction region and prevent FR2 crossing without later lift failure",
    "comparators": {
      "original_BC": "joint-only controller failure",
      "whole_network_distillation_v1": "FR2 fixed but robot tilt at20.038s; failed fit target and later lift",
    },
    "arguments": {
      k: str(v)
      if isinstance(v, Path)
      else [str(p) for p in v]
      if isinstance(v, list)
      else v
      for k, v in vars(args).items()
    },
    "cost": {
      "physics_steps": 0,
      "environment_control_steps": 0,
      "updates": 0,
      "training_sample_exposures": 0,
      "base_actor_samples": 0,
      "residual_actor_samples": 0,
      "compiled_actor_samples": 0,
      "json_actor_samples": 0,
      "teacher_function_samples": 0,
    },
  }
  stopped, previous = [], {}

  def stop(signum, _frame):
    if not stopped:
      stopped.append(signal.Signals(signum).name)

  for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1):
    previous[sig] = signal.signal(sig, stop)
  try:
    import torch
    from rsl_rl.models import MLPModel
    from rsl_rl.modules import MLP
    from rsl_rl.modules.normalization import EmpiricalNormalization
    from tensordict import TensorDict

    from mjlab.tasks.pupper.export import convert_pupper_policy, json_forward
    from mjlab.utils.torch import configure_torch_backends

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    configure_torch_backends(allow_tf32=False)
    rng = np.random.default_rng(args.seed)
    hashes: dict[str, Any] = {
      name: file_sha256(getattr(args, name))
      for name in ("checkpoint", "template", "anchor_data", "validator")
    }
    hashes["teacher_data"] = [file_sha256(path) for path in args.teacher_data]
    for name, expected in (
      ("checkpoint", BASE_NATIVE_SHA),
      ("template", BASE_JSON_SHA),
      ("anchor_data", ANCHOR_SHA),
      ("validator", VALIDATOR_SHA),
      ("teacher_data", [TEACHER_DATA_SHA, SECOND_TEACHER_SHA]),
    ):
      if hashes[name] != expected:
        raise ValueError(f"selected input {name} changed")
    report["input_sha256"] = hashes
    report["source_sha256"] = file_sha256(Path(__file__))
    report["teacher_law_sha256"] = file_sha256(
      Path(__file__).with_name("limit_teacher.py")
    )
    if report["teacher_law_sha256"] not in LAW_ACCEPTED_SOURCE_SHA:
      raise ValueError("predeclared encoder law source changed")
    report["original_teacher_law_sha256"] = LAW_SHA
    report["teacher_law_parameters"] = vars(CONFIG)
    report["runtime"] = {
      "python": sys.version,
      "torch": torch.__version__,
      "numpy": np.__version__,
      "torch_threads": torch.get_num_threads(),
      "device": "cpu",
      "simulator_created": False,
    }
    template = json.loads(args.template.read_text())
    records, critical, context, trajectories = load_teacher_trajectories(
      args.teacher_data
    )
    actual = records["observation"].astype(np.float32)
    with np.load(args.anchor_data, allow_pickle=False) as data:
      anchors = data["observations"].astype(np.float32)
    training_aug, train_centers = augment_measured_encoders(
      actual, context, 64, args.augmentation_seed
    )
    validation_aug, validation_centers = augment_measured_encoders(
      actual, context, 32, args.validation_seed
    )
    raw = np.concatenate((actual, anchors, training_aug, validation_aug))
    if raw.shape[1] != 69 or not np.isfinite(raw).all():
      raise ValueError("invalid actual or mathematical observations")
    n_actual, n_anchor, n_aug = len(actual), len(anchors), len(training_aug)
    n_fit = n_actual + n_anchor + n_aug
    sections = {
      "actual": np.arange(n_actual),
      "critical_actual": critical,
      "anchors": np.arange(n_actual, n_actual + n_anchor),
      "mathematical_training": np.arange(n_actual + n_anchor, n_fit),
      "mathematical_validation": np.arange(n_fit, len(raw)),
    }
    reference_start_rows = []
    for index, trajectory in enumerate(trajectories):
      begin = trajectory["row_offset"]
      sections[f"actual_trajectory_{index}"] = np.arange(
        begin, begin + trajectory["rows"]
      )
      reference_start_rows.extend(
        begin
        + np.flatnonzero(
          np.all(
            actual[begin : begin + trajectory["rows"], :24] == actual[begin, :24],
            axis=1,
          )
        )
      )
    sections["actual_reference_start"] = np.asarray(
      reference_start_rows, dtype=np.int64
    )
    report["physical_teacher_trajectories"] = trajectories
    data_report: dict[str, Any] = {key: len(rows) for key, rows in sections.items()}
    report["data"] = data_report
    report["data"]["augmentation_status"] = (
      "mathematical encoder perturbations, not physical trajectories or protected validation"
    )
    np.savez_compressed(
      output / "mathematical_augmentation.npz",
      training=training_aug,
      validation=validation_aug,
      training_center_rows=train_centers,
      validation_center_rows=validation_centers,
      critical_actual_rows=critical,
    )
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)

    def make_actor(dims):
      return MLPModel(
        obs=TensorDict({"actor": torch.as_tensor(actual[:1])}, batch_size=[1]),
        obs_groups={"actor": ["actor"]},
        obs_set="actor",
        output_dim=12,
        hidden_dims=dims,
        activation="elu",
        obs_normalization=True,
        distribution_cfg={
          "class_name": "rsl_rl.modules.distribution:GaussianDistribution",
          "init_std": 0.15,
          "std_type": "scalar",
        },
      )

    base = make_actor(BASE_DIMS)
    base.load_state_dict(checkpoint["actor_state_dict"], strict=True)
    base_normalizer = cast(EmpiricalNormalization, base.obs_normalizer)
    base_normalizer.until = int(cast(torch.Tensor, base_normalizer.count).item())
    base.eval().requires_grad_(False)
    frozen_base = copy.deepcopy(base.state_dict())
    with torch.no_grad():
      normalized = base.obs_normalizer(torch.as_tensor(raw)).clone()
      base_predictions = torch.cat(
        [base.mlp(part) for part in normalized.split(4096)]
      ).numpy()
    report["cost"]["base_actor_samples"] += len(raw)
    encoded = normalized[:, 33:57].contiguous()
    real_rows = n_actual + n_anchor
    report["base_json_torch_max_error"] = float(
      np.abs(
        json_forward(template, raw[:real_rows]) - base_predictions[:real_rows]
      ).max()
    )
    report["cost"]["json_actor_samples"] += real_rows
    report["recorded_base_max_error"] = float(
      np.abs(records["base_raw_action"] - base_predictions[:n_actual]).max()
    )
    if (
      max(report["base_json_torch_max_error"], report["recorded_base_max_error"])
      >= 1e-3
    ):
      raise RuntimeError("selected native actor and actual teacher base disagree")
    default, lower, upper = [
      np.asarray(template[key])
      for key in ("default_joint_pos", "joint_lower_limits", "joint_upper_limits")
    ]
    delta = np.stack(
      [
        encoder_limit_delta(row[33:45] + default, row[45:57], lower, upper)
        for row in raw
      ]
    )
    report["cost"]["teacher_function_samples"] += len(raw)
    unit_targets = torch.as_tensor(
      (delta / CONFIG.maximum_target_correction_rad).astype(np.float32)
    )
    output_scale = CONFIG.maximum_target_correction_rad / template["action_scale"]
    report["recorded_teacher_max_error"] = float(
      np.abs(
        base_predictions[:n_actual]
        + delta[:n_actual] / template["action_scale"]
        - records["teacher_raw_action"]
      ).max()
    )
    if report["recorded_teacher_max_error"] >= 1e-3:
      raise RuntimeError(
        "known correction labels disagree with passing teacher actions"
      )
    active_channels = np.flatnonzero(np.any(delta[:n_fit] != 0, axis=0))
    zero_channels = np.setdiff1d(np.arange(12), active_channels)
    if not len(active_channels):
      raise ValueError("selected training data lacks a corrective target")
    if np.any(delta[n_fit:, zero_channels] != 0):
      raise ValueError(
        "mathematical validation exposes a channel absent from correction training"
      )
    report["active_output_channels"] = active_channels.tolist()
    report["zero_label_output_channels"] = zero_channels.tolist()
    residual = MLP(24, 12, RESIDUAL_DIMS, "elu")
    last = cast(torch.nn.Linear, residual[-1])
    torch.nn.init.zeros_(last.weight)
    torch.nn.init.zeros_(cast(torch.Tensor, last.bias))
    optimizer = torch.optim.Adam(residual.parameters(), lr=args.learning_rate)
    compiled = make_actor(HIDDEN_DIMS)
    for key, value in frozen_base.items():
      if not key.startswith("mlp."):
        compiled.state_dict()[key].copy_(value)
    cast(EmpiricalNormalization, compiled.obs_normalizer).until = base_normalizer.until
    compiled.eval()

    def dense_layers(module):
      return [layer for layer in module.modules() if isinstance(layer, torch.nn.Linear)]

    def compile_current():
      def arrays(module):
        return [
          (layer.weight.detach().numpy(), layer.bias.detach().numpy())
          for layer in dense_layers(module)
        ]

      merged = merge_dense_layers(
        arrays(base.mlp), arrays(residual), output_scale=output_scale
      )
      with torch.no_grad():
        for layer, (weight, bias) in zip(
          dense_layers(compiled.mlp), merged, strict=True
        ):
          if (
            tuple(layer.weight.shape) != weight.shape
            or tuple(layer.bias.shape) != bias.shape
          ):
            raise RuntimeError("compiled RSL shape mismatch")
          layer.weight.copy_(torch.as_tensor(weight))
          layer.bias.copy_(torch.as_tensor(bias))

    compile_current()
    with torch.no_grad():
      initial = compiled.mlp(normalized[:real_rows]).numpy()
    report["cost"]["compiled_actor_samples"] += real_rows
    report["initial_zero_residual_base_max_error"] = float(
      np.abs(initial - base_predictions[:real_rows]).max()
    )
    if report["initial_zero_residual_base_max_error"] >= 1e-3:
      raise RuntimeError("zero-residual compiled actor does not preserve base")
    active_rows = np.flatnonzero(np.any(delta[:n_fit] != 0, axis=1))
    near_indices = np.r_[context, sections["mathematical_training"]]
    near_zero = near_indices[~np.any(delta[near_indices] != 0, axis=1)]
    groups = [critical, active_rows, near_zero, np.arange(real_rows)]
    if any(not len(group) for group in groups):
      raise ValueError("balanced correction/near-zero/anchor groups must be populated")
    counts = [args.batch_size // 4] * 3
    counts.append(args.batch_size - sum(counts))
    report["sampling"] = {
      "groups": [
        "critical_actual",
        "active_function",
        "near_boundary_zero",
        "actual_and_anchors",
      ],
      "sizes": [len(group) for group in groups],
      "batch_counts": counts,
      "loss": "unit-target MSE + 0.5*largest64 squared component errors",
      "target_scale_rad": 0.05,
      "compiled_output_scale": output_scale,
    }
    history = []

    def evaluate(update):
      residual.eval()
      with torch.no_grad():
        predictions = torch.cat(
          [residual(part) for part in encoded.split(4096)]
        ).numpy()
      report["cost"]["residual_actor_samples"] += len(raw)
      error = predictions * output_scale - delta / template["action_scale"]
      zero_error = (
        float(np.abs(predictions[:, zero_channels]).max())
        if len(zero_channels)
        else 0.0
      )
      if zero_error != 0:
        raise RuntimeError("zero-label residual channels changed from exact zero")
      actual_zero = np.flatnonzero(~np.any(delta[:n_actual] != 0, axis=1))
      reference_zero = sections["actual_reference_start"][
        ~np.any(delta[sections["actual_reference_start"]] != 0, axis=1)
      ]
      return {
        "update": update,
        "maximum_abs_action_error": float(np.abs(error).max()),
        "mse": float(np.square(error).mean()),
        "zero_label_channel_max": zero_error,
        "section_maximum_errors": {
          key: float(np.abs(error[ids]).max()) for key, ids in sections.items()
        },
        "zero_target_state_max_correction": float(
          np.abs(predictions[~np.any(delta != 0, axis=1)] * output_scale).max()
        ),
        "zero_target_actual_max_correction": float(
          np.abs(predictions[actual_zero] * output_scale).max()
        ),
        "zero_target_reference_start_max_correction": float(
          np.abs(predictions[reference_zero] * output_scale).max()
        ),
        "cpu_seconds": cpu_used(),
      }

    if cpu_used() >= args.max_cpu_seconds - 45:
      raise RuntimeError("preparation consumed fit/export CPU reserve")
    report["state"] = "fitting"
    best = evaluate(0)
    report["baseline_fit"] = best
    best_state, best_optimizer = (
      copy.deepcopy(residual.state_dict()),
      copy.deepcopy(optimizer.state_dict()),
    )
    active_t = torch.as_tensor(active_channels)
    for update in range(1, args.max_updates + 1):
      if stopped or cpu_used() >= args.max_cpu_seconds - 45:
        report["stop_reason"] = stopped[0] if stopped else "CPU budget reserve reached"
        break
      ids = torch.as_tensor(
        np.concatenate(
          [
            rng.choice(group, size=count, replace=True)
            for group, count in zip(groups, counts, strict=True)
          ]
        )
      )
      residual.train()
      squared = (
        residual(encoded[ids])[:, active_t] - unit_targets[ids][:, active_t]
      ).square()
      loss = (
        squared.mean()
        + 0.5 * squared.flatten().topk(min(64, squared.numel())).values.mean()
      )
      if not torch.isfinite(loss):
        raise RuntimeError("nonfinite residual fit loss")
      optimizer.zero_grad(set_to_none=True)
      loss.backward()
      torch.nn.utils.clip_grad_norm_(residual.parameters(), 1.0)
      optimizer.step()
      for group in optimizer.param_groups:
        group["lr"] = args.learning_rate * (
          0.01 + 0.99 * (1 + math.cos(math.pi * update / args.max_updates)) / 2
        )
      report["cost"]["updates"] = update
      report["cost"]["training_sample_exposures"] += args.batch_size
      if update % args.eval_every and update != args.max_updates:
        continue
      fit = evaluate(update)
      history.append(fit)
      if (fit["maximum_abs_action_error"], fit["mse"]) < (
        best["maximum_abs_action_error"],
        best["mse"],
      ):
        best, best_state, best_optimizer = (
          fit,
          copy.deepcopy(residual.state_dict()),
          copy.deepcopy(optimizer.state_dict()),
        )
      atomic_json(output / "fit_progress.json", {"latest": fit, "best": best})
      print(
        f"[RESIDUAL] update={update} max={fit['maximum_abs_action_error']:.6g} zero={fit['zero_target_state_max_correction']:.6g} cpu={cpu_used():.2f}",
        flush=True,
      )
      if best["maximum_abs_action_error"] <= args.target_error:
        report["stop_reason"] = "predeclared fit target reached"
        break
    latest = report["cost"]["updates"]
    if latest and (not history or history[-1]["update"] != latest):
      fit = evaluate(latest)
      history.append(fit)
      if (fit["maximum_abs_action_error"], fit["mse"]) < (
        best["maximum_abs_action_error"],
        best["mse"],
      ):
        best, best_state, best_optimizer = (
          fit,
          copy.deepcopy(residual.state_dict()),
          copy.deepcopy(optimizer.state_dict()),
        )
    residual.load_state_dict(best_state)
    residual.eval()
    if len(zero_channels) and (
      torch.count_nonzero(last.weight[zero_channels]).item()
      or torch.count_nonzero(cast(torch.Tensor, last.bias)[zero_channels]).item()
    ):
      raise RuntimeError(
        "globally zero-label residual output parameters are not exactly zero"
      )
    if any(
      not torch.equal(base.state_dict()[key], value)
      for key, value in frozen_base.items()
    ):
      raise RuntimeError("frozen base network, normalizer or std changed")
    compile_current()
    with torch.no_grad():
      residual_mean = (
        torch.cat([residual(part) for part in encoded.split(4096)]).numpy()
        * output_scale
      )
      combined_mean = torch.cat(
        [compiled.mlp(part) for part in normalized.split(4096)]
      ).numpy()
    report["cost"]["residual_actor_samples"] += len(raw)
    report["cost"]["compiled_actor_samples"] += len(raw)
    compiled_error = float(
      np.abs(combined_mean - (base_predictions + residual_mean)).max()
    )
    if compiled_error >= 1e-3:
      raise RuntimeError("compiled actor and parallel sum differ")
    for key, value in frozen_base.items():
      if not key.startswith("mlp.") and not torch.equal(
        compiled.state_dict()[key], value
      ):
        raise RuntimeError("compiled actor changed frozen normalizer or std")
    converted = convert_pupper_policy(
      compiled,
      action_scale=template["action_scale"],
      kp=template["kp"],
      kd=template["kd"],
      default_joint_pos=template["default_joint_pos"],
      joint_lower_limits=template["joint_lower_limits"],
      joint_upper_limits=template["joint_upper_limits"],
      observation_history=1,
      single_obs_dim=69,
      use_imu=template["use_imu"],
      obs_components=COMPONENTS,
    )
    exported = replace_network_layers(template, converted)
    exported_mean = json_forward(exported, raw)
    report["cost"]["json_actor_samples"] += len(raw)
    parity = float(np.abs(exported_mean - combined_mean).max())
    if not math.isfinite(parity) or parity >= 1e-3:
      raise RuntimeError(f"compiled JSON parity failed: {parity}")
    np.savez_compressed(
      output / "fit_predictions.npz",
      observations=raw,
      teacher_delta_q=delta,
      base_raw_actions=base_predictions,
      residual_raw_actions=residual_mean,
      compiled_raw_actions=combined_mean,
      actual_rows=np.arange(n_actual),
      anchor_rows=sections["anchors"],
      training_function_rows=sections["mathematical_training"],
      validation_function_rows=sections["mathematical_validation"],
    )
    atomic_json(output / "policy.json", exported)
    info = {
      "contract": CONTRACT,
      "actor_hidden_dims": list(HIDDEN_DIMS),
      "actor_activation": "elu",
      "actor_input_size": 69,
      "actor_output_size": 12,
      "completed_ppo_updates": 0,
      "normalizer_until_count": base.obs_normalizer.until,
      "normalizer_count": int(cast(torch.Tensor, base_normalizer.count).item()),
      "motion_sha256": checkpoint["infos"]["caster_bootstrap"]["motion_sha256"],
      "source_sha256": report["source_sha256"],
      "input_sha256": hashes,
      "teacher_law_sha256": report["teacher_law_sha256"],
      "original_teacher_law_sha256": LAW_SHA,
      "physical_teacher_trajectories": trajectories,
      "selected_residual_update": best["update"],
      "executed_residual_updates": report["cost"]["updates"],
      "residual_hidden_dims": list(RESIDUAL_DIMS),
      "residual_encoder_columns": list(ENCODER_COLUMNS),
      "residual_output_scale": output_scale,
      "frozen_base_exact": True,
      "zero_label_output_channels": zero_channels.tolist(),
      "standalone_actor": True,
      "runtime_external_teacher": False,
      "qualified": False,
      "fit": best,
      "compiled_parallel_max_error": compiled_error,
      "parity_max_error": parity,
    }
    saved = copy.deepcopy(checkpoint)
    if saved["optimizer_state_dict"]["state"]:
      raise RuntimeError("base native PPO optimizer is not fresh")
    saved["actor_state_dict"] = copy.deepcopy(compiled.state_dict())
    saved.pop("bc_optimizer_state_dict", None)
    saved["iter"] = -1
    saved["infos"] = {
      "actor_hidden_dims": list(HIDDEN_DIMS),
      "actor_activation": "elu",
      "caster_residual_distillation": info,
      "env_state": {"common_step_counter": 0},
    }
    torch.save(saved, output / "model_0.pt")
    torch.save(
      {
        "residual_state_dict": best_state,
        "optimizer_state_dict": best_optimizer,
        "selected_update": best["update"],
        "provenance": info,
      },
      output / "residual_fit.pt",
    )
    validator = subprocess.run(
      [
        sys.executable,
        str(args.validator),
        "--validate-only",
        str(output / "policy.json"),
      ],
      capture_output=True,
      text=True,
      timeout=20,
    )
    (output / "validator_stdout.txt").write_text(validator.stdout)
    (output / "validator_stderr.txt").write_text(validator.stderr)
    report["validator_returncode"] = validator.returncode
    if validator.returncode:
      raise RuntimeError("stock robot validator rejected compiled actor")
    report.update(
      state="completed",
      selected_fit=best,
      fit_history=history,
      fit_target_met=best["maximum_abs_action_error"] <= args.target_error,
      frozen_base_exact=True,
      compiled_parallel_max_error=compiled_error,
      parity_max_error=parity,
      native_checkpoint_sha256=file_sha256(output / "model_0.pt"),
      policy_sha256=file_sha256(output / "policy.json"),
      provenance=info,
    )
    atomic_json(output / "distillation.json", info)
  except BaseException as exc:
    report.update(state="failed", error=f"{type(exc).__name__}: {exc}")
    raise
  finally:
    report["cost"].update(cpu_seconds=cpu_used(), wall_seconds=time.monotonic() - wall0)
    report["cost"]["cpu_ceiling_exceeded"] = (
      report["cost"]["cpu_seconds"] > args.max_cpu_seconds
    )
    report["cost"]["network_forward_sample_evaluations"] = sum(
      report["cost"][key]
      for key in (
        "training_sample_exposures",
        "base_actor_samples",
        "residual_actor_samples",
        "compiled_actor_samples",
        "json_actor_samples",
      )
    )
    report["artifacts"] = {
      path.name: file_sha256(path)
      for path in output.iterdir()
      if path.is_file() and path.name != "report.json"
    }
    atomic_json(output / "report.json", report)
    for sig, handler in previous.items():
      signal.signal(sig, handler)
  return report


def main(argv: list[str] | None = None) -> int:
  return 0 if run(parse_args(argv))["state"] == "completed" else 2


if __name__ == "__main__":
  raise SystemExit(main())
