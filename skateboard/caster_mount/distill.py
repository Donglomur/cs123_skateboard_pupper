"""Distill the passing BC-plus-encoder teacher into a standalone tracking MLP.

No simulator is constructed. Actual teacher observations and original nominal
demonstration observations anchor the fit. Explicit mathematical q/qdot
augmentation probes the known teacher function; it is not physical rollout or
held-out physical evidence. Only MLP weights change: the observation normalizer,
Gaussian std, motion, gains, limits and deployment metadata remain frozen.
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
from skateboard.caster_mount.limit_teacher import (
  COMPONENTS,
  CONFIG,
  encoder_limit_delta,
)
from skateboard.caster_mount.train import atomic_json, file_sha256

CONTRACT = "caster_encoder_teacher_distillation_v1"
BASE_NATIVE_SHA = "5d1ce5661f6f0d87142022060e075b2d3a47892049261f746143189f96eb42e3"
BASE_JSON_SHA = "e0bec41e8986bf252218c9f279b06b6318250a37639b24d6c118cd8683dc5bf7"
TEACHER_DATA_SHA = "0793e355e7a1dbddafe4264504a9d38d5b5a5bd23d1f716623ee78c67a1884db"
VALIDATOR_SHA = "f69f3f82a93bb672282fc7012165b188fad188cc730ab4fe4f9741c5a9fce164"
LAW_SHA = "5f1be690a8444cd1ac4be8078c076a002c4a52ff1ffc52deec49b093270e8b77"
# Preserve the teacher-data source identity. Reviewed later source variants
# change only formatting and a local dataset-dictionary type annotation.
LAW_ACCEPTED_SOURCE_SHA = frozenset(
  {
    LAW_SHA,
    "f8759585bc0cc64f04b24de93471a43ccc82b92fdba41c5afc85a860879af638",
    "887c2c46b3cca9fab07013729f90121fb8f6462661e83574f984e90fdb52acf9",
  }
)


def validate_teacher_law_source(path: Path) -> str:
  """Validate exact reviewed teacher bytes before any fitting begins."""
  source_sha = file_sha256(path)
  if source_sha not in LAW_ACCEPTED_SOURCE_SHA:
    raise ValueError("predeclared teacher law source changed")
  return source_sha


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
  p = argparse.ArgumentParser(description=__doc__)
  for name in ("checkpoint", "template", "anchor-data", "validator", "output"):
    p.add_argument("--" + name, type=Path, required=True)
  p.add_argument("--teacher-data", type=Path, nargs="+", required=True)
  p.add_argument("--max-updates", type=int, default=20000)
  p.add_argument("--batch-size", type=int, default=1024)
  p.add_argument("--max-cpu-seconds", type=float, default=600)
  p.add_argument("--learning-rate", type=float, default=1e-4)
  p.add_argument("--target-error", type=float, default=0.002)
  p.add_argument("--eval-every", type=int, default=200)
  p.add_argument("--seed", type=int, default=4401)
  p.add_argument("--augmentation-seed", type=int, default=4402)
  p.add_argument("--validation-seed", type=int, default=4403)
  args = p.parse_args(argv)
  if not 0 < args.max_updates <= 20000 or not 0 < args.batch_size <= 1024:
    p.error("selected dose is at most 20000 updates and 1024 samples per update")
  if not 30 < args.max_cpu_seconds <= 600 or args.eval_every <= 0:
    p.error("CPU ceiling must be in (30,600] seconds and eval-every positive")
  if not 0 < args.learning_rate <= 1e-4 or not 0 < args.target_error <= 0.002:
    p.error("learning-rate must be in (0,1e-4] and target-error in (0,.002]")
  if args.augmentation_seed == args.validation_seed:
    p.error("mathematical fit and validation augmentation need distinct seeds")
  return args


def critical_context(
  activation: np.ndarray, radius: int = 4
) -> tuple[np.ndarray, np.ndarray]:
  """Include the approach to/release from the brief measured corrections."""
  active = np.flatnonzero(np.any(activation, axis=1))
  if not len(active):
    raise ValueError("passing teacher dataset contains no corrective examples")
  context = np.unique(
    np.clip(
      (active[:, None] + np.arange(-radius, radius + 1)).ravel(), 0, len(activation) - 1
    )
  )
  return active, context


def load_teacher_trajectories(
  paths: list[Path],
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, list[dict[str, Any]]]:
  """Join actual saved demonstrations without crossing episode boundaries."""
  keys = ("observation", "base_raw_action", "teacher_raw_action", "activation")
  chunks, critical_rows, context_rows, provenance = [], [], [], []
  offset = 0
  for path in paths:
    with np.load(path, allow_pickle=False) as data:
      chunk = {key: data[key].copy() for key in keys}
    count = len(chunk["observation"])
    if chunk["observation"].shape != (count, 69) or any(
      chunk[k].shape != (count, 12) for k in keys[1:]
    ):
      raise ValueError(f"teacher trajectory shapes differ: {path}")
    if np.any(chunk["activation"]):
      critical, context = critical_context(chunk["activation"])
    else:
      critical = context = np.empty(0, dtype=np.int64)
    critical_rows.append(critical + offset)
    context_rows.append(context + offset)
    source = {
      "path": str(path),
      "sha256": file_sha256(path),
      "rows": count,
      "row_offset": offset,
      "critical_rows": len(critical),
    }
    physical_report_path = path.with_name("report.json")
    if physical_report_path.exists():
      physical = json.loads(physical_report_path.read_text())
      source["physical_report_sha256"] = file_sha256(physical_report_path)
      source["source_outcome"] = {
        key: physical.get(key)
        for key in (
          "pass",
          "pass_per_trial",
          "failure_reasons",
          "approach_required",
          "approach_pass",
          "learned_goal_pass",
          "mount_kind",
        )
      }
      source["source_outcome"]["mount_entry"] = physical.get("mount_entry")
      source["data_role"] = (
        "actual teacher control-function training data; source qualification flags preserved"
      )
      if physical.get("mount_kind") != "encoder_limit_teacher_not_learned":
        raise ValueError(
          "actual teacher trajectory must report the external encoder teacher explicitly"
        )
    provenance.append(source)
    chunks.append(chunk)
    offset += count
  if not sum(len(rows) for rows in critical_rows):
    raise ValueError("teacher trajectories contain no corrective examples")
  return (
    {key: np.concatenate([chunk[key] for chunk in chunks]) for key in keys},
    np.concatenate(critical_rows),
    np.concatenate(context_rows),
    provenance,
  )


def augment_measured_encoders(
  observations: np.ndarray,
  centers: np.ndarray,
  repeats: int,
  seed: int,
) -> tuple[np.ndarray, np.ndarray]:
  """Mathematical function samples, explicitly NOT simulated trajectories."""
  if observations.ndim != 2 or observations.shape[1] != 69 or repeats <= 0:
    raise ValueError("69-input observations and positive repeats required")
  ids = np.repeat(centers, repeats)
  augmented = observations[ids].copy()
  rng = np.random.default_rng(seed)
  augmented[:, 33:45] += rng.uniform(-0.02, 0.02, size=(len(ids), 12)).astype(
    np.float32
  )
  augmented[:, 45:57] += rng.uniform(-0.2, 0.2, size=(len(ids), 12)).astype(np.float32)
  return augmented, ids


def replace_network_layers(
  template: dict[str, Any], converted: dict[str, Any]
) -> dict[str, Any]:
  for key in ("in_shape", "obs_spec", "single_observation_size", "observation_history"):
    if template[key] != converted[key]:
      raise ValueError(f"distillation export changed {key}")
  output = copy.deepcopy(template)
  output["layers"] = converted["layers"]
  return output


def run(args: argparse.Namespace) -> dict[str, Any]:
  output = args.output.expanduser().resolve()
  output.mkdir(parents=True, exist_ok=False)
  wall0, cpu0 = time.monotonic(), time.process_time()
  children0 = resource.getrusage(resource.RUSAGE_CHILDREN)

  def cpu_used() -> float:
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return (
      time.process_time()
      - cpu0
      + r.ru_utime
      + r.ru_stime
      - children0.ru_utime
      - children0.ru_stime
    )

  report: dict[str, Any] = {
    "contract": CONTRACT,
    "qualified": False,
    "learned_goal_pass": False,
    "scope": "standalone MLP distillation; mathematical fit checks, no new physical evaluation",
    "state": "initializing",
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
      "teacher_function_samples": 0,
      "validation_actor_samples": 0,
      "parity_actor_samples": 0,
      "base_json_forward_samples": 0,
      "parity_json_forward_samples": 0,
    },
  }
  stopped: list[str] = []
  previous = {}

  def request_stop(signum, _frame):
    if not stopped:
      stopped.append(signal.Signals(signum).name)

  for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1):
    previous[sig] = signal.signal(sig, request_stop)
  try:
    import torch
    from rsl_rl.models import MLPModel
    from rsl_rl.modules.normalization import EmpiricalNormalization
    from tensordict import TensorDict

    from mjlab.tasks.pupper.export import convert_pupper_policy, json_forward
    from mjlab.utils.torch import configure_torch_backends

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    configure_torch_backends(allow_tf32=False)
    rng = np.random.default_rng(args.seed)
    inputs: dict[str, Any] = {
      name: file_sha256(getattr(args, name))
      for name in ("checkpoint", "template", "anchor_data", "validator")
    }
    inputs["teacher_data"] = [file_sha256(path) for path in args.teacher_data]
    for name, expected in (
      ("checkpoint", BASE_NATIVE_SHA),
      ("template", BASE_JSON_SHA),
      ("validator", VALIDATOR_SHA),
    ):
      if inputs[name] != expected:
        raise ValueError(f"selected {name} SHA differs")
    if inputs["teacher_data"][0] != TEACHER_DATA_SHA:
      raise ValueError(
        "first teacher dataset must be the selected passing nominal trajectory"
      )
    report["input_sha256"] = inputs
    report["source_sha256"] = file_sha256(Path(__file__))
    report["runtime"] = {
      "python": sys.version,
      "torch": torch.__version__,
      "numpy": np.__version__,
      "torch_threads": torch.get_num_threads(),
      "device": "cpu",
      "simulator_created": False,
    }
    report["export_source_sha256"] = file_sha256(
      Path(__file__).resolve().parents[2] / "src/mjlab/tasks/pupper/export.py"
    )
    report["teacher_law_sha256"] = validate_teacher_law_source(
      Path(__file__).with_name("limit_teacher.py")
    )
    report["original_teacher_law_sha256"] = LAW_SHA
    report["teacher_law_parameters"] = vars(CONFIG)
    template = json.loads(args.template.read_text())
    actual_data, critical, context, trajectories = load_teacher_trajectories(
      args.teacher_data
    )
    report["physical_teacher_trajectories"] = trajectories
    anchors_data = np.load(args.anchor_data, allow_pickle=False)
    actual = actual_data["observation"].astype(np.float32)
    anchors = anchors_data["observations"].astype(np.float32)
    actual_targets = actual_data["teacher_raw_action"].astype(np.float32)
    augmentation, train_centers = augment_measured_encoders(
      actual, context, 64, args.augmentation_seed
    )
    validation_aug, val_centers = augment_measured_encoders(
      actual, context, 32, args.validation_seed
    )
    n_actual, n_anchor, n_aug = len(actual), len(anchors), len(augmentation)
    raw = np.concatenate([actual, anchors, augmentation, validation_aug])
    if not np.isfinite(raw).all() or raw.shape[1] != 69:
      raise ValueError("invalid input data")
    sections = {
      "actual": np.arange(n_actual),
      "critical_actual": critical,
      "anchors": np.arange(n_actual, n_actual + n_anchor),
      "mathematical_training": np.arange(
        n_actual + n_anchor, n_actual + n_anchor + n_aug
      ),
      "mathematical_validation": np.arange(n_actual + n_anchor + n_aug, len(raw)),
    }
    for index, trajectory in enumerate(trajectories):
      start = trajectory["row_offset"]
      sections[f"actual_trajectory_{index}"] = np.arange(
        start, start + trajectory["rows"]
      )
    np.savez_compressed(
      output / "mathematical_augmentation.npz",
      training=augmentation,
      validation=validation_aug,
      training_center_rows=train_centers,
      validation_center_rows=val_centers,
      critical_actual_rows=critical,
    )
    data_report: dict[str, Any] = {name: len(rows) for name, rows in sections.items()}
    report["data"] = data_report
    report["data"]["augmentation_status"] = (
      "known teacher-function samples, not physical rollouts or protected physical seeds"
    )
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    actor = MLPModel(
      obs=TensorDict({"actor": torch.as_tensor(actual[:1])}, batch_size=[1]),
      obs_groups={"actor": ["actor"]},
      obs_set="actor",
      output_dim=12,
      hidden_dims=(256, 128, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "rsl_rl.modules.distribution:GaussianDistribution",
        "init_std": 0.15,
        "std_type": "scalar",
      },
    )
    actor.load_state_dict(checkpoint["actor_state_dict"], strict=True)
    normalizer = cast(EmpiricalNormalization, actor.obs_normalizer)
    normalizer.until = int(cast(torch.Tensor, normalizer.count).item())
    actor.eval()
    frozen = {
      k: v.detach().clone()
      for k, v in actor.state_dict().items()
      if not k.startswith("mlp.")
    }
    raw_tensor = torch.as_tensor(raw)
    with torch.no_grad():
      normalized = actor.obs_normalizer(raw_tensor).clone()
      base_mean = torch.cat(
        [actor.mlp(part) for part in normalized.split(4096)]
      ).numpy()
    report["cost"]["teacher_function_samples"] += len(raw)
    base_parity = float(
      np.abs(
        json_forward(template, raw[: n_actual + n_anchor])
        - base_mean[: n_actual + n_anchor]
      ).max()
    )
    report["cost"]["base_json_forward_samples"] += n_actual + n_anchor
    report["base_json_torch_max_error"] = base_parity
    report["actual_recorded_base_max_error"] = float(
      np.abs(base_mean[:n_actual] - actual_data["base_raw_action"]).max()
    )
    if max(base_parity, report["actual_recorded_base_max_error"]) >= 1e-3:
      raise RuntimeError(
        "base native actor does not reproduce the selected BC teacher network"
      )
    default, lower, upper = [
      np.asarray(template[k])
      for k in ("default_joint_pos", "joint_lower_limits", "joint_upper_limits")
    ]
    delta = np.stack(
      [
        encoder_limit_delta(row[33:45] + default, row[45:57], lower, upper)
        for row in raw
      ]
    )
    labels = base_mean + (delta / template["action_scale"]).astype(np.float32)
    report["actual_saved_teacher_label_max_error"] = float(
      np.abs(labels[:n_actual] - actual_targets).max()
    )
    if report["actual_saved_teacher_label_max_error"] >= 1e-3:
      raise RuntimeError(
        "computed teacher function does not match recorded passing actions"
      )
    labels[:n_actual] = actual_targets  # retain exact passing-controller action labels
    targets = torch.as_tensor(labels)
    component_weights = torch.as_tensor(
      1.0 + 4.0 * (np.abs(delta) > 1e-10), dtype=torch.float32
    )
    optimizer = torch.optim.Adam(actor.mlp.parameters(), lr=args.learning_rate)
    groups = [
      sections[n]
      for n in ("critical_actual", "mathematical_training", "actual", "anchors")
    ]
    counts = [int(args.batch_size * f) for f in (0.4, 0.4, 0.1)]
    counts.append(args.batch_size - sum(counts))
    report["sampling"] = {
      "group_names": ["critical_actual", "mathematical_training", "actual", "anchors"],
      "batch_counts": counts,
      "corrected_component_loss_weight": 5.0,
    }
    history, best, best_state, best_optimizer = [], None, None, None

    def evaluate(update: int) -> dict[str, Any]:
      actor.eval()
      with torch.no_grad():
        predicted = torch.cat([actor.mlp(part) for part in normalized.split(4096)])
      difference = (predicted - targets).numpy()
      report["cost"]["validation_actor_samples"] += len(raw)
      return {
        "update": update,
        "maximum_abs_action_error": float(np.abs(difference).max()),
        "mse": float(np.square(difference).mean()),
        "section_maximum_errors": {
          name: float(np.abs(difference[ids]).max()) for name, ids in sections.items()
        },
        "cpu_seconds": cpu_used(),
      }

    report["state"] = "fitting"
    if cpu_used() >= args.max_cpu_seconds - 45:
      raise RuntimeError("preparation consumed fit/export CPU budget")
    baseline = evaluate(0)
    report["baseline_fit"] = baseline
    best = baseline
    best_state = copy.deepcopy(actor.state_dict())
    best_optimizer = copy.deepcopy(optimizer.state_dict())
    for update in range(1, args.max_updates + 1):
      # Reserve CPU for final selected-candidate evaluation/export/hash/validator.
      if stopped or cpu_used() >= args.max_cpu_seconds - 45:
        report["stop_reason"] = stopped[0] if stopped else "CPU budget reserve reached"
        break
      selected = np.concatenate(
        [
          rng.choice(group, size=count, replace=True)
          for group, count in zip(groups, counts, strict=True)
        ]
      )
      ids = torch.as_tensor(selected)
      actor.mlp.train()
      prediction = actor.mlp(normalized[ids])
      loss = ((prediction - targets[ids]).square() * component_weights[ids]).mean()
      if not torch.isfinite(loss):
        raise RuntimeError("nonfinite distillation loss")
      optimizer.zero_grad(set_to_none=True)
      loss.backward()
      torch.nn.utils.clip_grad_norm_(actor.mlp.parameters(), 1.0)
      optimizer.step()
      fraction = update / args.max_updates
      for group in optimizer.param_groups:
        group["lr"] = args.learning_rate * (
          0.1 + 0.9 * (1 + math.cos(math.pi * fraction)) / 2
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
        best, best_state = fit, copy.deepcopy(actor.state_dict())
        best_optimizer = copy.deepcopy(optimizer.state_dict())
      atomic_json(
        output / "fit_progress.json",
        {"latest": fit, "best": best, "baseline": baseline},
      )
      print(
        f"[DISTILL] update={update} max={fit['maximum_abs_action_error']:.6g} critical={fit['section_maximum_errors']['critical_actual']:.6g} cpu={cpu_used():.2f}",
        flush=True,
      )
      if best["maximum_abs_action_error"] <= args.target_error:
        report["stop_reason"] = "predeclared fit target reached"
        break
    latest_update = report["cost"]["updates"]
    if latest_update and (not history or history[-1]["update"] != latest_update):
      fit = evaluate(latest_update)
      history.append(fit)
      if (fit["maximum_abs_action_error"], fit["mse"]) < (
        best["maximum_abs_action_error"],
        best["mse"],
      ):
        best, best_state = fit, copy.deepcopy(actor.state_dict())
        best_optimizer = copy.deepcopy(optimizer.state_dict())
    actor.load_state_dict(best_state)
    actor.eval()
    for key, value in frozen.items():
      if not torch.equal(actor.state_dict()[key], value):
        raise RuntimeError(f"frozen normalizer/distribution changed: {key}")
    converted = convert_pupper_policy(
      actor,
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
    parity_rows = raw[: n_actual + n_anchor]
    with torch.no_grad():
      expected = actor.mlp(actor.obs_normalizer(torch.as_tensor(parity_rows))).numpy()
    parity = float(np.abs(json_forward(exported, parity_rows) - expected).max())
    report["cost"]["parity_actor_samples"] += len(parity_rows)
    report["cost"]["parity_json_forward_samples"] += len(parity_rows)
    if not math.isfinite(parity) or parity >= 1e-3:
      raise RuntimeError(f"standalone export parity failed: {parity}")
    atomic_json(output / "policy.json", exported)
    provenance = {
      "contract": CONTRACT,
      "base_checkpoint_sha256": inputs["checkpoint"],
      "base_json_sha256": inputs["template"],
      "teacher_dataset_sha256": inputs["teacher_data"],
      "physical_teacher_trajectories": trajectories,
      "anchor_dataset_sha256": inputs["anchor_data"],
      "teacher_law_sha256": report["teacher_law_sha256"],
      "original_teacher_law_sha256": LAW_SHA,
      "completed_ppo_updates": 0,
      "selected_distillation_update": best["update"],
      "executed_distillation_updates": report["cost"]["updates"],
      "normalizer_until_count": actor.obs_normalizer.until,
      "normalizer_count": int(cast(torch.Tensor, normalizer.count).item()),
      "actor_input_width": 69,
      "motion_sha256": checkpoint["infos"]["caster_bootstrap"]["motion_sha256"],
      "source_sha256": report["source_sha256"],
      "export_source_sha256": report["export_source_sha256"],
      "standalone_actor": True,
      "runtime_external_teacher": False,
      "qualified": False,
      "fit": best,
      "parity_max_error": parity,
    }
    saved = copy.deepcopy(checkpoint)
    if saved["optimizer_state_dict"]["state"]:
      raise RuntimeError("base checkpoint PPO optimizer is not fresh")
    saved["actor_state_dict"] = copy.deepcopy(actor.state_dict())
    saved["distillation_optimizer_state_dict"] = best_optimizer
    saved.pop("bc_optimizer_state_dict", None)
    saved["iter"] = -1
    saved["infos"] = {
      "caster_distillation": provenance,
      "env_state": {"common_step_counter": 0},
    }
    torch.save(saved, output / "model_0.pt")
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
      raise RuntimeError("stock robot validator rejected the distilled JSON")
    report.update(
      state="completed",
      selected_fit=best,
      fit_history=history,
      fit_target_met=best["maximum_abs_action_error"] <= args.target_error,
      parity_max_error=parity,
      native_checkpoint_sha256=file_sha256(output / "model_0.pt"),
      policy_sha256=file_sha256(output / "policy.json"),
      provenance=provenance,
    )
    atomic_json(output / "distillation.json", provenance)
  except BaseException as exc:
    report.update(state="failed", error=f"{type(exc).__name__}: {exc}")
    raise
  finally:
    report["cost"].update(cpu_seconds=cpu_used(), wall_seconds=time.monotonic() - wall0)
    report["cost"]["cpu_ceiling_exceeded"] = (
      report["cost"]["cpu_seconds"] > args.max_cpu_seconds
    )
    report["cost"]["network_forward_sample_evaluations"] = sum(
      report["cost"][name]
      for name in (
        "teacher_function_samples",
        "training_sample_exposures",
        "validation_actor_samples",
        "parity_actor_samples",
        "base_json_forward_samples",
        "parity_json_forward_samples",
      )
    )
    report["artifacts"] = {
      p.name: file_sha256(p)
      for p in output.iterdir()
      if p.is_file() and p.name != "report.json"
    }
    atomic_json(output / "report.json", report)
    for sig, handler in previous.items():
      signal.signal(sig, handler)
  return report


def main(argv: list[str] | None = None) -> int:
  report = run(parse_args(argv))
  return 0 if report["state"] == "completed" else 2


if __name__ == "__main__":
  raise SystemExit(main())
