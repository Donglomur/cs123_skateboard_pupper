"""Inspect or explicitly fit one simulator-free board-aware BC initializer.

Default execution is read-only. ``--fit`` additionally requires explicit fitting
budgets and a fresh output directory. This is supervised actor-mean fitting, not
PPO, a rollout, a policy-selection test or mounting qualification. The complete
native source is retained; only its eight actor-MLP tensors and provenance change.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import struct
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from skateboard.tools.board_mount_bc_data import load_bc_dataset

ROOT = Path(__file__).resolve().parents[2]
PROVENANCE_PATH = ROOT / "src/mjlab/tasks/pupper_skate/board_aware_provenance.py"
LAYER_SHAPES = ((512, 268), (256, 512), (128, 256), (12, 128))
MLP_KEYS = tuple(f"mlp.{2 * i}.{part}" for i in range(4) for part in ("weight", "bias"))


def provenance_module():
  # Import the pure helper without triggering the mjlab task registry/simulator.
  spec = importlib.util.spec_from_file_location("board_bc_provenance", PROVENANCE_PATH)
  if spec is None or spec.loader is None:
    raise RuntimeError("Cannot load pure board-aware provenance helper")
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


def sha256_file(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b""):
      digest.update(block)
  return digest.hexdigest()


def canonical_sha(value: Any) -> str:
  return hashlib.sha256(
    json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
  ).hexdigest()


def initializer_source_sha256() -> str:
  files = (
    Path(__file__),
    Path(__file__).with_name("board_mount_bc_data.py"),
    PROVENANCE_PATH,
  )
  return canonical_sha(
    {path.relative_to(ROOT).as_posix(): sha256_file(path) for path in files}
  )


def state_sha256(value: Any) -> str:
  """Hash tensor bytes, dtype/shape and recursively typed native state.

  Unlike torch.save ZIP bytes, this remains stable after native serialization.
  It performs no model forward or optimizer operation.
  """
  import torch

  digest = hashlib.sha256()

  def add(item):
    if isinstance(item, torch.Tensor):
      tensor = item.detach().cpu().contiguous()
      digest.update(
        b"tensor" + str(tensor.dtype).encode() + repr(tuple(tensor.shape)).encode()
      )
      digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    elif isinstance(item, dict):
      digest.update(b"dict" + str(len(item)).encode())
      for key in sorted(item, key=lambda k: (type(k).__name__, repr(k))):
        add(key)
        add(item[key])
    elif isinstance(item, (list, tuple)):
      digest.update(type(item).__name__.encode() + str(len(item)).encode())
      for entry in item:
        add(entry)
    elif item is None:
      digest.update(b"none")
    elif type(item) is bool:
      digest.update(b"bool1" if item else b"bool0")
    elif type(item) is int:
      digest.update(b"int" + str(item).encode() + b";")
    elif type(item) is float:
      digest.update(b"float" + struct.pack("!d", item))
    elif type(item) is str:
      raw = item.encode()
      digest.update(b"str" + str(len(raw)).encode() + b":" + raw)
    else:
      raise TypeError(f"Unsupported native state type: {type(item).__name__}")

  add(value)
  return digest.hexdigest()


def preserved_state(checkpoint: dict) -> dict:
  """Everything except mean tensors and the two explicitly amended records."""
  result = {
    key: (
      {name: tensor for name, tensor in value.items() if name not in MLP_KEYS}
      if key == "actor_state_dict"
      else value
    )
    for key, value in checkpoint.items()
    if key != "infos"
  }
  result["infos"] = {
    key: value
    for key, value in checkpoint["infos"].items()
    if key not in ("board_aware_training_state", "mount_training_contract_provenance")
  }
  return result


def validate_source_export_provenance(
  state: dict, exported: object, source_sha: str
) -> None:
  """Require the canonical export made immediately after native500 was loaded.

  Its load-local fields correctly differ from the saved source's prior lineage.
  All cumulative counters, stage, scheduler state and BC ancestry must agree.
  """
  helper = provenance_module()
  expected = copy.deepcopy(state)
  expected.update(
    source_checkpoint_sha256=source_sha,
    source_checkpoint_stage=state["policy_stage"],
    actor_updates_since_load=0,
    bc_optimizer_steps_since_load=0,
  )
  if helper.validate_board_training_state(exported) != expected:
    raise ValueError("Source JSON is not the canonical immediate native500 re-export")


def validate_native_source(checkpoint: dict, policy: dict, checkpoint_sha: str) -> dict:
  """Validate complete actual500 data and exact native/JSON source agreement."""
  import torch

  required = {
    "actor_state_dict",
    "critic_state_dict",
    "optimizer_state_dict",
    "iter",
    "infos",
  }
  if not isinstance(checkpoint, dict) or not required <= checkpoint.keys():
    raise ValueError(
      "A complete native actor/critic/optimizer/iteration checkpoint is required"
    )
  helper = provenance_module()
  infos = checkpoint["infos"]
  state = helper.validate_board_training_state(infos.get("board_aware_training_state"))
  if (
    state["actor_updates_completed"] != 500
    or state["policy_stage"] != "one_foot_fixed"
    or state["supervised_initialization"] is not None
  ):
    raise ValueError(
      "This initializer requires the original actual500 one-foot PPO source"
    )
  if type(checkpoint["iter"]) is not int or checkpoint["iter"] < 0:
    raise ValueError("Invalid native iteration label")
  contract = infos.get("board_aware_mount_contract", {})
  if (
    contract.get("contract_version") != 4
    or contract.get("mount_skill_schema_version") != 3
    or contract.get("observation_action_metadata") != policy.get("board_aware_mount")
    or contract != policy.get("board_aware_mount_contract")
  ):
    raise ValueError("Native/export observation-action contracts differ")
  if (
    policy.get("contract_version") != 4
    or policy.get("in_shape") != [None, 268]
    or policy.get("mount_skill", {}).get("stage") != "one_foot_fixed"
    or policy["mount_skill"].get("full_floor_start") is not False
    or policy["mount_skill"].get("fixed_board") is not True
    or policy["mount_skill"].get("hardware_qualified") is not False
  ):
    raise ValueError("Source export has misleading stage or training provenance")
  validate_source_export_provenance(
    state, policy.get("board_aware_training_state"), checkpoint_sha
  )
  for key in ("mount_training_contract", "mount_training_contract_provenance"):
    if policy.get(key) != infos.get(key):
      raise ValueError(f"Source native/export disagree on {key}")
  actor = checkpoint["actor_state_dict"]
  if any(name.startswith("obs_normalizer.") for name in actor):
    raise ValueError("Only Identity actor normalization is supported")
  if set(actor) - set(MLP_KEYS) != {"distribution.std_param"}:
    raise ValueError(
      "Unexpected actor parameters; only the scalar Gaussian source is supported"
    )
  distribution = actor["distribution.std_param"]
  if (
    not isinstance(distribution, torch.Tensor)
    or tuple(distribution.shape) != (12,)
    or not torch.isfinite(distribution).all()
    or (distribution <= 0).any()
  ):
    raise ValueError("Invalid source action distribution")
  layers = policy.get("layers", [])
  if len(layers) != 4:
    raise ValueError("Source export must have four dense layers")
  for i, shape in enumerate(LAYER_SHAPES):
    weight, bias = actor.get(f"mlp.{2 * i}.weight"), actor.get(f"mlp.{2 * i}.bias")
    if (
      not isinstance(weight, torch.Tensor)
      or not isinstance(bias, torch.Tensor)
      or tuple(weight.shape) != shape
      or tuple(bias.shape) != (shape[0],)
      or weight.dtype != torch.float32
      or bias.dtype != torch.float32
      or not torch.isfinite(weight).all()
      or not torch.isfinite(bias).all()
    ):
      raise ValueError(
        "Source MLP differs from the exact 268/512/256/128/12 float32 architecture"
      )
    layer = layers[i]
    if (
      layer.get("type") != "dense"
      or layer.get("activation") != ("elu" if i < 3 else "")
      or layer.get("shape") != [None, shape[0]]
      or not np.array_equal(np.asarray(layer["weights"][0]), weight.cpu().numpy().T)
      or not np.array_equal(np.asarray(layer["weights"][1]), bias.cpu().numpy())
    ):
      raise ValueError(
        "Source JSON arrays do not exactly match native Identity-normalized weights"
      )
  if not checkpoint["critic_state_dict"] or not checkpoint["optimizer_state_dict"].get(
    "state"
  ):
    raise ValueError(
      "The actual500 learned critic and PPO optimizer state must be present"
    )
  return state


def inspect_inputs(
  checkpoint_path: Path,
  checkpoint_sha: str,
  policy_path: Path,
  policy_sha: str,
  dataset_path: Path,
  dataset_sha: str,
):
  import torch

  if (
    sha256_file(checkpoint_path) != checkpoint_sha
    or sha256_file(policy_path) != policy_sha
  ):
    raise ValueError("Source native checkpoint or JSON SHA256 mismatch")
  checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
  policy = json.loads(policy_path.read_text())
  state = validate_native_source(checkpoint, policy, checkpoint_sha)
  data = load_bc_dataset(dataset_path, expected_manifest_sha256=dataset_sha)
  for key, expected in (
    ("source_checkpoint_sha256", checkpoint_sha),
    ("source_policy_sha256", policy_sha),
    ("source_policy_stage", "one_foot_fixed"),
    ("source_actor_updates_completed", 500),
  ):
    if data.metadata.get(key) != expected:
      raise ValueError(f"Dataset {key} differs from the verified native500 source")
  for key in ("joint_lower_limits", "joint_upper_limits"):
    recorded = np.asarray(data.metadata.get(key), dtype=np.float32)
    expected = np.asarray(policy[key], dtype=np.float32)
    if recorded.shape != (12,) or not np.array_equal(recorded, expected):
      raise ValueError(f"Dataset {key} differs from the pinned source action clamp")
  return checkpoint, policy, state, data


@dataclass(frozen=True)
class FitConfig:
  steps: int
  batch_size: int
  learning_rate: float
  seed: int
  threads: int = 2
  device: str = "cpu"
  loss: str = "equal_prefix_suffix_mean_action_mse"


def validate_fit_config(config: FitConfig) -> None:
  for name in ("steps", "batch_size", "threads"):
    if type(getattr(config, name)) is not int or getattr(config, name) < 1:
      raise ValueError(f"{name} must be a positive integer")
  if (
    type(config.seed) is not int
    or not 0 <= config.seed < 2**32
    or config.seed in (1001, 1002, 1003)
  ):
    raise ValueError("Use a nonnegative development fitting seed")
  if (
    type(config.learning_rate) not in (int, float)
    or not math.isfinite(config.learning_rate)
    or config.learning_rate <= 0
  ):
    raise ValueError("learning_rate must be finite and positive")
  if config.loss != "equal_prefix_suffix_mean_action_mse":
    raise ValueError("Unsupported fitting objective")


def stamp_checkpoint(
  source: dict, new_mlp_state: dict, source_sha: str, provenance: dict, steps: int
) -> dict:
  """Copy a full source and replace only mean tensors plus explicit lineage."""
  import torch

  helper = provenance_module()
  output = copy.deepcopy(source)
  if set(new_mlp_state) != set(MLP_KEYS):
    raise ValueError("Only the eight actor-MLP tensors may be replaced")
  for key, tensor in new_mlp_state.items():
    previous = source["actor_state_dict"][key]
    if (
      not isinstance(tensor, torch.Tensor)
      or tensor.shape != previous.shape
      or tensor.dtype != previous.dtype
      or tensor.dtype != torch.float32
      or not torch.isfinite(tensor).all()
    ):
      raise ValueError(
        "Replacement actor tensors must retain finite float32 source shapes"
      )
    output["actor_state_dict"][key] = tensor.detach().cpu().clone()
  state = helper.validate_board_training_state(
    source["infos"]["board_aware_training_state"]
  )
  state.update(
    source_checkpoint_stage=state["policy_stage"],
    source_checkpoint_sha256=source_sha,
    actor_updates_since_load=0,
  )
  output["infos"]["board_aware_training_state"] = (
    helper.record_supervised_initialization(state, provenance, steps)
  )
  objective = output["infos"].get("mount_training_contract_provenance")
  if objective is not None:
    objective.update(
      source_checkpoint_sha256=source_sha,
      source_checkpoint_contract=copy.deepcopy(
        source["infos"]["mount_training_contract"]
      ),
      actor_updates_since_load=0,
      critic_warmup_updates_since_load=0,
    )
  if state_sha256(preserved_state(output)) != state_sha256(preserved_state(source)):
    raise RuntimeError("BC changed preserved critic/distribution/PPO/iteration state")
  return output


def export_copied_policy(source_policy: dict, checkpoint: dict) -> dict:
  """Keep pinned physical/I/O metadata; replace Identity MLP and provenance."""
  output = copy.deepcopy(source_policy)
  for i, layer in enumerate(output["layers"]):
    weight = (
      checkpoint["actor_state_dict"][f"mlp.{2 * i}.weight"].detach().cpu().numpy()
    )
    bias = checkpoint["actor_state_dict"][f"mlp.{2 * i}.bias"].detach().cpu().numpy()
    layer["weights"] = [weight.T.tolist(), bias.tolist()]
  for key in ("board_aware_training_state", "mount_training_contract_provenance"):
    if key in checkpoint["infos"]:
      output[key] = copy.deepcopy(checkpoint["infos"][key])
  return output


def json_mean(policy: dict, observations: np.ndarray) -> np.ndarray:
  """Independent float64 dense evaluator, used only during explicitly selected fit."""
  values = np.asarray(observations, dtype=np.float64)
  for layer in policy["layers"]:
    values = values @ np.asarray(layer["weights"][0]) + np.asarray(layer["weights"][1])
    if layer["activation"] == "elu":
      values = np.where(values > 0, values, np.expm1(np.minimum(values, 0)))
  return values


def fit_initializer(
  checkpoint: dict,
  policy: dict,
  data,
  source_sha: str,
  config: FitConfig,
  output_dir: Path,
) -> dict:
  """Explicit supervised execution; never called by read-only inspection/tests."""
  import torch
  from torch import nn

  validate_fit_config(config)
  output_dir.mkdir(parents=True, exist_ok=False)
  report: dict[str, Any] = {
    "status": "fitting",
    "method": "actor_mlp_behavioral_cloning",
    "ppo_updates_this_run": 0,
    "source_ppo_updates": 500,
    "physics_steps": 0,
    "configuration": asdict(config),
    "runtime": {
      "torch": str(torch.__version__),
      "numpy": np.__version__,
      "float32_matmul_precision": "highest",
    },
    "dataset_manifest_sha256": data.manifest_sha256,
    "dataset_sha256": data.metadata["dataset_sha256"],
    "source_checkpoint_sha256": source_sha,
    "source_policy_sha256": data.metadata["source_policy_sha256"],
    "initializer_source_sha256": initializer_source_sha256(),
    "hardware_qualified": False,
    "evaluation": "not_run; requires actor-only closed-loop audits",
    "optimizer_policy": "preserve_all_ppo_optimizer_state",
    "optimizer_state_potentially_stale": True,
    "training_sample_presentations": 2 * config.batch_size * config.steps,
    "batch_size_per_group": config.batch_size,
    "held_out_scope": "whole trajectories"
    if len(data.validation_actions)
    else "none; feasibility only",
  }
  started = time.monotonic()
  try:
    torch.set_num_threads(config.threads)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(config.seed)
    modules: list[nn.Module] = []
    for i, (out_size, in_size) in enumerate(LAYER_SHAPES):
      modules.append(nn.Linear(in_size, out_size, dtype=torch.float32))
      if i < 3:
        modules.append(nn.ELU())
    model = nn.Sequential(*modules).to(config.device)
    model.load_state_dict(
      {
        key.removeprefix("mlp."): checkpoint["actor_state_dict"][key]
        for key in MLP_KEYS
      }
    )
    # This optimizer owns only the copied actor mean, never native PPO state.
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    x = torch.as_tensor(data.train_observations, device=config.device)
    y = torch.as_tensor(data.train_actions, device=config.device)
    groups = [np.flatnonzero(data.train_sources == source) for source in (0, 1)]
    if any(len(group) == 0 for group in groups):
      raise ValueError("Training requires both genuine prefix and suffix samples")
    generator = np.random.default_rng(config.seed)
    history = []
    for step in range(config.steps):
      optimizer.zero_grad()
      losses = []
      # Equal group weighting prevents a long suffix hold from hiding acquisition error.
      for group in groups:
        indices = generator.choice(group, size=config.batch_size, replace=True)
        losses.append((model(x[indices]) - y[indices]).square().mean())
      loss = (losses[0] + losses[1]) * 0.5
      if not torch.isfinite(loss):
        raise RuntimeError("Nonfinite supervised loss")
      loss.backward()
      nn.utils.clip_grad_norm_(model.parameters(), 1.0)
      optimizer.step()
      if step % 100 == 0 or step + 1 == config.steps:
        history.append({"step": step + 1, "minibatch_action_mse": float(loss.detach())})
    # Fixed-budget final weights, not selected by low held-out loss.
    fitted = {
      f"mlp.{name}": value.detach().cpu().clone()
      for name, value in model.state_dict().items()
    }
    provenance = {
      "schema_version": 1,
      "method": "actor_mlp_behavioral_cloning",
      "source_checkpoint_sha256": source_sha,
      "source_policy_stage": "one_foot_fixed",
      "source_actor_updates_completed": 500,
      "dataset_sha256": data.metadata["dataset_sha256"],
      "dataset_manifest_sha256": data.manifest_sha256,
      "configuration_sha256": canonical_sha(asdict(config)),
      "initializer_source_sha256": initializer_source_sha256(),
      "optimizer_policy": "preserve_all_ppo_optimizer_state",
      "optimizer_state_potentially_stale": True,
    }
    result = stamp_checkpoint(checkpoint, fitted, source_sha, provenance, config.steps)
    exported = export_copied_policy(policy, result)
    model.eval()
    with torch.no_grad():
      metrics = {}
      for name, observations, labels in (
        ("train", data.train_observations, data.train_actions),
        ("validation", data.validation_observations, data.validation_actions),
      ):
        if not len(labels):
          metrics[name] = None
          continue
        prediction = np.concatenate(
          [
            model(
              torch.as_tensor(observations[start : start + 1024], device=config.device)
            )
            .cpu()
            .numpy()
            for start in range(0, len(observations), 1024)
          ]
        )
        metrics[name] = {
          "samples": len(labels),
          "action_mse": float(np.mean((prediction - labels) ** 2)),
          "unclipped_target_rmse_rad": float(
            0.75 * np.sqrt(np.mean((prediction - labels) ** 2))
          ),
        }
      probe = data.train_observations[:512]
      native = model(torch.as_tensor(probe, device=config.device)).cpu().numpy()
      parity = float(np.max(np.abs(json_mean(exported, probe) - native)))
    if not math.isfinite(parity) or parity >= 1e-3:
      raise RuntimeError("Supervised native/JSON parity failed")
    checkpoint_path, policy_path = (
      output_dir / "model_bc.pt",
      output_dir / "policy.json",
    )
    torch.save(result, checkpoint_path)
    reloaded = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if state_sha256(reloaded) != state_sha256(result):
      raise RuntimeError("Native serialization changed checkpoint contents")
    policy_path.write_text(json.dumps(exported, allow_nan=False) + "\n")
    report.update(
      status="behavior_cloned_candidate_unaudited",
      bc_optimizer_steps=config.steps,
      checkpoint_sha256=sha256_file(checkpoint_path),
      policy_sha256=sha256_file(policy_path),
      preserved_native_state_sha256=state_sha256(preserved_state(result)),
      history=history,
      offline_reconstruction=metrics,
      export_max_abs_error=parity,
      training_state=result["infos"]["board_aware_training_state"],
    )
  except BaseException as error:
    report.update(status="failed", error=f"{type(error).__name__}: {error}")
    raise
  finally:
    report["wall_seconds"] = time.monotonic() - started
    (output_dir / "report.json").write_text(
      json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
  return report


def main(argv: list[str] | None = None) -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  for name in ("checkpoint", "policy", "dataset-manifest"):
    parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--" + name + "-sha256", required=True)
  parser.add_argument(
    "--fit",
    action="store_true",
    help="Explicitly execute separately selected supervised fitting",
  )
  parser.add_argument("--output-dir", type=Path)
  parser.add_argument("--steps", type=int)
  parser.add_argument("--batch-size", type=int)
  parser.add_argument("--learning-rate", type=float)
  parser.add_argument("--seed", type=int)
  parser.add_argument("--threads", type=int, default=2)
  parser.add_argument("--device", default="cpu")
  args = parser.parse_args(argv)
  if args.fit and any(
    getattr(args, key) is None
    for key in ("output_dir", "steps", "batch_size", "learning_rate", "seed")
  ):
    parser.error(
      "--fit requires an explicit output directory, steps, batch size, learning rate and seed"
    )
  checkpoint, policy, state, data = inspect_inputs(
    args.checkpoint,
    args.checkpoint_sha256,
    args.policy,
    args.policy_sha256,
    args.dataset_manifest,
    args.dataset_manifest_sha256,
  )
  if not args.fit:
    print(
      json.dumps(
        {
          "status": "checked_read_only",
          "ppo_updates": state["actor_updates_completed"],
          "train_samples": len(data.train_actions),
          "validation_samples": len(data.validation_actions),
          "dataset_manifest_sha256": data.manifest_sha256,
          "preserved_native_state_sha256": state_sha256(preserved_state(checkpoint)),
          "forwards": 0,
          "optimizer_steps": 0,
          "physics_steps": 0,
        },
        indent=2,
      )
    )
    return
  config = FitConfig(
    args.steps,
    args.batch_size,
    args.learning_rate,
    args.seed,
    args.threads,
    args.device,
  )
  result = fit_initializer(
    checkpoint, policy, data, args.checkpoint_sha256, config, args.output_dir
  )
  print(json.dumps({"status": result["status"], "output": str(args.output_dir)}))


if __name__ == "__main__":
  main()
