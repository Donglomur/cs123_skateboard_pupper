"""Bounded frozen-base residual PPO; no continuation beyond the selected dose.

Signals checkpoint at completed PPO updates. Native state restores optimizer,
mask invariants, fixed replay targets/RNG, curriculum and global RNG; physics
episodes deliberately restart and draw fresh resets from the restored state.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import random
import shutil
import signal
import sys
import tarfile
import time
import traceback
from pathlib import Path
from typing import Any, cast

if __package__ in (None, ""):
  sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from skateboard.caster_mount.train import atomic_json, file_sha256  # noqa: E402

TASK = "Mjlab-Tracking-SkateMount-Caster1-Pupper-v3"
CONTRACT = "caster_robust_mount_training_v1"
SCHEDULE = (0, 40, 56, 104, 200)
MOTION_SHA = "77ff9aa2d128295c94914167ab014f9cb0a18bd92b2d11a7d0e2f42ab7d74855"
ANCHOR_SOURCES = (
  (
    "bc_cpu_nominal_fixed_s44/teacher_data.npz",
    "observations",
    3600,
    "a3b28d5aa6aa26d18b70b0fb50d91694001eb32df68807650e322b6cefc0d63b",
  ),
  (
    "bc_limit_teacher_cpu_s43/teacher_data.npz",
    "observation",
    1040,
    "0793e355e7a1dbddafe4264504a9d38d5b5a5bd23d1f716623ee78c67a1884db",
  ),
  (
    "bc_limit_teacher_approach_cpu_s44/teacher_data.npz",
    "observation",
    1040,
    "652848710ef4da7b91b011239019c37e47fc1e2d5472f8e04f1697bafdfc9b9c",
  ),
)
NOMINAL_RECONSTRUCTION = {
  "path": "actual_nominal_anchor_reconstruction_v1/nominal_cpu_44/observations.npz",
  "key": "observations",
  "rows": 1040,
  "sha256": "259c8d5f3111a59bca32f04a5106b7395dade613066c48015756659e631289db",
  "kind": "source_backed_reconstructed_inputs_not_directly_recorded",
  "source_trace_sha256": "1bb96e3270f68c20133daa6b38e5c1b0866d023e471a19a7fbce15292b2ed646",
  "source_math_receipt_sha256": "897f5f9e6de652d53d588d7281eada08e8b8a892404487f33ccae3c062570e11",
  "qualified_policy_sha256": "176dd31ecd9d8c8211b3a9351dc18a3d7deae7c00c31cd690297f3da7e6fbbf2",
  "measured_raw_action_parity_max": 0.0,
}
V2_REPLAY_STRATA = {"nominal_uniform": 96, "nominal_critical": 96, "legacy": 64}
SELECTED_RECIPES = ("partial_reverse_v1", "exploratory_early_v1")
STRATIFIED_RECIPES = ("goal_reverse_v2", *SELECTED_RECIPES)
CORE_RESET_SOURCES = (
  "envs/manager_based_rl_env.py",
  "scene/scene.py",
  "entity/entity.py",
  "entity/data.py",
  "actuator/builtin_group.py",
  "actuator/actuator.py",
  "utils/buffers/delay_buffer.py",
  "utils/buffers/circular_buffer.py",
  "sim/sim.py",
  "sim/sim_data.py",
  "sim/randomization.py",
  "managers/event_manager.py",
  "managers/command_manager.py",
  "managers/action_manager.py",
  "envs/mdp/actions/actions.py",
)
# Explicit engineering selection after successful reduced-variation collection;
# changing this dose requires a new frozen recipe, never a v1 default fallback.
GOAL_REVERSE_V2_SELECTION: dict[str, Any] | None = {
  "max_updates": 400,
  "critic_warmup_updates": 40,
  "num_envs": 512,
  "checkpoints": [0, 40, 80, 160, 280, 400],
  "max_seconds": 1800,
}


def selected_goal_reverse_v2_configuration() -> dict[str, Any]:
  if GOAL_REVERSE_V2_SELECTION is None:
    raise ValueError("v2 training dose has not been selected")
  return json.loads(json.dumps(GOAL_REVERSE_V2_SELECTION))


def training_source_identity(recipe: str) -> dict[str, str]:
  """Pin actual reset dependencies for standalone as well as archived resume."""
  names = [
    "robust_train.py",
    "robust_ppo.py",
    "robust_actor.py",
    "robust_env.py",
    "robust_entry.py",
    "robust_curriculum.py",
    "robust_model_restore.py",
    "robust_restore_metadata.py",
    "robust_reset_control.py",
    "prepared_entry.py",
    "controller_runtime.py",
    "metrics.py",
    "train.py",
  ]
  if recipe in STRATIFIED_RECIPES:
    names.append("robust_margin.py")
  if recipe in SELECTED_RECIPES:
    names.extend(
      ("robust_partial_bank.py", "phase_reset_contract.py", "robust_partial_recipe.py")
    )
  if recipe == "exploratory_early_v1":
    names.extend(("exploratory_env.py", "exploratory_inputs.py"))
  sources = {name: file_sha256(Path(__file__).with_name(name)) for name in names}
  root = Path(__file__).resolve().parents[2]
  for relative in CORE_RESET_SOURCES:
    key = "src/mjlab/" + relative
    sources[key] = file_sha256(root / key)
  if recipe in SELECTED_RECIPES:
    # The strict importer also depends on the environment's reset/event order,
    # observation/action code, tracking config and native simulator bridge.
    # Pin the whole local mjlab source tree instead of an incomplete transitive
    # import list. Paths are portable and no private absolute path enters a hash.
    for path in sorted((root / "src/mjlab").rglob("*.py")):
      sources[path.relative_to(root).as_posix()] = file_sha256(path)
  return sources


def validate_resume_recipe(saved: dict, recipe: dict) -> None:
  """Reject old reset semantics/input/source identities before environment setup."""

  def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False)

  previous = saved.get("recipe")
  if not isinstance(previous, dict) or canonical(previous) != canonical(recipe):
    raise ValueError(
      "Resume source/input/environment recipe differs before environment construction"
    )
  expected_sha = hashlib.sha256(
    canonical({key: value for key, value in recipe.items() if key != "sha256"}).encode()
  ).hexdigest()
  if recipe.get("sha256") != expected_sha:
    raise ValueError("Resume recipe content/digest disagree")
  info = saved.get("infos", {}).get("caster_robust_training", {})
  algorithm = saved.get("robust_ppo", {})
  completed = info.get("completed_updates")
  if (
    info.get("contract") != recipe["contract"]
    or info.get("recipe_sha256") != expected_sha
    or type(completed) is not int
    or not 0 <= completed <= recipe["maximum_updates"]
    or algorithm.get("completed_updates") != completed
    or saved.get("iter") != completed - 1
  ):
    raise ValueError("Resume completed-update/contract metadata differs")


def build_anchor_bank(archive: Path, output: Path) -> dict[str, Any]:
  """Read only the selected recorded rows; no model/physics execution."""
  import numpy as np

  if output.exists():
    raise FileExistsError("Preserve immutable anchor banks; choose a fresh output")
  arrays = []
  sources = []
  with tarfile.open(archive, "r:gz") as bundle:
    for member, key, rows, expected in ANCHOR_SOURCES:
      stream = bundle.extractfile(member)
      if stream is None:
        raise ValueError(f"Missing selected replay source: {member}")
      raw = stream.read()
      if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Selected replay source changed: {member}")
      with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        values = np.asarray(data[key], dtype=np.float32).copy()
      if values.shape != (rows, 69) or not np.isfinite(values).all():
        raise ValueError("Recorded replay shape/finiteness mismatch")
      arrays.append(values)
      sources.append({"path": member, "key": key, "rows": rows, "sha256": expected})
  values = np.concatenate(arrays)
  metadata = {
    "contract": "caster_nominal_retention_replay_v1",
    "sources": sources,
    "rows": len(values),
    "observation_sha256": hashlib.sha256(values.tobytes()).hexdigest(),
    "archive_sha256": file_sha256(archive),
    "target_source": "Qualified176dd31e base means recomputed at trainer initialization",
    "prepared_failure_states_included": False,
    "approach_teacher_role": "Nominal-hardware mount/hold/ride passed; approach parking failed. Retained as function-training observations, not qualification.",
  }
  output.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(
    output,
    observations=values,
    metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
  )
  return {**metadata, "bank_sha256": file_sha256(output)}


def build_goal_reverse_anchor_bank(
  legacy_bank: Path,
  nominal_observations: Path,
  nominal_trace: Path,
  source_math_receipt: Path,
  output: Path,
) -> dict[str, Any]:
  """Append only the selected successful nominal reconstruction; no NN/physics."""
  import numpy as np
  from skateboard.caster_mount.robust_margin import critical_nominal_mask

  if output.exists():
    raise FileExistsError("Preserve immutable anchor banks; choose a fresh output")
  legacy_meta = validate_anchor_bank(legacy_bank)
  for path, expected in (
    (nominal_observations, NOMINAL_RECONSTRUCTION["sha256"]),
    (nominal_trace, NOMINAL_RECONSTRUCTION["source_trace_sha256"]),
    (source_math_receipt, NOMINAL_RECONSTRUCTION["source_math_receipt_sha256"]),
  ):
    if file_sha256(path) != expected:
      raise ValueError("Selected nominal reconstruction provenance changed")
  with np.load(legacy_bank, allow_pickle=False) as data:
    legacy = np.asarray(data["observations"], dtype=np.float32).copy()
  with np.load(nominal_observations, allow_pickle=False) as data:
    nominal = np.asarray(data["observations"], dtype=np.float32).copy()
    indices = np.asarray(data["source_indices"]).copy()
  if (
    nominal.shape != (1040, 69)
    or indices.dtype.kind not in "iu"
    or not np.array_equal(indices, np.arange(468, 1508))
  ):
    raise ValueError("Selected nominal reconstruction row alignment changed")
  with np.load(nominal_trace, allow_pickle=False) as trace:
    # Controller trace row i is post-control; inference row i used physical
    # joint state from row i-1. These are physical limits, not JSON target clips.
    critical = critical_nominal_mask(
      trace["joint_pos"][indices - 1],
      trace["joint_vel"][indices - 1],
      trace["joint_limits"][indices - 1],
      source_indices=indices,
    )
  if not critical.any():
    raise ValueError("Selected nominal critical replay stratum is empty")
  values = np.concatenate((legacy, nominal))
  metadata = {
    **legacy_meta,
    "contract": "caster_nominal_retention_replay_v2",
    "sources": [*legacy_meta["sources"], NOMINAL_RECONSTRUCTION],
    "rows": len(values),
    "observation_sha256": hashlib.sha256(values.tobytes()).hexdigest(),
    "legacy_bank_sha256": file_sha256(legacy_bank),
    "legacy_observation_sha256": legacy_meta["observation_sha256"],
    "nominal_observation_sha256": hashlib.sha256(nominal.tobytes()).hexdigest(),
    "replay_strata": V2_REPLAY_STRATA,
    "critical_nominal": {
      "lookahead_s": 0.06,
      "margin_rad_lt": 0.02,
      "preceding_valid_rows": 2,
      "count": int(critical.sum()),
      "mask_sha256": hashlib.sha256(critical.tobytes()).hexdigest(),
      "row_alignment": "physical joint_pos/joint_vel/joint_limits at source_indices-1",
      "selector_source_sha256": file_sha256(
        Path(__file__).with_name("robust_margin.py")
      ),
    },
    "reconstruction_scope": "Exact measured raw-action parity on1040 rows; historical gyro/orientation inputs reconstructed, not recorded byte-exact sensor vectors",
  }
  output.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(
    output,
    observations=values,
    critical_nominal_mask=critical,
    nominal_source_indices=indices,
    metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
  )
  validate_anchor_bank(output, recipe="goal_reverse_v2")
  return {**metadata, "bank_sha256": file_sha256(output)}


def validate_anchor_bank(path: Path, *, recipe: str = "paired_v1") -> dict[str, Any]:
  import numpy as np

  with np.load(path, allow_pickle=False) as data:
    metadata = json.loads(str(data["metadata_json"].item()))
    values = np.asarray(data["observations"], dtype=np.float32)
    critical = (
      data["critical_nominal_mask"].copy() if recipe in STRATIFIED_RECIPES else None
    )
    indices = (
      data["nominal_source_indices"].copy() if recipe in STRATIFIED_RECIPES else None
    )
  expected_sources = [
    {"path": path, "key": key, "rows": rows, "sha256": digest}
    for path, key, rows, digest in ANCHOR_SOURCES
  ]
  if recipe not in ("paired_v1", *STRATIFIED_RECIPES):
    raise ValueError("Unknown replay recipe")
  rows, contract = 5680, "caster_nominal_retention_replay_v1"
  if recipe in STRATIFIED_RECIPES:
    rows, contract = 6720, "caster_nominal_retention_replay_v2"
    expected_sources.append(NOMINAL_RECONSTRUCTION)
  if (
    metadata.get("contract") != contract
    or metadata.get("sources") != expected_sources
    or metadata.get("rows") != rows
    or metadata.get("prepared_failure_states_included") is not False
    or values.shape != (rows, 69)
    or not np.isfinite(values).all()
    or metadata.get("observation_sha256")
    != hashlib.sha256(values.tobytes()).hexdigest()
  ):
    raise ValueError(
      "Replay bank does not match the selected nominal retention sources"
    )
  if recipe in STRATIFIED_RECIPES:
    critical_meta = metadata.get("critical_nominal", {})
    if (
      critical is None
      or indices is None
      or critical.shape != (1040,)
      or critical.dtype != np.bool_
      or not critical.any()
      or indices.dtype.kind not in "iu"
      or not np.array_equal(indices, np.arange(468, 1508))
      or metadata.get("replay_strata") != V2_REPLAY_STRATA
      or metadata.get("legacy_observation_sha256")
      != hashlib.sha256(values[:5680].tobytes()).hexdigest()
      or metadata.get("nominal_observation_sha256")
      != hashlib.sha256(values[5680:].tobytes()).hexdigest()
      or critical_meta.get("count") != int(critical.sum())
      or critical_meta.get("mask_sha256")
      != hashlib.sha256(critical.tobytes()).hexdigest()
      or critical_meta.get("lookahead_s") != 0.06
      or critical_meta.get("margin_rad_lt") != 0.02
      or critical_meta.get("preceding_valid_rows") != 2
    ):
      raise ValueError("V2 replay strata or critical-mask provenance changed")
  return metadata


class CheckpointStop(Exception):
  pass


def validate_entry_recipe(path: Path, recipe: str) -> dict:
  import numpy as np

  with np.load(path, allow_pickle=False) as data:
    meta = json.loads(str(data["metadata_json"].item()))
  if recipe == "paired_v1":
    if meta.get("contract") != "caster_robust_entry_v1":
      raise ValueError("paired_v1 requires its original paired-entry bank")
  elif recipe == "goal_reverse_v2":
    if meta.get("contract") != "caster_robust_entry_v2" or meta.get(
      "prepared_start_levels_s"
    ) != [15, 12, 9, 6, 3, 0]:
      raise ValueError("goal_reverse_v2 requires the explicit six-level goal bank")
  elif recipe == "partial_reverse_v1":
    from skateboard.caster_mount.robust_entry import read_robust_bank
    from skateboard.caster_mount.robust_partial_bank import CONTRACT as PARTIAL_BANK

    if meta.get("contract") != PARTIAL_BANK:
      raise ValueError(
        "partial_reverse_v1 requires its distinct validated partial-capture bank"
      )
    meta, _ = read_robust_bank(path, require_strict_restore=True)
  elif recipe == "exploratory_early_v1":
    from skateboard.caster_mount.robust_entry import read_robust_bank

    if meta.get("contract") != "caster_robust_entry_v1":
      raise ValueError(
        "exploratory_early_v1 requires actual recorded0/3-second entries"
      )
    meta, _ = read_robust_bank(path, require_strict_restore=True)
  else:
    raise ValueError("Unknown entry recipe")
  return meta


def partial_curriculum_receipt(metadata: dict, num_envs: int) -> dict[str, Any]:
  """Validate every-world coverage/frontier before constructing a simulator."""
  from skateboard.caster_mount.robust_curriculum import ReverseStartCurriculum

  curriculum = ReverseStartCurriculum(metadata, num_envs)
  if not curriculum.is_partial:
    raise ValueError("Partial training requires the distinct partial curriculum")
  return {
    "contract": curriculum.contract,
    "prepared_start_control_ticks": list(metadata["prepared_start_control_ticks"]),
    "nominal_start_control_tick": 0,
    "source_counts": {
      role: len(sources) for role, sources in curriculum.profile_sources.items()
    },
    "source_available_start_control_ticks": {
      name: list(value["available_start_control_ticks"])
      for name, value in metadata["sources"].items()
    },
    "every_source_assigned": True,
    "full_start_qualification": False,
  }


def exploratory_curriculum_receipt(metadata: dict, num_envs: int) -> dict[str, Any]:
  """Keep recorded3→0 training starts separate from accepted late suffixes."""
  from skateboard.caster_mount.robust_curriculum import ReverseStartCurriculum

  curriculum = ReverseStartCurriculum(metadata, num_envs)
  if curriculum.is_partial or curriculum.is_v2 or curriculum.start_levels != (3.0, 0.0):
    raise ValueError("Exploratory entry curriculum must retain actual3→0 starts")
  if any(
    len(sources) > num_envs // 2 for sources in curriculum.profile_sources.values()
  ):
    raise ValueError(
      "Exploratory assignment must cover every recorded source in each role"
    )
  return {
    "contract": curriculum.contract,
    "prepared_start_control_ticks": [156, 0],
    "nominal_start_control_tick": 0,
    "source_counts": {
      role: len(sources) for role, sources in curriculum.profile_sources.items()
    },
    "every_source_assigned": True,
    "admission_policy": "recorded_clean_prefix_future_failure_allowed",
    "full_start_qualification": False,
  }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
  p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
  p.add_argument("--base-checkpoint", type=Path, required=True)
  p.add_argument("--anchors", type=Path, required=True)
  p.add_argument("--entry-bank", type=Path, required=True)
  p.add_argument("--run-dir", type=Path, required=True)
  p.add_argument(
    "--recipe",
    choices=("paired_v1", "goal_reverse_v2", *SELECTED_RECIPES),
    default="paired_v1",
  )
  p.add_argument("--num-envs", type=int)
  p.add_argument("--total-updates", type=int)
  p.add_argument("--critic-warmup-updates", type=int)
  p.add_argument("--seed", type=int)
  p.add_argument("--anchor-seed", type=int)
  p.add_argument("--device", default="cuda:0")
  p.add_argument("--max-seconds", type=float)
  p.add_argument("--resume", type=Path)
  p.add_argument("--stop-file", type=Path)
  p.add_argument(
    "--selection", "--partial-selection", dest="partial_selection", type=Path
  )
  p.add_argument(
    "--selection-sha256", "--partial-selection-sha256", dest="partial_selection_sha256"
  )
  p.add_argument(
    "--selected-mode",
    "--partial-mode",
    dest="partial_mode",
    choices=("preflight", "training"),
  )
  a = p.parse_args(argv)
  a.v2_configuration = None
  a.partial_selection = (
    None if a.partial_selection is None else a.partial_selection.resolve()
  )
  a.partial_configuration = None
  a.partial_mode_configuration = None
  if a.recipe in SELECTED_RECIPES:
    if a.partial_selection is None or a.partial_selection_sha256 is None:
      p.error(
        f"{a.recipe} requires an explicitly selected SHA-pinned recipe; no dose default"
      )
    from skateboard.caster_mount.robust_partial_recipe import (
      load_training_selection,
      selected_mode_configuration,
    )

    try:
      a.partial_configuration, verified_sha = load_training_selection(
        cast(Path, a.partial_selection), a.partial_selection_sha256
      )
      if a.partial_configuration["recipe"] != a.recipe:
        raise ValueError("Selected recipe and CLI recipe differ")
      if a.partial_mode is None:
        raise ValueError(
          "An explicit --selected-mode preflight or training is required"
        )
      a.partial_mode_configuration = selected_mode_configuration(
        a.partial_configuration, a.partial_mode
      )
      for key in ("num_envs", "total_updates", "critic_warmup_updates", "max_seconds"):
        selected = a.partial_mode_configuration[key]
        if getattr(a, key) is not None and getattr(a, key) != selected:
          raise ValueError(f"Explicit {key} differs from selected partial dose")
        setattr(a, key, selected)
      for key in ("seed", "anchor_seed"):
        if (
          getattr(a, key) is not None
          and getattr(a, key) != a.partial_configuration[key]
        ):
          raise ValueError(f"Explicit {key} differs from selected partial seed")
        setattr(a, key, a.partial_configuration[key])
      for name, path in (
        ("base_checkpoint_sha256", a.base_checkpoint),
        ("anchor_sha256", a.anchors),
        ("entry_bank_sha256", a.entry_bank),
      ):
        if file_sha256(path) != a.partial_configuration["inputs"][name]:
          raise ValueError(f"Selected partial input bytes changed: {name}")
      a.partial_selection_sha256 = verified_sha
    except (ValueError, OSError) as exc:
      p.error(str(exc))
    a.integration_preflight = a.partial_mode == "preflight"
    return a
  if any(
    value is not None
    for value in (a.partial_selection, a.partial_selection_sha256, a.partial_mode)
  ):
    p.error("Selection flags require an explicit partial or exploratory recipe")
  for key, default in {
    "num_envs": 512,
    "total_updates": 200,
    "critic_warmup_updates": 40,
    "seed": 42,
    "anchor_seed": 4401,
    "max_seconds": 1200,
  }.items():
    if getattr(a, key) is None:
      setattr(a, key, default)
  maximum_updates, maximum_envs = 200, 512
  if a.recipe == "goal_reverse_v2":
    try:
      a.v2_configuration = selected_goal_reverse_v2_configuration()
    except ValueError as exc:
      p.error(str(exc))
    maximum_updates = a.v2_configuration["max_updates"]
    maximum_envs = a.v2_configuration["num_envs"]
  if (
    not 0 < a.total_updates <= maximum_updates
    or not 0 < a.num_envs <= maximum_envs
    or not math.isfinite(a.max_seconds)
    or a.max_seconds <= 0
    or a.critic_warmup_updates not in (1, 40)
  ):
    p.error(
      f"selected dose permits1..{maximum_updates} updates,1..{maximum_envs} environments and a positive wall cap"
    )
  if a.critic_warmup_updates == 1 and (a.num_envs, a.total_updates) != (4, 2):
    p.error(
      "one-update critic warmup is only selected for the explicit4env/2update preflight"
    )
  a.integration_preflight = a.critic_warmup_updates == 1
  return a


def rng_state() -> dict[str, Any]:
  import numpy as np
  import torch

  return {
    "python": random.getstate(),
    "numpy": np.random.get_state(),
    "torch_cpu": torch.get_rng_state(),
    "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
  }


def restore_rng(state: dict[str, Any]) -> None:
  import numpy as np
  import torch

  if set(state) != {"python", "numpy", "torch_cpu", "torch_cuda"}:
    raise ValueError("Checkpoint RNG contract differs")
  random.setstate(state["python"])
  np.random.set_state(state["numpy"])
  torch.set_rng_state(state["torch_cpu"].cpu())
  if state["torch_cuda"]:
    if not torch.cuda.is_available():
      raise ValueError("CUDA RNG checkpoint cannot silently resume on CPU")
    torch.cuda.set_rng_state_all([value.cpu() for value in state["torch_cuda"]])


def actor_state_sha(actor: Any) -> str:
  digest = hashlib.sha256()
  for name, value in sorted(actor.state_dict().items()):
    digest.update(name.encode())
    digest.update(str((tuple(value.shape), str(value.dtype))).encode())
    digest.update(value.detach().cpu().contiguous().numpy().tobytes())
  return digest.hexdigest()


def mirror_completed(run_dir: Path, durable: Path | None) -> None:
  if durable is None:
    return
  durable.mkdir(parents=True, exist_ok=True)
  for source in sorted(run_dir.iterdir()):
    if (
      not source.is_file()
      or source.name.startswith(".")
      or source.suffix not in (".pt", ".json", ".jsonl")
    ):
      continue
    target = durable / source.name
    if target.exists() and file_sha256(target) == file_sha256(source):
      continue
    temp = target.with_name("." + target.name + ".tmp")
    shutil.copyfile(source, temp)
    temp.replace(target)


def save_checkpoint(
  runner: Any,
  env: Any,
  run_dir: Path,
  recipe: dict[str, Any],
  durable: Path | None,
  *,
  reason: str,
) -> None:
  import numpy as np
  import torch
  from skateboard.caster_mount.robust_env import get_curriculum_state

  from mjlab.tasks.pupper.export import json_forward
  from mjlab.tasks.tracking.config.pupper.export_trick import (
    export_trick_policy_from_env,
  )

  alg = runner.alg
  alg.validate_invariants()
  completed = alg.completed_updates
  checkpoint = run_dir / f"model_{completed}.pt"
  policy_path = run_dir / f"policy_{completed}.json"
  manifest_path = run_dir / f"candidate_{completed}.json"
  actor_sha = actor_state_sha(alg.get_policy())
  if manifest_path.exists():
    manifest = json.loads(manifest_path.read_text())
    if (
      manifest["actor_state_sha256"] != actor_sha
      or manifest["checkpoint_sha256"] != file_sha256(checkpoint)
      or manifest["policy_sha256"] != file_sha256(policy_path)
    ):
      raise ValueError("Published completed-update candidate changed")
  else:
    actor = alg.get_policy()
    policy = export_trick_policy_from_env(actor, env, "skate_mount")
    # Reference rows remain50fps although PPO/control run52Hz; stock controller
    # uses this metadata to sample the same physical15s reference correctly.
    policy["trick"]["fps"] = 50
    policy["trick"]["duration_s"] = policy["trick"]["frames"] / 50
    replay = alg.anchors[:32]
    with torch.no_grad():
      expected = actor.mlp(actor.obs_normalizer(replay)).cpu().numpy()
    exported = json_forward(policy, replay.cpu().numpy())
    parity = float(np.max(np.abs(expected - exported)))
    if not np.isfinite(parity) or parity >= 1e-3:
      raise RuntimeError(f"Robust policy export parity failed: {parity}")
    alg.costs["export_native_samples"] = alg.costs.get(
      "export_native_samples", 0
    ) + len(replay)
    alg.costs["export_json_samples"] = alg.costs.get("export_json_samples", 0) + len(
      replay
    )
    info = {
      "contract": recipe.get("contract", CONTRACT),
      "recipe_sha256": recipe["sha256"],
      "completed_updates": completed,
      "actor_hidden_dims": [384, 256, 256],
      "actor_activation": "elu",
      "actor_input_size": 69,
      "actor_output_size": 12,
      "actor_state_sha256": actor_sha,
      "normalizer_until": actor.obs_normalizer.until,
      "fresh_physics_on_resume": True,
      "partial_rollout_resumed": False,
    }
    state = alg.save()
    state.update(
      iter=completed - 1,
      rng_state=rng_state(),
      recipe=recipe,
      curriculum_state=get_curriculum_state(env),
      infos={
        "caster_robust_training": info,
        "actor_hidden_dims": [384, 256, 256],
        "actor_activation": "elu",
        "env_state": {"common_step_counter": env.common_step_counter},
      },
    )
    temporary = checkpoint.with_name("." + checkpoint.name + ".tmp")
    with temporary.open("wb") as stream:
      torch.save(state, stream)
      stream.flush()
      os.fsync(stream.fileno())
    temporary.replace(checkpoint)
    atomic_json(policy_path, policy)
    manifest = {
      **info,
      "reason": reason,
      "checkpoint": checkpoint.name,
      "checkpoint_sha256": file_sha256(checkpoint),
      "policy": policy_path.name,
      "policy_sha256": file_sha256(policy_path),
      "parity_max_abs_error": parity,
      "motion_sha256": MOTION_SHA,
      "curriculum_state": state["curriculum_state"],
      "cumulative_algorithm_costs": dict(alg.costs),
      "qualified": False,
      "qualification_scope": "Export parity only; physical evaluation pending",
    }
    atomic_json(manifest_path, manifest)
  for source, name in ((checkpoint, "latest.pt"), (policy_path, "policy.json")):
    temp = run_dir / ("." + name + ".tmp")
    temp.unlink(missing_ok=True)
    os.link(source, temp)
    temp.replace(run_dir / name)
  atomic_json(run_dir / "latest.json", manifest)
  mirror_completed(run_dir, durable)


def main(argv: list[str] | None = None) -> int:
  args = parse_args(argv)
  started, cpu_started = time.monotonic(), time.process_time()
  stop_reasons: list[str] = []

  def request_stop(signum: int, _frame: Any) -> None:
    stop_reasons.append(signal.Signals(signum).name)

  for signum in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
    signal.signal(signum, request_stop)

  def stopping() -> bool:
    if (
      args.stop_file is not None
      and args.stop_file.exists()
      and "stop_file" not in stop_reasons
    ):
      stop_reasons.append("stop_file")
    if (
      time.monotonic() - started >= args.max_seconds and "wall_cap" not in stop_reasons
    ):
      stop_reasons.append("wall_cap")
    return bool(stop_reasons)

  run_dir = args.run_dir.expanduser().resolve()
  run_dir.mkdir(parents=True, exist_ok=True)
  if any(run_dir.iterdir()):
    raise ValueError(
      "Use a fresh training attempt directory, including explicit resume"
    )
  durable = (
    Path(os.environ["CASTER_DURABLE_CHECKPOINT_DIR"])
    if os.environ.get("CASTER_DURABLE_CHECKPOINT_DIR")
    else None
  )
  env = runner = None
  recipe: dict[str, Any] = {}
  start_updates = start_common_step = 0
  initial_costs: dict[str, int] = {}
  status, error = "initializing", None
  try:
    import dataclasses

    import numpy as np
    import torch
    from skateboard.caster_mount.robust_actor import configure_actor
    from skateboard.caster_mount.robust_env import (
      configure_robust_env,
      set_curriculum_state,
    )
    from skateboard.caster_mount.robust_ppo import RobustPPO

    import mjlab.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from mjlab.tasks.tracking.mdp.commands import MotionCommandCfg
    from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner
    from mjlab.utils.torch import configure_torch_backends

    threads = int(
      os.environ.get("SLURM_CPUS_PER_TASK", os.environ.get("OMP_NUM_THREADS", "4"))
    )
    torch.set_num_threads(threads)
    configure_torch_backends(allow_tf32=False)
    if args.device.startswith("cuda"):
      if not torch.cuda.is_available():
        raise RuntimeError("CUDA requested; no silent CPU fallback")
      torch.cuda.set_device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
      torch.cuda.manual_seed_all(args.seed)
    env_cfg = load_env_cfg(TASK)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    bank_metadata = validate_entry_recipe(args.entry_bank, args.recipe)
    partial_curriculum = (
      partial_curriculum_receipt(bank_metadata, args.num_envs)
      if args.recipe == "partial_reverse_v1"
      else None
    )
    if args.recipe == "exploratory_early_v1":
      partial_curriculum = exploratory_curriculum_receipt(bank_metadata, args.num_envs)
    if args.recipe == "paired_v1":
      env_receipt = configure_robust_env(env_cfg, args.entry_bank)
    elif args.recipe == "exploratory_early_v1":
      from skateboard.caster_mount.exploratory_env import configure_exploratory_env

      env_receipt = configure_exploratory_env(
        env_cfg,
        args.entry_bank,
        reward_variant=args.partial_configuration["reward_variant"],
      )
    else:
      env_receipt = configure_robust_env(env_cfg, args.entry_bank, recipe=args.recipe)
    anchor_receipt = validate_anchor_bank(args.anchors, recipe=args.recipe)
    schedule = list(SCHEDULE)
    if args.recipe == "goal_reverse_v2":
      schedule = (
        [0, 2]
        if args.critic_warmup_updates == 1
        else args.v2_configuration["checkpoints"]
      )
    elif args.recipe in SELECTED_RECIPES:
      schedule = args.partial_mode_configuration["checkpoints"]
    motion = Path(cast(MotionCommandCfg, env_cfg.commands["motion"]).motion_file)
    if file_sha256(motion) != MOTION_SHA:
      raise ValueError("Qualified motion reference changed")
    rl_cfg = load_rl_cfg(TASK)
    configure_actor(rl_cfg)
    cfg = dataclasses.asdict(rl_cfg)
    cfg.update(
      seed=args.seed,
      logger="tensorboard",
      upload_model=False,
      save_interval=10**9,
      num_steps_per_env=24,
      torch_compile_mode=None,
    )
    cfg["algorithm"].update(
      class_name="skateboard.caster_mount.robust_ppo:RobustPPO",
      clip_param=0.1,
      gamma=0.995,
      entropy_coef=0.0,
      learning_rate=1e-3,
      schedule="fixed",
      max_grad_norm=0.5,
      base_checkpoint=str(args.base_checkpoint.resolve()),
      anchor_path=str(args.anchors.resolve()),
      anchor_coefficient=100.0,
      anchor_batch_size=256,
      residual_seed=args.seed,
      anchor_seed=args.anchor_seed,
      critic_warmup_updates=args.critic_warmup_updates,
      integration_preflight=args.integration_preflight,
      resume_state_path=str(args.resume.resolve()) if args.resume else None,
    )
    if args.recipe == "goal_reverse_v2":
      cfg["algorithm"].update(
        training_recipe=args.recipe,
        maximum_updates=args.v2_configuration["max_updates"],
      )
    elif args.recipe in SELECTED_RECIPES:
      cfg["algorithm"].update(
        training_recipe=args.recipe,
        maximum_updates=args.total_updates,
        workload_selection=args.partial_configuration,
        selected_mode=args.partial_mode,
      )
    sources = training_source_identity(args.recipe)
    recipe = {
      "contract": CONTRACT,
      "base_sha256": file_sha256(args.base_checkpoint),
      "anchor_sha256": file_sha256(args.anchors),
      "entry_bank_sha256": file_sha256(args.entry_bank),
      "motion_sha256": MOTION_SHA,
      "source_sha256": sources,
      "environment": env_receipt,
      "anchor_sources": anchor_receipt,
      "num_envs": args.num_envs,
      "steps_per_env": 24,
      "seed": args.seed,
      "anchor_seed": args.anchor_seed,
      "actor_hidden_dims": [384, 256, 256],
      "fixed_raw_std": 0.005,
      "actor_lr": 2e-6,
      "critic_lr": 1e-3,
      "critic_warmup_updates": args.critic_warmup_updates,
      "maximum_updates": 2 if args.integration_preflight else 200,
      "integration_preflight": args.integration_preflight,
      "anchor_coefficient": 100.0,
      "anchor_batch_size": 256,
      "checkpoints": schedule,
      "control_hz": 52,
      "physics_hz": 520,
      "motion_fps": 50,
      "fresh_physics_on_resume": True,
    }
    if args.recipe == "goal_reverse_v2":
      recipe.update(
        contract="caster_robust_mount_training_v2",
        recipe=args.recipe,
        selected_configuration=args.v2_configuration,
        maximum_updates=2
        if args.critic_warmup_updates == 1
        else args.v2_configuration["max_updates"],
        replay_strata=V2_REPLAY_STRATA,
        nominal_readout_joint_margin_rad_at_least=0.005,
        nominal_readout_joint_margin_scope="BL2/FR2 actual520Hz physics substeps",
      )
    elif args.recipe == "partial_reverse_v1":
      recipe.update(
        contract="caster_partial_reverse_mount_training_v1",
        recipe=args.recipe,
        partial_selection_sha256=args.partial_selection_sha256,
        selected_configuration=args.partial_configuration,
        selected_mode=args.partial_mode,
        maximum_updates=args.total_updates,
        replay_strata=V2_REPLAY_STRATA,
        strict_restore_required=True,
        actual_prepared_start_control_ticks=bank_metadata[
          "prepared_start_control_ticks"
        ],
        nominal_start_control_tick=0,
        admission_policy=bank_metadata["admission_policy"],
        curriculum_frontier=partial_curriculum,
        full_start_qualification=False,
        warm_start_from_previous_pilot=False,
      )
    elif args.recipe == "exploratory_early_v1":
      recipe.update(
        contract="caster_exploratory_early_mount_training_v1",
        recipe=args.recipe,
        selection_sha256=args.partial_selection_sha256,
        selected_configuration=args.partial_configuration,
        selected_mode=args.partial_mode,
        reward_variant=args.partial_configuration["reward_variant"],
        maximum_updates=args.total_updates,
        replay_strata=V2_REPLAY_STRATA,
        strict_restore_required=True,
        curriculum_frontier=partial_curriculum,
        full_start_qualification=False,
        warm_start_from_previous_pilot=False,
      )
    recipe["sha256"] = hashlib.sha256(
      json.dumps(recipe, sort_keys=True).encode()
    ).hexdigest()
    atomic_json(run_dir / "recipe.json", recipe)
    if args.resume is not None:
      # Reject source/input/restore drift before any simulator or runner exists.
      # Full algorithm, tensor and optimizer guards still run during native load.
      early_checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
      validate_resume_recipe(early_checkpoint, recipe)
      del early_checkpoint
    if stopping():
      raise CheckpointStop()
    env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=rl_cfg.clip_actions)
    wrapped.get_observations = torch.inference_mode()(wrapped.get_observations)  # ty: ignore[invalid-assignment]
    wrapped.reset = torch.inference_mode()(wrapped.reset)  # ty: ignore[invalid-assignment]

    class Runner(MotionTrackingOnPolicyRunner):
      @property
      def robust_alg(self) -> RobustPPO:
        if not isinstance(self.alg, RobustPPO):
          raise TypeError("Robust trainer requires its selected PPO implementation")
        return self.alg

      def save(self, path: str, infos: Any = None) -> None:
        if self.robust_alg.completed_updates in schedule:
          save_checkpoint(self, env, run_dir, recipe, durable, reason="scheduled")

    runner = Runner(wrapped, cfg, str(run_dir), args.device)
    if len(runner.robust_alg.anchors) != anchor_receipt["rows"]:
      raise ValueError(
        "Selected pilot replay bank row count disagrees with its validated recipe"
      )
    if args.resume is not None:
      saved = torch.load(args.resume, map_location=args.device, weights_only=False)
      validate_resume_recipe(saved, recipe)
      runner.robust_alg.load(saved, None, True)
      info = saved["infos"]["caster_robust_training"]
      if (
        info["contract"] != recipe["contract"]
        or info["completed_updates"] != runner.robust_alg.completed_updates
        or info["actor_state_sha256"] != actor_state_sha(runner.robust_alg.get_policy())
      ):
        raise ValueError("Native trainer/algorithm counters or actor hash disagree")
      set_curriculum_state(env, saved["curriculum_state"])
      env.common_step_counter = int(saved["infos"]["env_state"]["common_step_counter"])
      restore_rng(saved["rng_state"])
      wrapped.reset()  # Deliberate fresh episodes using restored curriculum/RNG.
      del saved
    start_updates = runner.robust_alg.completed_updates
    runner.current_learning_iteration = start_updates
    start_common_step = env.common_step_counter
    initial_costs = dict(runner.robust_alg.costs) if args.resume is not None else {}
    if start_updates > args.total_updates:
      raise ValueError("Requested total is behind the completed checkpoint")
    original_log = runner.logger.log

    def boundary(*values: Any, **keywords: Any) -> None:
      if runner.robust_alg.completed_updates != runner.current_learning_iteration + 1:
        raise RuntimeError(
          "RSL zero-based iteration and completed-update count disagree"
        )
      original_log(*values, **keywords)
      if stopping():
        raise CheckpointStop()
      if runner.robust_alg.completed_updates in schedule:
        save_checkpoint(runner, env, run_dir, recipe, durable, reason="scheduled")

    runner.logger.log = boundary  # ty: ignore[invalid-assignment]
    if args.resume is None:
      save_checkpoint(runner, env, run_dir, recipe, durable, reason="initial")
    if stopping():
      raise CheckpointStop()
    status = "training"
    if args.total_updates > start_updates:
      runner.learn(args.total_updates - start_updates, init_at_random_ep_len=False)
    save_checkpoint(runner, env, run_dir, recipe, durable, reason="completed")
    status = "completed"
  except CheckpointStop:
    status = "checkpointed_stop"
    if runner is not None:
      save_checkpoint(
        runner, env, run_dir, recipe, durable, reason="preemption_or_wall_cap"
      )
  except BaseException:
    status, error = "failed", traceback.format_exc()
    print(error, file=sys.stderr, flush=True)
  finally:
    completed = runner.robust_alg.completed_updates if runner is not None else 0
    vector_steps = (
      max(0, env.common_step_counter - start_common_step) if env is not None else 0
    )
    costs = dict(runner.robust_alg.costs) if runner is not None else {}
    curriculum_state = None
    if env is not None:
      from skateboard.caster_mount.robust_env import get_curriculum_state

      curriculum_state = get_curriculum_state(env)
    result = {
      "state": status,
      "error": error,
      "stop_reasons": stop_reasons,
      "completed_updates": completed,
      "updates_this_invocation": completed - start_updates,
      "environment_controls_this_invocation": vector_steps * args.num_envs,
      "physics_substeps_this_invocation": vector_steps * args.num_envs * 10,
      "sample_counts_complete": status != "failed",
      "cumulative_algorithm_costs": costs,
      "curriculum_state": curriculum_state,
      "algorithm_costs_this_invocation": {
        key: value - initial_costs.get(key, 0) for key, value in costs.items()
      },
      "wall_seconds": time.monotonic() - started,
      "cpu_seconds": time.process_time() - cpu_started,
      "recipe_sha256": recipe.get("sha256"),
      "qualified": False,
    }
    atomic_json(run_dir / "result.json", result)
    mirror_completed(run_dir, durable)
    if runner is not None and runner.logger.writer is not None:
      runner.logger.stop_logging_writer()
    if env is not None:
      env.close()
  return {"completed": 0, "checkpointed_stop": 75}.get(status, 2)


if __name__ == "__main__":
  raise SystemExit(main())
