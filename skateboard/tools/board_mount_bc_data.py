"""Read reviewed board-mount bridge data without importing a simulator or Torch.

This loader accepts complete, retained, physically passing first episodes only.
It never repairs rows, drops failures, reshapes legacy 960-input data, or generates
teacher labels. A training-only trajectory is explicitly a feasibility dataset;
an offline validation split must contain distinct whole recorded trajectories.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, cast

import numpy as np

SOURCE_CHECKPOINT_SHA256 = (
  "3abd1220d12755bb9755fd1b00e905b1548ed34a40355b3788ababee37e4a174"
)
SOURCE_POLICY_SHA256 = (
  "6e4a87cfe0db24d0beaaeb1da6125bd3ab1762a85b1bd17606c23903d39a37a6"
)
PREFIX_SHA256 = "4cd814758e20d42fbde805020d4e1928fcd1ea71ec8c43f4be4b4586ab160e31"
HOME = (0.26, 0.0, -0.52, -0.26, 0.0, 0.52) * 2
# Exact float32 bounds of the pinned source500 JSON above; manifest bounds are
# checked against them rather than trusted as a way to widen physical criteria.
LOWER = (-1.22, -0.42, -2.79, -2.51, -3.14, -0.71) * 2
UPPER = (2.51, 3.14, 0.71, 1.22, 0.42, 2.79) * 2
FRAME_SIZE, HISTORY, INPUT_SIZE, ACTION_SIZE = 67, 4, 268, 12
CONTROLS, DT, ACTION_SCALE = 750, 0.02, 0.75
PROTECTED_SEEDS = frozenset((1001, 1002, 1003))
ARTIFACTS = frozenset(
  (
    "observations",
    "actions",
    "transitions",
    "audit",
    "capture",
    "bridge_capture",
    "registration",
    "source_manifest",
  )
)


@dataclass(frozen=True)
class BoardMountBcDataset:
  train_observations: np.ndarray
  train_actions: np.ndarray
  validation_observations: np.ndarray
  validation_actions: np.ndarray
  train_sources: np.ndarray
  validation_sources: np.ndarray
  manifest_sha256: str
  trajectories: tuple[dict[str, Any], ...]
  metadata: dict[str, Any]


def _require(condition: bool, message: str) -> None:
  if not condition:
    raise ValueError(message)


def _keys(value: object, keys: set[str] | frozenset[str], name: str) -> dict:
  _require(isinstance(value, dict) and set(value) == keys, f"Invalid {name} fields")
  assert isinstance(value, dict)
  return value


def _sha(value: object, name: str) -> str:
  _require(
    isinstance(value, str)
    and len(value) == 64
    and all(c in "0123456789abcdef" for c in value),
    f"Invalid {name} SHA256",
  )
  assert isinstance(value, str)
  return value


def _json(data: bytes, name: str) -> Any:
  def pairs(items):
    result = {}
    for key, value in items:
      _require(key not in result, f"Duplicate JSON field in {name}: {key}")
      result[key] = value
    return result

  def invalid(value):
    raise ValueError(f"Nonfinite JSON constant in {name}: {value}")

  return json.loads(data, object_pairs_hook=pairs, parse_constant=invalid)


def _canonical_sha(value: object) -> str:
  return hashlib.sha256(
    json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
  ).hexdigest()


def _artifact(root: Path, spec: object, name: str) -> tuple[bytes, str]:
  item = _keys(spec, {"path", "sha256"}, name)
  relative = item["path"]
  _require(isinstance(relative, str) and bool(relative), f"Invalid {name} path")
  parsed = PurePosixPath(relative)
  _require(
    not parsed.is_absolute()
    and ".." not in parsed.parts
    and "\\" not in relative
    and parsed.as_posix() == relative,
    f"{name} needs a portable relative path without traversal",
  )
  path = (root / relative).resolve()
  _require(path.is_relative_to(root), f"{name} symlink escapes dataset directory")
  expected = _sha(item["sha256"], name)
  data = path.read_bytes()
  _require(hashlib.sha256(data).hexdigest() == expected, f"{name} hash mismatch")
  return data, expected


def _vector(value: object, name: str) -> np.ndarray:
  _require(isinstance(value, list) and len(value) == 12, f"Invalid {name} shape")
  assert isinstance(value, list)
  _require(
    all(type(v) in (int, float) and math.isfinite(cast(int | float, v)) for v in value),
    f"Invalid {name} values",
  )
  with np.errstate(over="ignore"):
    result = np.asarray(value, dtype=np.float32)
  _require(bool(np.isfinite(result).all()), f"Nonfinite float32 {name}")
  return result


def _count(value: object, expected: int, name: str) -> None:
  _require(type(value) is int and value == expected, f"Invalid {name}")


def _bounds(lower, upper):
  _require(
    lower.tobytes() == np.asarray(LOWER, np.float32).tobytes()
    and upper.tobytes() == np.asarray(UPPER, np.float32).tobytes(),
    "Joint bounds differ from pinned source500 policy",
  )


def _admit_reports(items: dict, trajectory: dict) -> None:
  audit, capture, bridge, reg = (
    items[name] for name in ("audit", "capture", "bridge_capture", "registration")
  )
  _require(
    all(isinstance(v, dict) for v in (audit, capture, bridge, reg)), "Invalid reports"
  )
  prefix = trajectory["prefix_controls"]
  _require(
    audit.get("stage") == "board-floor-fixed"
    and audit.get("seed") == trajectory["seed"]
    and audit.get("timeout_s") == 15.0
    and audit.get("goal_dwell_s") == 1.5,
    "Audit protocol does not match the floor-fixed trajectory",
  )
  entry = audit.get("entry_protocol", {})
  _require(isinstance(entry, dict), "Invalid entry protocol")
  context = entry.get("board_aware_mount", {})
  _require(isinstance(context, dict), "Invalid mount protocol")
  _require(
    entry.get("nominal") is trajectory["nominal"]
    and entry.get("home_hold_seconds") == 0
    and context.get("evaluated_stage") == "floor_fixed"
    and context.get("full_floor_start") is True
    and context.get("board_root_fixed") is True
    and context.get("root_constraint_verified_in_runtime") is True
    and context.get("easier_start_fraction") == 0
    and context.get("actor_observation_noise_enabled") is True,
    "Changed bridge entry or observation protocol",
  )
  metrics = audit.get("metrics", {})
  _require(isinstance(metrics, dict), "Invalid audit metrics")
  _require(
    metrics.get("physical_verdict") == "PASS", "Trajectory did not physically pass"
  )
  _require(metrics.get("guard_verdict") == "PASS", "Trajectory did not guard-pass")
  for key, expected in (
    ("num_trials", 1),
    ("strict_physical_accepted_trials", 1),
    ("completed_trials", 1),
    ("retained_successes", 1),
    ("failed_trials", 0),
    ("unfinished_trials", 0),
    ("joint_limit_trials", 0),
    ("contact_loss_after_goal_trials", 0),
    ("stability_loss_after_goal_trials", 0),
  ):
    _count(metrics.get(key), expected, "audit " + key)
  _require(
    metrics.get("strict_physical_accepted_per_trial") == [True], "No strict pass"
  )
  _require(
    metrics.get("deck_contact_at_end") == [[True, True]], "Missing final deck support"
  )
  _require(
    metrics.get("ground_contact_at_end") == [[True, True]],
    "Missing final floor support",
  )
  seconds = metrics.get("observed_seconds")
  saturation = metrics.get("torque_saturated_fraction_per_trial")
  _require(
    isinstance(seconds, list)
    and len(seconds) == 1
    and type(seconds[0]) in (int, float)
    and abs(seconds[0] - 15.0) < 1e-8,
    "Whole trajectory must retain through 15 seconds",
  )
  _require(
    isinstance(saturation, list)
    and len(saturation) == 1
    and type(saturation[0]) in (int, float)
    and 0 <= saturation[0] <= 0.05,
    "Whole-trajectory saturation exceeds the original criterion",
  )
  _require(
    capture.get("capture_complete") is True
    and capture.get("error") is None
    and capture.get("stop_reason") is None
    and capture.get("cleanup_errors") == [],
    "Incomplete or failed native capture",
  )
  for key, expected in (
    ("frames", CONTROLS + 1),
    ("policy_calls", CONTROLS),
    ("policy_calls_completed", CONTROLS),
    ("controls", CONTROLS),
    ("physics_steps", 5 * CONTROLS),
    ("extra_observation_calls", 0),
    ("extra_forward_calls", 0),
    ("extra_sensing_calls", 0),
  ):
    _count(capture.get(key), expected, "capture " + key)
  _require(
    all(
      bridge.get(key) is None
      for key in ("error", "label_error", "diagnostic_stop_reason")
    )
    and bridge.get("policy_metadata_changed") is False
    and bridge.get("learned_full_floor_policy") is False
    and bridge.get("policy_source_stage") == "one_foot_fixed",
    "Invalid bridge provenance or incomplete labels",
  )
  for key, expected in (
    ("audit_exit_code", 0),
    ("recorded_controls", CONTROLS),
    ("prefix_controls_requested", prefix),
    ("suffix_nn_call_attempts", CONTROLS - prefix),
    ("suffix_nn_calls_completed", CONTROLS - prefix),
    ("switch_resets", 0),
    ("additional_observation_calls", 0),
    ("additional_forward_calls", 0),
    ("additional_sensing_calls", 0),
    ("optimizer_updates", 0),
  ):
    _count(bridge.get(key), expected, "bridge " + key)
  _require(
    reg.get("stage") == "board-floor-fixed"
    and reg.get("seed") == trajectory["seed"]
    and reg.get("nominal") is trajectory["nominal"]
    and reg.get("home_hold_seconds") == 0
    and reg.get("easier_start_fraction") == 0
    and reg.get("prefix_controls") == prefix
    and reg.get("maximum_suffix_calls") == CONTROLS - prefix
    and reg.get("actor_updates_completed") == 500
    and reg.get("policy_source_stage") == "one_foot_fixed",
    "Registration protocol mismatch",
  )
  bindings = reg.get("input_hashes", {})
  _require(isinstance(bindings, dict), "Invalid registration bindings")
  for key, expected in (
    ("native_checkpoint", SOURCE_CHECKPOINT_SHA256),
    ("policy", SOURCE_POLICY_SHA256),
    ("trajectory", PREFIX_SHA256),
    ("source_manifest", trajectory["artifacts"]["source_manifest"]["sha256"]),
  ):
    _require(
      bindings.get(reg.get(key)) == expected, "Registration does not bind " + key
    )


def _trajectory(root: Path, spec: object, lower: np.ndarray, upper: np.ndarray):
  row = _keys(
    spec,
    {"id", "split", "seed", "nominal", "prefix_controls", "artifacts"},
    "trajectory",
  )
  _require(isinstance(row["id"], str) and bool(row["id"]), "Invalid trajectory ID")
  _require(row["split"] in ("train", "validation"), "Unknown whole-trajectory split")
  _require(
    type(row["seed"]) is int
    and row["seed"] >= 0
    and row["seed"] not in PROTECTED_SEEDS,
    "Invalid or protected trajectory seed",
  )
  _require(type(row["nominal"]) is bool, "Invalid nominal flag")
  prefix = row["prefix_controls"]
  _require(
    type(prefix) is int and 0 < prefix < CONTROLS, "Invalid prefix control count"
  )
  files = _keys(row["artifacts"], ARTIFACTS, "trajectory artifacts")
  blobs = {key: _artifact(root, value, key)[0] for key, value in files.items()}
  items = {
    key: _json(blobs[key], key)
    for key in ("audit", "capture", "bridge_capture", "registration", "source_manifest")
  }
  _require(isinstance(items["source_manifest"], dict), "Invalid source manifest")
  _admit_reports(items, row)
  _require(
    len(blobs["observations"]) == CONTROLS * INPUT_SIZE * 4,
    "Wrong 268-input byte count",
  )
  _require(
    len(blobs["actions"]) == CONTROLS * ACTION_SIZE * 4,
    "Wrong issued-action byte count",
  )
  obs = np.frombuffer(blobs["observations"], dtype="<f4").reshape(CONTROLS, INPUT_SIZE)
  actions = np.frombuffer(blobs["actions"], dtype="<f4").reshape(CONTROLS, ACTION_SIZE)
  _require(
    bool(np.isfinite(obs).all() and np.isfinite(actions).all()),
    "Nonfinite recorded arrays",
  )
  transitions = [
    _json(line, "transition") for line in blobs["transitions"].splitlines()
  ]
  _require(
    len(transitions) == CONTROLS, "Incomplete transition rows; no filtering allowed"
  )
  home = np.asarray(HOME, dtype=np.float32)
  sources = np.zeros(CONTROLS, dtype=np.uint8)
  sources[prefix:] = 1
  saturation = 0
  for index, transition in enumerate(transitions):
    _require(isinstance(transition, dict), "Invalid transition row")
    _count(transition.get("transition_index"), index, "transition index")
    _require(
      transition.get("time_before_s") == index * DT
      and transition.get("time_after_s") == (index + 1) * DT,
      "Transition time mismatch",
    )
    source = "scripted_prefix" if index < prefix else "learned_suffix"
    _require(transition.get("control_source") == source, "Wrong command-source phase")
    _require(
      transition.get("actor_input_sha256")
      == hashlib.sha256(obs[index].tobytes()).hexdigest(),
      "Per-row actor-input hash mismatch",
    )
    for name in (
      "issued_joint_target",
      "issued_home_relative_action",
      "requested_action",
    ):
      _require(
        isinstance(transition.get(name), list) and len(transition[name]) == 1,
        "Invalid " + name,
      )
    target = _vector(transition["issued_joint_target"][0], "issued target")
    label = _vector(transition["issued_home_relative_action"][0], "issued label")
    _vector(transition["requested_action"][0], "requested action")
    _require(
      bool(np.all((target >= lower) & (target <= upper))),
      "Issued target is not clipped to limits",
    )
    expected = (target - home) / np.float32(ACTION_SCALE)
    _require(
      label.tobytes() == actions[index].tobytes() == expected.tobytes(),
      "Actual issued-action mapping mismatch",
    )
    previous = actions[index - 1] if index else np.zeros(12, dtype=np.float32)
    _require(
      obs[index, 231:243].tobytes() == previous.tobytes(),
      "Previous issued-action feedback discontinuity",
    )
    if index:
      _require(
        obs[index, :201].tobytes() == obs[index - 1, 67:].tobytes(),
        "Observation history discontinuity",
      )
    _require(
      type(transition.get("torque_saturated")) is bool, "Invalid saturation sample"
    )
    saturation += int(transition["torque_saturated"])
  _require(
    saturation / CONTROLS <= 0.05, "Recorded samples exceed saturation criterion"
  )
  reported = items["audit"]["metrics"]["torque_saturated_fraction_per_trial"][0]
  _require(
    abs(reported - saturation / CONTROLS) < 1e-12, "Saturation report/sample mismatch"
  )
  # An instantaneous shell flag is NOT a new failure criterion: the original
  # native failure uses a >.12 s held contact, already reflected in the audit.
  identity = {key: value["sha256"] for key, value in files.items()}
  summary = {
    "id": row["id"],
    "split": row["split"],
    "seed": row["seed"],
    "nominal": row["nominal"],
    "controls": CONTROLS,
    "prefix_controls": prefix,
    "trajectory_sha256": _canonical_sha(identity),
    "artifact_sha256": identity,
    "guard_verdict": items["audit"]["metrics"].get("guard_verdict"),
  }
  return obs, actions, sources, summary


def load_bc_dataset(
  manifest_path: Path,
  *,
  expected_manifest_sha256: str | None = None,
) -> BoardMountBcDataset:
  """Validate complete artifacts, then concatenate only whole selected trajectories."""
  path = Path(manifest_path).resolve()
  data = path.read_bytes()
  manifest_sha = hashlib.sha256(data).hexdigest()
  if expected_manifest_sha256 is not None:
    _require(
      manifest_sha == _sha(expected_manifest_sha256, "manifest"),
      "Manifest hash mismatch",
    )
  parsed = _json(data, "manifest")
  if (
    isinstance(parsed, dict) and parsed.get("format") == "board_mount_demonstrations_v1"
  ):
    return _load_cohort(path.parent, parsed, manifest_sha)
  manifest = _keys(
    parsed,
    {
      "schema_version",
      "dataset_kind",
      "contract_version",
      "observation_shape",
      "action_scale",
      "home_joint_positions",
      "joint_lower_limits",
      "joint_upper_limits",
      "source_checkpoint",
      "source_policy_sha256",
      "scripted_prefix_sha256",
      "validation_scope",
      "trajectories",
    },
    "dataset manifest",
  )
  _count(manifest["schema_version"], 1, "dataset schema")
  _count(manifest["contract_version"], 4, "contract version")
  _require(
    manifest["dataset_kind"] == "board_mount_actual_issued_v1", "Wrong dataset kind"
  )
  _require(
    manifest["observation_shape"] == [4, 67],
    "Only genuine 67 x 4 observations are accepted",
  )
  _require(
    type(manifest["action_scale"]) is float
    and manifest["action_scale"] == ACTION_SCALE,
    "Wrong action scale",
  )
  home = _vector(manifest["home_joint_positions"], "HOME")
  _require(
    home.tobytes() == np.asarray(HOME, dtype=np.float32).tobytes(), "HOME changed"
  )
  lower = _vector(manifest["joint_lower_limits"], "lower limits")
  upper = _vector(manifest["joint_upper_limits"], "upper limits")
  _bounds(lower, upper)
  _require(
    bool(np.all(lower < upper) and np.all((home >= lower) & (home <= upper))),
    "Invalid joint bounds",
  )
  source = _keys(
    manifest["source_checkpoint"],
    {"sha256", "ppo_updates", "policy_stage"},
    "source checkpoint",
  )
  _require(
    source["sha256"] == SOURCE_CHECKPOINT_SHA256
    and source["policy_stage"] == "one_foot_fixed",
    "Wrong source500 checkpoint",
  )
  _count(source["ppo_updates"], 500, "source PPO count")
  _require(
    manifest["source_policy_sha256"] == SOURCE_POLICY_SHA256, "Wrong source500 policy"
  )
  _require(
    manifest["scripted_prefix_sha256"] == PREFIX_SHA256, "Wrong scripted-prefix source"
  )
  specifications = manifest["trajectories"]
  _require(isinstance(specifications, list) and bool(specifications), "No trajectories")
  splits: dict[str, list] = {"train": [], "validation": []}
  summaries, ids, hashes, observation_hashes = [], set(), set(), set()
  for specification in specifications:
    obs, actions, sources, summary = _trajectory(
      path.parent, specification, lower, upper
    )
    _require(summary["id"] not in ids, "Duplicate trajectory ID across splits")
    _require(
      summary["trajectory_sha256"] not in hashes, "Duplicate trajectory artifact hash"
    )
    observation_sha = summary["artifact_sha256"]["observations"]
    _require(
      observation_sha not in observation_hashes,
      "Repeated observations are not a held-out trajectory",
    )
    ids.add(summary["id"])
    hashes.add(summary["trajectory_sha256"])
    observation_hashes.add(observation_sha)
    summaries.append(summary)
    splits[summary["split"]].append((obs, actions, sources))
  _require(bool(splits["train"]), "Training split must contain a complete trajectory")
  scope = "held_out_trajectories" if splits["validation"] else "none_feasibility_only"
  _require(
    manifest["validation_scope"] == scope,
    "Validation scope does not match whole-trajectory split",
  )

  def combined(split, slot, width):
    parts = [entry[slot] for entry in splits[split]]
    dtype = np.uint8 if slot == 2 else np.float32
    shape = (0,) if slot == 2 else (0, width)
    value = (
      np.concatenate(parts).astype(dtype, copy=False)
      if parts
      else np.empty(shape, dtype=dtype)
    )
    value.setflags(write=False)
    return value

  metadata = {
    "dataset_sha256": _canonical_sha(manifest),
    "validation_scope": scope,
    "source_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
    "source_policy_sha256": SOURCE_POLICY_SHA256,
    "source_actor_updates_completed": 500,
    "source_policy_stage": "one_foot_fixed",
    "home_joint_positions": list(HOME),
    "joint_lower_limits": lower.tolist(),
    "joint_upper_limits": upper.tolist(),
    "training_stage": "floor_fixed",
    "source_ids": {"scripted_prefix": 0, "learned_suffix": 1},
    "sample_selection": "complete trajectories; no row filtering",
    "offline_loss_is_closed_loop_success": False,
  }
  return BoardMountBcDataset(
    combined("train", 0, INPUT_SIZE),
    combined("train", 1, ACTION_SIZE),
    combined("validation", 0, INPUT_SIZE),
    combined("validation", 1, ACTION_SIZE),
    combined("train", 2, 0),
    combined("validation", 2, 0),
    manifest_sha,
    tuple(summaries),
    metadata,
  )


def _validate_frozen_cohort(cohort: object, registered_cohorts: object) -> None:
  """Admit only the original study map or its explicitly selected expansion."""
  frozen = {
    "nominal_seed10": {
      "id": "nominal_seed10",
      "seed": 10,
      "nominal": True,
      "num_worlds": 1,
      "split_by_world_id": {"0": "positive_control"},
    },
    "randomized_seed20": {
      "id": "randomized_seed20",
      "seed": 20,
      "nominal": False,
      "num_worlds": 32,
      "split_by_world_id": {
        str(i): "train" if i < 24 else "heldout" for i in range(32)
      },
    },
    "randomized_seed21": {
      "id": "randomized_seed21",
      "seed": 21,
      "nominal": False,
      "num_worlds": 256,
      "split_by_world_id": {
        str(i): "train" if i < 192 else "heldout" for i in range(256)
      },
    },
  }
  selected = _keys(
    cohort, {"id", "seed", "nominal", "num_worlds", "split_by_world_id"}, "cohort"
  )
  _require(isinstance(selected["id"], str), "Invalid cohort ID")
  expected = frozen.get(selected["id"])
  _require(
    expected is not None and _canonical_sha(selected) == _canonical_sha(expected),
    "Cohort differs from frozen preregistered assignment",
  )
  legacy = {key: value for key, value in frozen.items() if key != "randomized_seed21"}
  _require(
    isinstance(registered_cohorts, dict)
    and _canonical_sha(registered_cohorts)
    in (_canonical_sha(legacy), _canonical_sha(frozen)),
    "Registration does not preserve frozen cohort assignment",
  )
  assert isinstance(registered_cohorts, dict)
  _require(
    selected["id"] in registered_cohorts,
    "Selected cohort is absent from the registered cohort map",
  )


def _load_cohort(root: Path, manifest: dict, manifest_sha: str) -> BoardMountBcDataset:
  """Read one predeclared vectorized cohort, preserving rejected archive bindings.

  The archive contains whole first-episode traces. Only complete eligible worlds
  can become examples, and their split was declared before outcome measurement.
  No phase, world ID, elapsed time, or eligibility field becomes an actor input.
  """
  _count(manifest.get("schema_version"), 1, "cohort schema")
  for key, expected in (
    ("source_checkpoint_sha256", SOURCE_CHECKPOINT_SHA256),
    ("source_policy_sha256", SOURCE_POLICY_SHA256),
    ("source_policy_stage", "one_foot_fixed"),
    ("trajectory_sha256", PREFIX_SHA256),
  ):
    _require(manifest.get(key) == expected, "Wrong cohort " + key)
  _count(manifest.get("source_actor_updates_completed"), 500, "cohort PPO count")
  for key in ("source_manifest_sha256", "verification_sha256"):
    _sha(manifest.get(key), key)
  _require(
    isinstance(manifest.get("source_revision"), str)
    and bool(manifest["source_revision"]),
    "Missing source revision",
  )
  _require(
    isinstance(manifest.get("source_bindings"), dict)
    and bool(manifest["source_bindings"]),
    "Missing source bindings",
  )
  for key, expected in (
    ("native_checkpoint", SOURCE_CHECKPOINT_SHA256),
    ("policy", SOURCE_POLICY_SHA256),
    ("trajectory", PREFIX_SHA256),
    ("verification", manifest["verification_sha256"]),
    ("source_manifest", manifest["source_manifest_sha256"]),
  ):
    item = manifest["source_bindings"].get(key)
    _require(
      isinstance(item, dict) and item.get("sha256") == expected,
      "Unbound cohort source " + key,
    )
  _require(
    manifest.get("capture_complete") is True and manifest.get("error") is None,
    "Incomplete cohort capture",
  )
  semantics = manifest.get("semantics")
  _require(isinstance(semantics, dict), "Missing collector semantics")
  assert isinstance(semantics, dict)
  for key, expected in (
    ("phase_is_actor_input", False),
    ("only_whole_eligible_first_episodes_enter_BC", True),
    ("full_learned_freeboard_controller_qualification", False),
    ("native_label_and_history_bytes_preserved", True),
    ("independent_cpu_feedback_recompute_zero_requires_exact_match", True),
  ):
    _require(semantics.get(key) is expected, "Changed collector semantics " + key)
  for key in ("extra_observations", "extra_rng_calls", "extra_resets"):
    _count(semantics.get(key), 0, key)
  _count(
    semantics.get("independent_cpu_feedback_recompute_max_float32_ulps"),
    2,
    "feedback arithmetic ULP bound",
  )
  _require(manifest.get("action_scale") == ACTION_SCALE, "Wrong action scale")
  home = _vector(manifest.get("home"), "HOME")
  _require(
    home.tobytes() == np.asarray(HOME, dtype=np.float32).tobytes(), "HOME changed"
  )
  lower = _vector(manifest.get("joint_lower_limits"), "lower limits")
  upper = _vector(manifest.get("joint_upper_limits"), "upper limits")
  _bounds(lower, upper)
  _require(
    bool(np.all(lower < upper) and np.all((home >= lower) & (home <= upper))),
    "Invalid joint bounds",
  )
  cohort = _keys(
    manifest.get("cohort"),
    {"id", "seed", "nominal", "num_worlds", "split_by_world_id"},
    "cohort",
  )
  _require(isinstance(cohort["id"], str) and bool(cohort["id"]), "Missing cohort ID")
  _require(
    type(cohort["seed"]) is int
    and cohort["seed"] >= 0
    and cohort["seed"] not in PROTECTED_SEEDS,
    "Invalid or protected cohort seed",
  )
  _require(type(cohort["nominal"]) is bool, "Invalid nominal flag")
  n = cohort["num_worlds"]
  _require(type(n) is int and n > 0, "Invalid cohort size")
  accounting = manifest.get("accounting")
  _require(isinstance(accounting, dict), "Missing collector accounting")
  assert isinstance(accounting, dict)
  for key, expected in (
    ("policy_batch_attempts", 750),
    ("policy_batch_completed", 750),
    ("suffix_batch_attempts", 422),
    ("suffix_batch_completed", 422),
    ("suffix_rows_attempted", 422 * n),
    ("suffix_rows_completed", 422 * n),
    ("batch_controls", 750),
    ("batch_physics_steps", 3750),
    ("world_controls", 750 * n),
    ("world_physics_steps", 3750 * n),
    ("prefix_batch_commands_completed", 328),
    ("native_physics_counter_delta", 3750),
    ("step_attempts", 750),
  ):
    _count(accounting.get(key), expected, key)
  _require(
    accounting.get("interrupted_substep_completion_unknown") is False,
    "Uncertain native physics completion",
  )
  assigned = _keys(
    cohort["split_by_world_id"], {str(i) for i in range(n)}, "predeclared split"
  )
  _require(
    all(s in ("train", "heldout", "positive_control") for s in assigned.values()),
    "Unknown predeclared split",
  )
  if cohort["nominal"]:
    _require(
      all(s == "positive_control" for s in assigned.values()),
      "Nominal positive control cannot enter BC",
    )
  registration_bytes, _ = _artifact(root, manifest.get("registration"), "registration")
  registration = _json(registration_bytes, "registration")
  _require(isinstance(registration, dict), "Invalid collection registration")
  _validate_frozen_cohort(cohort, registration.get("cohorts"))
  _require(
    registration.get("source_revision") == manifest["source_revision"]
    and registration.get("inputs") == manifest["source_bindings"],
    "Registration/source bindings mismatch",
  )
  _require(
    registration.get("protocol")
    == {
      "stage": "board-floor-fixed",
      "prefix_controls": 328,
      "maximum_suffix_calls": 422,
      "controls": 750,
      "physics_steps": 3750,
      "home_hold_seconds": 0,
      "easier_start_fraction": 0,
      "optimizer_updates": 0,
      "native_audit_loop_unchanged": True,
      "instant_shell_stop": False,
      "qcross_handling": "native_audit_latch_and_whole_trajectory_rejection",
    },
    "Registration changes the native floor acquisition protocol",
  )
  execution = registration.get("execution")
  _require(
    isinstance(execution, dict)
    and execution.get("authorized") is True
    and execution.get("state") == "ROOT_SELECTED"
    and execution.get("selected_cohort") == cohort["id"],
    "Unselected collection registration",
  )
  _require(
    manifest.get("bindings_error") is None
    and manifest.get("input_and_source_hashes_unchanged") is True,
    "Collection source/input bindings changed",
  )
  clock = manifest.get("clock", {})
  _require(isinstance(clock, dict), "Missing collector clock")
  for key, expected in (
    ("total_controls", 750),
    ("prefix_controls", 328),
    ("maximum_suffix_calls", 422),
  ):
    _count(clock.get(key), expected, key)
  _require(
    clock.get("control_dt") == DT and clock.get("physics_dt") == 0.004,
    "Changed collector timestep",
  )
  _require(
    clock.get("phase_definitions")
    == {
      "0": "scripted_acquisition_0_287",
      "1": "scripted_bridge_288_327",
      "2": "learned_suffix_328_749",
    },
    "Changed collector phases",
  )
  specifications = _keys(manifest.get("archives"), {"eligible", "rejected"}, "archives")
  archives, archive_hashes, all_ids = {}, {}, []
  for name, spec in specifications.items():
    _keys(spec, {"path", "sha256", "world_ids"}, name + " archive")
    ids = spec["world_ids"]
    _require(
      isinstance(ids, list) and all(type(i) is int and 0 <= i < n for i in ids),
      "Invalid archive world IDs",
    )
    _require(len(set(ids)) == len(ids), "Duplicate archive world ID")
    blob, digest = _artifact(
      root, {"path": spec["path"], "sha256": spec["sha256"]}, name
    )
    with np.load(io.BytesIO(blob), allow_pickle=False) as loaded:
      arrays = {key: loaded[key] for key in loaded.files}
    count = len(ids)
    for key, shape, dtype in (
      ("world_ids", (count,), np.dtype("int64")),
      ("obs", (CONTROLS, count, INPUT_SIZE), np.dtype("float32")),
      ("actions", (CONTROLS, count, ACTION_SIZE), np.dtype("float32")),
      ("issued_targets", (CONTROLS, count, ACTION_SIZE), np.dtype("float32")),
      ("phase", (CONTROLS, count), np.dtype("uint8")),
      ("active", (CONTROLS, count), np.dtype("bool")),
      ("initial_feedback", (count, 12), np.dtype("float32")),
      ("q", (CONTROLS, count, 12), np.dtype("float32")),
      ("torques", (CONTROLS, count, 12), np.dtype("float32")),
      ("deck_support", (CONTROLS, count, 2), np.dtype("bool")),
      ("right_support", (CONTROLS, count, 2), np.dtype("bool")),
      ("stable", (CONTROLS, count), np.dtype("bool")),
      ("finished", (CONTROLS, count), np.dtype("bool")),
      ("failed", (CONTROLS, count), np.dtype("bool")),
      ("ready_ever", (CONTROLS, count), np.dtype("bool")),
      ("false_ready_ever", (CONTROLS, count), np.dtype("bool")),
      ("joint_limit_ever", (CONTROLS, count), np.dtype("bool")),
      ("elapsed", (CONTROLS, count), np.dtype("float64")),
      ("samples", (CONTROLS, count), np.dtype("int64")),
      ("saturated_samples", (CONTROLS, count), np.dtype("int64")),
      ("goal_completed", (CONTROLS, count), np.dtype("bool")),
      ("stable_dwell", (CONTROLS, count), np.dtype("float64")),
      ("completion_time_s", (CONTROLS, count), np.dtype("float64")),
    ):
      value = arrays.get(key)
      _require(
        isinstance(value, np.ndarray) and value.shape == shape and value.dtype == dtype,
        "Invalid archive array " + key,
      )
    _require(
      arrays["world_ids"].tolist() == ids, "Archive world IDs do not match manifest"
    )
    archives[name], archive_hashes[name] = arrays, digest
    all_ids.extend(ids)
  _require(
    sorted(all_ids) == list(range(n)),
    "Archives must preserve every collected world exactly once",
  )
  active_count = sum(int(a["active"].sum()) for a in archives.values())
  active_suffix = sum(int(a["active"][328:].sum()) for a in archives.values())
  for key, expected in (
    ("active_first_episode_controls", active_count),
    ("active_first_episode_physics_steps", active_count * 5),
    ("suffix_active_first_episode_rows_attempted", active_suffix),
    ("suffix_active_first_episode_rows_completed", active_suffix),
  ):
    _count(accounting.get(key), expected, key)
  reset_events = manifest.get("native_partial_reset_events")
  _require(isinstance(reset_events, list), "Missing native reset events")
  assert isinstance(reset_events, list)
  for event in reset_events:
    event = _keys(event, {"after_control", "world_ids"}, "native reset event")
    _require(
      type(event["after_control"]) is int and 0 <= event["after_control"] <= 750,
      "Invalid reset timing",
    )
    ids = event["world_ids"]
    _require(
      isinstance(ids, list) and all(type(i) is int and 0 <= i < n for i in ids),
      "Invalid reset world IDs",
    )
    if event["after_control"] < 750:
      _require(
        not set(ids).intersection(specifications["eligible"]["world_ids"]),
        "Eligible world reset before episode end",
      )
  _require(
    manifest.get("dataset_sha256") == archive_hashes["eligible"],
    "Producer eligible-archive digest mismatch",
  )
  outcomes = manifest.get("outcomes")
  _require(
    isinstance(outcomes, list) and len(outcomes) == n, "Missing whole-world outcomes"
  )
  assert isinstance(outcomes, list)
  audit_bytes, _ = _artifact(root, manifest.get("audit"), "audit")
  audit = _json(audit_bytes, "audit")
  _require(isinstance(audit, dict), "Missing native audit")
  _count(audit.get("num_trials"), n, "native audit size")
  audit_arrays = {
    "strict_physical_accepted": "strict_physical_accepted_per_trial",
    "retained_success": "retained_success_per_trial",
    "joint_limit_ever": "joint_limit_ever_per_trial",
    "torque_saturation_fraction": "torque_saturated_fraction_per_trial",
    "observed_seconds": "observed_seconds",
  }
  for key in audit_arrays.values():
    _require(
      isinstance(audit.get(key), list) and len(audit[key]) == n,
      "Invalid native audit " + key,
    )
  by_id, trajectory_ids = {}, set()
  for outcome in outcomes:
    _require(isinstance(outcome, dict), "Invalid world outcome")
    world = outcome.get("world_id")
    _require(
      type(world) is int and 0 <= world < n and world not in by_id,
      "Duplicate or invalid outcome world",
    )
    identity = outcome.get("trajectory_id")
    _require(
      isinstance(identity, str) and bool(identity) and identity not in trajectory_ids,
      "Duplicate or invalid trajectory ID",
    )
    trajectory_ids.add(identity)
    _require(
      outcome.get("split") == assigned[str(world)], "Post-outcome split reassignment"
    )
    is_eligible = world in specifications["eligible"]["world_ids"]
    _require(
      outcome.get("eligible") is is_eligible,
      "Archive eligibility disagrees with outcome",
    )
    for key, audit_key in audit_arrays.items():
      _require(
        outcome.get(key) == audit[audit_key][world],
        "Outcome disagrees with native audit " + key,
      )
    reasons = outcome.get("rejection_reasons")
    _require(
      isinstance(reasons, list) and (not reasons if is_eligible else bool(reasons)),
      "Missing or inconsistent rejection reasons",
    )
    by_id[world] = outcome
  splits: dict[str, list] = {"train": [], "validation": []}
  summaries, observation_hashes = [], set()
  eligible = archives["eligible"]
  phases = np.zeros(CONTROLS, dtype=np.uint8)
  phases[288:328], phases[328:] = 1, 2
  for offset, world in enumerate(eligible["world_ids"].tolist()):
    outcome = by_id[world]
    for key, expected in (
      ("strict_physical_accepted", True),
      ("retained_success", True),
      ("guard_pass", True),
      ("failed", False),
      ("finished", True),
      ("ready_ever", True),
      ("false_ready_ever", False),
      ("joint_limit_ever", False),
      ("finite", True),
      ("history_continuity", True),
      ("initial_feedback_matches", True),
    ):
      _require(outcome.get(key) is expected, "Ineligible whole trajectory: " + key)
    _count(outcome.get("active_transitions"), CONTROLS, "active transition count")
    seconds, saturation = (
      outcome.get("observed_seconds"),
      outcome.get("torque_saturation_fraction"),
    )
    _require(
      type(seconds) in (int, float) and abs(seconds - 15) < 1e-8,
      "Incomplete episode duration",
    )
    _require(
      type(saturation) in (int, float) and 0 <= saturation <= 0.05,
      "Saturation criterion failed",
    )
    obs, actions, targets = (
      eligible[key][:, offset] for key in ("obs", "actions", "issued_targets")
    )
    _require(
      bool(
        np.isfinite(obs).all()
        and np.isfinite(actions).all()
        and np.isfinite(targets).all()
      ),
      "Nonfinite eligible arrays",
    )
    for key, value in eligible.items():
      if value.dtype.kind == "f" and key != "initial_feedback":
        _require(
          value.shape[:2] == (CONTROLS, len(eligible["world_ids"]))
          and bool(np.isfinite(value[:, offset]).all()),
          "Nonfinite or malformed eligible diagnostic " + key,
        )
    initial = eligible["initial_feedback"][offset]
    _require(
      initial.tobytes() == np.zeros(12, np.float32).tobytes(),
      "Initial feedback is not HOME",
    )
    _require(
      bool(eligible["active"][:, offset].all()),
      "Cannot filter incomplete first episode",
    )
    _require(
      np.array_equal(eligible["phase"][:, offset], phases),
      "Changed command-source phases",
    )
    _require(
      bool(np.all((targets >= lower) & (targets <= upper))),
      "Issued targets exceed physical bounds",
    )
    # CUDA may lower division to reciprocal multiplication. Preserve native label
    # bytes and exact feedback continuity; bound only this CPU arithmetic check.
    expected_actions = (targets - home) / np.float32(ACTION_SCALE)
    tolerance = 2.0 * np.spacing(np.abs(expected_actions)).astype(np.float64)
    affine_ok = np.abs(actions.astype(np.float64) - expected_actions) <= tolerance
    affine_ok &= (expected_actions != 0) | (actions == 0)
    _require(
      bool(affine_ok.all()), "Actual issued-action mapping exceeds two float32 ULP"
    )
    _require(
      obs[0, 231:243].tobytes() == np.zeros(12, np.float32).tobytes(),
      "Initial issued feedback is not HOME",
    )
    _require(
      obs[1:, 231:243].tobytes() == actions[:-1].tobytes(),
      "Previous issued-action feedback discontinuity",
    )
    _require(
      obs[1:, :201].tobytes() == obs[:-1, 67:].tobytes(),
      "Observation history discontinuity",
    )
    q, torques = (eligible[key][:, offset] for key in ("q", "torques"))
    _require(
      bool(np.isfinite(q).all() and np.isfinite(torques).all()),
      "Nonfinite measured safety samples",
    )
    # The unchanged native audit uses the existing 1e-4 rad comparison tolerance.
    crossings = np.any((q < lower - 1e-4) | (q > upper + 1e-4), axis=1)
    _require(
      not bool(crossings.any()), "Measured joint crossing in eligible trajectory"
    )
    saturated = np.max(np.abs(torques), axis=1) / np.float32(3.0) >= np.float32(0.95)
    _require(
      abs(float(np.mean(saturated)) - saturation) < 1e-12,
      "Measured saturation disagrees with outcome",
    )
    _require(
      np.array_equal(eligible["samples"][:, offset], np.arange(1, 751)),
      "Native sample counter mismatch",
    )
    _require(
      np.array_equal(eligible["saturated_samples"][:, offset], np.cumsum(saturated)),
      "Native saturation counter mismatch",
    )
    _require(
      np.allclose(
        eligible["elapsed"][:, offset], np.arange(1, 751) * DT, rtol=0, atol=1e-8
      ),
      "Native elapsed clock mismatch",
    )
    for key in ("failed", "false_ready_ever", "joint_limit_ever"):
      _require(
        not bool(eligible[key][:, offset].any()), "Native unsafe diagnostic " + key
      )
    _require(
      not bool(eligible["finished"][:-1, offset].any())
      and bool(eligible["finished"][-1, offset]),
      "Native episode finished early",
    )
    _require(bool(eligible["ready_ever"][-1, offset]), "Native guard never ready")
    _require(
      bool(
        eligible["stable"][-1, offset]
        and eligible["deck_support"][-1, offset].all()
        and eligible["right_support"][-1, offset].all()
      ),
      "Final native supports/stability missing",
    )
    stable = eligible["stable"][:, offset]
    dwell, running = np.zeros(CONTROLS, np.float64), 0.0
    for index, valid_stable in enumerate(stable):
      running = running + DT if valid_stable else 0.0
      dwell[index] = running
    _require(
      np.allclose(eligible["stable_dwell"][:, offset], dwell, rtol=0, atol=1e-8),
      "Native stable dwell mismatch",
    )
    goal_indices = np.flatnonzero(dwell + 1e-9 >= 1.5)
    _require(bool(len(goal_indices)), "No original 1.5 second physical dwell")
    first_goal = int(goal_indices[0])
    completed = np.arange(CONTROLS) >= first_goal
    _require(
      np.array_equal(eligible["goal_completed"][:, offset], completed),
      "Native goal completion latch mismatch",
    )
    expected_completion = np.where(
      completed, eligible["elapsed"][first_goal, offset], -1.0
    )
    _require(
      np.allclose(
        eligible["completion_time_s"][:, offset], expected_completion, rtol=0, atol=1e-8
      ),
      "Native completion time mismatch",
    )
    _require(
      bool(stable[first_goal:].all()), "Lost physical stability after first completion"
    )
    obs_sha = hashlib.sha256(obs.tobytes()).hexdigest()
    _require(
      obs_sha not in observation_hashes, "Repeated observations across trajectories"
    )
    observation_hashes.add(obs_sha)
    split = assigned[str(world)]
    summary = dict(
      outcome,
      cohort_id=cohort["id"],
      seed=cohort["seed"],
      nominal=cohort["nominal"],
      observations_sha256=obs_sha,
      prefix_controls=328,
      controls=750,
    )
    summaries.append(summary)
    if split != "positive_control":
      split = "validation" if split == "heldout" else "train"
      splits[split].append((obs, actions, (phases == 2).astype(np.uint8)))
  _require(
    bool(splits["train"]),
    "No eligible training trajectories; positive controls are not BC data",
  )
  scope = "held_out_trajectories" if splits["validation"] else "none_feasibility_only"

  def combined(split, slot, width):
    parts = [entry[slot] for entry in splits[split]]
    dtype = np.uint8 if slot == 2 else np.float32
    shape = (0,) if slot == 2 else (0, width)
    value = (
      np.concatenate(parts).astype(dtype, copy=False)
      if parts
      else np.empty(shape, dtype=dtype)
    )
    value.setflags(write=False)
    return value

  metadata = {
    "dataset_sha256": _canonical_sha(manifest),
    "producer_eligible_archive_sha256": archive_hashes["eligible"],
    "archive_sha256": archive_hashes,
    "validation_scope": scope,
    "source_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
    "source_policy_sha256": SOURCE_POLICY_SHA256,
    "source_actor_updates_completed": 500,
    "source_policy_stage": "one_foot_fixed",
    "home_joint_positions": list(HOME),
    "joint_lower_limits": lower.tolist(),
    "joint_upper_limits": upper.tolist(),
    "source_manifest_sha256": manifest["source_manifest_sha256"],
    "source_revision": manifest["source_revision"],
    "training_stage": "floor_fixed",
    "source_ids": {"scripted_prefix": 0, "learned_suffix": 1},
    "sample_selection": "complete eligible first episodes; rejected archives preserved; no row filtering",
    "rejected_outcomes": [by_id[i] for i in specifications["rejected"]["world_ids"]],
    "positive_control_ids": [
      s["trajectory_id"] for s in summaries if s["split"] == "positive_control"
    ],
    "offline_loss_is_closed_loop_success": False,
  }
  return BoardMountBcDataset(
    combined("train", 0, INPUT_SIZE),
    combined("train", 1, ACTION_SIZE),
    combined("validation", 0, INPUT_SIZE),
    combined("validation", 1, ACTION_SIZE),
    combined("train", 2, 0),
    combined("validation", 2, 0),
    manifest_sha,
    tuple(summaries),
    metadata,
  )
