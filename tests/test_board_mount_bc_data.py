"""Pure synthetic artifact checks: no simulator, Torch, model, or real data."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

MODULE = Path(__file__).resolve().parents[1] / "skateboard/tools/board_mount_bc_data.py"
SPEC = importlib.util.spec_from_file_location("board_mount_bc_data_test_module", MODULE)
assert SPEC is not None and SPEC.loader is not None
bc = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = bc
SPEC.loader.exec_module(bc)


def sha(data):
  return hashlib.sha256(data).hexdigest()


def encoded(value):
  return json.dumps(value, sort_keys=True, allow_nan=False).encode()


def fixture_trajectory(root, name="first", seed=10, split="train"):
  directory = root / name
  directory.mkdir()
  home = np.asarray(bc.HOME, dtype=np.float32)
  targets = np.tile(home, (750, 1))
  targets[:, 0] += np.arange(750, dtype=np.float32) * np.float32(0.00001)
  actions = (targets - home) / np.float32(0.75)
  frame = np.zeros(67, dtype=np.float32)
  frame[0] = seed / 1000
  history = np.tile(frame, (4, 1))
  observations = np.empty((750, 268), dtype=np.float32)
  transitions = []
  for index in range(750):
    if index:
      frame = frame.copy()
      frame[1] = index / 1000
      frame[30:42] = actions[index - 1]
      history = np.concatenate((history[1:], frame[None]))
    observations[index] = history.reshape(-1)
    transitions.append(
      {
        "transition_index": index,
        "time_before_s": index * 0.02,
        "time_after_s": (index + 1) * 0.02,
        "control_source": "scripted_prefix" if index < 328 else "learned_suffix",
        "actor_input_sha256": sha(observations[index].tobytes()),
        "issued_joint_target": [targets[index].tolist()],
        "issued_home_relative_action": [actions[index].tolist()],
        "requested_action": [actions[index].tolist()],
        "torque_saturated": False,
        "shell_collision": [index == 100],
      }
    )
  metrics = dict(
    physical_verdict="PASS",
    guard_verdict="PASS",
    num_trials=1,
    strict_physical_accepted_trials=1,
    strict_physical_accepted_per_trial=[True],
    completed_trials=1,
    retained_successes=1,
    failed_trials=0,
    unfinished_trials=0,
    joint_limit_trials=0,
    contact_loss_after_goal_trials=0,
    stability_loss_after_goal_trials=0,
    deck_contact_at_end=[[True, True]],
    ground_contact_at_end=[[True, True]],
    observed_seconds=[15.0],
    torque_saturated_fraction_per_trial=[0.0],
  )
  audit = dict(
    stage="board-floor-fixed",
    seed=seed,
    timeout_s=15.0,
    goal_dwell_s=1.5,
    entry_protocol=dict(
      nominal=True,
      home_hold_seconds=0,
      board_aware_mount=dict(
        evaluated_stage="floor_fixed",
        full_floor_start=True,
        board_root_fixed=True,
        root_constraint_verified_in_runtime=True,
        easier_start_fraction=0,
        actor_observation_noise_enabled=True,
      ),
    ),
    metrics=metrics,
  )
  capture = dict(
    capture_complete=True,
    error=None,
    stop_reason=None,
    cleanup_errors=[],
    frames=751,
    policy_calls=750,
    policy_calls_completed=750,
    controls=750,
    physics_steps=3750,
    extra_observation_calls=0,
    extra_forward_calls=0,
    extra_sensing_calls=0,
  )
  bridge = dict(
    error=None,
    label_error=None,
    diagnostic_stop_reason=None,
    policy_metadata_changed=False,
    learned_full_floor_policy=False,
    policy_source_stage="one_foot_fixed",
    audit_exit_code=0,
    recorded_controls=750,
    prefix_controls_requested=328,
    suffix_nn_call_attempts=422,
    suffix_nn_calls_completed=422,
    switch_resets=0,
    additional_observation_calls=0,
    additional_forward_calls=0,
    additional_sensing_calls=0,
    optimizer_updates=0,
  )
  source = {"sha256": {"synthetic_fixture_only.py": "a" * 64}}
  registration = dict(
    stage="board-floor-fixed",
    seed=seed,
    nominal=True,
    home_hold_seconds=0,
    easier_start_fraction=0,
    prefix_controls=328,
    maximum_suffix_calls=422,
    actor_updates_completed=500,
    policy_source_stage="one_foot_fixed",
    native_checkpoint="original500.pt",
    policy="original500.json",
    trajectory="script.json",
    source_manifest="sources.json",
    input_hashes={
      "original500.pt": bc.SOURCE_CHECKPOINT_SHA256,
      "original500.json": bc.SOURCE_POLICY_SHA256,
      "script.json": bc.PREFIX_SHA256,
      "sources.json": sha(encoded(source)),
    },
  )
  blobs = dict(
    observations=observations.astype("<f4").tobytes(),
    actions=actions.astype("<f4").tobytes(),
    transitions=b"\n".join(encoded(t) for t in transitions) + b"\n",
    audit=encoded(audit),
    capture=encoded(capture),
    bridge_capture=encoded(bridge),
    registration=encoded(registration),
    source_manifest=encoded(source),
  )
  artifacts = {}
  for key, blob in blobs.items():
    path = directory / key
    path.write_bytes(blob)
    artifacts[key] = {"path": path.relative_to(root).as_posix(), "sha256": sha(blob)}
  return dict(
    id=name,
    split=split,
    seed=seed,
    nominal=True,
    prefix_controls=328,
    artifacts=artifacts,
  )


def fixture_manifest(root, rows=None):
  rows = rows or [fixture_trajectory(root)]
  manifest = dict(
    schema_version=1,
    dataset_kind="board_mount_actual_issued_v1",
    contract_version=4,
    observation_shape=[4, 67],
    action_scale=0.75,
    home_joint_positions=list(bc.HOME),
    joint_lower_limits=list(bc.LOWER),
    joint_upper_limits=list(bc.UPPER),
    source_checkpoint=dict(
      sha256=bc.SOURCE_CHECKPOINT_SHA256, ppo_updates=500, policy_stage="one_foot_fixed"
    ),
    source_policy_sha256=bc.SOURCE_POLICY_SHA256,
    scripted_prefix_sha256=bc.PREFIX_SHA256,
    validation_scope="held_out_trajectories"
    if any(r["split"] == "validation" for r in rows)
    else "none_feasibility_only",
    trajectories=rows,
  )
  path = root / "dataset.json"
  path.write_bytes(encoded(manifest))
  return path, manifest


def rewrite_artifact(root, manifest, key, value, index=0):
  artifact = manifest["trajectories"][index]["artifacts"][key]
  blob = value if isinstance(value, bytes) else encoded(value)
  (root / artifact["path"]).write_bytes(blob)
  artifact["sha256"] = sha(blob)
  (root / "dataset.json").write_bytes(encoded(manifest))


def test_training_only_keeps_entire_episode_and_transient_contact(tmp_path):
  path, _ = fixture_manifest(tmp_path)
  data = bc.load_bc_dataset(path, expected_manifest_sha256=sha(path.read_bytes()))
  assert data.train_observations.shape == (750, 268)
  assert data.train_actions.shape == (750, 12)
  assert data.validation_observations.shape == (0, 268)
  assert data.train_sources.dtype == np.uint8
  assert (data.train_sources[:328] == 0).all()
  assert (data.train_sources[328:] == 1).all()
  assert not data.train_observations.flags.writeable
  assert not data.train_actions.flags.writeable
  assert data.metadata["source_actor_updates_completed"] == 500
  assert data.metadata["validation_scope"] == "none_feasibility_only"
  assert not data.metadata["offline_loss_is_closed_loop_success"]
  assert len(data.metadata["dataset_sha256"]) == 64


def test_whole_trajectory_validation(tmp_path):
  rows = [
    fixture_trajectory(tmp_path),
    fixture_trajectory(tmp_path, "second", 20, "validation"),
  ]
  path, _ = fixture_manifest(tmp_path, rows)
  data = bc.load_bc_dataset(path)
  assert data.validation_observations.shape == (750, 268)
  assert data.metadata["validation_scope"] == "held_out_trajectories"


@pytest.mark.parametrize(
  "change,match",
  [
    (lambda m: m.update(observation_shape=[20, 48]), "67 x 4"),
    (lambda m: m["source_checkpoint"].update(ppo_updates=1000), "PPO count"),
    (lambda m: m["trajectories"][0].update(seed=1001), "protected"),
    (lambda m: m.update(validation_scope="held_out_trajectories"), "Validation scope"),
    (lambda m: m["trajectories"][0].update(split="validation"), "Training split"),
    (
      lambda m: m["trajectories"].append(m["trajectories"][0]),
      "Duplicate trajectory ID",
    ),
  ],
)
def test_reject_invalid_manifest(tmp_path, change, match):
  path, manifest = fixture_manifest(tmp_path)
  change(manifest)
  path.write_bytes(encoded(manifest))
  with pytest.raises(ValueError, match=match):
    bc.load_bc_dataset(path)


def test_hash_and_traversal_checks(tmp_path):
  path, manifest = fixture_manifest(tmp_path)
  with pytest.raises(ValueError, match="Manifest hash"):
    bc.load_bc_dataset(path, expected_manifest_sha256="0" * 64)
  artifact = manifest["trajectories"][0]["artifacts"]["actions"]
  artifact["sha256"] = "0" * 64
  path.write_bytes(encoded(manifest))
  with pytest.raises(ValueError, match="hash mismatch"):
    bc.load_bc_dataset(path)
  artifact["path"] = "../escape"
  path.write_bytes(encoded(manifest))
  with pytest.raises(ValueError, match="traversal"):
    bc.load_bc_dataset(path)


@pytest.mark.parametrize(
  "failure", ["nonfinite", "legacy", "feedback", "history", "issued_mapping"]
)
def test_reject_bad_arrays_even_after_rehash(tmp_path, failure):
  path, manifest = fixture_manifest(tmp_path)
  artifacts = manifest["trajectories"][0]["artifacts"]
  observations = (
    np.frombuffer((tmp_path / artifacts["observations"]["path"]).read_bytes(), "<f4")
    .copy()
    .reshape(750, 268)
  )
  if failure == "legacy":
    rewrite_artifact(tmp_path, manifest, "observations", bytes(750 * 960 * 4))
  elif failure == "issued_mapping":
    actions = np.frombuffer(
      (tmp_path / artifacts["actions"]["path"]).read_bytes(), "<f4"
    ).copy()
    actions[0] = 1.0
    rewrite_artifact(tmp_path, manifest, "actions", actions.tobytes())
  else:
    observations[3, {"nonfinite": 0, "feedback": 231, "history": 1}[failure]] = (
      np.nan if failure == "nonfinite" else 1.0
    )
    rewrite_artifact(tmp_path, manifest, "observations", observations.tobytes())
    rows = [
      json.loads(row)
      for row in (tmp_path / artifacts["transitions"]["path"]).read_bytes().splitlines()
    ]
    rows[3]["actor_input_sha256"] = sha(observations[3].tobytes())
    rewrite_artifact(
      tmp_path, manifest, "transitions", b"\n".join(encoded(row) for row in rows)
    )
  with pytest.raises(ValueError):
    bc.load_bc_dataset(path)


@pytest.mark.parametrize(
  "key,change,match",
  [
    (
      "audit",
      lambda x: x["metrics"].update(physical_verdict="FAIL"),
      "physically pass",
    ),
    ("audit", lambda x: x["metrics"].update(guard_verdict="FAIL"), "guard-pass"),
    (
      "audit",
      lambda x: x["metrics"].update(torque_saturated_fraction_per_trial=[0.01]),
      "Saturation report",
    ),
    ("capture", lambda x: x.update(controls=749), "capture controls"),
    ("bridge_capture", lambda x: x.update(switch_resets=1), "switch_resets"),
    (
      "registration",
      lambda x: x.update(actor_updates_completed=1000),
      "Registration protocol",
    ),
  ],
)
def test_reject_failed_or_changed_reports(tmp_path, key, change, match):
  path, manifest = fixture_manifest(tmp_path)
  artifact = manifest["trajectories"][0]["artifacts"][key]
  value = json.loads((tmp_path / artifact["path"]).read_bytes())
  change(value)
  rewrite_artifact(tmp_path, manifest, key, value)
  with pytest.raises(ValueError, match=match):
    bc.load_bc_dataset(path)


def test_reject_wrong_clock_phase(tmp_path):
  path, manifest = fixture_manifest(tmp_path)
  artifact = manifest["trajectories"][0]["artifacts"]["transitions"]
  rows = [
    json.loads(row) for row in (tmp_path / artifact["path"]).read_bytes().splitlines()
  ]
  rows[300]["control_source"] = "learned_suffix"
  rewrite_artifact(
    tmp_path, manifest, "transitions", b"\n".join(encoded(row) for row in rows)
  )
  with pytest.raises(ValueError, match="command-source phase"):
    bc.load_bc_dataset(path)


def write_archive(root, manifest, name, arrays):
  buffer = io.BytesIO()
  np.savez(buffer, **arrays)
  blob = buffer.getvalue()
  spec = manifest["archives"][name]
  (root / spec["path"]).write_bytes(blob)
  spec["sha256"] = sha(blob)
  if name == "eligible":
    manifest["dataset_sha256"] = sha(blob)
  (root / "cohort.json").write_bytes(encoded(manifest))


def frozen_cohort_maps():
  """Independent synthetic registrations for the two explicitly selected profiles."""
  legacy = {
    "nominal_seed10": dict(
      id="nominal_seed10",
      seed=10,
      nominal=True,
      num_worlds=1,
      split_by_world_id={"0": "positive_control"},
    ),
    "randomized_seed20": dict(
      id="randomized_seed20",
      seed=20,
      nominal=False,
      num_worlds=32,
      split_by_world_id={str(i): "train" if i < 24 else "heldout" for i in range(32)},
    ),
  }
  expanded = deepcopy(legacy)
  expanded["randomized_seed21"] = dict(
    id="randomized_seed21",
    seed=21,
    nominal=False,
    num_worlds=256,
    split_by_world_id={str(i): "train" if i < 192 else "heldout" for i in range(256)},
  )
  return legacy, expanded


def cohort_fixture(root, *, nominal=False, expanded=False):
  profile = "nominal_seed10" if nominal else "randomized_seed20"
  declared = frozen_cohort_maps()[int(expanded)]
  cohort = declared[profile]
  n = cohort["num_worlds"]
  selected_ids = [0] if nominal else [0, 24]
  observations, actions, targets = [], [], []
  for world in range(3):
    row = fixture_trajectory(root, "world" + str(world), seed=world + 20)
    observations.append(
      np.frombuffer(
        (root / row["artifacts"]["observations"]["path"]).read_bytes(), "<f4"
      ).reshape(750, 268)
    )
    actions.append(
      np.frombuffer(
        (root / row["artifacts"]["actions"]["path"]).read_bytes(), "<f4"
      ).reshape(750, 12)
    )
    rows = [
      json.loads(line)
      for line in (root / row["artifacts"]["transitions"]["path"])
      .read_bytes()
      .splitlines()
    ]
    targets.append(
      np.asarray([t["issued_joint_target"][0] for t in rows], dtype=np.float32)
    )
  select = [0 if i == 0 else 1 if i == 24 else 2 for i in range(n)]
  phase = np.zeros((750, n), dtype=np.uint8)
  phase[288:328], phase[328:] = 1, 2
  arrays = dict(
    world_ids=np.arange(n, dtype=np.int64),
    obs=np.stack(observations, axis=1)[:, select],
    actions=np.stack(actions, axis=1)[:, select],
    issued_targets=np.stack(targets, axis=1)[:, select],
    phase=phase,
    active=np.ones((750, n), dtype=bool),
  )
  rejected = [i for i in range(n) if i not in selected_ids]
  arrays["active"][500:, rejected] = False
  arrays["initial_feedback"] = np.zeros((n, 12), dtype=np.float32)
  arrays["q"] = np.tile(np.asarray(bc.HOME, dtype=np.float32), (750, n, 1))
  arrays["torques"] = np.zeros((750, n, 12), dtype=np.float32)
  for key in ("stable", "ready_ever"):
    arrays[key] = np.ones((750, n), dtype=bool)
  for key in ("finished", "failed", "false_ready_ever", "joint_limit_ever"):
    arrays[key] = np.zeros((750, n), dtype=bool)
  arrays["finished"][-1] = True
  for key in ("deck_support", "right_support"):
    arrays[key] = np.ones((750, n, 2), dtype=bool)
  arrays["elapsed"] = np.tile((np.arange(1, 751) * 0.02)[:, None], (1, n))
  arrays["samples"] = np.tile(np.arange(1, 751, dtype=np.int64)[:, None], (1, n))
  arrays["saturated_samples"] = np.zeros((750, n), dtype=np.int64)
  arrays["stable_dwell"] = arrays["elapsed"].copy()
  arrays["goal_completed"] = arrays["samples"] >= 75
  arrays["completion_time_s"] = np.where(arrays["goal_completed"], 1.5, -1.0)
  outcomes = [
    dict(
      world_id=i,
      trajectory_id=f"cohort-world-{i}",
      split=cohort["split_by_world_id"][str(i)],
      eligible=i not in rejected,
      rejection_reasons=[] if i not in rejected else ["failed_first_episode"],
      observed_seconds=15.0 if i not in rejected else 10.0,
      active_transitions=750 if i not in rejected else 500,
      strict_physical_accepted=i not in rejected,
      retained_success=i not in rejected,
      failed=i in rejected,
      finished=True,
      ready_ever=i not in rejected,
      false_ready_ever=False,
      joint_limit_ever=False,
      guard_pass=i not in rejected,
      torque_saturation_fraction=0.0,
      finite=True,
      history_continuity=True,
      initial_feedback_matches=True,
    )
    for i in range(n)
  ]
  manifest = dict(
    schema_version=1,
    format="board_mount_demonstrations_v1",
    cohort=deepcopy(cohort),
    clock=dict(
      control_dt=0.02,
      physics_dt=0.004,
      total_controls=750,
      prefix_controls=328,
      maximum_suffix_calls=422,
      phase_definitions={
        "0": "scripted_acquisition_0_287",
        "1": "scripted_bridge_288_327",
        "2": "learned_suffix_328_749",
      },
    ),
    source_checkpoint_sha256=bc.SOURCE_CHECKPOINT_SHA256,
    source_policy_sha256=bc.SOURCE_POLICY_SHA256,
    source_policy_stage="one_foot_fixed",
    source_actor_updates_completed=500,
    source_manifest_sha256="a" * 64,
    source_revision="synthetic-fixture-only",
    trajectory_sha256=bc.PREFIX_SHA256,
    verification_sha256="b" * 64,
    source_bindings={
      key: {"path": key, "sha256": digest}
      for key, digest in (
        ("native_checkpoint", bc.SOURCE_CHECKPOINT_SHA256),
        ("policy", bc.SOURCE_POLICY_SHA256),
        ("trajectory", bc.PREFIX_SHA256),
        ("verification", "b" * 64),
        ("source_manifest", "a" * 64),
      )
    },
    home=list(bc.HOME),
    joint_lower_limits=list(bc.LOWER),
    joint_upper_limits=list(bc.UPPER),
    action_scale=0.75,
    archives={
      "eligible": dict(path="eligible.npz", sha256="0" * 64, world_ids=selected_ids),
      "rejected": dict(path="rejected.npz", sha256="0" * 64, world_ids=rejected),
    },
    outcomes=outcomes,
    capture_complete=True,
    error=None,
    native_partial_reset_events=[],
    bindings_error=None,
    input_and_source_hashes_unchanged=True,
    semantics=dict(
      phase_is_actor_input=False,
      only_whole_eligible_first_episodes_enter_BC=True,
      full_learned_freeboard_controller_qualification=False,
      extra_observations=0,
      extra_rng_calls=0,
      extra_resets=0,
      native_label_and_history_bytes_preserved=True,
      independent_cpu_feedback_recompute_zero_requires_exact_match=True,
      independent_cpu_feedback_recompute_max_float32_ulps=2,
    ),
    accounting=dict(
      policy_batch_attempts=750,
      policy_batch_completed=750,
      suffix_batch_attempts=422,
      suffix_batch_completed=422,
      suffix_rows_attempted=422 * n,
      suffix_rows_completed=422 * n,
      batch_controls=750,
      batch_physics_steps=3750,
      world_controls=750 * n,
      world_physics_steps=3750 * n,
      prefix_batch_commands_completed=328,
      native_physics_counter_delta=3750,
      step_attempts=750,
      interrupted_substep_completion_unknown=False,
      active_first_episode_controls=int(arrays["active"].sum()),
      active_first_episode_physics_steps=int(arrays["active"].sum()) * 5,
      suffix_active_first_episode_rows_attempted=int(arrays["active"][328:].sum()),
      suffix_active_first_episode_rows_completed=int(arrays["active"][328:].sum()),
    ),
  )
  registration = dict(
    source_revision=manifest["source_revision"],
    inputs=manifest["source_bindings"],
    cohorts=declared,
  )
  registration["protocol"] = dict(
    stage="board-floor-fixed",
    prefix_controls=328,
    maximum_suffix_calls=422,
    controls=750,
    physics_steps=3750,
    home_hold_seconds=0,
    easier_start_fraction=0,
    optimizer_updates=0,
    native_audit_loop_unchanged=True,
    instant_shell_stop=False,
    qcross_handling="native_audit_latch_and_whole_trajectory_rejection",
  )
  registration["execution"] = dict(
    authorized=True, state="ROOT_SELECTED", selected_cohort=profile
  )
  blob = encoded(registration)
  (root / "registration.json").write_bytes(blob)
  manifest["registration"] = dict(path="registration.json", sha256=sha(blob))
  audit = dict(num_trials=n)
  for field, audit_key in (
    ("strict_physical_accepted", "strict_physical_accepted_per_trial"),
    ("retained_success", "retained_success_per_trial"),
    ("joint_limit_ever", "joint_limit_ever_per_trial"),
    ("torque_saturation_fraction", "torque_saturated_fraction_per_trial"),
    ("observed_seconds", "observed_seconds"),
  ):
    audit[audit_key] = [outcome[field] for outcome in outcomes]
  blob = encoded(audit)
  (root / "audit.json").write_bytes(blob)
  manifest["audit"] = dict(path="audit.json", sha256=sha(blob))
  subsets = {}
  for name, indices in (("eligible", selected_ids), ("rejected", rejected)):
    subsets[name] = {
      key: value[indices]
      if key in ("world_ids", "initial_feedback")
      else value[:, indices]
      for key, value in arrays.items()
    }
    write_archive(root, manifest, name, subsets[name])
  return root / "cohort.json", manifest, subsets


def test_cohort_whole_trajectory_split_and_failure_preservation(tmp_path):
  path, manifest, _ = cohort_fixture(tmp_path)
  data = bc.load_bc_dataset(path)
  assert data.train_observations.shape == (750, 268)
  assert data.validation_observations.shape == (750, 268)
  assert data.metadata["source_actor_updates_completed"] == 500
  assert data.metadata["rejected_outcomes"][0]["world_id"] == 1
  assert data.metadata["dataset_sha256"] != manifest["dataset_sha256"]
  assert data.metadata["producer_eligible_archive_sha256"] == manifest["dataset_sha256"]
  assert (
    data.metadata["archive_sha256"]["rejected"]
    == manifest["archives"]["rejected"]["sha256"]
  )
  assert not data.train_observations.flags.writeable


@pytest.mark.parametrize(
  "failure", ["nan", "feedback", "history", "label", "phase", "inactive", "duplicated"]
)
def test_cohort_reject_bad_eligible_arrays(tmp_path, failure):
  path, manifest, subsets = cohort_fixture(tmp_path)
  arrays = subsets["eligible"]
  if failure == "nan":
    arrays["obs"][0, 0, 0] = np.nan
  elif failure == "feedback":
    arrays["obs"][50, 0, 231] = 1
  elif failure == "history":
    arrays["obs"][50, 0, 0] = 1
  elif failure == "label":
    arrays["actions"][0, 0, 0] = 1
  elif failure == "phase":
    arrays["phase"][300, 0] = 2
  elif failure == "inactive":
    arrays["active"][749, 0] = False
  else:
    arrays["obs"][:, 1] = arrays["obs"][:, 0]
  write_archive(tmp_path, manifest, "eligible", arrays)
  with pytest.raises(ValueError):
    bc.load_bc_dataset(path)


@pytest.mark.parametrize(
  "change,match",
  [
    (lambda m: m["cohort"].update(seed=1002), "protected"),
    (lambda m: m["outcomes"][0].update(split="heldout"), "reassignment"),
    (lambda m: m["outcomes"][0].update(false_ready_ever=True), "false_ready"),
    (lambda m: m["outcomes"][0].update(joint_limit_ever=True), "joint_limit"),
    (lambda m: m["outcomes"][0].update(torque_saturation_fraction=0.06), "saturation"),
    (lambda m: m["outcomes"][2].update(rejection_reasons=[]), "rejection reasons"),
    (lambda m: m["outcomes"][0].update(active_transitions=749), "transition count"),
    (lambda m: m["archives"]["rejected"].update(world_ids=[0]), "world_ids"),
  ],
)
def test_cohort_reject_changed_registration_or_outcomes(tmp_path, change, match):
  path, manifest, _ = cohort_fixture(tmp_path)
  change(manifest)
  path.write_bytes(encoded(manifest))
  with pytest.raises(ValueError, match=match):
    bc.load_bc_dataset(path)


def test_cohort_nominal_positive_control_not_training(tmp_path):
  path, manifest, _ = cohort_fixture(tmp_path)
  manifest["cohort"]["nominal"] = True
  for key in manifest["cohort"]["split_by_world_id"]:
    manifest["cohort"]["split_by_world_id"][key] = "positive_control"
  for outcome in manifest["outcomes"]:
    outcome["split"] = "positive_control"
  path.write_bytes(encoded(manifest))
  with pytest.raises(ValueError, match="frozen preregistered assignment"):
    bc.load_bc_dataset(path)


def test_cohort_rejects_recovery_after_first_goal(tmp_path):
  path, manifest, subsets = cohort_fixture(tmp_path)
  arrays = subsets["eligible"]
  arrays["stable"][100, 0] = False
  arrays["stable_dwell"][100:, 0] = np.arange(650) * 0.02
  write_archive(tmp_path, manifest, "eligible", arrays)
  with pytest.raises(
    ValueError, match="Lost physical stability after first completion"
  ):
    bc.load_bc_dataset(path)


@pytest.mark.parametrize("ulps", [1, 3])
def test_cohort_arithmetic_tolerance_preserves_native_label_bytes(tmp_path, ulps):
  path, manifest, subsets = cohort_fixture(tmp_path)
  arrays = subsets["eligible"]
  action = arrays["actions"][100, 0, 0]
  for _ in range(ulps):
    action = np.nextafter(action, np.float32(np.inf))
  arrays["actions"][100, 0, 0] = action
  for i in range(101, 750):
    arrays["obs"][i, 0, 231:243] = arrays["actions"][i - 1, 0]
    arrays["obs"][i, 0, :201] = arrays["obs"][i - 1, 0, 67:]
  write_archive(tmp_path, manifest, "eligible", arrays)
  if ulps > 2:
    with pytest.raises(ValueError, match="two float32 ULP"):
      bc.load_bc_dataset(path)
  else:
    data = bc.load_bc_dataset(path)
    assert data.train_actions[100, 0].tobytes() == action.tobytes()


@pytest.mark.parametrize(
  "change,match",
  [
    (
      lambda m: m["accounting"].update(native_physics_counter_delta=3751),
      "native_physics_counter",
    ),
    (
      lambda m: m["accounting"].update(suffix_active_first_episode_rows_completed=0),
      "suffix_active",
    ),
    (lambda m: m.update(input_and_source_hashes_unchanged=False), "bindings changed"),
    (
      lambda m: m.update(
        native_partial_reset_events=[dict(after_control=500, world_ids=[0])]
      ),
      "reset before",
    ),
  ],
)
def test_cohort_rejects_changed_native_provenance(tmp_path, change, match):
  path, manifest, _ = cohort_fixture(tmp_path)
  change(manifest)
  path.write_bytes(encoded(manifest))
  with pytest.raises(ValueError, match=match):
    bc.load_bc_dataset(path)


def test_cohort_rejects_changed_protocol_after_registration_rehash(tmp_path):
  path, manifest, _ = cohort_fixture(tmp_path)
  registration_path = tmp_path / "registration.json"
  registration = json.loads(registration_path.read_bytes())
  registration["protocol"]["easier_start_fraction"] = 0.1
  blob = encoded(registration)
  registration_path.write_bytes(blob)
  manifest["registration"]["sha256"] = sha(blob)
  path.write_bytes(encoded(manifest))
  with pytest.raises(ValueError, match="floor acquisition protocol"):
    bc.load_bc_dataset(path)


@pytest.mark.parametrize(
  "profile,expanded",
  [
    ("randomized_seed20", False),
    ("randomized_seed20", True),
    ("randomized_seed21", True),
    ("nominal_seed10", False),
    ("nominal_seed10", True),
  ],
)
def test_frozen_cohort_accepts_only_selected_profiles_in_registered_map(
  profile, expanded
):
  registered = frozen_cohort_maps()[int(expanded)]
  bc._validate_frozen_cohort(deepcopy(registered[profile]), registered)


def test_new_256_cohort_requires_expanded_registration():
  legacy, expanded = frozen_cohort_maps()
  with pytest.raises(ValueError):
    bc._validate_frozen_cohort(expanded["randomized_seed21"], legacy)


@pytest.mark.parametrize(
  "change",
  [
    lambda c: c.update(seed=22),
    lambda c: c.update(seed=1001),
    lambda c: c.update(num_worlds=255),
    lambda c: c.update(nominal=True),
    lambda c: c.update(id="randomized_seed22"),
    lambda c: c["split_by_world_id"].update({"191": "heldout"}),
    lambda c: c["split_by_world_id"].update({"192": "train"}),
    lambda c: c["split_by_world_id"].pop("255"),
    lambda c: c["split_by_world_id"].update({"256": "heldout"}),
  ],
)
def test_new_cohort_rejects_changed_seed_size_profile_or_split(change):
  registered = frozen_cohort_maps()[1]
  cohort = deepcopy(registered["randomized_seed21"])
  change(cohort)
  with pytest.raises(ValueError):
    bc._validate_frozen_cohort(cohort, registered)


@pytest.mark.parametrize(
  "change",
  [
    lambda m: m.pop("nominal_seed10"),
    lambda m: m.pop("randomized_seed20"),
    lambda m: m.update(arbitrary_profile=deepcopy(m["randomized_seed21"])),
    lambda m: m["randomized_seed20"].update(seed=21),
    lambda m: m["nominal_seed10"]["split_by_world_id"].update({"0": "train"}),
    lambda m: m["randomized_seed21"]["split_by_world_id"].update({"192": "train"}),
  ],
)
def test_frozen_cohort_rejects_unknown_incomplete_or_changed_full_maps(change):
  registered = frozen_cohort_maps()[1]
  cohort = deepcopy(registered["randomized_seed21"])
  change(registered)
  with pytest.raises(ValueError):
    bc._validate_frozen_cohort(cohort, registered)


def test_frozen_cohort_cannot_reassign_split_in_both_cohort_and_registration():
  registered = frozen_cohort_maps()[1]
  registered["randomized_seed21"]["split_by_world_id"]["192"] = "train"
  with pytest.raises(ValueError):
    bc._validate_frozen_cohort(deepcopy(registered["randomized_seed21"]), registered)


def test_old_32_world_dataset_loads_under_expanded_registration(tmp_path):
  path, _, _ = cohort_fixture(tmp_path, expanded=True)
  data = bc.load_bc_dataset(path)
  assert data.train_observations.shape == (750, 268)
  assert data.validation_observations.shape == (750, 268)
  assert {t["cohort_id"] for t in data.trajectories} == {"randomized_seed20"}
  assert {t["world_id"] for t in data.trajectories} == {0, 24}


def test_nominal_control_remains_excluded_under_expanded_registration(tmp_path):
  path, _, _ = cohort_fixture(tmp_path, nominal=True, expanded=True)
  with pytest.raises(ValueError, match="No eligible training"):
    bc.load_bc_dataset(path)
