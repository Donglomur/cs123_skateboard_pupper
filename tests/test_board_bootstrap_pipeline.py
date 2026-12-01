"""Pure bootstrap orchestration checks; no simulator, model, or real child runs.

Native/NPZ files below are intentionally opaque tiny byte fixtures. These tests
exercise admission and orchestration, not dataset semantics or policy quality.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / "skateboard/tools/board_bootstrap_pipeline.py"
CONFIG = ROOT / "skateboard/sherlock/board_bootstrap.study.json"
EXPANDED_CONFIG = ROOT / "skateboard/sherlock/board_bootstrap_expanded.study.json"
BC_DATA = ROOT / "skateboard/tools/board_mount_bc_data.py"
BC_INITIALIZER = ROOT / "skateboard/tools/initialize_board_mount_bc.py"


def _sha(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json(path, value):
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps(value, allow_nan=False))
  return path


def _put(path, value=b"opaque host-only fixture"):
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_bytes(value)
  return path


def _set(record, dotted, value):
  parts = dotted.split(".")
  target = record
  for part in parts[:-1]:
    target = target[part]
  target[parts[-1]] = value


def _producer_canonical_sha(value):
  """Execute only the producer's actual stdlib hashing function, never imports."""
  parsed = ast.parse(BC_DATA.read_text(), filename=str(BC_DATA))
  definition = next(
    node
    for node in parsed.body
    if isinstance(node, ast.FunctionDef) and node.name == "_canonical_sha"
  )
  namespace: dict[str, Any] = {"hashlib": hashlib, "json": json}
  code = compile(ast.Module(body=[definition], type_ignores=[]), str(BC_DATA), "exec")
  exec(code, namespace)
  return namespace["_canonical_sha"](value)


@pytest.fixture
def pipeline():
  spec = importlib.util.spec_from_file_location("pure_bootstrap_pipeline", HELPER)
  assert spec is not None and spec.loader is not None
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


@pytest.fixture
def config():
  return json.loads(CONFIG.read_text())


@pytest.fixture
def setup(tmp_path, monkeypatch, pipeline, config):
  source, run, durable = (tmp_path / name for name in ("source", "run", "durable"))
  for path in (source, run, durable):
    path.mkdir()
  files = {}
  for key, relative in config["assets"].items():
    files[relative] = (key + " fixture").encode()
  template = {
    "schema_version": 1,
    "cohorts": {
      "nominal_seed10": _cohort(True),
      "randomized_seed20": _cohort(False),
    },
    "protocol": {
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
    "inputs": {},
    "execution": {},
  }
  files[config["assets"]["collection_template"]] = json.dumps(template).encode()
  files["skateboard/tools/board_bootstrap_pipeline.py"] = HELPER.read_bytes()
  for relative in (
    "skateboard/tools/initialize_board_mount_bc.py",
    "skateboard/tools/board_mount_bc_data.py",
    "src/mjlab/tasks/pupper_skate/board_aware_provenance.py",
  ):
    files[relative] = b"# Source identity fixture; never imported.\n"
  for relative, content in files.items():
    _put(source / relative, content)
  manifest = {
    "revision": "fixture-revision",
    "sha256": {relative: _sha(source / relative) for relative in files},
  }
  _json(source / "source-manifest.json", manifest)
  native = _put(tmp_path / "original/model_498.pt", b"canonical native fixture")
  policy = _put(tmp_path / "original/policy.json", b"canonical JSON fixture")
  # Production constants are asserted separately; synthetic files cannot claim
  # actual500 model validity and never reach a framework/model loader.
  monkeypatch.setattr(pipeline, "NATIVE_SHA", _sha(native))
  monkeypatch.setattr(pipeline, "POLICY_SHA", _sha(policy))
  monkeypatch.setattr(
    pipeline, "PREFIX_SHA", _sha(source / config["assets"]["trajectory"])
  )
  monkeypatch.setattr(
    pipeline, "PROOF_SHA", _sha(source / config["assets"]["verification"])
  )
  config_path = _json(tmp_path / "selected-config.json", config)
  args = SimpleNamespace(
    config=str(config_path),
    config_sha256=_sha(config_path),
    source=str(source),
    source_archive_sha256="a" * 64,
    checkpoint=str(native),
    checkpoint_sha256=_sha(native),
    policy=str(policy),
    policy_sha256=_sha(policy),
    run_dir=str(run),
    durable_dir=str(durable),
  )
  return SimpleNamespace(
    source=source,
    run=run,
    durable=durable,
    args=args,
    config=config,
    manifest=manifest,
  )


def _cohort(nominal, collection: dict[str, Any] | None = None):
  if collection is None:
    collection = {
      "random_seed": 20,
      "random_worlds": 32,
      "train_world_ids": list(range(24)),
      "heldout_world_ids": list(range(24, 32)),
    }
  return {
    "id": "nominal_seed10"
    if nominal
    else "randomized_seed" + str(collection["random_seed"]),
    "seed": 10 if nominal else collection["random_seed"],
    "nominal": nominal,
    "num_worlds": 1 if nominal else collection["random_worlds"],
    "split_by_world_id": (
      {"0": "positive_control"}
      if nominal
      else {
        str(i): "train" if i in collection["train_world_ids"] else "heldout"
        for i in range(collection["random_worlds"])
      }
    ),
  }


def _collection(folder, pipeline, *, nominal, eligible=None, collection=None):
  cohort = _cohort(nominal, collection)
  if eligible is None:
    eligible = (
      [0]
      if nominal
      else (
        [
          i
          for i in range(cohort["num_worlds"])
          if cohort["split_by_world_id"][str(i)] == "train"
        ][:8]
        + [
          i
          for i in range(cohort["num_worlds"])
          if cohort["split_by_world_id"][str(i)] == "heldout"
        ][:2]
      )
    )
  records = []
  for index in range(cohort["num_worlds"]):
    included = index in eligible
    records.append(
      {
        "world_id": index,
        "trajectory_id": f"{cohort['id']}_world{index:03d}",
        "split": cohort["split_by_world_id"][str(index)],
        "eligible": included,
        "rejection_reasons": [] if included else ["native_guard"],
        "strict_physical_accepted": True,
        "guard_pass": included,
        "finite": True,
        "active_transitions": 750,
        "observed_seconds": 15.0,
      }
    )
  archives = {}
  for name, ids in (
    ("eligible", eligible),
    ("rejected", [i for i in range(cohort["num_worlds"]) if i not in eligible]),
  ):
    path = _put(Path(folder) / (name + ".npz"), (name + repr(ids)).encode())
    archives[name] = {"path": path.name, "sha256": _sha(path), "world_ids": ids}
  record = {
    "cohort": cohort,
    "capture_complete": True,
    "error": None,
    "input_and_source_hashes_unchanged": True,
    "source_checkpoint_sha256": pipeline.NATIVE_SHA,
    "source_policy_sha256": pipeline.POLICY_SHA,
    "backend": {"physics_device_actual": "cuda:0"},
    "outcomes": records,
    "archives": archives,
    "dataset_sha256": archives["eligible"]["sha256"],
    "accounting": {
      "batch_controls": 750,
      "batch_physics_steps": 3750,
      "world_controls": 750 * cohort["num_worlds"],
      "suffix_active_first_episode_rows_completed": 422 * cohort["num_worlds"],
    },
  }
  path = _json(Path(folder) / "manifest.json", record)
  return path, record


def _bc_report(root, pipeline, config):
  native = _put(root / "bc/model_bc.pt", b"actor-only fitted native fixture")
  policy = _put(root / "bc/policy.json", b"actor-only fitted JSON fixture")
  dataset = root / "randomized/eligible.npz"
  rejected = root / "randomized/rejected.npz"
  manifest = root / "randomized/manifest.json"
  if not dataset.exists():
    _put(dataset, b"dataset fixture")
  if not rejected.exists():
    _put(rejected, b"rejected dataset fixture")
  if not manifest.exists():
    _json(
      manifest,
      {
        "fixture": True,
        "dataset_sha256": _sha(dataset),
        "archives": {
          "eligible": {"path": dataset.name, "sha256": _sha(dataset)},
          "rejected": {"path": rejected.name, "sha256": _sha(rejected)},
        },
      },
    )
  dataset_identity = _producer_canonical_sha(json.loads(manifest.read_text()))
  bc = config["bc"]
  configuration = {
    "steps": bc["steps"],
    "batch_size": bc["batch_size_per_group"],
    "learning_rate": bc["learning_rate"],
    "seed": bc["seed"],
    "threads": bc["threads"],
    "device": bc["device"],
    "loss": "equal_prefix_suffix_mean_action_mse",
  }
  state = {
    "schema_version": 2,
    "actor_updates_completed": 500,
    "actor_updates_since_load": 0,
    "bc_optimizer_steps_completed": bc["steps"],
    "bc_optimizer_steps_since_load": bc["steps"],
    "curriculum_stage": "one_foot_fixed",
    "policy_stage": "one_foot_fixed",
    "source_checkpoint_stage": "one_foot_fixed",
    "source_checkpoint_sha256": pipeline.NATIVE_SHA,
    "last_update_method": "behavioral_cloning",
    "status": "behavior_cloned_candidate_unaudited",
    "hardware_qualified": False,
    "scheduler_learning_rate": 0.0001,
    "supervised_initialization": {
      "optimizer_steps": bc["steps"],
      "provenance": {
        "schema_version": 1,
        "method": "actor_mlp_behavioral_cloning",
        "source_checkpoint_sha256": pipeline.NATIVE_SHA,
        "source_policy_stage": "one_foot_fixed",
        "source_actor_updates_completed": 500,
        "dataset_sha256": dataset_identity,
        "dataset_manifest_sha256": _sha(manifest),
        "configuration_sha256": "b" * 64,
        "initializer_source_sha256": "c" * 64,
        "optimizer_policy": "preserve_all_ppo_optimizer_state",
        "optimizer_state_potentially_stale": True,
      },
    },
  }
  report = {
    "status": "behavior_cloned_candidate_unaudited",
    "method": "actor_mlp_behavioral_cloning",
    "ppo_updates_this_run": 0,
    "source_ppo_updates": 500,
    "physics_steps": 0,
    "configuration": configuration,
    "bc_optimizer_steps": bc["steps"],
    "training_sample_presentations": 2 * bc["steps"] * bc["batch_size_per_group"],
    "batch_size_per_group": bc["batch_size_per_group"],
    "source_checkpoint_sha256": pipeline.NATIVE_SHA,
    "source_policy_sha256": pipeline.POLICY_SHA,
    "optimizer_policy": "preserve_all_ppo_optimizer_state",
    "optimizer_state_potentially_stale": True,
    "preserved_native_state_sha256": pipeline.PRESERVED_SHA,
    "export_max_abs_error": 1e-6,
    "checkpoint_sha256": _sha(native),
    "policy_sha256": _sha(policy),
    "dataset_manifest_sha256": _sha(manifest),
    "dataset_sha256": dataset_identity,
    "training_state": state,
    "offline_reconstruction": {"fixture": True},
  }
  return _json(root / "bc/report.json", report), report


def test_selected_config_and_actual500_identities_are_explicit(pipeline, config):
  assert pipeline.validate_config(config) is config
  assert (
    pipeline.NATIVE_SHA
    == "3abd1220d12755bb9755fd1b00e905b1548ed34a40355b3788ababee37e4a174"
  )
  assert (
    pipeline.POLICY_SHA
    == "6e4a87cfe0db24d0beaaeb1da6125bd3ab1762a85b1bd17606c23903d39a37a6"
  )
  assert config["resources"]["wall_seconds"] == 3600
  assert config["collection"]["min_eligible_train"] == 8
  assert config["collection"]["min_eligible_heldout"] == 2
  assert config["bc"]["steps"] == 2000
  assert config["bc"]["batch_size_per_group"] == 512
  assert config["bc"]["learning_rate"] == 1e-4
  assert config["ppo"]["additional_updates"] == 500
  assert config["max_durable_bootstrap_bytes"] == 256 * 1024**2


@pytest.mark.parametrize(
  "field,value",
  [
    ("schema_version", True),
    ("stage", "floor_free"),
    ("resources.wall_seconds", 2700),
    ("collection.min_eligible_train", 0),
    ("collection.min_eligible_heldout", 9),
    ("collection.nominal_wall_seconds", None),
    ("collection.random_wall_seconds", True),
    ("collection.random_seed", 1001),
    ("collection.train_world_ids", list(range(23))),
    ("bc.steps", None),
    ("bc.batch_size_per_group", 0),
    ("bc.learning_rate", float("inf")),
    ("bc.seed", 1001),
    ("bc.seed", 2**32),
    ("bc.threads", 5),
    ("bc.device", "cpu"),
    ("ppo.additional_updates", 499),
    ("audits.criterion", "guard"),
    ("max_durable_bootstrap_bytes", 0),
    ("assets.trajectory", "../outside.npz"),
  ],
)
def test_config_rejects_unselected_missing_or_invalid_values(
  pipeline, config, field, value
):
  _set(config, field, value)
  with pytest.raises((ValueError, TypeError)):
    pipeline.validate_config(config)


def test_config_rejects_missing_and_unknown_fields(pipeline, config):
  del config["bc"]["steps"]
  with pytest.raises(ValueError, match="Missing BC"):
    pipeline.validate_config(config)
  config["bc"]["steps"] = 2000
  config["hidden_teacher_in_ppo"] = True
  with pytest.raises(ValueError, match="Unknown/missing"):
    pipeline.validate_config(config)


def test_check_is_readonly_and_binds_source_inputs(setup, pipeline):
  before: dict[str, object] = {
    str(path): path.read_bytes() for path in setup.source.rglob("*") if path.is_file()
  }
  selected, source, manifest = pipeline.check(setup.args)
  assert (
    selected == setup.config and source == setup.source and manifest == setup.manifest
  )
  assert not list(setup.run.iterdir()) and not list(setup.durable.iterdir())
  assert before == {
    str(path): path.read_bytes() for path in setup.source.rglob("*") if path.is_file()
  }


@pytest.mark.parametrize(
  "kind", ["target_context_json", "native_mutation", "source_mutation", "missing_asset"]
)
def test_check_rejects_wrong_canonical_or_source_identity(setup, pipeline, kind):
  if kind == "target_context_json":
    setup.args.policy_sha256 = "c2a619" + "0" * 58
  elif kind == "native_mutation":
    Path(setup.args.checkpoint).write_bytes(b"different checkpoint")
  elif kind == "source_mutation":
    (setup.source / setup.config["assets"]["collector"]).write_text("changed source")
  else:
    (setup.source / setup.config["assets"]["trajectory"]).unlink()
  with pytest.raises((ValueError, FileNotFoundError)):
    pipeline.check(setup.args)
  assert not list(setup.run.iterdir())


def test_copy_exact_rejects_input_drift_and_never_replaces_existing(tmp_path, pipeline):
  source = _put(tmp_path / "source.pt", b"canonical")
  target = tmp_path / "copied.pt"
  pipeline.copy_exact(source, target, _sha(source))
  assert target.read_bytes() == source.read_bytes()
  with pytest.raises(ValueError, match="existing immutable"):
    pipeline.copy_exact(source, target, _sha(source))
  source.write_bytes(b"changed")
  with pytest.raises(ValueError, match="SHA-256 mismatch"):
    pipeline.copy_exact(source, tmp_path / "second.pt", _sha(target))


@pytest.mark.parametrize("nominal", [True, False])
def test_whole_trajectory_admission_accepts_declared_thresholds(
  tmp_path, pipeline, config, nominal
):
  path, record = _collection(tmp_path, pipeline, nominal=nominal)
  assert pipeline.validate_collection(path, nominal, config) == record


def test_collection_accepts_only_accumulation_tolerance_at_fifteen_seconds(
  tmp_path, pipeline, config
):
  path, record = _collection(tmp_path, pipeline, nominal=True)
  record["outcomes"][0]["observed_seconds"] = 15.0 - 2e-13
  _json(path, record)
  pipeline.validate_collection(path, True, config)
  record["outcomes"][0]["observed_seconds"] = 14.999
  _json(path, record)
  with pytest.raises(ValueError, match="Partial/failed"):
    pipeline.validate_collection(path, True, config)


@pytest.mark.parametrize(
  "kind",
  [
    "physical_fail",
    "guard_fail",
    "partial_frames",
    "split_changed",
    "incomplete",
    "source_changed",
    "nonfinite_rejected_world",
    "archive_membership",
    "archive_bytes",
    "outside_archive",
    "too_few_train",
    "too_few_heldout",
  ],
)
def test_collection_rejects_invalid_or_insufficient_whole_trajectories(
  tmp_path, pipeline, config, kind
):
  eligible = list(range(8)) + [24, 25]
  if kind == "too_few_train":
    eligible.remove(7)
  elif kind == "too_few_heldout":
    eligible.remove(25)
  path, record = _collection(tmp_path, pipeline, nominal=False, eligible=eligible)
  if kind == "physical_fail":
    record["outcomes"][0]["strict_physical_accepted"] = False
  elif kind == "guard_fail":
    record["outcomes"][0]["guard_pass"] = False
  elif kind == "partial_frames":
    record["outcomes"][0]["active_transitions"] = 749
  elif kind == "split_changed":
    record["outcomes"][0]["split"] = "heldout"
  elif kind == "incomplete":
    record["capture_complete"] = False
  elif kind == "source_changed":
    record["input_and_source_hashes_unchanged"] = False
  elif kind == "nonfinite_rejected_world":
    record["outcomes"][31]["finite"] = False
  elif kind == "archive_membership":
    record["archives"]["eligible"]["world_ids"].append(8)
  elif kind == "archive_bytes":
    (tmp_path / "eligible.npz").write_bytes(b"changed after manifest")
  elif kind == "outside_archive":
    record["archives"]["eligible"]["path"] = "../eligible.npz"
  _json(path, record)
  with pytest.raises(ValueError):
    pipeline.validate_collection(path, False, config)


def test_bc_report_accepts_actor_only_preserved_native_state(
  tmp_path, pipeline, config
):
  _, report = _bc_report(tmp_path, pipeline, config)
  assert pipeline.validate_bc(tmp_path, config) == report


@pytest.mark.parametrize(
  "field,value",
  [
    ("status", "failed"),
    ("ppo_updates_this_run", 1),
    ("preserved_native_state_sha256", "0" * 64),
    ("export_max_abs_error", 0.001),
    ("training_sample_presentations", 2000 * 512),
    ("configuration.learning_rate", 0.001),
    ("configuration.seed", 10),
    ("training_state.actor_updates_completed", 2500),
    ("training_state.policy_stage", "floor_fixed"),
  ],
)
def test_bc_admission_rejects_state_budget_or_export_mismatch(
  tmp_path, pipeline, config, field, value
):
  path, report = _bc_report(tmp_path, pipeline, config)
  _set(report, field, value)
  _json(path, report)
  with pytest.raises(ValueError):
    pipeline.validate_bc(tmp_path, config)


def test_bc_admission_rejects_changed_checkpoint_bytes(tmp_path, pipeline, config):
  _bc_report(tmp_path, pipeline, config)
  (tmp_path / "bc/model_bc.pt").write_bytes(b"changed")
  with pytest.raises(ValueError, match="SHA-256 mismatch"):
    pipeline.validate_bc(tmp_path, config)


def _states(config):
  before: dict[str, object] = {
    "actor_updates_completed": 500,
    "policy_stage": "one_foot_fixed",
    "last_update_method": "behavioral_cloning",
    "bc_optimizer_steps_completed": config["bc"]["steps"],
    "supervised_initialization": {"immutable": "BC ancestry"},
  }
  after = before.copy()
  after.update(
    {
      "actor_updates_completed": 1000,
      "actor_updates_since_load": 500,
      "source_checkpoint_sha256": "b" * 64,
      "policy_stage": "floor_fixed",
      "curriculum_stage": "floor_fixed",
      "last_update_method": "ppo",
      "bc_optimizer_steps_since_load": 0,
    }
  )
  return before, after


def test_ppo_counts_are_actual_additional_updates_with_separate_bc_ancestry(
  pipeline, config
):
  before, after = _states(config)
  pipeline.verify_ppo_states(before, after, config, "b" * 64)
  assert before["actor_updates_completed"] == 500


@pytest.mark.parametrize(
  "field,value",
  [
    ("actor_updates_completed", 997),
    ("actor_updates_since_load", 499),
    ("source_checkpoint_sha256", "c" * 64),
    ("policy_stage", "floor_free"),
    ("bc_optimizer_steps_completed", 2500),
    ("bc_optimizer_steps_since_load", 1),
    ("supervised_initialization", {"changed": True}),
  ],
)
def test_ppo_verification_rejects_filename_counts_or_lineage_changes(
  pipeline, config, field, value
):
  before, after = _states(config)
  after[field] = value
  with pytest.raises(ValueError):
    pipeline.verify_ppo_states(before, after, config, "b" * 64)


def test_bulk_archival_preserves_exact_files_and_separate_budget(tmp_path, pipeline):
  run, durable = tmp_path / "run", tmp_path / "durable"
  durable.mkdir()
  _put(run / "bootstrap/randomized/eligible.npz", b"whole trajectories")
  _put(run / "bootstrap/canonical/model_498.pt", b"unchanged native")
  _put(run / "bootstrap/incomplete.npz.tmp", b"unfinished writer")
  _put(run / "bootstrap-logs/randomized.log", b"scratch log")
  record = pipeline.archive_bulk(run, durable, 256 * 1024**2)
  assert set(record["sha256"]) == {
    "bootstrap/randomized/eligible.npz",
    "bootstrap/canonical/model_498.pt",
  }
  assert record["limit_bytes"] == 256 * 1024**2
  for relative, digest in record["sha256"].items():
    assert _sha(durable / relative) == digest
  assert not (durable / "bootstrap-logs").exists()
  assert not (durable / "bootstrap/incomplete.npz.tmp").exists()
  with pytest.raises(ValueError, match="budget exceeded"):
    pipeline.archive_bulk(run, durable, record["total_bytes"] - 1)


def test_bulk_archival_charges_free_space_only_for_new_files(
  tmp_path, pipeline, monkeypatch
):
  run, durable = tmp_path / "run", tmp_path / "durable"
  durable.mkdir()
  _put(run / "bootstrap/first.npz", b"x" * 100)
  pipeline.archive_bulk(run, durable, 1000)
  _put(run / "bootstrap/second.npz", b"y" * 10)
  monkeypatch.setattr(
    pipeline.shutil, "disk_usage", lambda _: SimpleNamespace(free=16 * 1024**2 + 50)
  )
  result = pipeline.archive_bulk(run, durable, 1000)
  assert result["total_bytes"] == 110
  assert (durable / "bootstrap/second.npz").read_bytes() == b"y" * 10


@pytest.mark.parametrize(
  "kind", ["source_symlink", "durable_mutation", "forbidden_extension"]
)
def test_bulk_archival_rejects_untrusted_or_mutated_artifacts(tmp_path, pipeline, kind):
  run, durable = tmp_path / "run", tmp_path / "durable"
  durable.mkdir()
  original = _put(run / "bootstrap/result.npz", b"original")
  if kind == "source_symlink":
    original.unlink()
    original.symlink_to(_put(tmp_path / "outside.npz"))
  elif kind == "durable_mutation":
    pipeline.archive_bulk(run, durable, 1000)
    (durable / "bootstrap/result.npz").write_bytes(b"tampered")
  else:
    _put(run / "bootstrap/unknown.bin")
  with pytest.raises(ValueError):
    pipeline.archive_bulk(run, durable, 1000)


def _supervisor_stub(monkeypatch, pipeline, case):
  state = SimpleNamespace(
    now=0.0, calls=[], waits=[], cleanup=[], signals=[], handlers={}, alive=True
  )

  def register(signum, handler):
    old = state.handlers.get(signum, signal.SIG_DFL)
    state.handlers[signum] = handler
    state.signals.append((signum, handler))
    return old

  class Process:
    pid = 987654
    returncode = None

    def wait(self, timeout):
      state.waits.append(timeout)
      state.now += 2.0
      if case == "timeout":
        raise subprocess.TimeoutExpired("fake-child", timeout)
      if case == "signal":
        state.handlers[signal.SIGTERM](signal.SIGTERM, None)
      self.returncode = 3 if case == "nonzero" else 0
      state.alive = case in ("descendants", "cleanup_failure")
      return self.returncode

    def poll(self):
      return self.returncode

  def popen(command, **kwargs):
    assert "capture_output" not in kwargs and "text" not in kwargs
    assert kwargs["start_new_session"] is True
    assert kwargs["stderr"] == subprocess.STDOUT
    state.calls.append(command)
    kwargs["stdout"].write("head " + "x" * 100 + " tail\n")
    state.now += 31.0 if case == "slow_start" else 1.0
    if case == "launch_error":
      raise OSError("cannot launch fixture")
    return Process()

  def cleanup(process, deadline):
    assert state.handlers[signal.SIGTERM] == signal.SIG_IGN
    assert state.handlers[signal.SIGINT] == signal.SIG_IGN
    state.cleanup.append((process.pid, deadline))
    state.now += 1.0
    if case == "cleanup_failure":
      raise RuntimeError("owned fixture group did not terminate")
    state.alive = False
    process.returncode = -9

  monkeypatch.setattr(pipeline.subprocess, "Popen", popen)
  monkeypatch.setattr(pipeline.signal, "signal", register)
  monkeypatch.setattr(pipeline.time, "monotonic", lambda: state.now)
  monkeypatch.setattr(pipeline, "_group_exists", lambda _: state.alive)
  monkeypatch.setattr(pipeline, "_stop_group", cleanup)
  monkeypatch.setattr(
    pipeline.resource,
    "getrusage",
    lambda _: SimpleNamespace(ru_utime=state.now / 2, ru_stime=0),
  )
  return state


@pytest.mark.parametrize(
  "case",
  [
    "success",
    "nonzero",
    "timeout",
    "signal",
    "descendants",
    "cleanup_failure",
    "launch_error",
    "slow_start",
  ],
)
def test_supervisor_records_one_bounded_child_and_restores_signals(
  tmp_path, pipeline, monkeypatch, case
):
  state = _supervisor_stub(monkeypatch, pipeline, case)
  if case == "success":
    result = pipeline.run_child(["fake-child"], 30, "nominal", tmp_path, log_bytes=32)
    assert result["complete"] is True
  else:
    with pytest.raises((ValueError, RuntimeError, OSError, subprocess.TimeoutExpired)):
      pipeline.run_child(["fake-child"], 30, "nominal", tmp_path, log_bytes=32)
  assert state.calls == [["fake-child"]]
  record = json.loads((tmp_path / "bootstrap/supervision/nominal.json").read_text())
  assert record["complete"] is (case == "success")
  assert record["owned_process_group_stopped"] is (
    case not in ("cleanup_failure", "launch_error")
  )
  assert record["attempts"] == 1 and record["automatic_retry"] is False
  assert record["full_child_wall_seconds"] == state.now
  for signum in (signal.SIGTERM, signal.SIGINT):
    assert state.handlers[signum] == signal.SIG_DFL
  if case in ("timeout", "signal", "descendants", "cleanup_failure"):
    assert len(state.cleanup) == 1
  if case == "cleanup_failure":
    assert "raw log may still change" in record["log_snapshot_skipped"]
    assert not (tmp_path / "bootstrap/logs/nominal.log").exists()
  else:
    snapshot = tmp_path / "bootstrap/logs/nominal.log"
    raw = (tmp_path / "bootstrap-logs/nominal.log").read_bytes()
    assert snapshot.read_bytes() == raw[:16] + raw[-16:]
    assert record["log_snapshot"]["source_sha256"] == hashlib.sha256(raw).hexdigest()
    assert record["log_snapshot"]["snapshot_sha256"] == _sha(snapshot)
    assert record["log_snapshot"]["truncated"] is True


def _fake_phase_outputs(monkeypatch, pipeline, setup, failure):
  events = []
  original_archive = pipeline.archive_bulk

  def archive(run, durable, limit):
    events.append("archive")
    return original_archive(run, durable, limit)

  def child(command, seconds, phase, run, log_bytes):
    assert log_bytes == setup.config["max_phase_log_bytes"]
    events.append(phase)
    root = Path(run) / "bootstrap"
    assert (setup.durable / "bootstrap/canonical/model_498.pt").read_bytes() == Path(
      setup.args.checkpoint
    ).read_bytes()
    if phase in ("nominal", "randomized"):
      if phase == "randomized":
        assert (setup.durable / "bootstrap/nominal/manifest.json").is_file()
      flag = command.index("--registration")
      registration = json.loads(Path(command[flag + 1]).read_text())
      assert registration["execution"]["attempts"] == 1
      assert registration["execution"]["automatic_retry"] is False
      assert registration["inputs"]["policy"]["sha256"] == pipeline.POLICY_SHA
      assert seconds == (300 if phase == "nominal" else 600)
      eligible = None
      if failure == phase + "_eligibility":
        eligible = [] if phase == "nominal" else list(range(7)) + [24, 25]
      path, record = _collection(
        root / phase, pipeline, nominal=phase == "nominal", eligible=eligible
      )
      if failure == phase + "_gate":
        record["outcomes"][0]["guard_pass"] = False
        _json(path, record)
      if phase == "randomized":
        assert registration["inputs"]["positive_control_manifest"]["sha256"] == _sha(
          root / "nominal/manifest.json"
        )
    else:
      assert phase == "bc" and seconds == 300
      assert (setup.durable / "bootstrap/randomized/eligible.npz").is_file()
      assert command[1:3] == ["-m", "skateboard.tools.initialize_board_mount_bc"]
      for flag, value in (
        ("--steps", "2000"),
        ("--batch-size", "512"),
        ("--seed", "30"),
      ):
        assert command[command.index(flag) + 1] == value
      _bc_report(root, pipeline, setup.config)
    receipt = {
      "phase": phase,
      "command": command,
      "cap_seconds": seconds,
      "attempts": 1,
      "automatic_retry": False,
      "returncode": 0,
      "status": "completed",
      "pid": 987654,
      "full_child_wall_seconds": 1.0,
      "wall_cap_exceeded": False,
      "complete": True,
      "owned_process_group_stopped": True,
    }
    _json(root / "supervision" / (phase + ".json"), receipt)
    if failure == phase + "_runtime":
      raise RuntimeError("selected child failure: " + phase)
    return receipt

  monkeypatch.setattr(pipeline, "archive_bulk", archive)
  monkeypatch.setattr(pipeline, "run_child", child)
  return events


def test_prepare_runs_ordered_gated_phases_with_boundary_archival(
  setup, pipeline, monkeypatch
):
  original_native = Path(setup.args.checkpoint).read_bytes()
  original_json = Path(setup.args.policy).read_bytes()
  events = _fake_phase_outputs(monkeypatch, pipeline, setup, None)
  pipeline.prepare(setup.args)
  phases = [value for value in events if value != "archive"]
  assert phases == ["nominal", "randomized", "bc"]
  for first, second in zip(phases, phases[1:], strict=False):
    assert "archive" in events[events.index(first) + 1 : events.index(second)]
  assert Path(setup.args.checkpoint).read_bytes() == original_native
  assert Path(setup.args.policy).read_bytes() == original_json
  result = json.loads((setup.run / "bootstrap-result.json").read_text())
  assert result["ppo_updates_completed"] == 500
  assert result["bc_optimizer_steps"] == 2000
  assert result["additional_ppo_updates_requested"] == 500
  assert result["teacher_actions_in_ppo"] is False
  assert result["training_sample_presentations"] == 2 * 512 * 2000
  assert result["eligible_train_worlds"] == list(range(8))
  assert result["eligible_heldout_worlds"] == [24, 25]
  assert (setup.durable / "bootstrap/bc/model_bc.pt").read_bytes() == (
    setup.run / "bootstrap/bc/model_bc.pt"
  ).read_bytes()


@pytest.mark.parametrize(
  "failure,expected",
  [
    ("nominal_gate", ["nominal"]),
    ("nominal_runtime", ["nominal"]),
    ("randomized_gate", ["nominal", "randomized"]),
    ("randomized_runtime", ["nominal", "randomized"]),
    ("bc_runtime", ["nominal", "randomized", "bc"]),
  ],
)
def test_prepare_stops_dependent_work_and_archives_completed_failure_artifacts(
  setup, pipeline, monkeypatch, failure, expected
):
  events = _fake_phase_outputs(monkeypatch, pipeline, setup, failure)
  with pytest.raises((ValueError, RuntimeError)):
    pipeline.prepare(setup.args)
  assert [value for value in events if value != "archive"] == expected
  assert events[-1] == "archive"
  assert not (setup.run / "bootstrap-result.json").exists()
  status = json.loads((setup.run / "bootstrap-status.json").read_text())
  assert status["state"] == "failed"
  assert not pipeline.cache_release_ready(
    setup.run, setup.args.config_sha256, setup.args.source_archive_sha256
  )
  if expected[-1] == "bc":
    assert (setup.durable / "bootstrap/bc/report.json").is_file()
  else:
    assert (setup.durable / "bootstrap" / expected[-1] / "manifest.json").is_file()


def test_prepare_refuses_automatic_bootstrap_resume(setup, pipeline, monkeypatch):
  _fake_phase_outputs(monkeypatch, pipeline, setup, None)
  (setup.run / "bootstrap").mkdir()
  with pytest.raises(ValueError, match="no automatic resume"):
    pipeline.prepare(setup.args)
  assert not (setup.run / "bootstrap-result.json").exists()


def test_group_cleanup_escalates_without_repeated_signal_interruptions(
  pipeline, monkeypatch
):
  signals, waits = [], []
  alive = [True]

  def kill(_pid, signum):
    signals.append(signum)
    if signum == signal.SIGKILL:
      alive[0] = False

  def wait(timeout):
    waits.append(timeout)
    if len(waits) == 1:
      raise subprocess.TimeoutExpired("fake-child", timeout)
    return -9

  monkeypatch.setattr(pipeline, "_group_exists", lambda _pid: alive[0])
  monkeypatch.setattr(pipeline.os, "killpg", kill)
  monkeypatch.setattr(pipeline.time, "monotonic", lambda: 20.0)
  process = SimpleNamespace(pid=987654, wait=wait)
  pipeline._stop_group(process, 25.0)
  assert signals == [signal.SIGTERM, signal.SIGKILL]
  assert waits == [2, 5]


@pytest.mark.parametrize("failure", ["canonical_copy", "registration"])
def test_prepare_archives_completed_inputs_even_before_child_start(
  setup, pipeline, monkeypatch, failure
):
  children = []
  monkeypatch.setattr(pipeline, "run_child", lambda *args: children.append(args))
  if failure == "canonical_copy":
    original = pipeline.copy_exact

    def copy(source, target, expected):
      if Path(target) == setup.run / "bootstrap/canonical/policy.json":
        raise OSError("fixture copy interruption")
      return original(source, target, expected)

    monkeypatch.setattr(pipeline, "copy_exact", copy)
  else:

    def registration(_context, _nominal):
      _json(setup.run / "bootstrap/registrations/partial.json", {"complete": True})
      raise ValueError("fixture registration rejected")

    monkeypatch.setattr(pipeline, "make_registration", registration)
  with pytest.raises((OSError, ValueError)):
    pipeline.prepare(setup.args)
  assert not children
  assert (setup.durable / "bootstrap/canonical/model_498.pt").read_bytes() == Path(
    setup.args.checkpoint
  ).read_bytes()
  if failure == "registration":
    assert (setup.durable / "bootstrap/registrations/partial.json").is_file()
  assert (
    json.loads((setup.run / "bootstrap-status.json").read_text())["state"] == "failed"
  )


def test_archival_failure_blocks_all_dependent_children(setup, pipeline, monkeypatch):
  children = []
  monkeypatch.setattr(pipeline, "run_child", lambda *args: children.append(args))

  def archive(*_args):
    raise OSError("fixture durable storage unavailable")

  monkeypatch.setattr(pipeline, "archive_bulk", archive)
  with pytest.raises(OSError, match="durable storage unavailable"):
    pipeline.prepare(setup.args)
  assert not children
  status = json.loads((setup.run / "bootstrap-status.json").read_text())
  assert status["state"] == "artifact_archive_failed"
  assert "durable storage unavailable" in status["archive_error"]


@pytest.mark.parametrize(
  "nominal,eligible",
  [(True, []), (False, list(range(7)) + [24, 25]), (False, list(range(8)) + [24])],
)
def test_only_completed_scientific_gates_raise_typed_eligibility_failure(
  tmp_path, pipeline, config, nominal, eligible
):
  path, _ = _collection(tmp_path, pipeline, nominal=nominal, eligible=eligible)
  with pytest.raises(pipeline.BootstrapEligibilityFailure) as captured:
    pipeline.validate_collection(path, nominal, config)
  assert type(captured.value) is pipeline.BootstrapEligibilityFailure


@pytest.mark.parametrize(
  "kind", ["incomplete", "nonfinite", "wrong_archive", "malformed_eligibility"]
)
def test_collection_admission_errors_never_claim_scientific_eligibility_failure(
  tmp_path, pipeline, config, kind
):
  path, record = _collection(tmp_path, pipeline, nominal=True)
  if kind == "incomplete":
    record["capture_complete"] = False
  elif kind == "nonfinite":
    record["outcomes"][0]["finite"] = False
  elif kind == "wrong_archive":
    (tmp_path / "eligible.npz").write_bytes(b"changed after collector")
  else:
    record["outcomes"][0]["guard_pass"] = False
  _json(path, record)
  with pytest.raises(ValueError) as captured:
    pipeline.validate_collection(path, True, config)
  assert not isinstance(captured.value, pipeline.BootstrapEligibilityFailure)


def _completed_eligibility_stop(setup, pipeline, monkeypatch, phase):
  events = _fake_phase_outputs(monkeypatch, pipeline, setup, phase + "_eligibility")
  with pytest.raises(pipeline.BootstrapEligibilityFailure):
    pipeline.prepare(setup.args)
  return events


@pytest.mark.parametrize("phase", ["nominal", "randomized"])
def test_completed_eligibility_failure_proves_cache_writers_stopped(
  setup, pipeline, monkeypatch, phase
):
  events = _completed_eligibility_stop(setup, pipeline, monkeypatch, phase)
  expected = ["nominal"] if phase == "nominal" else ["nominal", "randomized"]
  assert [entry for entry in events if entry != "archive"] == expected
  status = json.loads((setup.run / "bootstrap-status.json").read_text())
  assert status["state"] == "eligibility_failed"
  assert status["phase"] == phase
  assert status["failure_kind"] == "eligibility_gate"
  assert status["cache_writers_stopped"] is True
  assert not (setup.run / "bootstrap/bc").exists()
  assert not (setup.run / "train").exists()
  assert pipeline.cache_release_ready(
    setup.run, setup.args.config_sha256, setup.args.source_archive_sha256
  )
  assert (setup.durable / "bootstrap" / phase / "manifest.json").is_file()


@pytest.mark.parametrize(
  "kind",
  [
    "missing_status",
    "malformed_status",
    "nondict_status",
    "wrong_state",
    "wrong_phase",
    "wrong_failure_kind",
    "writers_not_stopped",
    "wrong_config",
    "wrong_archive",
    "wrong_native",
    "wrong_policy",
    "argument_config",
    "argument_archive",
    "changed_config_bytes",
    "missing_receipt",
    "malformed_receipt",
    "nondict_receipt",
    "nonterminal_receipt",
    "receipt_wrong_phase",
    "nonzero_receipt",
    "boolean_returncode",
    "incomplete_receipt",
    "writers_group_alive",
    "missing_group_stop_proof",
    "over_cap_receipt",
    "oversized_duration",
    "wrong_cap_receipt",
    "retried_receipt",
    "automatic_retry",
    "receipt_error",
    "cleanup_error",
    "log_snapshot_skipped",
    "log_archive_error",
    "extra_bc_receipt",
    "extra_unknown_receipt",
    "bc_output",
    "bc_log",
    "ppo_output",
    "archive_error",
  ],
)
def test_cache_release_is_denied_for_incomplete_or_contradictory_proof(
  setup, pipeline, monkeypatch, kind
):
  _completed_eligibility_stop(setup, pipeline, monkeypatch, "randomized")
  status_path = setup.run / "bootstrap-status.json"
  status = json.loads(status_path.read_text())
  receipt_path = setup.run / "bootstrap/supervision/randomized.json"
  receipt = json.loads(receipt_path.read_text())
  config_sha, archive_sha = setup.args.config_sha256, setup.args.source_archive_sha256
  status_changes = {
    "wrong_state": ("state", "failed"),
    "wrong_phase": ("phase", "behavioral_cloning"),
    "wrong_failure_kind": ("failure_kind", "runtime"),
    "writers_not_stopped": ("cache_writers_stopped", False),
    "wrong_config": ("config_sha256", "0" * 64),
    "wrong_archive": ("source_archive_sha256", "0" * 64),
    "wrong_native": ("canonical_checkpoint_sha256", "0" * 64),
    "wrong_policy": ("canonical_policy_sha256", "0" * 64),
    "archive_error": ("archive_error", "durable write failed"),
  }
  receipt_changes = {
    "nonterminal_receipt": ("status", "running"),
    "receipt_wrong_phase": ("phase", "bc"),
    "nonzero_receipt": ("returncode", 1),
    "boolean_returncode": ("returncode", False),
    "incomplete_receipt": ("complete", False),
    "writers_group_alive": ("owned_process_group_stopped", False),
    "over_cap_receipt": ("wall_cap_exceeded", True),
    "oversized_duration": ("full_child_wall_seconds", 10**400),
    "wrong_cap_receipt": ("cap_seconds", 601),
    "retried_receipt": ("attempts", 2),
    "automatic_retry": ("automatic_retry", True),
    "receipt_error": ("error", "unexpected runtime failure"),
    "cleanup_error": ("cleanup_error", "owned group still alive"),
    "log_snapshot_skipped": ("log_snapshot_skipped", "raw log still changing"),
    "log_archive_error": ("log_archive_error", "could not snapshot log"),
  }
  if kind in status_changes:
    key, value = status_changes[kind]
    status[key] = value
    _json(status_path, status)
  elif kind in receipt_changes:
    key, value = receipt_changes[kind]
    receipt[key] = value
    _json(receipt_path, receipt)
  elif kind == "missing_status":
    status_path.unlink()
  elif kind == "malformed_status":
    status_path.write_text('{"state":')
  elif kind == "nondict_status":
    _json(status_path, ["not a status object"])
  elif kind == "argument_config":
    config_sha = "0" * 64
  elif kind == "argument_archive":
    archive_sha = "0" * 64
  elif kind == "changed_config_bytes":
    (setup.run / "bootstrap/config.json").write_text("{}")
  elif kind == "missing_receipt":
    receipt_path.unlink()
  elif kind == "malformed_receipt":
    receipt_path.write_text('{"complete":')
  elif kind == "nondict_receipt":
    _json(receipt_path, ["not a supervisor record"])
  elif kind == "missing_group_stop_proof":
    del receipt["owned_process_group_stopped"]
    _json(receipt_path, receipt)
  elif kind in ("extra_bc_receipt", "extra_unknown_receipt"):
    filename = "bc.json" if kind == "extra_bc_receipt" else "unexpected.json"
    _json(receipt_path.parent / filename, receipt)
  elif kind == "bc_output":
    (setup.run / "bootstrap/bc").mkdir()
  elif kind == "bc_log":
    _put(setup.run / "bootstrap-logs/bc.log", b"BC already started")
  elif kind == "ppo_output":
    (setup.run / "train").mkdir()
  else:
    raise AssertionError("Unhandled test mutation: " + kind)
  assert pipeline.cache_release_ready(setup.run, config_sha, archive_sha) is False


def test_archive_failure_after_eligibility_gate_never_allows_cache_release(
  setup, pipeline, monkeypatch
):
  _fake_phase_outputs(monkeypatch, pipeline, setup, "nominal_eligibility")
  original_archive = pipeline.archive_bulk
  calls = []

  def archive(run, durable, limit):
    calls.append(None)
    # Canonical archival and completed collector archival succeed. The outer
    # terminal archival failure must revoke eligibility-only cache release.
    if len(calls) == 3:
      raise OSError("terminal archive unavailable")
    return original_archive(run, durable, limit)

  monkeypatch.setattr(pipeline, "archive_bulk", archive)
  with pytest.raises(pipeline.BootstrapEligibilityFailure):
    pipeline.prepare(setup.args)
  status = json.loads((setup.run / "bootstrap-status.json").read_text())
  assert status["state"] == "artifact_archive_failed"
  assert "terminal archive unavailable" in status["archive_error"]
  assert not pipeline.cache_release_ready(
    setup.run, setup.args.config_sha256, setup.args.source_archive_sha256
  )


def test_exact_legacy_and_expanded_cohorts_remain_separate(pipeline, config):
  expanded = json.loads(EXPANDED_CONFIG.read_text())
  assert pipeline.validate_config(config) == config
  assert pipeline.validate_config(expanded) == expanded
  assert config["collection"]["random_worlds"] == 32
  assert config["collection"]["random_seed"] == 20
  assert expanded["collection"]["random_worlds"] == 256
  assert expanded["collection"]["random_seed"] == 21
  assert expanded["collection"]["train_world_ids"] == list(range(192))
  assert expanded["collection"]["heldout_world_ids"] == list(range(192, 256))
  assert pipeline.declared_cohort(False, config["collection"]) == _cohort(False)
  assert pipeline.declared_cohort(False, expanded["collection"]) == _cohort(
    False, expanded["collection"]
  )
  assert pipeline.declared_cohort(True, expanded["collection"]) == _cohort(True)


@pytest.mark.parametrize("kind", ["unsupported_128", "wrong_seed", "pooled_split"])
def test_expansion_rejects_unselected_cohorts_or_pooled_splits(pipeline, kind):
  config = json.loads(EXPANDED_CONFIG.read_text())
  collection = config["collection"]
  if kind == "unsupported_128":
    collection.update(
      random_worlds=128,
      train_world_ids=list(range(96)),
      heldout_world_ids=list(range(96, 128)),
    )
  elif kind == "wrong_seed":
    collection["random_seed"] = 20
  else:
    collection["train_world_ids"] = list(range(192)) + [24]
  with pytest.raises(ValueError):
    pipeline.validate_config(config)


def test_expanded_collection_uses_its_own_whole_trajectory_heldout_ids(
  tmp_path, pipeline
):
  config = json.loads(EXPANDED_CONFIG.read_text())
  path, record = _collection(
    tmp_path, pipeline, nominal=False, collection=config["collection"]
  )
  assert record["archives"]["eligible"]["world_ids"] == list(range(8)) + [192, 193]
  assert pipeline.validate_collection(path, False, config) == record
  # IDs24/25 are training IDs in the new predeclared split. Counting every ID>=24
  # as held-out would silently accept a cohort with no held-out trajectories.
  path, _ = _collection(
    tmp_path,
    pipeline,
    nominal=False,
    eligible=list(range(8)) + [24, 25],
    collection=config["collection"],
  )
  with pytest.raises(pipeline.BootstrapEligibilityFailure):
    pipeline.validate_collection(path, False, config)


def test_expanded_collection_does_not_accept_legacy_manifest_or_changed_membership(
  tmp_path, pipeline
):
  config = json.loads(EXPANDED_CONFIG.read_text())
  path, _ = _collection(tmp_path, pipeline, nominal=False)
  with pytest.raises(ValueError, match="cohort/split"):
    pipeline.validate_collection(path, False, config)
  path, record = _collection(
    tmp_path, pipeline, nominal=False, collection=config["collection"]
  )
  record["outcomes"][192]["split"] = "train"
  _json(path, record)
  with pytest.raises(ValueError, match="predeclared"):
    pipeline.validate_collection(path, False, config)


def test_actual_bc_producer_and_initializer_define_distinct_manifest_identities():
  producer_tree = ast.parse(BC_DATA.read_text())
  producer = next(
    node
    for node in producer_tree.body
    if isinstance(node, ast.FunctionDef) and node.name == "_load_cohort"
  )
  wanted = ast.dump(ast.parse("_canonical_sha(manifest)", mode="eval").body)
  mappings = [
    value
    for node in ast.walk(producer)
    if isinstance(node, ast.Dict)
    for key, value in zip(node.keys, node.values, strict=True)
    if isinstance(key, ast.Constant) and key.value == "dataset_sha256"
  ]
  assert any(ast.dump(value) == wanted for value in mappings)
  initializer_tree = ast.parse(BC_INITIALIZER.read_text())
  initializer = next(
    node
    for node in initializer_tree.body
    if isinstance(node, ast.FunctionDef) and node.name == "fit_initializer"
  )
  report = next(
    node.value
    for node in ast.walk(initializer)
    if isinstance(node, ast.AnnAssign)
    and isinstance(node.target, ast.Name)
    and node.target.id == "report"
  )
  assert isinstance(report, ast.Dict)
  mapping = {
    key.value: value
    for key, value in zip(report.keys, report.values, strict=True)
    if isinstance(key, ast.Constant)
  }
  assert ast.dump(mapping["dataset_sha256"]) == ast.dump(
    ast.parse('data.metadata["dataset_sha256"]', mode="eval").body
  )
  assert ast.dump(mapping["dataset_manifest_sha256"]) == ast.dump(
    ast.parse("data.manifest_sha256", mode="eval").body
  )


def test_bc_consumer_accepts_actual_producer_canonical_identity_not_npz_digest(
  tmp_path, pipeline, config
):
  manifest, record = _collection(tmp_path / "randomized", pipeline, nominal=False)
  record["test_note"] = "Unicode µ and noncanonical raw formatting"
  manifest.write_text(json.dumps(record, ensure_ascii=False, indent=4))
  _, report = _bc_report(tmp_path, pipeline, config)
  expected = _producer_canonical_sha(record)
  assert report["dataset_sha256"] == expected
  assert expected != _sha(manifest)
  assert expected != record["archives"]["eligible"]["sha256"]
  assert pipeline.validate_bc(tmp_path, config) == report


@pytest.mark.parametrize(
  "kind", ["eligible_npz_identity", "raw_manifest_identity", "rejected_archive_changed"]
)
def test_bc_identity_rejects_conflated_digests_and_changed_rejected_archive(
  tmp_path, pipeline, config, kind
):
  path, report = _bc_report(tmp_path, pipeline, config)
  if kind == "eligible_npz_identity":
    report["dataset_sha256"] = _sha(tmp_path / "randomized/eligible.npz")
  elif kind == "raw_manifest_identity":
    report["dataset_sha256"] = _sha(tmp_path / "randomized/manifest.json")
  else:
    (tmp_path / "randomized/rejected.npz").write_bytes(b"changed rejected archive")
  _json(path, report)
  with pytest.raises(ValueError):
    pipeline.validate_bc(tmp_path, config)


def test_actual_saved_collector_manifest_uses_producer_canonical_sha():
  supplied = os.environ.get("MOUNT_BC_PRODUCER_MANIFEST")
  if not supplied:
    pytest.skip(
      "Set MOUNT_BC_PRODUCER_MANIFEST for the read-only saved-cohort identity regression"
    )
  assert supplied is not None
  path = Path(supplied)
  record = json.loads(path.read_text())
  assert (
    _sha(path) == "153a4bfd597d699a8918472537b2cb9bbf17e2a26250abb0462e4e7faacf31b7"
  )
  assert (
    _producer_canonical_sha(record)
    == "fe27e37972e8b9feef75a36b4feac24dab00e46b8ae16033bf31f767179853dc"
  )
  assert (
    record["archives"]["eligible"]["sha256"]
    == "6d9f9f2c693ee582d9bc9d85724a67f998b8beaa5cc556d15fceab086fcdf61b"
  )
  assert (
    record["archives"]["rejected"]["sha256"]
    == "5aff9dc6585a13990cf8ae2f3aab12df002a63708dbc00099501b1ab33057c18"
  )


def test_generic_error_text_cannot_forge_typed_eligibility_status(
  setup, pipeline, monkeypatch
):
  _fake_phase_outputs(monkeypatch, pipeline, setup, None)

  def generic_error(*_args):
    raise ValueError("Too few eligible predeclared train/held-out trajectories")

  monkeypatch.setattr(pipeline, "validate_collection", generic_error)
  with pytest.raises(ValueError) as captured:
    pipeline.prepare(setup.args)
  assert not isinstance(captured.value, pipeline.BootstrapEligibilityFailure)
  status = json.loads((setup.run / "bootstrap-status.json").read_text())
  assert status["state"] == "failed"
  assert not pipeline.cache_release_ready(
    setup.run, setup.args.config_sha256, setup.args.source_archive_sha256
  )


def test_public_cache_release_check_is_readonly_and_returns_gate_exit_status(
  setup, pipeline, monkeypatch
):
  _completed_eligibility_stop(setup, pipeline, monkeypatch, "nominal")

  def forbidden(*_args, **_kwargs):
    pytest.fail("Cache proof check must not enter a runtime or child path")

  monkeypatch.setattr(pipeline, "prepare", forbidden)
  monkeypatch.setattr(pipeline, "verify_ppo", forbidden)
  monkeypatch.setattr(pipeline.subprocess, "Popen", forbidden)
  before = {
    str(path): path.read_bytes() for path in setup.run.rglob("*") if path.is_file()
  }
  argv = [
    "cache-release-check",
    "--run-dir",
    str(setup.run),
    "--durable-dir",
    str(setup.durable),
    "--config-sha256",
    setup.args.config_sha256,
    "--source-archive-sha256",
    setup.args.source_archive_sha256,
  ]
  assert pipeline.main(argv) == 0
  argv[-1] = "0" * 64
  assert pipeline.main(argv) == 1
  assert before == {
    str(path): path.read_bytes() for path in setup.run.rglob("*") if path.is_file()
  }
