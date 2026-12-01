"""Pure bootstrap orchestration checks; no simulator, model, or real child runs.

Native/NPZ files below are intentionally opaque tiny byte fixtures. These tests
exercise admission and orchestration, not dataset semantics or policy quality.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import signal
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / "skateboard/tools/board_bootstrap_pipeline.py"
CONFIG = ROOT / "skateboard/sherlock/board_bootstrap.study.json"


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


def _cohort(nominal):
  return {
    "id": "nominal_seed10" if nominal else "randomized_seed20",
    "seed": 10 if nominal else 20,
    "nominal": nominal,
    "num_worlds": 1 if nominal else 32,
    "split_by_world_id": (
      {"0": "positive_control"}
      if nominal
      else {str(i): "train" if i < 24 else "heldout" for i in range(32)}
    ),
  }


def _collection(folder, pipeline, *, nominal, eligible=None):
  cohort = _cohort(nominal)
  if eligible is None:
    eligible = [0] if nominal else list(range(8)) + [24, 25]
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
  manifest = root / "randomized/manifest.json"
  if not dataset.exists():
    _put(dataset, b"dataset fixture")
  if not manifest.exists():
    _json(manifest, {"fixture": True})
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
        "dataset_sha256": _sha(dataset),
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
    "dataset_sha256": _sha(dataset),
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
      path, record = _collection(root / phase, pipeline, nominal=phase == "nominal")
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
    if failure == phase + "_runtime":
      raise RuntimeError("selected child failure: " + phase)
    return {"complete": True}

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
