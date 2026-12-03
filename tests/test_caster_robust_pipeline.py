"""Bash startup and standard-library staging checks; no containers or physics."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pytest
from skateboard.caster_mount import robust_batch

SCRIPT = Path(__file__).parents[1] / "skateboard/caster_mount/robust_pipeline.sh"


def shell_fixture(tmp_path, *, entry_bytes=None, warn=False, legacy_host=False):
  entry = tmp_path / "submitted_entry.sh"
  entry.write_bytes(SCRIPT.read_bytes())
  source = tmp_path / "bundle"
  archived_entry = source / "skateboard/caster_mount/robust_pipeline.sh"
  archived_entry.parent.mkdir(parents=True)
  archived_entry.write_bytes(
    SCRIPT.read_bytes() if entry_bytes is None else entry_bytes
  )
  archive = tmp_path / "source.tgz"
  with tarfile.open(archive, "w:gz") as output:
    output.add(archived_entry, arcname="skateboard/caster_mount/robust_pipeline.sh")
  digest = hashlib.sha256(archive.read_bytes()).hexdigest()
  bin_dir = tmp_path / "bin"
  bin_dir.mkdir()
  fake_apptainer = bin_dir / "apptainer"
  fake_apptainer.write_text(
    f"#!{sys.executable}\n"
    "import json,os,pathlib,sys\n"
    "pathlib.Path(os.environ['CAPTURE']).write_text(json.dumps(sys.argv[1:]))\n"
  )
  fake_apptainer.chmod(0o755)
  python = bin_dir / "python3"
  if legacy_host:
    python.write_text(
      f"#!{sys.executable}\n"
      "import ast,shutil,sys\n"
      "original=shutil.copytree\n"
      "def copytree36(src,dst,symlinks=False,ignore=None,copy_function=shutil.copy2,ignore_dangling_symlinks=False):\n"
      "    return original(src,dst,symlinks,ignore,copy_function,ignore_dangling_symlinks)\n"
      "shutil.copytree=copytree36\n"
      "source=sys.stdin.read()\n"
      "ast.parse(source,feature_version=(3,6))\n"
      "sys.argv=sys.argv[1:]\n"
      "exec(compile(source,'<python36-host-bootstrap>','exec'),{'__name__':'__main__'})\n"
    )
    python.chmod(0o755)
  elif warn:
    python.write_text(
      f"#!{sys.executable}\n"
      "import os,signal,sys\n"
      "os.kill(os.getppid(),signal.SIGUSR1)\n"
      f"os.execv({sys.executable!r},[{sys.executable!r},*sys.argv[1:]])\n"
    )
    python.chmod(0o755)
  else:
    python.symlink_to(sys.executable)
  env = os.environ.copy()
  env.update(
    PATH=str(bin_dir) + os.pathsep + env["PATH"],
    SCRATCH=str(tmp_path / "scratch with spaces"),
    GROUP_HOME=str(tmp_path / "group"),
    L_SCRATCH_JOB=str(tmp_path / "local1"),
    USER="testuser",
    SLURM_JOB_ID="777",
    SLURM_CPUS_PER_TASK="4",
    CUDA_VISIBLE_DEVICES="0",
    CAPTURE=str(tmp_path / "captured.json"),
  )
  command = ["/bin/bash", str(entry), str(archive), digest, "selected_pilot"]
  return command, env


def test_bash_syntax():
  subprocess.run(["/bin/bash", "-n", str(SCRIPT)], check=True)


def test_empty_resume_scalar_is_bash32_safe_and_entry_hash_is_preserved(tmp_path):
  command, env = shell_fixture(tmp_path)
  result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=10)
  assert result.returncode == 0, result.stderr
  argv = json.loads(Path(env["CAPTURE"]).read_text())
  assert "--resume" not in argv
  assert argv.count("--stop-file") == 1
  assert "--nv" in argv and "--cleanenv" in argv
  run = Path(env["SCRATCH"]) / "pupper_caster_mount/runs/selected_pilot"
  durable = (
    Path(env["GROUP_HOME"]) / "testuser/pupper_caster_mount/results/selected_pilot"
  )
  receipt = json.loads((durable / "allocations/777/startup.json").read_text())
  assert receipt["archive_sha256"] == command[3]
  assert (
    receipt["executed_entry_sha256"] == hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
  )
  assert (run / "allocations/777/executed_entry.sh").read_bytes() == SCRIPT.read_bytes()
  assert receipt["qualified"] is False


def test_resume_checkpoint_with_spaces_remains_one_argument(tmp_path):
  command, env = shell_fixture(tmp_path)
  assert (
    subprocess.run(command, env=env, capture_output=True, timeout=10).returncode == 0
  )
  run = Path(env["SCRATCH"]) / "pupper_caster_mount/runs/selected_pilot"
  checkpoint = run / "train/attempt_001/latest.pt"
  checkpoint.parent.mkdir(parents=True)
  checkpoint.write_bytes(b"synthetic checkpoint, no model")
  (run / "batch.json").write_text("{}")
  env.update(SLURM_JOB_ID="778", L_SCRATCH_JOB=str(tmp_path / "local2"))
  result = subprocess.run(
    command + ["--resume", str(checkpoint)],
    env=env,
    capture_output=True,
    text=True,
    timeout=10,
  )
  assert result.returncode == 0, result.stderr
  argv = json.loads(Path(env["CAPTURE"]).read_text())
  index = argv.index("--resume")
  assert argv[index + 1] == str(checkpoint)


def test_legacy_host_bootstrap_copies_fresh_receipt_and_restores_durable_tree(tmp_path):
  command, env = shell_fixture(tmp_path, legacy_host=True)
  fresh = subprocess.run(command, env=env, capture_output=True, text=True, timeout=10)
  assert fresh.returncode == 0, fresh.stderr
  run = Path(env["SCRATCH"]) / "pupper_caster_mount/runs/selected_pilot"
  durable = (
    Path(env["GROUP_HOME"]) / "testuser/pupper_caster_mount/results/selected_pilot"
  )
  original_receipt = (durable / "allocations/777/startup.json").read_bytes()
  assert original_receipt == (run / "allocations/777/startup.json").read_bytes()
  checkpoint = durable / "train/attempt_001/training/latest.pt"
  checkpoint.parent.mkdir(parents=True)
  checkpoint.write_bytes(b"synthetic durable checkpoint, no model")
  (durable / "batch.json").write_text('{"identity":"preserved"}')
  scratch_only = run / "scratch-only.txt"
  scratch_only.write_text("keep unrelated existing run contents")
  stale = run / "train/attempt_001/training/latest.pt"
  stale.parent.mkdir(parents=True)
  stale.write_bytes(b"stale partial copy")
  env.update(SLURM_JOB_ID="778", L_SCRATCH_JOB=str(tmp_path / "local2"))
  resumed = subprocess.run(
    command + ["--resume", str(checkpoint)],
    env=env,
    capture_output=True,
    text=True,
    timeout=10,
  )
  assert resumed.returncode == 0, resumed.stderr
  assert (run / "batch.json").read_bytes() == (durable / "batch.json").read_bytes()
  assert stale.read_bytes() == checkpoint.read_bytes()
  assert scratch_only.read_text() == "keep unrelated existing run contents"
  assert (durable / "allocations/777/startup.json").read_bytes() == original_receipt
  receipt = json.loads((durable / "allocations/778/startup.json").read_text())
  assert receipt["resume_path"] == str(checkpoint)
  assert receipt["archive_sha256"] == command[3]
  assert (
    durable / "allocations/778/executed_entry.sh"
  ).read_bytes() == SCRIPT.read_bytes()
  argv = json.loads(Path(env["CAPTURE"]).read_text())
  assert argv[argv.index("--resume") + 1] == str(checkpoint)


def test_wrong_archive_digest_stops_before_container(tmp_path):
  command, env = shell_fixture(tmp_path)
  command[3] = "0" * 64
  result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=10)
  assert result.returncode != 0 and "archive SHA mismatch" in result.stderr
  assert not Path(env["CAPTURE"]).exists()


def test_spooled_entry_must_match_the_archive(tmp_path):
  command, env = shell_fixture(tmp_path, entry_bytes=b"different entry bytes\n")
  result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=10)
  assert result.returncode != 0 and "Executed entry differs" in result.stderr
  assert not Path(env["CAPTURE"]).exists()


def test_startup_warning_is_latched_for_python_parent(tmp_path):
  command, env = shell_fixture(tmp_path, warn=True)
  result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=10)
  assert result.returncode == 0, result.stderr
  argv = json.loads(Path(env["CAPTURE"]).read_text())
  stop = Path(argv[argv.index("--stop-file") + 1])
  assert stop.is_file()


def test_missing_allocation_cannot_launch(tmp_path):
  command, env = shell_fixture(tmp_path)
  env.pop("SLURM_JOB_ID")
  assert (
    subprocess.run(command, env=env, capture_output=True, timeout=10).returncode == 2
  )
  assert not Path(env["CAPTURE"]).exists()


def readout(name, profile, seed, *, requires=()):
  return {
    "name": name,
    "candidate_update": 40,
    "profile": profile,
    "seed": seed,
    "max_seconds": 360,
    "requires": list(requires),
    "argv": [
      "--mount-policy",
      "{candidate_policy}",
      "--walk-policy",
      "{walk_policy}",
      "--ride-policy",
      "{ride_policy}",
      "--reference-motion",
      "{motion}",
      "--output",
      "{output}",
      "--profile",
      profile,
      "--seed",
      str(seed),
      "--device",
      "cuda:0",
      "--control-hz",
      "52",
    ],
  }


def test_no_plan_selects_no_readouts_and_prepared_requires_nominal(tmp_path):
  assert robust_batch.selected_readouts(tmp_path) == []
  plan = tmp_path / "selected-readouts.json"
  plan.write_text(
    json.dumps({"schema_version": 1, "cases": [readout("prepared", "prepared", 43)]})
  )
  with pytest.raises(ValueError, match="nominal pass"):
    robust_batch.selected_readouts(tmp_path)
  cases = [
    readout("nominal", "nominal", 44),
    readout("prepared", "prepared", 43, requires=("nominal",)),
  ]
  plan.write_text(json.dumps({"schema_version": 1, "cases": cases}))
  assert robust_batch.selected_readouts(tmp_path) == cases


def test_protected_seed_cannot_be_added_to_development_plan(tmp_path):
  plan = tmp_path / "selected-readouts.json"
  plan.write_text(
    json.dumps({"schema_version": 1, "cases": [readout("protected", "nominal", 101)]})
  )
  with pytest.raises(ValueError, match="protected seeds"):
    robust_batch.selected_readouts(tmp_path)


def test_completion_requires_exact_recipe_and_artifacts(tmp_path):
  stage = tmp_path / "stage"
  attempt = robust_batch.new_attempt(stage, resume=False)
  (attempt / "result.json").write_text('{"state":"completed"}')
  robust_batch.complete(stage, attempt, "frozen_recipe", result_state="completed")
  completion = robust_batch.verified_complete(stage, "frozen_recipe")
  assert completion is not None
  assert completion["result_state"] == "completed"
  with pytest.raises(ValueError, match="recipe changed"):
    robust_batch.verified_complete(stage, "other")
  (attempt / "result.json").write_text('{"state":"edited"}')
  with pytest.raises(ValueError, match="artifact changed"):
    robust_batch.verified_complete(stage, "frozen_recipe")


def fake_checkpoint(training, update):
  training.mkdir(parents=True, exist_ok=True)
  native, policy = training / f"model_{update}.pt", training / f"policy_{update}.json"
  native.write_bytes(f"synthetic native{update}".encode())
  policy.write_text(json.dumps({"synthetic_update": update}))
  manifest = {
    "checkpoint_sha256": robust_batch.digest(native),
    "policy_sha256": robust_batch.digest(policy),
  }
  robust_batch.atomic_json(training / f"candidate_{update}.json", manifest)
  (training / "latest.pt").write_bytes(native.read_bytes())
  robust_batch.atomic_json(training / "latest.json", manifest)


def test_preflight_checkpoint_resumes_preflight_then_starts_main_fresh(
  tmp_path, monkeypatch
):
  run, durable = tmp_path / "run", tmp_path / "durable"
  run.mkdir()
  durable.mkdir()
  args = SimpleNamespace(
    source=tmp_path / "source",
    archive_sha256="a" * 64,
    run=run,
    durable=durable,
    resume=None,
  )
  selected = {
    "preflight": {
      "envs": 4,
      "updates": 2,
      "critic_warmup_updates": 1,
      "max_seconds": 180,
    },
    "train": {
      "envs": 512,
      "updates": 200,
      "critic_warmup_updates": 40,
      "max_seconds": 1200,
    },
    "readouts": [],
  }
  monkeypatch.setattr(robust_batch, "recipe", lambda *_: selected)
  calls = []

  def fake_invoke(command, output, max_seconds, stop, *, train, env):
    training = Path(robust_batch.option(command, "--run-dir"))
    assert not training.exists()  # Parent receipts/logs never occupy trainer directory.
    envs = int(robust_batch.option(command, "--num-envs"))
    assert robust_batch.option(command, "--critic-warmup-updates") == (
      "1" if envs == 4 else "40"
    )
    resume = robust_batch.option(command, "--resume") if "--resume" in command else None
    calls.append((envs, resume))
    update = 1 if len(calls) == 1 else (2 if envs == 4 else 200)
    fake_checkpoint(training, update)
    halted = len(calls) == 1
    robust_batch.atomic_json(
      training / "result.json",
      {
        "state": "checkpointed_stop" if halted else "completed",
        "completed_updates": update,
      },
    )
    process = {
      "returncode": 75 if halted else 0,
      "wall_seconds": 0.1,
      "child_cpu_seconds": 0.05,
    }
    robust_batch.atomic_json(output / "process.json", process)
    if halted:
      stop.request()
    return process

  monkeypatch.setattr(robust_batch, "invoke", fake_invoke)
  assert robust_batch.run(args, robust_batch.StopLatch(tmp_path / "first.flag")) == 75
  checkpoint = run / "preflight/attempt_001/training/latest.pt"
  args.resume = checkpoint
  assert robust_batch.run(args, robust_batch.StopLatch(tmp_path / "next.flag")) == 0
  assert calls == [(4, None), (4, str(checkpoint)), (512, None)]
  assert (durable / "preflight/attempt_001/process.json").exists()
  assert (durable / "preflight/attempt_002/training/model_2.pt").exists()
  assert (durable / "train/attempt_001/training/model_200.pt").exists()
  with pytest.raises(ValueError, match="Main training already started"):
    robust_batch.run(args, robust_batch.StopLatch(tmp_path / "third.flag"))
  assert len(calls) == 3


def test_candidates_survive_across_preempted_training_attempts(tmp_path):
  stage = tmp_path / "train"
  first = robust_batch.new_attempt(stage, resume=False)
  robust_batch.atomic_json(first / "launch.json", {"recipe_sha256": "identity"})
  fake_checkpoint(first / "training", 40)
  second = robust_batch.new_attempt(stage, resume=True)
  robust_batch.atomic_json(second / "launch.json", {"recipe_sha256": "identity"})
  fake_checkpoint(second / "training", 200)
  assert (
    robust_batch.candidate_policy(stage, 40, "identity")
    == first / "training/policy_40.json"
  )
  assert (
    robust_batch.candidate_policy(stage, 200, "identity")
    == second / "training/policy_200.json"
  )
  (first / "training/policy_40.json").write_text("modified candidate")
  with pytest.raises(ValueError, match="artifact changed"):
    robust_batch.candidate_policy(stage, 40, "identity")


def test_selected_plan_is_exactly_the_root_selected_development_readouts(tmp_path):
  template = SCRIPT.with_name("robust_selected_readouts.json")
  (tmp_path / "selected-readouts.json").write_bytes(template.read_bytes())
  cases = robust_batch.selected_readouts(tmp_path)
  assert [
    (case["candidate_update"], case["profile"], case["seed"]) for case in cases
  ] == [
    (40, "nominal", 44),
    (56, "nominal", 44),
    (56, "prepared", 43),
    (200, "nominal", 44),
    (200, "prepared", 43),
  ]
  assert cases[2]["requires"] == [cases[1]["name"]]
  assert cases[4]["requires"] == [cases[3]["name"]]
  assert cases[3]["requires"] == []
  for case in cases:
    assert case["max_seconds"] == 360
    assert case["expected_counts"] == {
      "control_steps": 2236,
      "physics_steps": 22360,
      "policy_inferences": 1924,
    }


def synthetic_report(tmp_path):
  source, output = tmp_path / "source", tmp_path / "output"
  output.mkdir()
  source_files = source / "skateboard/caster_mount"
  source_files.mkdir(parents=True)
  for name in ("controller_sequence.py", "controller_runtime.py"):
    (source_files / name).write_text("synthetic source, never executed")
  policy = tmp_path / "candidate.json"
  policy.write_text("synthetic candidate, never loaded")
  case = readout("nominal", "nominal", 44)
  case["expected_counts"] = {
    "control_steps": 2236,
    "physics_steps": 22360,
    "policy_inferences": 1924,
  }
  report: dict[str, Any] = {
    "contract": "caster_controller_sequence_v2",
    "mount_kind": "learned_exported_policy",
    "profile": "nominal",
    "seed": 44,
    "control_hz": 52,
    "physics_hz": 520,
    "initialization_target_hz": 520,
    "policy_inference_hz": 52,
    "initialization_target_updates": 3120,
    "joint_measurement": "joint_pos_biased",
    "target_coordinates": "encoder_command_then_single_bias_subtraction_before_actuator_delay",
    "decimation": 10,
    "approach_required": True,
    "walk_command_duration_s": 1,
    "walk_command_mps": 0.1,
    "no_reset_after_initialization": True,
    "scripted_reference_evaluations": 0,
    "physics_substep_monitor_present": True,
    "pass": True,
    "failure": None,
    "physical_stop": None,
    "triangle_hold": None,
    "learned_goal_pass": True,
    "approach_pass": True,
    "terminal_hold": {"pass": True},
    "criteria": {"version": "caster_mount_physical_v1"},
    "max_target_transport_error_rad": 0.0,
    "max_physical_target_transport_error_rad": 0.0,
    "harness_source_sha256": robust_batch.digest(
      source_files / "controller_sequence.py"
    ),
    "runtime_source_sha256": robust_batch.digest(
      source_files / "controller_runtime.py"
    ),
    "policies": {
      "mount": {"sha256": robust_batch.digest(policy)},
      "walk": {"sha256": robust_batch.PINNED["walk_policy"]},
      "ride": {"sha256": robust_batch.PINNED["ride_policy"]},
    },
    "artifacts": {},
    **case["expected_counts"],
  }
  for key in (
    "joint_limit_ever",
    "shell_collision_ever",
    "tipped_ever",
    "reset_ever",
    "nonfinite_ever",
  ):
    report[key] = [False]
  for name in ("trace.npz", "template_model.mjb", "model_fields.npz"):
    (output / name).write_text("synthetic artifact, never loaded")
    report["artifacts"][name] = {"sha256": robust_batch.digest(output / name)}
  return source, output, policy, case, report


def test_readout_requires_complete_startup_and_keeps_partial_physical_failure(tmp_path):
  source, output, policy, case, report = synthetic_report(tmp_path)
  robust_batch.atomic_json(output / "report.json", report)
  assert robust_batch.readout_report(output, case, policy, 0, source)["pass"] is True
  report["initialization_target_updates"] = 3119
  robust_batch.atomic_json(output / "report.json", report)
  with pytest.raises(ValueError, match="complete 520Hz initialization"):
    robust_batch.readout_report(output, case, policy, 0, source)
  report.update(
    {
      "pass": False,
      "learned_goal_pass": False,
      "physical_stop": {"reason": "tilt"},
      "initialization_target_updates": 100,
      "control_steps": 10,
      "physics_steps": 100,
      "policy_inferences": 0,
    }
  )
  robust_batch.atomic_json(output / "report.json", report)
  assert robust_batch.readout_report(output, case, policy, 1, source)["pass"] is False
  report["max_physical_target_transport_error_rad"] = 3e-6
  robust_batch.atomic_json(output / "report.json", report)
  with pytest.raises(ValueError, match="transport mismatch"):
    robust_batch.readout_report(output, case, policy, 1, source)


def test_stop_latch_never_signals_uninitialized_child(tmp_path):
  stop = robust_batch.StopLatch(tmp_path / "stop.flag")
  # This sentinel deliberately has no signal methods; no process is started.
  stop.child = cast(subprocess.Popen[bytes], object())
  stop.request()
  assert stop.requested()


def mocked_input_hashes(source, monkeypatch):
  hashes = {
    "base": next(iter(robust_batch.BASE_HASHES)),
    "anchors": "a" * 64,
    "entry_bank": "b" * 64,
    **robust_batch.PINNED,
  }
  paths = {
    source / relative: hashes[name] for name, relative in robust_batch.INPUTS.items()
  }
  monkeypatch.setattr(robust_batch, "digest", lambda path: paths[path])
  return hashes


def mocked_v2_selection(source, monkeypatch, config=None):
  # Synthetic metadata only: these values never authorize or execute training.
  robust_batch.atomic_json(
    source / "training-recipe.json", {"recipe": "goal_reverse_v2"}
  )
  module = ModuleType("skateboard.caster_mount.robust_train")

  def selected():
    if config is None:
      raise ValueError("v2 training dose has not been selected")
    return config

  module.selected_goal_reverse_v2_configuration = selected  # type: ignore[attr-defined]
  monkeypatch.setitem(sys.modules, module.__name__, module)


def synthetic_v2_dose():
  # Deliberately small arbitrary metadata; no process uses this test fixture.
  return {
    "max_updates": 57,
    "critic_warmup_updates": 40,
    "num_envs": 8,
    "checkpoints": [0, 40, 57],
    "max_seconds": 17,
  }


def v2_readout_plan(source, cases):
  for case in cases:
    if case["profile"] == "nominal" and "--record-joint-margin" not in case["argv"]:
      case["argv"].append("--record-joint-margin")
  robust_batch.atomic_json(
    source / "selected-readouts.json",
    {
      "schema_version": 1,
      "recipe": "goal_reverse_v2",
      "cases": cases,
    },
  )


def test_absent_training_recipe_preserves_exact_v1_dictionary_and_argv(
  tmp_path, monkeypatch
):
  hashes = mocked_input_hashes(tmp_path, monkeypatch)
  selected = robust_batch.recipe(tmp_path, "f" * 64)
  assert selected == {
    "contract": "caster_robust_pilot_pipeline_v1",
    "archive_sha256": "f" * 64,
    "inputs": hashes,
    "readouts": [],
    "preflight": {
      "envs": 4,
      "updates": 2,
      "critic_warmup_updates": 1,
      "max_seconds": 180,
    },
    "train": {
      "envs": 512,
      "updates": 200,
      "critic_warmup_updates": 40,
      "max_seconds": 1200,
    },
    "seed": 42,
    "fresh_physics_on_resume": True,
    "qualified": False,
  }
  for name in ("preflight", "train"):
    command = robust_batch.train_argv(tmp_path, tmp_path / name, selected[name], None)
    assert "--recipe" not in command
    assert robust_batch.option(command, "--max-seconds") == str(
      selected[name]["max_seconds"]
    )


def test_v2_pending_selection_stops_before_inputs_state_or_child_launch(
  tmp_path, monkeypatch
):
  mocked_v2_selection(tmp_path, monkeypatch)
  args = SimpleNamespace(
    source=tmp_path,
    archive_sha256="f" * 64,
    run=tmp_path / "run",
    durable=tmp_path / "durable",
    resume=None,
  )
  with pytest.raises(ValueError, match="v2 training dose has not been selected"):
    robust_batch.run(args, robust_batch.StopLatch(tmp_path / "stop.flag"))
  assert not args.run.exists()
  assert not args.durable.exists()


@pytest.mark.parametrize(
  "discriminator",
  [
    {},
    [],
    {"recipe": "unknown"},
    {"recipe": "goal_reverse_v2", "max_updates": 400},
  ],
)
def test_unknown_or_embedded_dose_selection_never_falls_back_to_v1(
  tmp_path, discriminator
):
  robust_batch.atomic_json(tmp_path / "training-recipe.json", discriminator)
  with pytest.raises(ValueError, match="Unknown or malformed"):
    robust_batch.selected_training_configuration(tmp_path)


@pytest.mark.parametrize(
  "change",
  [
    {"num_envs": True},
    {"num_envs": 3},
    {"max_updates": 0},
    {"max_updates": 1},
    {"max_seconds": float("inf")},
    {"critic_warmup_updates": 7},
    {"checkpoints": [0, 7, 2]},
    {"checkpoints": [0, 2]},
  ],
)
def test_invalid_selected_v2_metadata_is_rejected(tmp_path, monkeypatch, change):
  mocked_v2_selection(tmp_path, monkeypatch, {**synthetic_v2_dose(), **change})
  with pytest.raises(ValueError, match="Selected v2"):
    robust_batch.selected_training_configuration(tmp_path)


def test_v2_requires_its_own_nonempty_readout_selection(tmp_path, monkeypatch):
  mocked_v2_selection(tmp_path, monkeypatch, synthetic_v2_dose())
  mocked_input_hashes(tmp_path, monkeypatch)
  with pytest.raises(ValueError, match="readout plan has not been selected"):
    robust_batch.recipe(tmp_path, "f" * 64)
  (tmp_path / "selected-readouts.json").write_bytes(
    SCRIPT.with_name("robust_selected_readouts.json").read_bytes()
  )
  with pytest.raises(ValueError, match="does not match"):
    robust_batch.recipe(tmp_path, "f" * 64)
  v2_readout_plan(tmp_path, [])
  with pytest.raises(ValueError, match="readout plan has not been selected"):
    robust_batch.recipe(tmp_path, "f" * 64)
  v2_readout_plan(
    tmp_path, [{**readout("unselected_update", "nominal", 44), "candidate_update": 56}]
  )
  with pytest.raises(ValueError, match="declared pilot checkpoint"):
    robust_batch.recipe(tmp_path, "f" * 64)


def test_v2_explicit_configuration_controls_both_child_commands(tmp_path, monkeypatch):
  config = synthetic_v2_dose()
  mocked_v2_selection(tmp_path, monkeypatch, config)
  mocked_input_hashes(tmp_path, monkeypatch)
  case = {**readout("selected", "nominal", 44), "candidate_update": 57}
  v2_readout_plan(tmp_path, [case])
  selected = robust_batch.recipe(tmp_path, "f" * 64)
  assert selected["contract"] == "caster_robust_pilot_pipeline_v2"
  assert selected["recipe"] == "goal_reverse_v2"
  assert selected["preflight"] == {
    "recipe": "goal_reverse_v2",
    "envs": 4,
    "updates": 2,
    "critic_warmup_updates": 1,
    "max_seconds": 300,
  }
  assert selected["train"] == {
    "recipe": "goal_reverse_v2",
    "envs": 8,
    "updates": 57,
    "critic_warmup_updates": 40,
    "max_seconds": 17,
    "checkpoints": [0, 40, 57],
  }
  for name in ("preflight", "train"):
    command = robust_batch.train_argv(tmp_path, tmp_path / name, selected[name], None)
    assert robust_batch.option(command, "--recipe") == "goal_reverse_v2"
    assert robust_batch.option(command, "--num-envs") == str(selected[name]["envs"])
    assert robust_batch.option(command, "--total-updates") == str(
      selected[name]["updates"]
    )
    assert robust_batch.option(command, "--max-seconds") == str(
      selected[name]["max_seconds"]
    )


def test_contracted_readout_is_v2_only_and_requires_its_nominal_gate(tmp_path):
  nominal = readout("nominal", "nominal", 44)
  contracted = readout("contracted", "prepared", 43, requires=("nominal",))
  contracted.update(profile="prepared_contracted", prepared_alpha=0.25)
  contracted["argv"].extend(("--prepared-alpha", "0.25"))
  cases = [nominal, contracted]
  robust_batch.atomic_json(
    tmp_path / "selected-readouts.json", {"schema_version": 1, "cases": cases}
  )
  with pytest.raises(ValueError, match="profile is unsupported"):
    robust_batch.selected_readouts(tmp_path)
  v2_readout_plan(tmp_path, cases)
  assert (
    robust_batch.selected_readouts(tmp_path, training_recipe="goal_reverse_v2") == cases
  )
  contracted["requires"] = []
  v2_readout_plan(tmp_path, cases)
  with pytest.raises(ValueError, match="nominal pass"):
    robust_batch.selected_readouts(tmp_path, training_recipe="goal_reverse_v2")
  contracted["requires"] = ["nominal"]
  contracted["prepared_alpha"] = 0.5
  v2_readout_plan(tmp_path, cases)
  with pytest.raises(ValueError, match="alpha differs"):
    robust_batch.selected_readouts(tmp_path, training_recipe="goal_reverse_v2")


def test_contracted_report_keeps_profile_and_pins_alpha_and_provenance(tmp_path):
  source, output, policy, case, report = synthetic_report(tmp_path)
  contraction_source = source / "skateboard/caster_mount/prepared_contraction.py"
  contraction_source.write_text("synthetic contraction source, never executed")
  case.update(profile="prepared_contracted", prepared_alpha=0.25)
  report.update(
    profile="prepared_contracted",
    base_profile="prepared",
    prepared_contraction={
      "contract": "caster_prepared_contraction_v1",
      "alpha": 0.25,
      "applied_before_first_reset": True,
      "state_transplant": False,
      "source_sha256": robust_batch.digest(contraction_source),
    },
  )
  robust_batch.atomic_json(output / "report.json", report)
  assert (
    robust_batch.readout_report(output, case, policy, 0, source)["profile"]
    == "prepared_contracted"
  )
  report["prepared_contraction"]["alpha"] = 0.125
  robust_batch.atomic_json(output / "report.json", report)
  with pytest.raises(ValueError, match="provenance differs"):
    robust_batch.readout_report(output, case, policy, 0, source)
  case["profile"] = report["profile"] = "prepared"
  robust_batch.atomic_json(output / "report.json", report)
  with pytest.raises(ValueError, match="unexpectedly reduced prepared variation"):
    robust_batch.readout_report(output, case, policy, 0, source)


@pytest.mark.parametrize(
  "extra",
  [
    ["--seed=101"],
    ["--se", "101"],
    ["--seed", "101"],
    ["--prepared-alpha=0.5"],
    ["--prepared-a", "0.5"],
  ],
)
def test_readout_option_overrides_are_rejected_before_execution(tmp_path, extra):
  case = readout("nominal", "nominal", 44)
  case["argv"].extend(extra)
  robust_batch.atomic_json(
    tmp_path / "selected-readouts.json", {"schema_version": 1, "cases": [case]}
  )
  with pytest.raises(ValueError, match="duplicate or unsupported exact option"):
    robust_batch.selected_readouts(tmp_path)


@pytest.mark.parametrize("update", [False, 40.0])
def test_candidate_update_requires_integer_identity(tmp_path, update):
  case = {**readout("nominal", "nominal", 44), "candidate_update": update}
  v2_readout_plan(tmp_path, [case])
  with pytest.raises(ValueError, match="declared pilot checkpoint"):
    robust_batch.selected_readouts(
      tmp_path, training_recipe="goal_reverse_v2", checkpoints=(0, 40)
    )


def test_v2_nominal_readout_requires_physics_margin_flag(tmp_path):
  robust_batch.atomic_json(
    tmp_path / "selected-readouts.json",
    {
      "schema_version": 1,
      "recipe": "goal_reverse_v2",
      "cases": [readout("nominal", "nominal", 44)],
    },
  )
  with pytest.raises(ValueError, match="520Hz joint-margin monitor"):
    robust_batch.selected_readouts(tmp_path, training_recipe="goal_reverse_v2")


def synthetic_margin() -> dict[str, Any]:
  names = [
    f"leg_{end}_{side}_{joint}"
    for end in ("front", "back")
    for side in ("l", "r")
    for joint in (1, 2, 3)
  ]
  return {
    "contract": "caster_joint_margin_520hz_v1",
    "physics_hz": 520,
    "scope": "all_phases",
    "sampling": "post_integration_each_physics_step",
    "joint_names": names,
    "samples_per_trial": [22360],
    "per_joint_minimum_margin_rad": [[0.006] * 12],
    "minimum_margin_rad": [0.006],
    "finite_per_trial": [True],
  }


def test_v2_nominal_margin_failure_is_physical_gate_not_runtime_failure(tmp_path):
  source, output, policy, case, report = synthetic_report(tmp_path)
  report["joint_margin_physics"] = synthetic_margin()
  robust_batch.atomic_json(output / "report.json", report)
  checked = robust_batch.readout_report(
    output, case, policy, 0, source, "goal_reverse_v2"
  )
  assert checked["selected_readout_pass"] is True
  margin = report["joint_margin_physics"]
  index = margin["joint_names"].index("leg_back_l_2")
  margin["per_joint_minimum_margin_rad"][0][index] = 0.004
  margin["minimum_margin_rad"] = [0.004]
  robust_batch.atomic_json(output / "report.json", report)
  checked = robust_batch.readout_report(
    output, case, policy, 0, source, "goal_reverse_v2"
  )
  assert checked["pass"] is True  # Original endpoint remains distinct and unchanged.
  assert checked["selected_readout_pass"] is False
  assert (
    checked["nominal_joint_margin_gate"]["measured_minimum_rad"]["leg_back_l_2"]
    == 0.004
  )
  assert json.loads((output / "report.json").read_text())["pass"] is True
  margin["samples_per_trial"] = [22359]
  robust_batch.atomic_json(output / "report.json", report)
  with pytest.raises(ValueError, match="counts or per-trial shape"):
    robust_batch.readout_report(output, case, policy, 0, source, "goal_reverse_v2")


def test_nonfinite_margin_remains_a_failed_gate_with_null_evidence():
  margin = synthetic_margin()
  margin.update(
    finite_per_trial=[False],
    per_joint_minimum_margin_rad=[[None] * 12],
    minimum_margin_rad=[None],
  )
  gate = robust_batch.nominal_joint_margin_gate(
    {"joint_margin_physics": margin, "physics_steps": 22360}
  )
  assert gate["pass"] is False
  assert gate["measured_minimum_rad"]["leg_back_l_2"] is None


def test_failed_retention_gate_skips_dependents_but_keeps_later_candidate(
  tmp_path, monkeypatch
):
  cases = [
    readout("nominal40", "nominal", 44),
    readout("prepared40", "prepared", 43, requires=("nominal40",)),
    {**readout("nominal400", "nominal", 44), "candidate_update": 400},
  ]
  selected = {"recipe": "goal_reverse_v2", "readouts": cases}
  args = SimpleNamespace(
    source=tmp_path,
    archive_sha256="f" * 64,
    run=tmp_path / "run",
    durable=tmp_path / "durable",
    resume=None,
  )
  policy = tmp_path / "synthetic-policy.json"
  policy.write_text("no model loaded")
  monkeypatch.setattr(robust_batch, "recipe", lambda *_: selected)
  monkeypatch.setattr(
    robust_batch,
    "verified_complete",
    lambda stage, _: {} if stage.name in ("preflight", "train") else None,
  )
  monkeypatch.setattr(robust_batch, "candidate_policy", lambda *_: policy)
  calls = []

  def fake_invoke(command, output, *_args, **_kwargs):
    calls.append(output.parent.name)
    return {"returncode": 0}

  def fake_report(_output, case, *_args):
    return {
      "pass": True,
      "selected_readout_pass": case["name"] != "nominal40",
      "nominal_joint_margin_gate": {"pass": case["name"] != "nominal40"},
    }

  monkeypatch.setattr(robust_batch, "invoke", fake_invoke)
  monkeypatch.setattr(robust_batch, "readout_report", fake_report)
  assert robust_batch.run(args, robust_batch.StopLatch(tmp_path / "stop.flag")) == 1
  assert calls == ["nominal40", "nominal400"]
  assert (args.run / "readouts/prepared40/skipped.json").exists()
