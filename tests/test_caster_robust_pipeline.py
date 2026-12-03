"""Bash startup and standard-library staging checks; no containers or physics."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace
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
