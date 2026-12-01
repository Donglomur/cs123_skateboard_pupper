"""Exercise the Sherlock shell interface locally with mocked external programs.

These tests never invoke SSH, a real scheduler, a container, or a GPU. They can
run without the simulator dependencies using ``pytest --noconftest``.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SUBMIT = REPO / "skateboard/sherlock/submit_mount.sh"
BATCH = REPO / "skateboard/sherlock/mount.sbatch"

PPO_CONTROLS = (
  ("num_steps_per_env", "32", int),
  ("discount_factor", "0.997", float),
  ("entropy_coefficient", "0", float),
  ("desired_kl", "0.01", float),
  ("num_mini_batches", "4", int),
  ("save_interval", "32", int),
  ("nominal_anchor_fraction", "0.25", float),
  ("reference_critic_warmup_iterations", "32", int),
)


def _executable(path: Path, program: str) -> None:
  path.write_text(f"#!{sys.executable}\n" + textwrap.dedent(program))
  path.chmod(0o755)


@pytest.fixture
def shell_setup(tmp_path: Path) -> dict:
  source = tmp_path / "source with spaces;literal$"
  tools = source / "skateboard/tools"
  tools.mkdir(parents=True)
  for name in ("train_mount.py", "mount_audit.py"):
    (tools / name).write_text("# The mocked container never executes this file.\n")
  policies = source / "skateboard/policies"
  policies.mkdir()
  (policies / "split_steer_v6_max0.3_policy.json").write_text("{}\n")
  sherlock = source / "skateboard/sherlock"
  sherlock.mkdir()
  (sherlock / "mount.sbatch").write_bytes(BATCH.read_bytes())
  scratch = tmp_path / "scratch"
  venv = scratch / "skate/venv_c"
  (venv / "bin").mkdir(parents=True)
  (venv / "bin/python").symlink_to("/opt/conda/bin/python")
  (scratch / "skate/pytorch.sif").write_text("mock container\n")
  local = tmp_path / "node-local"
  local.mkdir()
  mock_bin = tmp_path / "mock-bin"
  mock_bin.mkdir()
  calls = tmp_path / "calls.jsonl"
  _executable(
    mock_bin / "sbatch",
    """
    import json, os, sys
    with open(os.environ["MOCK_CALLS"], "a") as stream:
        stream.write(json.dumps({"program": "sbatch", "args": sys.argv[1:]}) + "\\n")
    print("12345")
    """,
  )
  _executable(mock_bin / "sh_quota", "print('mock quota: room available')\n")
  _executable(mock_bin / "hostname", "print('mock-compute-node')\n")
  _executable(
    mock_bin / "apptainer",
    """
    import json, os, pathlib, sys
    args = sys.argv[1:]
    index = next(i for i, arg in enumerate(args) if arg.endswith("/bin/python"))
    python_args = args[index + 1:]
    with open(os.environ["MOCK_CALLS"], "a") as stream:
        stream.write(json.dumps({"program": "apptainer", "args": args,
                                "python_args": python_args}) + "\\n")
    if python_args == ["-"]:
        sys.stdin.read()
        sys.exit(0)
    if python_args[0] == "-c":
        sys.exit(77)  # The reused image lacks pytest; exercise explicit skip.
    def value(option):
        return python_args[python_args.index(option) + 1]
    if python_args[:2] == ["-m", "mjlab.scripts.export_pupper_policy"]:
        if os.environ.get("MOCK_EXPORT_ERROR"):
            print(os.environ["MOCK_EXPORT_ERROR"], file=sys.stderr)
        exit_code = int(os.environ.get("MOCK_EXPORT_EXIT", "0"))
        if exit_code:
            sys.exit(exit_code)
        pathlib.Path(value("--output")).write_text('{"policy": "mock public export"}')
        sys.exit(0)
    if python_args[0].endswith("train_mount.py"):
        output = pathlib.Path(value("--output-dir"))
        if (output / "run.json").exists():
            raise RuntimeError("Training output would overwrite an existing run")
        output.mkdir(parents=True, exist_ok=True)
        if "--smoke-test" in python_args:
            (output / "smoke.json").write_text('{"smoke": true}')
        else:
            (output / "policy.json").write_text('{"policy": "mock"}')
            (output / "run.json").write_text('{"status": "trained_unaudited"}')
            (output / "model_100.pt").write_bytes(b"mock checkpoint")
        sys.exit(0)
    if python_args[0].endswith("mount_audit.py"):
        output = pathlib.Path(value("--output"))
        prefix = {
            "input_audit.json": "MOCK_INPUT_AUDIT",
            "input_nominal_audit.json": "MOCK_INPUT_NOMINAL_AUDIT",
            "input_home_hold_audit.json": "MOCK_INPUT_HOME_HOLD_AUDIT",
            "nominal_audit.json": "MOCK_NOMINAL_AUDIT",
            "home_hold_audit.json": "MOCK_HOME_HOLD_AUDIT",
            "audit.json": "MOCK_AUDIT",
        }[output.name]
        exit_code = int(os.environ.get(prefix + "_EXIT", "0"))
        if os.environ.get(prefix + "_ERROR"):
            print(os.environ[prefix + "_ERROR"], file=sys.stderr)
        if os.environ.get(prefix + "_NO_REPORT"):
            sys.exit(exit_code)
        verdict = "PASS" if exit_code == 0 else "FAIL"
        report = {
            "stage": value("--stage"), "policy": value("--policy"),
            "task": {"settle": "Mjlab-SkateSplit-MountSettle-Pupper-v3",
                     "one-foot": "Mjlab-SkateSplit-MountOneFoot-Pupper-v3",
                     "mount": "Mjlab-SkateSplit-Mount-Pupper-v3",
                     "mount-reference": "Mjlab-SkateSplit-MountReference-Pupper-v3"}[value("--stage")],
            "seed": int(value("--seed")), "criterion": value("--criterion"),
            "entry_protocol": {
                "nominal": "--nominal" in python_args,
                "home_hold_seconds": float(value("--home-hold-seconds")) if "--home-hold-seconds" in python_args else 0.0,
                "home_hold": {"completed": True, "failed_trials": 0},
            },
            "passed": exit_code == 0,
            "metrics": {"verdict": verdict, "physical_verdict": verdict,
                        "guard_verdict": verdict, "combined_verdict": verdict,
                        "criterion": value("--criterion"),
                        "num_trials": int(value("--num-envs"))},
        }
        invalid = os.environ.get(prefix + "_INVALID_REPORT")
        if invalid == "malformed":
            output.write_text("not valid JSON")
            sys.exit(exit_code)
        if invalid == "missing_metrics":
            del report["metrics"]
        elif invalid == "stage":
            report["stage"] = "unexpected-stage"
        elif invalid == "task":
            report["task"] = "Mjlab-SkateSplit-Mount-Pupper-v3"
        elif invalid == "seed":
            report["seed"] += 1
        elif invalid == "policy":
            report["policy"] = str(output.parent / "different-policy.pt")
        elif invalid == "criterion":
            report["criterion"] = "physical" if report["criterion"] == "combined" else "combined"
        elif invalid == "metrics_criterion":
            report["metrics"]["criterion"] = "physical" if report["metrics"]["criterion"] == "combined" else "combined"
        elif invalid == "num_trials":
            report["metrics"]["num_trials"] -= 1
        elif invalid == "verdict":
            report["metrics"]["verdict"] = "INCOMPLETE"
        elif invalid == "verdict_exit":
            report["metrics"]["verdict"] = "FAIL"
            report["metrics"]["physical_verdict"] = "FAIL"
        elif invalid == "physical_verdict":
            report["metrics"]["physical_verdict"] = "FAIL"
        elif invalid == "guard_verdict":
            report["metrics"]["guard_verdict"] = "FAIL"
        elif invalid == "combined_verdict":
            report["metrics"]["combined_verdict"] = "FAIL"
        elif invalid == "nominal":
            report["entry_protocol"]["nominal"] = not report["entry_protocol"]["nominal"]
        elif invalid == "home_hold_seconds":
            report["entry_protocol"]["home_hold_seconds"] += 1
        elif invalid == "home_hold_incomplete":
            report["entry_protocol"]["home_hold"]["completed"] = False
        elif invalid == "home_hold_failed_trials":
            report["entry_protocol"]["home_hold"]["failed_trials"] = 1
        output.write_text(json.dumps(report))
        mutate = os.environ.get(prefix + "_MUTATE_INPUT")
        if mutate:
            provenance = json.loads((output.parent / "input_policy_provenance.json").read_text())
            pathlib.Path(provenance[mutate]).write_text('{"changed after audit": true}')
        sys.exit(exit_code)
    raise RuntimeError("Unexpected mocked container command: " + repr(python_args))
    """,
  )
  environment = dict(os.environ)
  environment.update(
    PATH=str(mock_bin) + os.pathsep + os.environ["PATH"],
    SCRATCH=str(scratch),
    GROUP_HOME=str(tmp_path / "group-home"),
    L_SCRATCH_JOB=str(local),
    SLURM_JOB_ID="12345",
    SLURM_CPUS_PER_TASK="4",
    CUDA_VISIBLE_DEVICES="GPU-assigned-by-slurm",
    MOCK_CALLS=str(calls),
  )
  # Host-specific inherited overrides must not escape the local fixture.
  for variable in (
    "MOUNT_IMAGE",
    "MOUNT_ENVIRONMENT",
    "MOCK_AUDIT_EXIT",
    "SLURM_RESTART_COUNT",
  ):
    environment.pop(variable, None)
  for variable in tuple(environment):
    if variable.startswith("MOCK_") and variable != "MOCK_CALLS":
      environment.pop(variable)
  return {
    "source": source,
    "scratch": scratch,
    "archive": tmp_path / "persistent-results",
    "calls": calls,
    "env": environment,
  }


def _calls(setup: dict, program: str) -> list[dict]:
  if not setup["calls"].exists():
    return []
  return [
    call
    for line in setup["calls"].read_text().splitlines()
    if (call := json.loads(line))["program"] == program
  ]


def _submit(setup: dict, *arguments: str) -> subprocess.CompletedProcess:
  return subprocess.run(
    [
      "bash",
      str(SUBMIT),
      "--source",
      str(setup["source"]),
      "--output-root",
      str(setup["scratch"] / "runs"),
      "--archive-root",
      str(setup["archive"]),
      *arguments,
    ],
    env=setup["env"],
    capture_output=True,
    text=True,
    check=False,
  )


def _batch_arguments(call: dict) -> list[str]:
  index = next(
    i for i, item in enumerate(call["args"]) if item.endswith("/mount.sbatch")
  )
  return call["args"][index + 1 :]


def _batch(setup: dict, arguments: list[str]) -> subprocess.CompletedProcess:
  return subprocess.run(
    ["bash", str(setup["source"] / "skateboard/sherlock/mount.sbatch"), *arguments],
    env=setup["env"],
    capture_output=True,
    text=True,
    check=False,
  )


def _reference_run(setup: dict) -> tuple[Path, list[str]]:
  checkpoint = setup["scratch"] / "reference checkpoint.pt"
  checkpoint.write_bytes(b"mock reference checkpoint")
  result = _submit(setup, "--stage", "mount-reference", "--checkpoint", str(checkpoint))
  assert result.returncode == 0, result.stderr
  return checkpoint, _batch_arguments(_calls(setup, "sbatch")[-1])


def _ppo_calls(setup: dict) -> list[list[str]]:
  return [
    call["python_args"]
    for call in _calls(setup, "apptainer")
    if call["python_args"][0].endswith("train_mount.py")
    and "--smoke-test" not in call["python_args"]
  ]


@pytest.mark.parametrize("partition", [None, "owners,gpu"])
def test_submission_partition_is_explicit_and_not_requeued(shell_setup, partition):
  options = [] if partition is None else ["--partition", partition]
  result = _submit(shell_setup, *options)
  assert result.returncode == 0, result.stderr
  call = _calls(shell_setup, "sbatch")[0]
  assert "--partition=" + (partition or "gpu") in call["args"]
  assert "--no-requeue" in call["args"]
  arguments = _batch_arguments(call)
  assert arguments[0] == str(shell_setup["source"])
  assert arguments[1:4] == ["settle", "1500", "2048"]
  assert arguments[7] == "0"
  assert arguments[8] == ""
  assert arguments[9] == "0"
  assert arguments[10:13] == ["", "", ""]
  assert arguments[13:21] == [""] * 8
  assert arguments[21] == ""
  assert (Path(arguments[4]) / "job-id.txt").read_text().strip() == "12345"


def test_dry_run_does_not_submit_or_create_output(shell_setup):
  result = _submit(shell_setup, "--partition", "owners,gpu", "--dry-run")
  assert result.returncode == 0, result.stderr
  assert not _calls(shell_setup, "sbatch")
  assert not (shell_setup["scratch"] / "runs").exists()


def test_submission_uses_batch_script_from_selected_source(shell_setup):
  selected = shell_setup["source"] / "skateboard/sherlock/mount.sbatch"
  selected.write_text("#!/usr/bin/env bash\nprintf 'selected snapshot batch\\n'\n")
  result = _submit(shell_setup)
  assert result.returncode == 0, result.stderr
  call = _calls(shell_setup, "sbatch")[-1]
  assert str(selected) in call["args"]
  assert str(BATCH) not in call["args"]
  arguments = _batch_arguments(call)
  batch = _batch(shell_setup, arguments)
  assert batch.returncode == 0, batch.stderr
  assert batch.stdout == "selected snapshot batch\n"


def test_submission_requires_batch_script_in_selected_source(shell_setup):
  (shell_setup["source"] / "skateboard/sherlock/mount.sbatch").unlink()
  result = _submit(shell_setup)
  assert result.returncode == 2
  assert not _calls(shell_setup, "sbatch")


def _write_source_manifest(setup):
  source = setup["source"]
  (source / "staged_asset.txt").write_bytes(b"frozen asset contents\n")
  manifest = {
    "source_id": "frozen-test-snapshot",
    "sha256": {
      path.relative_to(source).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
      for path in source.rglob("*")
      if path.is_file()
    },
  }
  path = source / "source-manifest.json"
  path.write_text(json.dumps(manifest, indent=2) + "\n")
  return path


def _assert_manifest_rejected_before_container(setup):
  result = _submit(setup)
  assert result.returncode == 0, result.stderr
  arguments = _batch_arguments(_calls(setup, "sbatch")[-1])
  batch = _batch(setup, arguments)
  assert batch.returncode != 0, (batch.stdout, batch.stderr)
  assert not _calls(setup, "apptainer")
  run = Path(arguments[4])
  assert not (run / "source-manifest.json").exists()
  status = json.loads((run / "status.json").read_text())
  assert status["status"] == "failed"
  assert status["step"] == "preflight"
  return batch


def test_batch_verifies_and_archives_supplied_manifest(shell_setup):
  manifest = _write_source_manifest(shell_setup).read_bytes()
  result = _submit(shell_setup)
  assert result.returncode == 0, result.stderr
  arguments = _batch_arguments(_calls(shell_setup, "sbatch")[-1])
  batch = _batch(shell_setup, arguments)
  assert batch.returncode == 0, (batch.stdout, batch.stderr)
  assert "Verified source manifest:" in batch.stdout
  assert _calls(shell_setup, "apptainer")
  assert (Path(arguments[4]) / "source-manifest.json").read_bytes() == manifest
  assert (Path(arguments[5]) / "source-manifest.json").read_bytes() == manifest


@pytest.mark.parametrize("change", ["modified", "missing", "directory"])
def test_stale_source_manifest_stops_before_container(shell_setup, change):
  _write_source_manifest(shell_setup)
  asset = shell_setup["source"] / "staged_asset.txt"
  if change == "modified":
    asset.write_bytes(b"modified after packaging\n")
  else:
    asset.unlink()
    if change == "directory":
      asset.mkdir()
  _assert_manifest_rejected_before_container(shell_setup)


@pytest.mark.parametrize("escape", ["absolute", "traversal", "symlink"])
def test_manifest_cannot_hash_files_outside_source(shell_setup, escape):
  manifest_path = _write_source_manifest(shell_setup)
  source = shell_setup["source"]
  outside = source.parent / "outside.txt"
  outside.write_bytes(b"frozen asset contents\n")
  manifest = json.loads(manifest_path.read_text())
  if escape == "symlink":
    asset = source / "staged_asset.txt"
    asset.unlink()
    asset.symlink_to(outside)
  else:
    key = str(outside) if escape == "absolute" else "../outside.txt"
    manifest["sha256"][key] = hashlib.sha256(outside.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
  _assert_manifest_rejected_before_container(shell_setup)


@pytest.mark.parametrize(
  "contents",
  [
    "not JSON",
    "[]",
    "{}",
    '{"sha256": []}',
    '{"sha256": {}}',
    '{"sha256": {"staged_asset.txt": "invalid digest"}}',
    '{"sha256": {"staged_asset.txt": 123}}',
    '{"sha256": {"staged_asset.txt": "first", "staged_asset.txt": "second"}}',
  ],
)
def test_malformed_source_manifest_stops_before_container(shell_setup, contents):
  (shell_setup["source"] / "source-manifest.json").write_text(contents)
  _assert_manifest_rejected_before_container(shell_setup)


@pytest.mark.parametrize("broken", [False, True])
def test_external_manifest_symlink_is_not_used_or_ignored(shell_setup, broken):
  manifest_path = _write_source_manifest(shell_setup)
  outside = shell_setup["source"].parent / "external-manifest.json"
  manifest_path.replace(outside)
  if broken:
    outside.unlink()
  manifest_path.symlink_to(outside)
  _assert_manifest_rejected_before_container(shell_setup)


@pytest.mark.parametrize(
  "options",
  [
    ["--partition", "owners"],
    ["--partition", "gpu,owners"],
    ["--partition", "gpu;touch unwanted"],
    ["--num-envs", "0"],
  ],
)
def test_invalid_submission_is_rejected_before_scheduler(shell_setup, options):
  result = _submit(shell_setup, *options)
  assert result.returncode == 2
  assert not _calls(shell_setup, "sbatch")


@pytest.mark.parametrize("stage", ["one-foot", "mount"])
def test_split_mean_rejected_for_later_stages(shell_setup, stage):
  checkpoint = shell_setup["scratch"] / "prior stage.pt"
  checkpoint.write_bytes(b"mock checkpoint")
  result = _submit(
    shell_setup,
    "--stage",
    stage,
    "--checkpoint",
    str(checkpoint),
    "--initialize-split-mean",
  )
  assert result.returncode == 2
  assert not _calls(shell_setup, "sbatch")


def test_split_mean_rejected_when_resuming_settle(shell_setup):
  checkpoint = shell_setup["scratch"] / "prior stage.pt"
  checkpoint.write_bytes(b"mock checkpoint")
  result = _submit(
    shell_setup,
    "--checkpoint",
    str(checkpoint),
    "--initialize-split-mean",
  )
  assert result.returncode == 2
  assert not _calls(shell_setup, "sbatch")


def test_mount_reference_requires_checkpoint_before_submission(shell_setup):
  result = _submit(shell_setup, "--stage", "mount-reference")
  assert result.returncode == 2
  assert not _calls(shell_setup, "sbatch")


def test_mount_reference_batch_requires_checkpoint_before_container(shell_setup):
  assert _submit(shell_setup).returncode == 0
  arguments = _batch_arguments(_calls(shell_setup, "sbatch")[-1])
  arguments[1] = "mount-reference"
  result = _batch(shell_setup, arguments)
  assert result.returncode == 2
  assert not _calls(shell_setup, "apptainer")


@pytest.mark.parametrize("baseline_exit", [0, 1])
def test_mount_reference_stage_keeps_matching_baseline_and_reports(
  shell_setup, baseline_exit
):
  checkpoint = shell_setup["scratch"] / "reference zero mean.pt"
  checkpoint.write_bytes(b"mock prebuilt reference checkpoint")
  result = _submit(
    shell_setup, "--stage", "mount-reference", "--checkpoint", str(checkpoint)
  )
  assert result.returncode == 0, result.stderr
  arguments = _batch_arguments(_calls(shell_setup, "sbatch")[-1])
  assert arguments[1] == "mount-reference"
  assert arguments[6] == str(checkpoint)
  shell_setup["env"]["MOCK_INPUT_AUDIT_EXIT"] = str(baseline_exit)
  batch = _batch(shell_setup, arguments)
  assert batch.returncode == 0, (batch.stdout, batch.stderr)
  calls = [call["python_args"] for call in _calls(shell_setup, "apptainer")]
  export = next(
    args for args in calls if args[:2] == ["-m", "mjlab.scripts.export_pupper_policy"]
  )
  run = Path(arguments[4])
  input_policy = run / "input_policy.json"
  assert export[2] == "Mjlab-SkateSplit-MountReference-Pupper-v3"
  assert export[export.index("--checkpoint-file") + 1] == str(checkpoint)
  assert export[export.index("--output") + 1] == str(input_policy)
  assert export[export.index("--device") + 1] == "cuda:0"
  stages = [
    args for args in calls if args[0].endswith(("train_mount.py", "mount_audit.py"))
  ]
  smoke, train = [args for args in stages if args[0].endswith("train_mount.py")]
  assert "--smoke-test" in smoke
  assert train[0].endswith("train_mount.py") and "--smoke-test" not in train
  for command in stages:
    assert command[command.index("--stage") + 1] == "mount-reference"
  audits = {
    Path(args[args.index("--output") + 1]).name: args
    for args in stages
    if args[0].endswith("mount_audit.py")
  }
  assert set(audits) == {
    "input_audit.json",
    "input_nominal_audit.json",
    "input_home_hold_audit.json",
    "audit.json",
    "nominal_audit.json",
    "home_hold_audit.json",
  }
  for name, audit in audits.items():
    before_training = name.startswith("input_")
    assert (calls.index(audit) < calls.index(train)) is before_training
    assert calls.index(export) < calls.index(audit)
    assert audit[audit.index("--seed") + 1] == "10"
    assert audit[audit.index("--policy") + 1] == str(
      input_policy if before_training else run / "train/policy.json"
    )
    if name in ("input_audit.json", "audit.json"):
      assert audit[audit.index("--num-envs") + 1] == "64"
      assert audit[audit.index("--criterion") + 1] == "physical"
      assert "--nominal" not in audit
    else:
      assert audit[audit.index("--num-envs") + 1] == "1"
      assert audit[audit.index("--criterion") + 1] == "combined"
      assert "--nominal" in audit
      home_hold = (
        float(audit[audit.index("--home-hold-seconds") + 1])
        if "--home-hold-seconds" in audit
        else 0.0
      )
      assert home_hold == (1.0 if "home_hold" in name else 0.0)
  assert train[train.index("--checkpoint") + 1] == str(checkpoint)
  archive = Path(arguments[5])
  for name in audits:
    assert (archive / name).is_file()
  assert (archive / "input_policy.json").read_bytes() == input_policy.read_bytes()
  provenance = json.loads((archive / "input_policy_provenance.json").read_text())
  checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
  policy_hash = hashlib.sha256(input_policy.read_bytes()).hexdigest()
  assert provenance["checkpoint_sha256"] == checkpoint_hash
  assert provenance["exported_json_sha256"] == policy_hash
  input_report = json.loads((archive / "input_audit.json").read_text())
  assert input_report["stage"] == "mount-reference"
  assert input_report["metrics"]["physical_verdict"] == (
    "PASS" if baseline_exit == 0 else "FAIL"
  )
  assert json.loads((archive / "audit.json").read_text())["stage"] == "mount-reference"
  status = json.loads((archive / "status.json").read_text())
  assert status["stage"] == "mount-reference"
  assert status["task_id"] == "Mjlab-SkateSplit-MountReference-Pupper-v3"
  assert status["input_audit_exit_code"] == baseline_exit
  assert status["input_checkpoint_sha256"] == checkpoint_hash
  assert status["input_exported_json_sha256"] == policy_hash
  assert status["status"] == "completed"
  assert status["hardware_ready"] is False
  assert checkpoint.read_bytes() == b"mock prebuilt reference checkpoint"


@pytest.mark.parametrize("mismatch", ["task", "reference provider"])
def test_mount_reference_checkpoint_contract_error_stops_before_ppo(
  shell_setup, mismatch
):
  """Public export owns validation; its error must stop audits and PPO."""
  checkpoint = shell_setup["scratch"] / "legacy checkpoint.pt"
  checkpoint.write_bytes(b"mock incompatible legacy checkpoint")
  result = _submit(
    shell_setup, "--stage", "mount-reference", "--checkpoint", str(checkpoint)
  )
  assert result.returncode == 0, result.stderr
  arguments = _batch_arguments(_calls(shell_setup, "sbatch")[-1])
  shell_setup["env"].update(
    MOCK_EXPORT_EXIT="2",
    MOCK_EXPORT_ERROR=f"Checkpoint {mismatch} mismatch",
  )
  batch = _batch(shell_setup, arguments)
  assert batch.returncode != 0
  assert f"Checkpoint {mismatch} mismatch" in batch.stderr
  calls = [call["python_args"] for call in _calls(shell_setup, "apptainer")]
  assert any(args[:2] == ["-m", "mjlab.scripts.export_pupper_policy"] for args in calls)
  assert not any(args[0].endswith("mount_audit.py") for args in calls)
  assert not any(
    args[0].endswith("train_mount.py") and "--smoke-test" not in args for args in calls
  )
  run = Path(arguments[4])
  assert not (run / "input_policy.json").exists()
  assert not (run / "input_audit.json").exists()
  assert not (run / "train").exists()
  assert json.loads((run / "status.json").read_text())["stage"] == "mount-reference"
  assert checkpoint.read_bytes() == b"mock incompatible legacy checkpoint"


def test_mount_reference_rejects_report_from_original_task(shell_setup):
  checkpoint = shell_setup["scratch"] / "reference checkpoint.pt"
  checkpoint.write_bytes(b"mock reference checkpoint")
  result = _submit(
    shell_setup, "--stage", "mount-reference", "--checkpoint", str(checkpoint)
  )
  assert result.returncode == 0, result.stderr
  arguments = _batch_arguments(_calls(shell_setup, "sbatch")[-1])
  shell_setup["env"]["MOCK_INPUT_AUDIT_INVALID_REPORT"] = "task"
  batch = _batch(shell_setup, arguments)
  assert batch.returncode != 0
  calls = [call["python_args"] for call in _calls(shell_setup, "apptainer")]
  assert not any(
    args[0].endswith("train_mount.py") and "--smoke-test" not in args for args in calls
  )
  report = json.loads((Path(arguments[4]) / "input_audit.json").read_text())
  assert report["stage"] == "mount-reference"
  assert report["task"] == "Mjlab-SkateSplit-Mount-Pupper-v3"


@pytest.mark.parametrize("gate", ["NOMINAL", "HOME_HOLD"])
def test_mount_reference_pre_entry_failure_stops_before_ppo(shell_setup, gate):
  _, arguments = _reference_run(shell_setup)
  shell_setup["env"][f"MOCK_INPUT_{gate}_AUDIT_EXIT"] = "1"
  result = _batch(shell_setup, arguments)
  assert result.returncode != 0
  assert not _ppo_calls(shell_setup)
  report = json.loads(
    (Path(arguments[4]) / f"input_{gate.lower()}_audit.json").read_text()
  )
  assert report["metrics"]["combined_verdict"] == "FAIL"
  assert not (Path(arguments[4]) / "train").exists()
  status = json.loads((Path(arguments[4]) / "status.json").read_text())
  assert status["reference_entry_audits_failed"] is True


@pytest.mark.parametrize(
  "invalid",
  [
    "missing_report",
    "malformed",
    "stage",
    "task",
    "policy",
    "seed",
    "criterion",
    "num_trials",
    "nominal",
    "home_hold_seconds",
    "home_hold_incomplete",
    "home_hold_failed_trials",
    "guard_verdict",
    "combined_verdict",
  ],
)
def test_mount_reference_rejects_invalid_entry_protocol_before_ppo(
  shell_setup, invalid
):
  _, arguments = _reference_run(shell_setup)
  if invalid == "missing_report":
    shell_setup["env"]["MOCK_INPUT_NOMINAL_AUDIT_NO_REPORT"] = "1"
  else:
    shell_setup["env"]["MOCK_INPUT_NOMINAL_AUDIT_INVALID_REPORT"] = invalid
  result = _batch(shell_setup, arguments)
  assert result.returncode != 0
  assert not _ppo_calls(shell_setup)
  assert not (Path(arguments[4]) / "train").exists()


@pytest.mark.parametrize("gate", ["NOMINAL", "HOME_HOLD"])
def test_mount_reference_post_entry_failure_retains_all_audits(shell_setup, gate):
  _, arguments = _reference_run(shell_setup)
  shell_setup["env"][f"MOCK_{gate}_AUDIT_EXIT"] = "1"
  result = _batch(shell_setup, arguments)
  assert result.returncode != 0
  assert len(_ppo_calls(shell_setup)) == 1
  run, archive = Path(arguments[4]), Path(arguments[5])
  for name in (
    "input_policy.json",
    "input_policy_provenance.json",
    "policy.json",
    "run.json",
    "input_nominal_audit.json",
    "input_home_hold_audit.json",
    "input_audit.json",
    "nominal_audit.json",
    "home_hold_audit.json",
    "audit.json",
    "status.json",
  ):
    assert (archive / name).is_file(), name
  assert (run / "train/model_100.pt").is_file()
  report = json.loads((archive / f"{gate.lower()}_audit.json").read_text())
  assert report["metrics"]["combined_verdict"] == "FAIL"
  assert (
    json.loads((archive / "audit.json").read_text())["metrics"]["physical_verdict"]
    == "PASS"
  )
  status = json.loads((archive / "status.json").read_text())
  assert status["status"] == "completed_audit_failed"
  assert status["reference_entry_audits_failed"] is True
  assert status["randomized_physical_audit_exit_code"] == 0
  assert status["exit_code"] != 0
  assert status["hardware_ready"] is False


@pytest.mark.parametrize("artifact", ["checkpoint", "exported_json"])
def test_mount_reference_rejects_changed_audited_input_before_ppo(
  shell_setup, artifact
):
  _, arguments = _reference_run(shell_setup)
  shell_setup["env"]["MOCK_INPUT_AUDIT_MUTATE_INPUT"] = artifact
  result = _batch(shell_setup, arguments)
  assert result.returncode != 0
  assert "Audited input changed before training" in result.stderr
  assert not _ppo_calls(shell_setup)


@pytest.mark.parametrize("stage", ["settle", "one-foot", "mount"])
def test_original_stages_are_not_rewritten_to_mount_reference(shell_setup, stage):
  options = ["--stage", stage]
  if stage != "settle":
    checkpoint = shell_setup["scratch"] / "original checkpoint.pt"
    checkpoint.write_bytes(b"mock original-stage checkpoint")
    options.extend(["--checkpoint", str(checkpoint)])
  result = _submit(shell_setup, *options)
  assert result.returncode == 0, result.stderr
  arguments = _batch_arguments(_calls(shell_setup, "sbatch")[-1])
  batch = _batch(shell_setup, arguments)
  assert batch.returncode == 0, (batch.stdout, batch.stderr)
  calls = [call["python_args"] for call in _calls(shell_setup, "apptainer")]
  assert not any(
    args[:2] == ["-m", "mjlab.scripts.export_pupper_policy"] for args in calls
  )
  stages = [args for args in calls if "--stage" in args]
  assert stages
  assert all(args[args.index("--stage") + 1] == stage for args in stages)
  assert "mount-reference" not in arguments
  assert json.loads((Path(arguments[5]) / "status.json").read_text())["stage"] == stage


def test_manual_resume_has_fresh_output_and_keeps_checkpoint(shell_setup):
  assert _submit(shell_setup).returncode == 0
  first = _batch_arguments(_calls(shell_setup, "sbatch")[-1])
  checkpoint = Path(first[4]) / "model_100.pt"
  checkpoint.write_bytes(b"preserve previous training")
  result = _submit(shell_setup, "--checkpoint", str(checkpoint), "--iterations", "400")
  assert result.returncode == 0, result.stderr
  second = _batch_arguments(_calls(shell_setup, "sbatch")[-1])
  assert second[4] != first[4]
  assert second[2] == "400"
  assert second[6] == str(checkpoint)
  assert second[7] == "0"
  assert checkpoint.read_bytes() == b"preserve previous training"


@pytest.mark.parametrize("audit_exit", [0, 1])
def test_batch_initializes_training_only_and_archives_physical_audit(
  shell_setup, audit_exit
):
  result = _submit(shell_setup, "--initialize-split-mean", "--partition", "owners,gpu")
  assert result.returncode == 0, result.stderr
  arguments = _batch_arguments(_calls(shell_setup, "sbatch")[-1])
  assert arguments[7] == "1"
  shell_setup["env"]["MOCK_AUDIT_EXIT"] = str(audit_exit)
  batch = _batch(shell_setup, arguments)
  assert batch.returncode == audit_exit, (batch.stdout, batch.stderr)
  container_calls = _calls(shell_setup, "apptainer")
  python_calls = [call["python_args"] for call in container_calls]
  training = [args for args in python_calls if args[0].endswith("train_mount.py")]
  smoke, train = training
  assert "--smoke-test" in smoke
  assert "--initialize-split-mean" not in smoke
  assert "--initialize-split-mean" in train
  audit = next(args for args in python_calls if args[0].endswith("mount_audit.py"))
  assert audit[audit.index("--criterion") + 1] == "physical"
  assert audit[audit.index("--seed") + 1] == "10"
  assert "--rider-policy" in audit
  assert all(
    "CUDA_VISIBLE_DEVICES=GPU-assigned-by-slurm" in call["args"]
    for call in container_calls
  )
  archive = Path(arguments[5])
  assert (archive / "policy.json").is_file()
  assert (archive / "run.json").is_file()
  report = json.loads((archive / "audit.json").read_text())
  assert report["criterion"] == "physical"
  status = json.loads((archive / "status.json").read_text())
  assert status["status"] == (
    "completed" if audit_exit == 0 else "completed_audit_failed"
  )
  assert status["exit_code"] == audit_exit
  assert status["hardware_ready"] is False


@pytest.mark.parametrize("argument_count", range(7, 23))
def test_batch_accepts_default_and_legacy_arguments(shell_setup, argument_count):
  assert _submit(shell_setup).returncode == 0
  arguments = _batch_arguments(_calls(shell_setup, "sbatch")[-1])[:argument_count]
  result = _batch(shell_setup, arguments)
  assert result.returncode == 0, (result.stdout, result.stderr)
  calls = [call["python_args"] for call in _calls(shell_setup, "apptainer")]
  assert all("--initialize-split-mean" not in args for args in calls)
  assert all("--action-std" not in args for args in calls)
  assert all("--freeze-actor-normalizer" not in args for args in calls)
  for option in ("--learning-rate", "--learning-rate-schedule", "--learning-epochs"):
    assert all(option not in args for args in calls)
  for name, _, _ in PPO_CONTROLS:
    option = "--" + name.replace("_", "-")
    assert all(option not in args for args in calls)
  assert all("--freeze-normalizers-after-warmup" not in args for args in calls)
  assert all("--no-freeze-normalizers-after-warmup" not in args for args in calls)
  status = json.loads((Path(arguments[5]) / "status.json").read_text())
  assert status["action_std_override"] is None
  assert status["freeze_actor_normalizer"] is False
  assert status["learning_rate_override"] is None
  assert status["learning_rate_schedule_override"] is None
  assert status["learning_epochs_override"] is None
  for name, _, _ in PPO_CONTROLS:
    assert status[name + "_override"] is None
  assert status["freeze_normalizers_after_warmup_override"] is None


def test_freeze_actor_normalizer_requires_checkpoint_before_submission(shell_setup):
  result = _submit(shell_setup, "--freeze-actor-normalizer")
  assert result.returncode == 2
  assert not _calls(shell_setup, "sbatch")


def test_batch_freeze_actor_normalizer_requires_checkpoint(shell_setup):
  assert _submit(shell_setup).returncode == 0
  arguments = _batch_arguments(_calls(shell_setup, "sbatch")[-1])
  arguments[9] = "1"
  result = _batch(shell_setup, arguments)
  assert result.returncode == 2
  assert not _calls(shell_setup, "apptainer")


@pytest.mark.parametrize("baseline_exit", [0, 1])
def test_checkpoint_baseline_and_normalizer_freeze_are_recorded(
  shell_setup, baseline_exit
):
  checkpoint = shell_setup["scratch"] / "input model.pt"
  checkpoint.write_bytes(b"retain input policy")
  result = _submit(
    shell_setup,
    "--stage",
    "one-foot",
    "--checkpoint",
    str(checkpoint),
    "--freeze-actor-normalizer",
  )
  assert result.returncode == 0, result.stderr
  arguments = _batch_arguments(_calls(shell_setup, "sbatch")[-1])
  assert arguments[9] == "1"
  shell_setup["env"]["MOCK_INPUT_AUDIT_EXIT"] = str(baseline_exit)
  batch = _batch(shell_setup, arguments)
  assert batch.returncode == 0, (batch.stdout, batch.stderr)
  calls = [call["python_args"] for call in _calls(shell_setup, "apptainer")]
  training = next(
    args
    for args in calls
    if args[0].endswith("train_mount.py") and "--smoke-test" not in args
  )
  assert "--freeze-actor-normalizer" in training
  assert all(
    "--freeze-actor-normalizer" not in args for args in calls if args is not training
  )
  audits = [args for args in calls if args[0].endswith("mount_audit.py")]
  assert len(audits) == 2
  baseline, final = audits
  assert calls.index(baseline) < calls.index(training) < calls.index(final)
  assert baseline[baseline.index("--policy") + 1] == str(checkpoint)
  for audit in audits:
    assert audit[audit.index("--stage") + 1] == "one-foot"
    assert audit[audit.index("--seed") + 1] == "10"
    assert audit[audit.index("--num-envs") + 1] == "64"
    assert audit[audit.index("--criterion") + 1] == "physical"
  archive = Path(arguments[5])
  input_report = json.loads((archive / "input_audit.json").read_text())
  assert input_report["metrics"]["verdict"] == (
    "PASS" if baseline_exit == 0 else "FAIL"
  )
  assert (archive / "audit.json").is_file()
  status = json.loads((archive / "status.json").read_text())
  assert status["freeze_actor_normalizer"] is True
  assert status["status"] == "completed"
  assert checkpoint.read_bytes() == b"retain input policy"


@pytest.mark.parametrize(
  "failure",
  [
    "runtime",
    "missing",
    "malformed",
    "missing_metrics",
    "stage",
    "seed",
    "policy",
    "criterion",
    "metrics_criterion",
    "num_trials",
    "verdict",
    "verdict_exit",
    "physical_verdict",
  ],
)
def test_invalid_checkpoint_baseline_stops_before_training(shell_setup, failure):
  checkpoint = shell_setup["scratch"] / "input model.pt"
  checkpoint.write_bytes(b"retain input policy")
  result = _submit(shell_setup, "--checkpoint", str(checkpoint))
  assert result.returncode == 0, result.stderr
  arguments = _batch_arguments(_calls(shell_setup, "sbatch")[-1])
  if failure == "runtime":
    shell_setup["env"]["MOCK_INPUT_AUDIT_EXIT"] = "7"
  elif failure == "missing":
    shell_setup["env"]["MOCK_INPUT_AUDIT_NO_REPORT"] = "1"
  else:
    shell_setup["env"]["MOCK_INPUT_AUDIT_INVALID_REPORT"] = failure
  batch = _batch(shell_setup, arguments)
  assert batch.returncode != 0, (batch.stdout, batch.stderr)
  calls = [call["python_args"] for call in _calls(shell_setup, "apptainer")]
  assert any(args[0].endswith("mount_audit.py") for args in calls)
  assert not any(
    args[0].endswith("train_mount.py") and "--smoke-test" not in args for args in calls
  )
  assert checkpoint.read_bytes() == b"retain input policy"


@pytest.mark.parametrize("action_std", ["0.03", "3e-2"])
def test_action_std_reaches_training_only_and_is_recorded(shell_setup, action_std):
  result = _submit(shell_setup, "--action-std", action_std)
  assert result.returncode == 0, result.stderr
  arguments = _batch_arguments(_calls(shell_setup, "sbatch")[-1])
  assert arguments[8] == action_std
  batch = _batch(shell_setup, arguments)
  assert batch.returncode == 0, (batch.stdout, batch.stderr)
  calls = [call["python_args"] for call in _calls(shell_setup, "apptainer")]
  training = next(
    args
    for args in calls
    if args[0].endswith("train_mount.py") and "--smoke-test" not in args
  )
  assert training[training.index("--action-std") + 1] == action_std
  assert all("--action-std" not in args for args in calls if args is not training)
  status = json.loads((Path(arguments[5]) / "status.json").read_text())
  assert status["action_std_override"] == pytest.approx(0.03)


@pytest.mark.parametrize(
  "action_std", ["nan", "inf", "-inf", "0", "-0.03", "", "invalid", "1e309", "1e-999"]
)
def test_invalid_action_std_rejected_before_submission(shell_setup, action_std):
  result = _submit(shell_setup, "--action-std", action_std)
  assert result.returncode == 2
  assert not _calls(shell_setup, "sbatch")


def test_action_std_can_override_resumed_checkpoint(shell_setup):
  checkpoint = shell_setup["scratch"] / "prior settle model.pt"
  checkpoint.write_bytes(b"preserve pretrained policy")
  result = _submit(
    shell_setup,
    "--stage",
    "one-foot",
    "--checkpoint",
    str(checkpoint),
    "--action-std",
    "0.03",
  )
  assert result.returncode == 0, result.stderr
  arguments = _batch_arguments(_calls(shell_setup, "sbatch")[-1])
  batch = _batch(shell_setup, arguments)
  assert batch.returncode == 0, (batch.stdout, batch.stderr)
  calls = [call["python_args"] for call in _calls(shell_setup, "apptainer")]
  training = next(
    args
    for args in calls
    if args[0].endswith("train_mount.py") and "--smoke-test" not in args
  )
  assert training[training.index("--checkpoint") + 1] == str(checkpoint)
  assert training[training.index("--action-std") + 1] == "0.03"
  assert "--initialize-split-mean" not in training
  assert checkpoint.read_bytes() == b"preserve pretrained policy"


@pytest.mark.parametrize("action_std", ["nan", "0", "-0.1"])
def test_batch_rejects_invalid_action_std_before_container(shell_setup, action_std):
  assert _submit(shell_setup).returncode == 0
  arguments = _batch_arguments(_calls(shell_setup, "sbatch")[-1])
  arguments[8] = action_std
  result = _batch(shell_setup, arguments)
  assert result.returncode == 2
  assert not _calls(shell_setup, "apptainer")


@pytest.mark.parametrize("schedule,resume", [("fixed", False), ("adaptive", True)])
def test_optimizer_overrides_reach_training_and_status(shell_setup, schedule, resume):
  options = [
    "--learning-rate",
    "1e-6",
    "--learning-rate-schedule",
    schedule,
    "--learning-epochs",
    "1",
  ]
  checkpoint = shell_setup["scratch"] / "optimizer input.pt"
  if resume:
    checkpoint.write_bytes(b"retain optimizer input")
    options.extend(["--checkpoint", str(checkpoint)])
  result = _submit(shell_setup, *options)
  assert result.returncode == 0, result.stderr
  arguments = _batch_arguments(_calls(shell_setup, "sbatch")[-1])
  assert arguments[10:13] == ["1e-6", schedule, "1"]
  batch = _batch(shell_setup, arguments)
  assert batch.returncode == 0, (batch.stdout, batch.stderr)
  calls = [call["python_args"] for call in _calls(shell_setup, "apptainer")]
  training = next(
    args
    for args in calls
    if args[0].endswith("train_mount.py") and "--smoke-test" not in args
  )
  for option, value in (
    ("--learning-rate", "1e-6"),
    ("--learning-rate-schedule", schedule),
    ("--learning-epochs", "1"),
  ):
    assert training[training.index(option) + 1] == value
    assert all(option not in args for args in calls if args is not training)
  if resume:
    assert training[training.index("--checkpoint") + 1] == str(checkpoint)
    assert checkpoint.read_bytes() == b"retain optimizer input"
  status = json.loads((Path(arguments[5]) / "status.json").read_text())
  assert status["learning_rate_override"] == pytest.approx(1e-6)
  assert status["learning_rate_schedule_override"] == schedule
  assert status["learning_epochs_override"] == 1
  assert type(status["learning_epochs_override"]) is int


@pytest.mark.parametrize(
  "option,value",
  [("--learning-rate", value) for value in ("", "nan", "inf", "0", "-0.1", "1e309")]
  + [("--learning-rate-schedule", value) for value in ("", "constant", "FIXED")]
  + [("--learning-epochs", value) for value in ("", "0", "-1", "1.5", "one")],
)
def test_invalid_optimizer_overrides_rejected_before_submission(
  shell_setup, option, value
):
  result = _submit(shell_setup, option, value)
  assert result.returncode == 2
  assert not _calls(shell_setup, "sbatch")


@pytest.mark.parametrize("index,value", [(10, "nan"), (11, "constant"), (12, "1.5")])
def test_batch_rejects_invalid_optimizer_overrides_before_container(
  shell_setup, index, value
):
  assert _submit(shell_setup).returncode == 0
  arguments = _batch_arguments(_calls(shell_setup, "sbatch")[-1])
  arguments[index] = value
  result = _batch(shell_setup, arguments)
  assert result.returncode == 2
  assert not _calls(shell_setup, "apptainer")


def test_reference_ppo_controls_reach_training_only_with_typed_status(shell_setup):
  checkpoint = shell_setup["scratch"] / "PPO input.pt"
  checkpoint.write_bytes(b"preserve PPO input checkpoint")
  options = [
    "--stage",
    "mount-reference",
    "--checkpoint",
    str(checkpoint),
    "--iterations",
    "160",
  ]
  for name, value, _ in PPO_CONTROLS:
    options.extend(["--" + name.replace("_", "-"), value])
  result = _submit(shell_setup, *options)
  assert result.returncode == 0, result.stderr
  arguments = _batch_arguments(_calls(shell_setup, "sbatch")[-1])
  assert arguments[13:21] == [value for _, value, _ in PPO_CONTROLS]
  batch = _batch(shell_setup, arguments)
  assert batch.returncode == 0, (batch.stdout, batch.stderr)
  (training,) = _ppo_calls(shell_setup)
  calls = [call["python_args"] for call in _calls(shell_setup, "apptainer")]
  status = json.loads((Path(arguments[5]) / "status.json").read_text())
  for name, value, value_type in PPO_CONTROLS:
    option = "--" + name.replace("_", "-")
    assert training[training.index(option) + 1] == value
    assert all(option not in args for args in calls if args != training)
    recorded = status[name + "_override"]
    assert type(recorded) is value_type
    assert recorded == pytest.approx(value_type(value))
  assert "--freeze-actor-normalizer" not in training
  assert "--freeze-normalizers-after-warmup" not in training
  assert "--no-freeze-normalizers-after-warmup" not in training
  assert status["freeze_normalizers_after_warmup_override"] is None
  assert checkpoint.read_bytes() == b"preserve PPO input checkpoint"


@pytest.mark.parametrize(
  "name,value",
  [("num_steps_per_env", value) for value in ("", "0", "-1", "1.5")]
  + [("discount_factor", value) for value in ("", "0", "1.001", "-0.1", "nan", "inf")]
  + [("entropy_coefficient", value) for value in ("", "-0.01", "nan", "inf")]
  + [("desired_kl", value) for value in ("", "0", "-0.01", "nan", "inf")]
  + [("num_mini_batches", value) for value in ("", "0", "-1", "1.5")]
  + [("save_interval", value) for value in ("", "0", "-1", "1.5")]
  + [("nominal_anchor_fraction", value) for value in ("", "-0.01", "1", "nan", "inf")]
  + [("reference_critic_warmup_iterations", value) for value in ("", "-1", "1.5")],
)
def test_invalid_ppo_controls_rejected_before_submission(shell_setup, name, value):
  checkpoint = shell_setup["scratch"] / "PPO input.pt"
  checkpoint.write_bytes(b"mock input checkpoint")
  result = _submit(
    shell_setup,
    "--stage",
    "mount-reference",
    "--checkpoint",
    str(checkpoint),
    "--" + name.replace("_", "-"),
    value,
  )
  assert result.returncode == 2
  assert not _calls(shell_setup, "sbatch")


@pytest.mark.parametrize(
  "index,value",
  [
    (13, "0"),
    (14, "0"),
    (15, "-1"),
    (16, "0"),
    (17, "0"),
    (18, "0"),
    (19, "1"),
    (20, "-1"),
  ],
)
def test_batch_rejects_invalid_ppo_controls_before_container(shell_setup, index, value):
  _, arguments = _reference_run(shell_setup)
  arguments[index] = value
  result = _batch(shell_setup, arguments)
  assert result.returncode == 2
  assert not _calls(shell_setup, "apptainer")


@pytest.mark.parametrize("stage", ["settle", "one-foot", "mount"])
@pytest.mark.parametrize(
  "option,value",
  [
    ("--nominal-anchor-fraction", "0.25"),
    ("--reference-critic-warmup-iterations", "32"),
  ],
)
def test_nonzero_reference_training_controls_rejected_for_original_stages(
  shell_setup, stage, option, value
):
  checkpoint = shell_setup["scratch"] / "original input.pt"
  checkpoint.write_bytes(b"mock original checkpoint")
  result = _submit(
    shell_setup, "--stage", stage, "--checkpoint", str(checkpoint), option, value
  )
  assert result.returncode == 2
  assert not _calls(shell_setup, "sbatch")


@pytest.mark.parametrize("stage", ["settle", "one-foot", "mount"])
def test_zero_reference_controls_and_numeric_endpoints_work_on_original_stages(
  shell_setup, stage
):
  options = [
    "--stage",
    stage,
    "--discount-factor",
    "1",
    "--entropy-coefficient",
    "0",
    "--nominal-anchor-fraction",
    "0",
    "--reference-critic-warmup-iterations",
    "0",
  ]
  if stage != "settle":
    checkpoint = shell_setup["scratch"] / "original input.pt"
    checkpoint.write_bytes(b"mock original checkpoint")
    options.extend(["--checkpoint", str(checkpoint)])
  result = _submit(shell_setup, *options)
  assert result.returncode == 0, result.stderr
  arguments = _batch_arguments(_calls(shell_setup, "sbatch")[-1])
  batch = _batch(shell_setup, arguments)
  assert batch.returncode == 0, (batch.stdout, batch.stderr)
  (training,) = _ppo_calls(shell_setup)
  for option, value in (
    ("--discount-factor", "1"),
    ("--entropy-coefficient", "0"),
    ("--nominal-anchor-fraction", "0"),
    ("--reference-critic-warmup-iterations", "0"),
  ):
    assert training[training.index(option) + 1] == value
  status = json.loads((Path(arguments[5]) / "status.json").read_text())
  assert status["discount_factor_override"] == 1.0
  assert status["entropy_coefficient_override"] == 0.0
  assert status["nominal_anchor_fraction_override"] == 0.0
  assert status["reference_critic_warmup_iterations_override"] == 0


@pytest.mark.parametrize(
  "option,expected,warmup",
  [
    ("--freeze-normalizers-after-warmup", True, "0"),
    ("--no-freeze-normalizers-after-warmup", False, "32"),
  ],
)
def test_reference_normalizer_freeze_override_is_tristate_and_training_only(
  shell_setup, option, expected, warmup
):
  checkpoint = shell_setup["scratch"] / "calibrated reference.pt"
  checkpoint.write_bytes(b"mock calibrated checkpoint")
  result = _submit(
    shell_setup,
    "--stage",
    "mount-reference",
    "--checkpoint",
    str(checkpoint),
    "--reference-critic-warmup-iterations",
    warmup,
    option,
  )
  assert result.returncode == 0, result.stderr
  arguments = _batch_arguments(_calls(shell_setup, "sbatch")[-1])
  assert arguments[21] == ("1" if expected else "0")
  batch = _batch(shell_setup, arguments)
  assert batch.returncode == 0, (batch.stdout, batch.stderr)
  (training,) = _ppo_calls(shell_setup)
  assert option in training
  opposite = (
    "--no-freeze-normalizers-after-warmup"
    if expected
    else "--freeze-normalizers-after-warmup"
  )
  assert opposite not in training
  calls = [call["python_args"] for call in _calls(shell_setup, "apptainer")]
  assert all(option not in args for args in calls if args != training)
  status = json.loads((Path(arguments[5]) / "status.json").read_text())
  assert status["freeze_normalizers_after_warmup_override"] is expected


@pytest.mark.parametrize("stage", ["settle", "one-foot", "mount"])
@pytest.mark.parametrize(
  "option",
  ["--freeze-normalizers-after-warmup", "--no-freeze-normalizers-after-warmup"],
)
def test_after_warmup_freeze_overrides_rejected_for_original_stages(
  shell_setup, stage, option
):
  checkpoint = shell_setup["scratch"] / "original input.pt"
  checkpoint.write_bytes(b"mock original checkpoint")
  result = _submit(
    shell_setup, "--stage", stage, "--checkpoint", str(checkpoint), option
  )
  assert result.returncode == 2
  assert not _calls(shell_setup, "sbatch")


@pytest.mark.parametrize("value", ["0", "1", "invalid"])
def test_batch_rejects_after_warmup_freeze_on_original_stage(shell_setup, value):
  assert _submit(shell_setup).returncode == 0
  arguments = _batch_arguments(_calls(shell_setup, "sbatch")[-1])
  arguments[21] = value
  result = _batch(shell_setup, arguments)
  assert result.returncode == 2
  assert not _calls(shell_setup, "apptainer")


def test_nonzero_critic_warmup_rejects_frozen_actor_normalizer(shell_setup):
  checkpoint = shell_setup["scratch"] / "reference input.pt"
  checkpoint.write_bytes(b"mock reference checkpoint")
  result = _submit(
    shell_setup,
    "--stage",
    "mount-reference",
    "--checkpoint",
    str(checkpoint),
    "--reference-critic-warmup-iterations",
    "32",
    "--freeze-actor-normalizer",
  )
  assert result.returncode == 2
  assert not _calls(shell_setup, "sbatch")


def test_batch_rejects_nonzero_warmup_with_frozen_actor_normalizer(shell_setup):
  _, arguments = _reference_run(shell_setup)
  arguments[9] = "1"
  arguments[20] = "32"
  result = _batch(shell_setup, arguments)
  assert result.returncode == 2
  assert not _calls(shell_setup, "apptainer")


def test_zero_critic_warmup_preserves_existing_actor_freeze_option(shell_setup):
  checkpoint = shell_setup["scratch"] / "calibrated reference.pt"
  checkpoint.write_bytes(b"mock calibrated checkpoint")
  result = _submit(
    shell_setup,
    "--stage",
    "mount-reference",
    "--checkpoint",
    str(checkpoint),
    "--reference-critic-warmup-iterations",
    "0",
    "--freeze-actor-normalizer",
  )
  assert result.returncode == 0, result.stderr
  arguments = _batch_arguments(_calls(shell_setup, "sbatch")[-1])
  batch = _batch(shell_setup, arguments)
  assert batch.returncode == 0, (batch.stdout, batch.stderr)
  (training,) = _ppo_calls(shell_setup)
  assert "--freeze-actor-normalizer" in training
  assert training[training.index("--reference-critic-warmup-iterations") + 1] == "0"


@pytest.mark.parametrize("existing", ["status", "train", "slurm_restart"])
def test_batch_refuses_restart_without_overwriting_prior_evidence(
  shell_setup, existing
):
  assert _submit(shell_setup).returncode == 0
  arguments = _batch_arguments(_calls(shell_setup, "sbatch")[-1])
  run = Path(arguments[4])
  if existing == "status":
    (run / "status.json").write_text('{"status":"preserve original"}\n')
  elif existing == "train":
    (run / "train").mkdir()
    (run / "train/model_100.pt").write_bytes(b"preserve partial training")
  else:
    shell_setup["env"]["SLURM_RESTART_COUNT"] = "1"
  result = _batch(shell_setup, arguments)
  assert result.returncode == 2
  assert not _calls(shell_setup, "apptainer")
  if existing == "status":
    assert (run / "status.json").read_text() == '{"status":"preserve original"}\n'
  elif existing == "train":
    assert (run / "train/model_100.pt").read_bytes() == b"preserve partial training"
    assert not (run / "status.json").exists()
  else:
    assert not (run / "status.json").exists()
