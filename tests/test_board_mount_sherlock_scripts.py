"""Local shell-contract checks; scheduler, container and GPU calls are mocked.

Run without simulator imports: pytest --noconftest tests/test_board_mount_sherlock_scripts.py
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SUBMIT = ROOT / "skateboard/sherlock/submit_board_mount.sh"
BATCH = ROOT / "skateboard/sherlock/board_mount.sbatch"
STAGES = {
  "settle_fixed": ("board-settle-fixed", "Mjlab-SkateSplit-MountBoardSettle-Pupper-v3"),
  "one_foot_fixed": (
    "board-one-foot-fixed",
    "Mjlab-SkateSplit-MountBoardOneFoot-Pupper-v3",
  ),
  "floor_fixed": ("board-floor-fixed", "Mjlab-SkateSplit-MountBoardFixed-Pupper-v3"),
  "floor_free": ("board-floor-free", "Mjlab-SkateSplit-MountBoard-Pupper-v3"),
}


def _sha(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def _executable(path: Path, source: str) -> None:
  path.write_text(f"#!{sys.executable}\n" + textwrap.dedent(source))
  path.chmod(0o755)


def _pack(setup, *, files=None, manifest=None, extra=(), include_manifest=True):
  files = dict(setup["files"] if files is None else files)
  if manifest is None:
    manifest = json.dumps(
      {
        "sha256": {
          name: hashlib.sha256(data).hexdigest() for name, data in files.items()
        }
      }
    ).encode()
  if include_manifest:
    files["source-manifest.json"] = manifest
  with tarfile.open(setup["source_archive"], "w:gz") as archive:
    for name, data in files.items():
      member = tarfile.TarInfo(name)
      member.size = len(data)
      archive.addfile(member, io.BytesIO(data))
    for member, data in extra:
      archive.addfile(member, io.BytesIO(data) if data else None)
  setup["source_sha"] = _sha(setup["source_archive"])


@pytest.fixture
def board_shell(tmp_path):
  mock_bin = tmp_path / "mock-bin"
  mock_bin.mkdir()
  scratch = tmp_path / "scratch"
  env_dir = scratch / "skate/venv_c"
  (env_dir / "bin").mkdir(parents=True)
  (env_dir / "bin/python").symlink_to("/opt/conda/bin/python")
  (scratch / "skate/pytorch.sif").write_text("mock image")
  local = tmp_path / "node-local"
  local.mkdir()
  calls = tmp_path / "calls.jsonl"
  _executable(
    mock_bin / "sbatch",
    """
    import json, os, sys
    with open(os.environ['MOCK_CALLS'], 'a') as stream:
        stream.write(json.dumps({'program': 'sbatch', 'args': sys.argv[1:]}) + '\\n')
    print('45678')
  """,
  )
  _executable(mock_bin / "hostname", "print('mock-compute-node')")
  _executable(mock_bin / "sh_quota", "print('mock quota: room available')")
  _executable(
    mock_bin / "apptainer",
    """
    import json, os, pathlib, sys
    args = sys.argv[1:]
    i = next(i for i, arg in enumerate(args) if arg.endswith('/bin/python'))
    command = args[i + 1:]
    with open(os.environ['MOCK_CALLS'], 'a') as stream:
        stream.write(json.dumps({'program': 'apptainer', 'args': args,
                                'python_args': command}) + '\\n')
    if command[0] == '-':
        sys.stdin.read()
        if len(command) > 1:
            pathlib.Path(command[1]).write_text('{"gpu": "mock"}')
        sys.exit(0)
    assert command[0] == '-m', command
    module = command[1]
    def value(flag): return command[command.index(flag) + 1]
    if module == 'mjlab.scripts.export_pupper_policy':
        code = int(os.environ.get('MOCK_EXPORT_EXIT', '0'))
        if not code:
            pathlib.Path(value('--output')).write_text('{"policy": "mock public export"}')
        sys.exit(code)
    if module == 'skateboard.tools.train_board_mount':
        output = pathlib.Path(value('--output-dir'))
        output.mkdir(parents=True, exist_ok=True)
        if '--smoke-test' in command:
            (output / 'smoke.json').write_text('{"smoke": true}')
            sys.exit(0)
        initial = '--initialize-only' in command
        name = 'model_0.pt' if initial else 'model_50.pt'
        checkpoint = output / name
        checkpoint.write_bytes(b'mock completed checkpoint')
        durable = pathlib.Path(value('--checkpoint-archive-dir'))
        durable.mkdir(parents=True, exist_ok=True)
        temporary = durable / (name + '.tmp')
        temporary.write_bytes(checkpoint.read_bytes())
        temporary.replace(durable / name)
        if not initial:
            failure = os.environ.get('MOCK_DURABLE_CHECKPOINT')
            if failure == 'missing':
                (durable / name).unlink()
            elif failure == 'mismatch':
                (durable / name).write_bytes(b'incomplete checkpoint')
        (output / 'policy.json').write_text('{"policy": "mock"}')
        (output / 'run.json').write_text(json.dumps({'stage': value('--stage'),
                                                   'checkpoint_output': str(checkpoint)}))
        if not initial and os.environ.get('MOCK_ARCHIVE_FAILURE'):
            with (output.parent / 'oversized.json').open('wb') as stream:
                stream.truncate(64 * 1024**2)
        if not initial and os.environ.get('MOCK_TRAIN_SIGTERM'):
            import signal
            os.kill(os.getppid(), signal.SIGTERM)
        sys.exit(0 if initial else int(os.environ.get('MOCK_TRAIN_EXIT', '0')))
    if module == 'skateboard.tools.mount_audit':
        output = pathlib.Path(value('--output'))
        prefix = {'input_audit.json': 'MOCK_INPUT_RANDOM',
                  'input_nominal_audit.json': 'MOCK_INPUT_NOMINAL',
                  'audit.json': 'MOCK_FINAL_RANDOM',
                  'nominal_audit.json': 'MOCK_FINAL_NOMINAL'}[output.name]
        code = int(os.environ.get(prefix + '_EXIT', '0'))
        if os.environ.get(prefix + '_NO_REPORT'):
            sys.exit(code)
        verdict = 'PASS' if code == 0 else 'FAIL'
        trials = int(value('--num-envs'))
        tasks = {'board-settle-fixed': 'Mjlab-SkateSplit-MountBoardSettle-Pupper-v3',
                 'board-one-foot-fixed': 'Mjlab-SkateSplit-MountBoardOneFoot-Pupper-v3',
                 'board-floor-fixed': 'Mjlab-SkateSplit-MountBoardFixed-Pupper-v3',
                 'board-floor-free': 'Mjlab-SkateSplit-MountBoard-Pupper-v3'}
        report = {'stage': value('--stage'), 'task': tasks[value('--stage')],
                  'policy': value('--policy'), 'seed': int(value('--seed')),
                  'criterion': value('--criterion'),
                  'entry_protocol': {'nominal': '--nominal' in command},
                  'metrics': {'verdict': verdict, 'physical_verdict': verdict,
                    'criterion': value('--criterion'), 'num_trials': trials,
                    'strict_physical_accepted_trials': int(os.environ.get(prefix + '_STRICT', str(trials if code == 0 else 0))),
                    'joint_limit_trials': int(os.environ.get(prefix + '_LIMITS', '0')),
                    'torque_saturated_fraction_per_trial': [float(os.environ.get(prefix + '_SATURATION', '0'))] * trials}}
        invalid = os.environ.get(prefix + '_INVALID')
        if invalid == 'malformed':
            output.write_text('not JSON')
            sys.exit(code)
        if invalid in ('stage', 'task', 'policy', 'criterion'):
            report[invalid] = 'mismatch'
        elif invalid == 'seed':
            report['seed'] += 1
        elif invalid == 'trials':
            report['metrics']['num_trials'] -= 1
        elif invalid == 'nominal':
            report['entry_protocol']['nominal'] = not report['entry_protocol']['nominal']
        elif invalid == 'diagnostics':
            del report['metrics']['strict_physical_accepted_trials']
        output.write_text(json.dumps(report))
        mutate = os.environ.get(prefix + '_MUTATE_INPUT')
        if mutate:
            record = json.loads((output.parent / 'input_policy_provenance.json').read_text())
            pathlib.Path(record[mutate]).write_text('changed after audit')
        sys.exit(code)
    raise RuntimeError('Unexpected module ' + module)
  """,
  )
  environment = {
    key: value
    for key, value in os.environ.items()
    if not key.startswith("MOCK_")
    and key not in ("MOUNT_IMAGE", "MOUNT_ENVIRONMENT", "SLURM_RESTART_COUNT")
  }
  environment.update(
    PATH=str(mock_bin) + os.pathsep + os.environ["PATH"],
    SCRATCH=str(scratch),
    L_SCRATCH_JOB=str(local),
    GROUP_HOME=str(tmp_path / "group-home"),
    SLURM_JOB_ID="45678",
    SLURM_CPUS_PER_TASK="4",
    CUDA_VISIBLE_DEVICES="GPU-allocated",
    MOCK_CALLS=str(calls),
  )
  setup = {
    "source_archive": tmp_path / "source archive;literal$.tar.gz",
    "scratch": scratch,
    "local": local,
    "durable": tmp_path / "persistent",
    "calls": calls,
    "env": environment,
    "files": {
      "skateboard/tools/train_board_mount.py": b"# mocked trainer\n",
      "skateboard/tools/mount_audit.py": b"# mocked audit\n",
      "skateboard/sherlock/board_mount.sbatch": BATCH.read_bytes(),
      "skateboard/sherlock/submit_board_mount.sh": SUBMIT.read_bytes(),
      "skateboard/policies/split_steer_v6_max0.3_policy.json": b"{}\n",
      "src/asset.txt": b"materialized source asset\n",
    },
  }
  _pack(setup)
  return setup


def _calls(setup, program):
  return (
    [
      record
      for line in setup["calls"].read_text().splitlines()
      if (record := json.loads(line))["program"] == program
    ]
    if setup["calls"].exists()
    else []
  )


def _submit(setup, *options):
  return subprocess.run(
    [
      "bash",
      str(SUBMIT),
      "--source-archive",
      str(setup["source_archive"]),
      "--source-sha256",
      setup["source_sha"],
      "--output-root",
      str(setup["scratch"] / "runs"),
      "--archive-root",
      str(setup["durable"]),
      *options,
    ],
    env=setup["env"],
    text=True,
    capture_output=True,
    check=False,
  )


def _arguments(setup):
  args = _calls(setup, "sbatch")[-1]["args"]
  index = next(i for i, arg in enumerate(args) if arg.endswith("/board_mount.sbatch"))
  return args[index + 1 :]


def _batch(setup, arguments):
  return subprocess.run(
    ["bash", str(BATCH), *arguments],
    env=setup["env"],
    text=True,
    capture_output=True,
    check=False,
  )


def _commands(setup, module):
  return [
    call["python_args"]
    for call in _calls(setup, "apptainer")
    if call["python_args"][:2] == ["-m", module]
  ]


def _training(setup):
  return [
    call
    for call in _commands(setup, "skateboard.tools.train_board_mount")
    if "--smoke-test" not in call and "--initialize-only" not in call
  ]


def _checkpoint(setup):
  path = setup["scratch"] / "resume checkpoint.pt"
  path.write_bytes(b"immutable resume checkpoint")
  return path


@pytest.mark.parametrize("partition", [None, "owners,gpu"])
def test_default_submission_and_fresh_pipeline_are_reproducible(board_shell, partition):
  options = [] if partition is None else ["--partition", partition]
  result = _submit(board_shell, *options)
  assert result.returncode == 0, result.stderr
  submitted = _calls(board_shell, "sbatch")[-1]["args"]
  assert "--partition=" + (partition or "gpu") in submitted
  assert "--no-requeue" in submitted
  arguments = _arguments(board_shell)
  assert arguments[:2] == [
    str(board_shell["source_archive"]),
    board_shell["source_sha"],
  ]
  assert arguments[2:10] == ["settle_fixed", "500", "2048", "10", "50", "", "", ""]
  result = _batch(board_shell, arguments)
  assert result.returncode == 0, (result.stdout, result.stderr)
  run, durable = Path(arguments[10]), Path(arguments[11])
  source = board_shell["local"] / "board_mount/source"
  for name, content in board_shell["files"].items():
    assert (source / name).read_bytes() == content
  assert _sha(board_shell["source_archive"]) == board_shell["source_sha"]
  (training,) = _training(board_shell)
  assert training[training.index("--checkpoint") + 1] == str(
    run / "baseline/model_0.pt"
  )
  assert training[training.index("--checkpoint-archive-dir") + 1] == str(
    durable / "checkpoints"
  )
  assert "--easier-start-fraction" not in training
  assert not _commands(board_shell, "mjlab.scripts.export_pupper_policy")
  for call in _calls(board_shell, "apptainer"):
    assert "CUDA_VISIBLE_DEVICES=GPU-allocated" in call["args"]
    assert f"PYTHONPATH={source}/src:{source}" in call["args"]
    assert f"{source}:{source}:ro" in call["args"]
  status = json.loads((durable / "status.json").read_text())
  assert status["status"] == "trained_audited"
  assert status["training_completed"] is True and status["audits_completed"] is True
  assert status["stage_gate"]["diagnostic_gate_passed"] is True
  assert status["source_archive_sha256"] == board_shell["source_sha"]
  assert status["easier_start_fraction_override"] is None
  assert status["qualified"] is False and status["hardware_ready"] is False
  assert status["automatic_stage_advancement"] is False
  assert status["handoff"] == "not_evaluated"
  hashes = json.loads((durable / "artifact-manifest.json").read_text())["sha256"]
  for name in (
    "checkpoints/baseline/model_0.pt",
    "checkpoints/model_50.pt",
    "input_audit.json",
    "input_nominal_audit.json",
    "audit.json",
    "nominal_audit.json",
  ):
    assert hashes[name] == _sha(durable / name)


def test_dry_run_does_not_submit_or_create_run(board_shell):
  result = _submit(board_shell, "--dry-run")
  assert result.returncode == 0, result.stderr
  assert not _calls(board_shell, "sbatch")
  assert not (board_shell["scratch"] / "runs").exists()
  assert not board_shell["durable"].exists()


@pytest.mark.parametrize("stage", ["one_foot_fixed", "floor_fixed", "floor_free"])
def test_later_stages_require_checkpoint(board_shell, stage):
  result = _submit(board_shell, "--stage", stage)
  assert result.returncode != 0
  assert not _calls(board_shell, "sbatch")


@pytest.mark.parametrize("stage", list(STAGES)[1:])
def test_resume_preserves_stage_hash_and_optional_controls(board_shell, stage):
  checkpoint = _checkpoint(board_shell)
  digest = _sha(checkpoint)
  result = _submit(
    board_shell,
    "--stage",
    stage,
    "--checkpoint",
    str(checkpoint),
    "--checkpoint-sha256",
    digest,
    "--seed",
    "11",
    "--iterations",
    "160",
    "--num-envs",
    "64",
    "--save-interval",
    "32",
    "--easier-start-fraction",
    "0.25",
  )
  assert result.returncode == 0, result.stderr
  arguments = _arguments(board_shell)
  result = _batch(board_shell, arguments)
  assert result.returncode == 0, (result.stdout, result.stderr)
  (training,) = _training(board_shell)
  for flag, value in (
    ("--stage", stage),
    ("--checkpoint", str(checkpoint)),
    ("--seed", "11"),
    ("--iterations", "160"),
    ("--num-envs", "64"),
    ("--save-interval", "32"),
    ("--easier-start-fraction", "0.25"),
  ):
    assert training[training.index(flag) + 1] == value
  assert all(
    "--easier-start-fraction" not in command
    for command in _commands(board_shell, "skateboard.tools.train_board_mount")
    if command != training
  )
  (export,) = _commands(board_shell, "mjlab.scripts.export_pupper_policy")
  assert export[2] == STAGES[stage][1]
  assert not any(
    "--initialize-only" in command
    for command in _commands(board_shell, "skateboard.tools.train_board_mount")
  )
  audits = _commands(board_shell, "skateboard.tools.mount_audit")
  assert len(audits) == 4
  assert all(
    command[command.index("--stage") + 1] == STAGES[stage][0] for command in audits
  )
  assert all(command[command.index("--seed") + 1] == "11" for command in audits)
  assert _sha(checkpoint) == digest
  status = json.loads((Path(arguments[11]) / "status.json").read_text())
  assert status["checkpoint_sha256"] == digest
  assert status["easier_start_fraction_override"] == 0.25


@pytest.mark.parametrize(
  "option,value",
  [
    ("--stage", "mount"),
    ("--partition", "owners"),
    ("--iterations", "0"),
    ("--num-envs", "0"),
    ("--seed", "-1"),
    ("--save-interval", "0"),
    ("--easier-start-fraction", ""),
    ("--easier-start-fraction", "nan"),
    ("--easier-start-fraction", "inf"),
    ("--easier-start-fraction", "1"),
    ("--easier-start-fraction", "-0.1"),
    ("--easier-start-fraction", "0.25"),
  ],
)
def test_invalid_submission_is_rejected_before_scheduler(board_shell, option, value):
  result = _submit(board_shell, option, value)
  assert result.returncode != 0
  assert not _calls(board_shell, "sbatch")


@pytest.mark.parametrize(
  "case", ["missing_hash", "missing_path", "mismatch", "bad_hash", "extension"]
)
def test_checkpoint_identity_requires_matching_path_and_hash(board_shell, case):
  checkpoint = _checkpoint(board_shell)
  options = ["--checkpoint", str(checkpoint), "--checkpoint-sha256", _sha(checkpoint)]
  if case == "missing_hash":
    options = options[:2]
  elif case == "missing_path":
    options = options[2:]
  elif case == "mismatch":
    options[-1] = "0" * 64
  elif case == "bad_hash":
    options[-1] = "invalid"
  else:
    other = checkpoint.with_suffix(".json")
    checkpoint.rename(other)
    options[1] = str(other)
  result = _submit(board_shell, *options)
  assert result.returncode != 0
  assert not _calls(board_shell, "sbatch")


def test_source_archive_hash_is_checked_before_submission(board_shell):
  result = _submit(board_shell, "--source-sha256", "0" * 64)
  assert result.returncode != 0
  assert not _calls(board_shell, "sbatch")


@pytest.mark.parametrize("input_name", ["source", "checkpoint"])
def test_changed_input_after_submission_stops_before_container(board_shell, input_name):
  checkpoint = _checkpoint(board_shell)
  result = _submit(
    board_shell,
    "--checkpoint",
    str(checkpoint),
    "--checkpoint-sha256",
    _sha(checkpoint),
  )
  assert result.returncode == 0, result.stderr
  arguments = _arguments(board_shell)
  target = board_shell["source_archive"] if input_name == "source" else checkpoint
  with target.open("ab") as stream:
    stream.write(b"changed")
  result = _batch(board_shell, arguments)
  assert result.returncode != 0
  assert not _calls(board_shell, "apptainer")


@pytest.mark.parametrize(
  "problem",
  [
    "missing_manifest",
    "stale",
    "unlisted",
    "missing_required",
    "batch_mismatch",
    "duplicate_key",
  ],
)
def test_source_manifest_must_cover_verified_immutable_snapshot(board_shell, problem):
  files = dict(board_shell["files"])
  manifest = json.dumps(
    {"sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}}
  ).encode()
  if problem == "stale":
    files["src/asset.txt"] = b"changed"
  elif problem == "unlisted":
    files["src/unlisted.txt"] = b"extra"
  elif problem == "missing_required":
    del files["skateboard/tools/train_board_mount.py"]
    manifest = None
  elif problem == "batch_mismatch":
    files["skateboard/sherlock/board_mount.sbatch"] += b"# different snapshot\n"
    manifest = None
  elif problem == "duplicate_key":
    manifest = b'{"sha256": {}, "sha256": {}}'
  _pack(
    board_shell,
    files=files,
    manifest=manifest,
    include_manifest=problem != "missing_manifest",
  )
  assert _submit(board_shell).returncode == 0
  arguments = _arguments(board_shell)
  result = _batch(board_shell, arguments)
  assert result.returncode != 0
  assert not _calls(board_shell, "apptainer")
  assert (
    json.loads((Path(arguments[11]) / "status.json").read_text())["status"] == "failed"
  )


@pytest.mark.parametrize("identity", ["matching", "mismatch", "missing", "directory"])
def test_command_string_launch_verifies_source_without_bash_source(
  board_shell, identity
):
  if identity == "mismatch":
    files = dict(board_shell["files"])
    files["skateboard/sherlock/board_mount.sbatch"] += b"# different snapshot\n"
    _pack(board_shell, files=files)
  assert _submit(board_shell).returncode == 0
  arguments = _arguments(board_shell)
  executing_file = str(BATCH)
  if identity == "missing":
    executing_file = str(board_shell["scratch"] / "missing-batch.sbatch")
  elif identity == "directory":
    executing_file = str(board_shell["scratch"])
  script = (
    "if [[ ${BASH_SOURCE[0]+present} ]]; then exit 91; fi\n"
    "printf 'BASH_SOURCE is unset\\n'\n" + BATCH.read_text()
  )
  result = subprocess.run(
    ["bash", "-c", script, executing_file, *arguments],
    env=board_shell["env"],
    text=True,
    capture_output=True,
    check=False,
  )
  assert "BASH_SOURCE is unset" in result.stdout
  status = json.loads((Path(arguments[11]) / "status.json").read_text())
  if identity == "matching":
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert len(_training(board_shell)) == 1
    assert status["status"] == "trained_audited" and status["audits_completed"] is True
  else:
    assert result.returncode != 0
    assert not _calls(board_shell, "apptainer")
    assert status["status"] == "failed" and status["step"] == "source_verification"
    assert status["training_completed"] is False


@pytest.mark.parametrize(
  "kind", ["traversal", "absolute", "symlink", "hardlink", "duplicate"]
)
def test_unsafe_archive_members_are_rejected_before_container(board_shell, kind):
  name = {
    "traversal": "../escaped.txt",
    "absolute": "/escaped.txt",
    "duplicate": "src/asset.txt",
  }.get(kind, "src/link")
  member = tarfile.TarInfo(name)
  data = b"x"
  member.size = len(data)
  if kind in ("symlink", "hardlink"):
    member.type = tarfile.SYMTYPE if kind == "symlink" else tarfile.LNKTYPE
    member.linkname = "../../escaped.txt"
    member.size = 0
    data = b""
  _pack(board_shell, extra=[(member, data)])
  assert _submit(board_shell).returncode == 0
  result = _batch(board_shell, _arguments(board_shell))
  assert result.returncode != 0
  assert not _calls(board_shell, "apptainer")
  assert not (board_shell["local"] / "board_mount/escaped.txt").exists()


def test_completed_physical_fail_baselines_allow_training_and_are_retained(board_shell):
  assert _submit(board_shell).returncode == 0
  arguments = _arguments(board_shell)
  board_shell["env"].update(MOCK_INPUT_RANDOM_EXIT="1", MOCK_INPUT_NOMINAL_EXIT="1")
  result = _batch(board_shell, arguments)
  assert result.returncode == 0, (result.stdout, result.stderr)
  assert len(_training(board_shell)) == 1
  for name in ("input_audit.json", "input_nominal_audit.json"):
    assert (
      json.loads((Path(arguments[11]) / name).read_text())["metrics"][
        "physical_verdict"
      ]
      == "FAIL"
    )


@pytest.mark.parametrize(
  "failure",
  ["runtime", "missing", "malformed", "stage", "policy", "seed", "trials", "nominal"],
)
def test_invalid_baseline_aborts_before_training_with_durable_evidence(
  board_shell, failure
):
  assert _submit(board_shell).returncode == 0
  arguments = _arguments(board_shell)
  if failure == "runtime":
    board_shell["env"]["MOCK_INPUT_RANDOM_EXIT"] = "7"
  elif failure == "missing":
    board_shell["env"]["MOCK_INPUT_RANDOM_NO_REPORT"] = "1"
  else:
    board_shell["env"]["MOCK_INPUT_RANDOM_INVALID"] = failure
  result = _batch(board_shell, arguments)
  assert result.returncode != 0
  assert not _training(board_shell)
  durable = Path(arguments[11])
  assert (durable / "checkpoints/baseline/model_0.pt").is_file()
  status = json.loads((durable / "status.json").read_text())
  assert status["status"] == "failed" and status["training_completed"] is False


@pytest.mark.parametrize("artifact", ["checkpoint", "policy"])
def test_audited_input_cannot_change_before_training(board_shell, artifact):
  assert _submit(board_shell).returncode == 0
  arguments = _arguments(board_shell)
  board_shell["env"]["MOCK_INPUT_NOMINAL_MUTATE_INPUT"] = artifact
  result = _batch(board_shell, arguments)
  assert result.returncode != 0
  assert "Audited input changed before training" in result.stderr
  assert not _training(board_shell)


def test_training_error_retains_completed_checkpoint_and_status(board_shell):
  assert _submit(board_shell).returncode == 0
  arguments = _arguments(board_shell)
  board_shell["env"]["MOCK_TRAIN_EXIT"] = "7"
  result = _batch(board_shell, arguments)
  assert result.returncode == 7, (result.stdout, result.stderr)
  durable = Path(arguments[11])
  assert (durable / "checkpoints/model_50.pt").is_file()
  status = json.loads((durable / "status.json").read_text())
  assert status["training_completed"] is False and status["audits_completed"] is False
  assert status["status"] == "failed" and status["qualified"] is False


def test_legacy_or_mismatched_checkpoint_export_aborts_with_durable_status(board_shell):
  checkpoint = _checkpoint(board_shell)
  assert (
    _submit(
      board_shell,
      "--stage",
      "one_foot_fixed",
      "--checkpoint",
      str(checkpoint),
      "--checkpoint-sha256",
      _sha(checkpoint),
    ).returncode
    == 0
  )
  arguments = _arguments(board_shell)
  board_shell["env"]["MOCK_EXPORT_EXIT"] = "2"
  result = _batch(board_shell, arguments)
  assert result.returncode == 2, (result.stdout, result.stderr)
  assert not _training(board_shell)
  assert not _commands(board_shell, "skateboard.tools.mount_audit")
  durable = Path(arguments[11])
  status = json.loads((durable / "status.json").read_text())
  assert status["status"] == "failed" and status["step"] == "input_export"
  assert status["training_completed"] is False
  assert (durable / "artifact-manifest.json").is_file()
  assert (durable / "smoke/smoke.json").is_file()


@pytest.mark.parametrize("failure", ["missing", "mismatch"])
def test_final_checkpoint_requires_verified_durable_copy_before_audit(
  board_shell, failure
):
  assert _submit(board_shell).returncode == 0
  arguments = _arguments(board_shell)
  board_shell["env"]["MOCK_DURABLE_CHECKPOINT"] = failure
  result = _batch(board_shell, arguments)
  assert result.returncode != 0
  assert len(_training(board_shell)) == 1
  audits = _commands(board_shell, "skateboard.tools.mount_audit")
  assert len(audits) == 2
  assert all("input_" in command[command.index("--output") + 1] for command in audits)
  durable = Path(arguments[11])
  status = json.loads((durable / "status.json").read_text())
  assert status["status"] == "failed" and status["step"] == "training"
  assert status["training_completed"] is False and status["audits_completed"] is False
  assert (durable / "train/run.json").is_file()
  assert not (durable / "checkpoint_provenance.json").exists()


@pytest.mark.parametrize(
  "problem", ["strict_count", "joint_limits", "saturation", "nominal"]
)
def test_stage_gate_failure_is_diagnostic_and_preserves_outputs(board_shell, problem):
  assert _submit(board_shell).returncode == 0
  arguments = _arguments(board_shell)
  changes = {
    "strict_count": {"MOCK_FINAL_RANDOM_EXIT": "1", "MOCK_FINAL_RANDOM_STRICT": "57"},
    "joint_limits": {
      "MOCK_FINAL_RANDOM_EXIT": "1",
      "MOCK_FINAL_RANDOM_STRICT": "63",
      "MOCK_FINAL_RANDOM_LIMITS": "1",
    },
    "saturation": {
      "MOCK_FINAL_RANDOM_EXIT": "1",
      "MOCK_FINAL_RANDOM_STRICT": "0",
      "MOCK_FINAL_RANDOM_SATURATION": "0.051",
    },
    "nominal": {"MOCK_FINAL_NOMINAL_EXIT": "1"},
  }
  board_shell["env"].update(changes[problem])
  result = _batch(board_shell, arguments)
  assert result.returncode == 1, (result.stdout, result.stderr)
  durable = Path(arguments[11])
  status = json.loads((durable / "status.json").read_text())
  assert status["status"] == "trained_audited"
  assert status["stage_gate"]["diagnostic_gate_passed"] is False
  assert status["qualified"] is False and status["automatic_stage_advancement"] is False
  assert (durable / "train/policy.json").is_file()
  assert (durable / "checkpoints/model_50.pt").is_file()


@pytest.mark.parametrize(
  "contradiction", ["strict_count", "joint_limits", "saturation"]
)
def test_inconsistent_physical_pass_diagnostics_fail_with_checkpoint_retained(
  board_shell, contradiction
):
  assert _submit(board_shell).returncode == 0
  arguments = _arguments(board_shell)
  changes = {
    "strict_count": {"MOCK_FINAL_RANDOM_STRICT": "63"},
    "joint_limits": {"MOCK_FINAL_RANDOM_LIMITS": "1"},
    "saturation": {"MOCK_FINAL_RANDOM_SATURATION": "0.051"},
  }
  board_shell["env"].update(changes[contradiction])
  result = _batch(board_shell, arguments)
  assert result.returncode != 0
  durable = Path(arguments[11])
  status = json.loads((durable / "status.json").read_text())
  assert status["status"] == "failed" and status["step"] == "stage_gate"
  assert status["training_completed"] is True and status["qualified"] is False
  assert (durable / "audit.json").is_file()
  assert (durable / "checkpoints/model_50.pt").is_file()


def test_stage_gate_accepts_documented_boundaries_without_qualification(board_shell):
  assert _submit(board_shell, "--easier-start-fraction", "0").returncode == 0
  arguments = _arguments(board_shell)
  board_shell["env"].update(
    MOCK_FINAL_RANDOM_EXIT="1",
    MOCK_FINAL_RANDOM_STRICT="58",
    MOCK_FINAL_RANDOM_SATURATION="0.05",
  )
  result = _batch(board_shell, arguments)
  assert result.returncode == 1, (result.stdout, result.stderr)
  status = json.loads((Path(arguments[11]) / "status.json").read_text())
  assert status["stage_gate"]["diagnostic_gate_passed"] is True
  assert status["stage_gate"]["random_physical_verdict"] == "FAIL"
  assert status["easier_start_fraction_override"] == 0.0
  assert status["qualified"] is False and status["hardware_ready"] is False


def test_requeue_is_rejected_before_mutating_run(board_shell):
  assert _submit(board_shell).returncode == 0
  arguments = _arguments(board_shell)
  board_shell["env"]["SLURM_RESTART_COUNT"] = "1"
  result = _batch(board_shell, arguments)
  assert result.returncode != 0
  assert not _calls(board_shell, "apptainer")
  assert not Path(arguments[11]).exists()


@pytest.mark.parametrize("root", ["scratch", "local", "run", "symlink"])
def test_durable_storage_cannot_resolve_inside_ephemeral_storage(board_shell, root):
  assert _submit(board_shell).returncode == 0
  arguments = _arguments(board_shell)
  if root == "run":
    target = Path(arguments[10]) / "durable"
  elif root == "symlink":
    alias = board_shell["durable"].parent / "scratch-alias"
    alias.symlink_to(board_shell["scratch"], target_is_directory=True)
    target = alias / "durable"
  else:
    target = board_shell[root] / "durable"
  arguments[11] = str(target)
  result = _batch(board_shell, arguments)
  assert result.returncode != 0
  assert not _calls(board_shell, "apptainer")
  assert not target.exists()
  assert not (board_shell["local"] / "board_mount").exists()


def test_archive_failure_is_visible_and_preserves_durable_checkpoint(board_shell):
  assert _submit(board_shell).returncode == 0
  arguments = _arguments(board_shell)
  board_shell["env"]["MOCK_ARCHIVE_FAILURE"] = "1"
  result = _batch(board_shell, arguments)
  assert result.returncode == 1, (result.stdout, result.stderr)
  run, durable = Path(arguments[10]), Path(arguments[11])
  for directory in (run, durable):
    status = json.loads((directory / "status.json").read_text())
    assert status["status"] == "artifact_archive_failed" and status["step"] == "archive"
  assert (durable / "checkpoints/model_50.pt").read_bytes() == (
    run / "train/model_50.pt"
  ).read_bytes()


def test_preemption_preserves_checkpoint_and_requires_manual_fresh_resume(board_shell):
  assert _submit(board_shell).returncode == 0
  arguments = _arguments(board_shell)
  board_shell["env"]["MOCK_TRAIN_SIGTERM"] = "1"
  result = _batch(board_shell, arguments)
  assert result.returncode == 143, (result.stdout, result.stderr)
  durable = Path(arguments[11])
  status = json.loads((durable / "status.json").read_text())
  assert status["status"] == "interrupted" and status["step"] == "training"
  assert status["automatic_requeue"] is False and status["training_completed"] is False
  assert len(_calls(board_shell, "sbatch")) == 1
  assert len(_commands(board_shell, "skateboard.tools.mount_audit")) == 2
  hashes = json.loads((durable / "artifact-manifest.json").read_text())["sha256"]
  assert hashes["checkpoints/model_50.pt"] == _sha(durable / "checkpoints/model_50.pt")
