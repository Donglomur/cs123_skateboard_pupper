"""Local shell-contract checks; scheduler, container and GPU calls are mocked.

Run without simulator imports: pytest --noconftest tests/test_board_mount_sherlock_scripts.py
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import io
import json
import os
import subprocess
import sys
import tarfile
import textwrap
from pathlib import Path
from types import ModuleType, SimpleNamespace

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

BOOTSTRAP_HELPER = textwrap.dedent("""\
import hashlib, json, os, pathlib, shutil, sys

command = sys.argv[1:]
phase = command[0]
def value(flag):
    return command[command.index(flag) + 1]
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
run = pathlib.Path(value('--run-dir'))
durable = pathlib.Path(value('--durable-dir'))
with open(os.environ['MOCK_CALLS'], 'a') as stream:
    stream.write(json.dumps({'program': 'bootstrap', 'phase': phase,
                            'args': command}) + '\\n')
(run / 'bootstrap-status.json').write_text(json.dumps({'phase': phase}))
code = int(os.environ.get('MOCK_BOOTSTRAP_' + phase.upper().replace('-', '_') + '_EXIT', '0'))
if phase == 'check':
    for flag in ('--config', '--checkpoint', '--policy'):
        assert digest(pathlib.Path(value(flag))) == value(flag + '-sha256')
    sys.exit(code)

root = run / 'bootstrap'
target = durable / 'bootstrap'
root.mkdir(parents=True, exist_ok=True)
target.mkdir(parents=True, exist_ok=True)
if phase == 'prepare':
    bc = root / 'bc'
    bc.mkdir(parents=True)
    (bc / 'model_bc.pt').write_bytes(b'mock verified BC checkpoint')
    (bc / 'policy.json').write_text('{"policy": "mock BC export"}')
    (bc / 'report.json').write_text('{"bootstrap": "mock complete"}')
    randomized = root / 'randomized'
    randomized.mkdir()
    (randomized / 'eligible.npz').write_bytes(b'mock eligible demonstration arrays')
    (randomized / 'rejected.npz').write_bytes(b'mock rejected demonstration arrays')
    (randomized / 'manifest.json').write_text('{"worlds": 32}')
    (root / 'nominal').mkdir()
    (root / 'nominal/manifest.json').write_text('{"worlds": 1}')
    (root / 'canonical').mkdir()
    shutil.copyfile(value('--checkpoint'), root / 'canonical/model_498.pt')
    shutil.copyfile(value('--policy'), root / 'canonical/policy.json')
    if os.environ.get('MOCK_BOOTSTRAP_LARGE'):
        with (root / 'demonstrations.npz').open('wb') as stream:
            stream.truncate(65 * 1024**2)
    result = {'checkpoint': str(bc / 'model_bc.pt'),
              'checkpoint_sha256': digest(bc / 'model_bc.pt'),
              'policy': str(bc / 'policy.json'),
              'policy_sha256': digest(bc / 'policy.json')}
    invalid = os.environ.get('MOCK_BOOTSTRAP_RESULT_INVALID')
    if invalid == 'checkpoint_hash':
        result['checkpoint_sha256'] = '0' * 64
    elif invalid == 'policy_hash':
        result['policy_sha256'] = '0' * 64
    elif invalid == 'checkpoint_path':
        result['checkpoint'] = value('--checkpoint')
        result['checkpoint_sha256'] = value('--checkpoint-sha256')
    elif invalid == 'policy_path':
        result['policy'] = value('--policy')
        result['policy_sha256'] = value('--policy-sha256')
    if not code and invalid != 'missing':
        (run / 'bootstrap-result.json').write_text(json.dumps(result))
elif phase == 'verify-ppo':
    (root / 'ppo_verification.json').write_text(json.dumps({'verified': not code}))
else:
    raise AssertionError('Unexpected bootstrap phase ' + phase)

hashes = {}
total = 0
for source in root.rglob('*'):
    if source.is_file():
        relative = source.relative_to(root)
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        hashes['bootstrap/' + str(relative)] = digest(destination)
        total += destination.stat().st_size
receipt = {'sha256': hashes, 'total_bytes': total, 'limit_bytes': 268435456}
omitted = os.environ.get('MOCK_BOOTSTRAP_RECEIPT_OMIT')
if omitted:
    del hashes[omitted]
    receipt['total_bytes'] -= (durable / omitted).stat().st_size
mismatch = os.environ.get('MOCK_BOOTSTRAP_RECEIPT_MISMATCH')
if mismatch:
    path = durable / mismatch
    receipt['total_bytes'] -= path.stat().st_size
    path.write_bytes(b'a different but hash-consistent durable artifact')
    hashes[mismatch] = digest(path)
    receipt['total_bytes'] += path.stat().st_size
invalid = os.environ.get('MOCK_BOOTSTRAP_RECEIPT_INVALID')
if invalid == 'hash':
    hashes['bootstrap/bc/model_bc.pt'] = '0' * 64
elif invalid == 'traversal':
    hashes['bootstrap/../outside.pt'] = '0' * 64
elif invalid == 'absolute':
    hashes[str(root / 'bc/model_bc.pt')] = digest(root / 'bc/model_bc.pt')
elif invalid == 'symlink':
    destination = target / 'outside.pt'
    destination.symlink_to(root / 'bc/model_bc.pt')
    hashes['bootstrap/outside.pt'] = digest(destination)
    receipt['total_bytes'] += destination.stat().st_size
elif invalid == 'total':
    receipt['total_bytes'] += 1
elif invalid == 'limit':
    receipt['limit_bytes'] += 1
if invalid != 'missing':
    (run / 'bootstrap-artifacts.json').write_text(json.dumps(receipt))
sys.exit(code)
""").encode()

BOOTSTRAP_REQUIRED_ARTIFACTS = (
  "bootstrap/bc/model_bc.pt",
  "bootstrap/bc/policy.json",
  "bootstrap/bc/report.json",
  "bootstrap/randomized/eligible.npz",
  "bootstrap/randomized/rejected.npz",
  "bootstrap/randomized/manifest.json",
  "bootstrap/nominal/manifest.json",
  "bootstrap/canonical/model_498.pt",
  "bootstrap/canonical/policy.json",
)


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
        output = pathlib.Path(command[1])
        cache_base = pathlib.Path(next(arg.split('=', 1)[1] for arg in args
                                      if arg.startswith('WARP_CACHE_PATH=')))
        if '--verify-warp-cache' in command:
            record = json.loads(output.read_text())
            owner_path = pathlib.Path(record['namespace']) / 'owner.lock'
            assert record['ownership_acquired'] is True
            assert json.loads(owner_path.read_text()) == record['owner']
            code = int(os.environ.get('MOCK_CACHE_VERIFY_EXIT', '0'))
            if code:
                sys.exit(code)
            assert cache_base == pathlib.Path(record['base_dir'])
            kernel = cache_base / record['warp_version']
            assert str(kernel) == record['kernel_dir']
            kernel.mkdir(parents=True, exist_ok=True)
            record['verified_kernel_dir'] = str(kernel)
            output.write_text(json.dumps(record))
        else:
            warp_version = os.environ.get('MOCK_WARP_VERSION', '1.14.0')
            identity = {
                'versions': {'torch': '2.8.0+cu128', 'warp-lang': warp_version + '+cu12',
                             'mujoco-warp': '3.10.0.2'},
                'python_version': '3.12.11', 'torch_cuda': '12.8',
                'warp_toolkit': [12, 8], 'warp_driver': [12, 8],
                'gpu_arch': 'sm89', 'warp_build_sha256': 'a' * 64,
                'distribution_records': {'warp-lang': 'b' * 64, 'mujoco-warp': 'c' * 64},
            }
            identity.update(json.loads(os.environ.get('MOCK_RUNTIME_IDENTITY', '{}')))
            output.write_text(json.dumps({'gpu': 'mock', 'warp_version': warp_version,
                                          'cache_identity': identity}))
        sys.exit(0)
    assert command[0] == '-m', command
    module = command[1]
    def value(flag): return command[command.index(flag) + 1]
    if module == 'skateboard.tools.board_bootstrap_pipeline':
        import runpy
        source = next(arg.split('=', 1)[1].split(':')[-1] for arg in args
                      if arg.startswith('PYTHONPATH='))
        helper = pathlib.Path(source) / 'skateboard/tools/board_bootstrap_pipeline.py'
        sys.argv = [str(helper), *command[2:]]
        runpy.run_path(str(helper), run_name='__main__')
    if module == 'mjlab.scripts.export_pupper_policy':
        code = int(os.environ.get('MOCK_EXPORT_EXIT', '0'))
        if not code:
            pathlib.Path(value('--output')).write_text('{"policy": "mock public export"}')
        sys.exit(code)
    if module == 'skateboard.tools.train_board_mount':
        output = pathlib.Path(value('--output-dir'))
        output.mkdir(parents=True, exist_ok=True)
        if '--smoke-test' in command:
            cache_base = pathlib.Path(next(arg.split('=', 1)[1] for arg in args
                                          if arg.startswith('WARP_CACHE_PATH=')))
            kernel = cache_base / os.environ.get('MOCK_WARP_VERSION', '1.14.0')
            marker = kernel / 'wp_mock_a123456' / 'wp_mock_a123456.sm89.cubin'
            hit = marker.exists()
            marker.parent.mkdir(parents=True, exist_ok=True)
            if not hit:
                marker.write_bytes(b'mock completed compiled kernel')
                marker.with_suffix('.meta').write_text('{}')
            with open(os.environ['MOCK_CALLS'], 'a') as stream:
                stream.write(json.dumps({'program': 'cache_usage', 'marker': str(marker),
                                        'hit': hit}) + '\\n')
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
        replacement = os.environ.get('MOCK_REPLACE_CACHE_OWNER')
        if replacement and output.name == 'nominal_audit.json':
            cache = json.loads((output.parent / 'warp-cache.json').read_text())
            owner_path = pathlib.Path(cache['namespace']) / 'owner.lock'
            owner = json.loads(owner_path.read_text())
            owner[replacement] = 'replacement-owner'
            owner_path.write_text(json.dumps(owner))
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
    and key
    not in (
      "MOUNT_IMAGE",
      "MOUNT_ENVIRONMENT",
      "MOUNT_WARP_CACHE_ROOT",
      "SLURM_RESTART_COUNT",
      "WARP_CACHE_PATH",
    )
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


def _bootstrap_options(setup):
  config = setup["scratch"] / "bootstrap config.json"
  config.write_bytes(
    (ROOT / "skateboard/sherlock/board_bootstrap.study.json").read_bytes()
  )
  policy = setup["scratch"] / "canonical policy.json"
  policy.write_text('{"policy": "canonical input"}')
  checkpoint = _checkpoint(setup)
  setup.update(
    bootstrap_config=config, canonical_policy=policy, canonical_checkpoint=checkpoint
  )
  setup["files"]["skateboard/tools/board_bootstrap_pipeline.py"] = BOOTSTRAP_HELPER
  _pack(setup)
  return [
    "--stage",
    "floor_fixed",
    "--iterations",
    "500",
    "--num-envs",
    "2048",
    "--seed",
    "10",
    "--save-interval",
    "10",
    "--easier-start-fraction",
    "0.2",
    "--checkpoint",
    str(checkpoint),
    "--checkpoint-sha256",
    _sha(checkpoint),
    "--bootstrap-config",
    str(config),
    "--bootstrap-config-sha256",
    _sha(config),
    "--canonical-policy",
    str(policy),
    "--canonical-policy-sha256",
    _sha(policy),
  ]


@pytest.mark.parametrize("partition", [None, "owners,gpu"])
def test_default_submission_and_fresh_pipeline_are_reproducible(board_shell, partition):
  options = [] if partition is None else ["--partition", partition]
  result = _submit(board_shell, *options)
  assert result.returncode == 0, result.stderr
  submitted = _calls(board_shell, "sbatch")[-1]["args"]
  assert "--partition=" + (partition or "gpu") in submitted
  assert "--no-requeue" in submitted
  assert "--constraint=GPU_SKU:A40|GPU_SKU:L40S" in submitted
  arguments = _arguments(board_shell)
  assert len(arguments) == 12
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


def _next_cache_run(setup, arguments, tag="next"):
  local = setup["local"].parent / ("node-local-" + tag)
  local.mkdir()
  setup["env"]["L_SCRATCH_JOB"] = str(local)
  setup["env"]["SLURM_JOB_ID"] = "45679"
  following = list(arguments)
  for index in (10, 11):
    path = Path(arguments[index])
    following[index] = str(path.with_name(path.name + "-" + tag))
  return following


def _cache_record(arguments):
  return json.loads((Path(arguments[10]) / "warp-cache.json").read_text())


@pytest.mark.parametrize("custom_root", [False, True])
def test_persistent_cache_is_bound_only_after_identity_probe_and_archives_provenance(
  board_shell,
  custom_root,
):
  expected_root = board_shell["scratch"] / (
    "custom cache;literal$" if custom_root else "pupper_board_mount/warp_cache"
  )
  if custom_root:
    board_shell["env"]["MOUNT_WARP_CACHE_ROOT"] = str(expected_root)
  assert _submit(board_shell).returncode == 0
  arguments = _arguments(board_shell)
  result = _batch(board_shell, arguments)
  assert result.returncode == 0, (result.stdout, result.stderr)
  cache = _cache_record(arguments)
  namespace = Path(cache["namespace"])
  assert expected_root in namespace.parents
  assert cache["kernel_dir"] == str(Path(cache["base_dir"]) / "1.14.0")
  assert cache["verified_kernel_dir"] == cache["kernel_dir"]
  assert cache["ownership_acquired"] is True
  assert cache["ownership_released"] is True
  assert not (namespace / "owner.lock").exists()
  calls = _calls(board_shell, "apptainer")
  assert calls[0]["python_args"] == ["-", str(Path(arguments[10]) / "runtime.json")]
  assert (
    f"WARP_CACHE_PATH={board_shell['local']}/board_mount/cache/warp" in calls[0]["args"]
  )
  assert f"{namespace}:{namespace}:rw" not in calls[0]["args"]
  assert calls[1]["python_args"] == [
    "-",
    str(Path(arguments[10]) / "warp-cache.json"),
    "--verify-warp-cache",
  ]
  for call in calls[1:]:
    assert f"WARP_CACHE_PATH={cache['base_dir']}" in call["args"]
    assert f"{namespace}:{namespace}:rw" in call["args"]
  durable = Path(arguments[11])
  hashes = json.loads((durable / "artifact-manifest.json").read_text())["sha256"]
  for name in (
    "runtime.json",
    "warp-cache.json",
    "image-identity.json",
    "phase-timings.jsonl",
  ):
    assert hashes[name] == _sha(durable / name)
  timings = [
    json.loads(line)
    for line in (durable / "phase-timings.jsonl").read_text().splitlines()
  ]
  assert timings
  for timing in timings:
    assert {
      "step",
      "status",
      "utc",
      "monotonic_s",
      "elapsed_s",
      "previous_step_elapsed_s",
    } <= timing.keys()
    assert timing["elapsed_s"] >= 0
  image = json.loads((durable / "image-identity.json").read_text())
  assert image["image_sha256"] == _sha(board_shell["scratch"] / "skate/pytorch.sif")
  assert image["receipt_reused"] is False


def test_completed_kernel_cache_survives_fresh_jobs_and_reuses_image_receipt(
  board_shell,
):
  assert _submit(board_shell).returncode == 0
  arguments = _arguments(board_shell)
  first = _batch(board_shell, arguments)
  assert first.returncode == 0, (first.stdout, first.stderr)
  previous = _cache_record(arguments)
  following = _next_cache_run(board_shell, arguments)
  second = _batch(board_shell, following)
  assert second.returncode == 0, (second.stdout, second.stderr)
  current = _cache_record(following)
  assert current["namespace"] == previous["namespace"]
  assert current["owner"]["token"] != previous["owner"]["token"]
  assert current["owner"]["slurm_job_id"] == "45679"
  usage = _calls(board_shell, "cache_usage")
  assert [record["hit"] for record in usage] == [False, True]
  assert usage[0]["marker"] == usage[1]["marker"]
  image = json.loads((Path(following[11]) / "image-identity.json").read_text())
  assert image["receipt_reused"] is True


def test_new_owner_removes_abandoned_build_directories_and_preserves_finished_cache(
  board_shell,
):
  assert _submit(board_shell).returncode == 0
  arguments = _arguments(board_shell)
  first = _batch(board_shell, arguments)
  assert first.returncode == 0, (first.stdout, first.stderr)
  previous = _cache_record(arguments)
  kernel = Path(previous["kernel_dir"])
  abandoned_names = {"wp_mock_a123456_p123_t456", "lto_p321_t654"}
  for name in abandoned_names:
    (kernel / name).mkdir()
    (kernel / name / "partial").write_bytes(b"unfinished")
  marker = Path(_calls(board_shell, "cache_usage")[0]["marker"])
  before = marker.read_bytes()
  following = _next_cache_run(board_shell, arguments)
  second = _batch(board_shell, following)
  assert second.returncode == 0, (second.stdout, second.stderr)
  assert (
    set(_cache_record(following)["removed_abandoned_build_dirs"]) == abandoned_names
  )
  assert all(not (kernel / name).exists() for name in abandoned_names)
  assert marker.read_bytes() == before
  assert [record["hit"] for record in _calls(board_shell, "cache_usage")] == [
    False,
    True,
  ]


@pytest.mark.parametrize(
  "identity_change",
  [
    {"gpu_arch": "sm86"},
    {"warp_build_sha256": "d" * 64},
    {"warp_toolkit": [12, 9]},
    {"warp_driver": [13, 0]},
    {"torch_cuda": "12.9"},
    {"distribution_records": {"warp-lang": "e" * 64}},
  ],
)
def test_changed_runtime_identity_uses_a_distinct_cache_namespace(
  board_shell, identity_change
):
  assert _submit(board_shell).returncode == 0
  arguments = _arguments(board_shell)
  first = _batch(board_shell, arguments)
  assert first.returncode == 0, (first.stdout, first.stderr)
  previous = _cache_record(arguments)
  following = _next_cache_run(board_shell, arguments)
  board_shell["env"]["MOCK_RUNTIME_IDENTITY"] = json.dumps(identity_change)
  second = _batch(board_shell, following)
  assert second.returncode == 0, (second.stdout, second.stderr)
  assert _cache_record(following)["namespace"] != previous["namespace"]
  assert [record["hit"] for record in _calls(board_shell, "cache_usage")] == [
    False,
    False,
  ]


def test_changed_image_with_restored_size_and_mtime_invalidates_hash_receipt(
  board_shell,
):
  assert _submit(board_shell).returncode == 0
  arguments = _arguments(board_shell)
  first = _batch(board_shell, arguments)
  assert first.returncode == 0, (first.stdout, first.stderr)
  previous = _cache_record(arguments)
  image = board_shell["scratch"] / "skate/pytorch.sif"
  before = image.stat()
  image.write_bytes(b"mock imago")
  os.utime(image, ns=(before.st_atime_ns, before.st_mtime_ns))
  assert image.stat().st_size == before.st_size
  following = _next_cache_run(board_shell, arguments)
  second = _batch(board_shell, following)
  assert second.returncode == 0, (second.stdout, second.stderr)
  assert _cache_record(following)["namespace"] != previous["namespace"]
  receipt = json.loads((Path(following[11]) / "image-identity.json").read_text())
  assert receipt["receipt_reused"] is False
  assert receipt["image_sha256"] == _sha(image)


@pytest.mark.parametrize("existing", ["owner", "stale_owner", "empty", "symlink"])
def test_existing_cache_lock_is_never_stolen_or_automatically_cleared(
  board_shell, existing
):
  assert _submit(board_shell).returncode == 0
  arguments = _arguments(board_shell)
  first = _batch(board_shell, arguments)
  assert first.returncode == 0, (first.stdout, first.stderr)
  lock = Path(_cache_record(arguments)["namespace"]) / "owner.lock"
  owner = lock
  if existing == "empty":
    lock.mkdir()
    owner = lock / "marker"
    owner.write_bytes(b"preserve an incomplete old owner directory")
  else:
    if existing == "symlink":
      owner = board_shell["scratch"] / "other-owner.json"
      lock.symlink_to(owner)
    owner.write_text(
      json.dumps(
        {
          "token": "other-owner",
          "slurm_job_id": "1" if existing == "stale_owner" else "45679",
        }
      )
    )
  before = owner.read_bytes()
  preceding_calls = len(_calls(board_shell, "apptainer"))
  following = _next_cache_run(board_shell, arguments)
  second = _batch(board_shell, following)
  assert second.returncode != 0
  assert lock.is_dir() if existing == "empty" else lock.is_file()
  if existing == "symlink":
    assert lock.is_symlink()
  assert owner.read_bytes() == before
  rejected = _cache_record(following)
  assert rejected["ownership_acquired"] is False
  assert rejected["ownership_released"] is False
  new_calls = _calls(board_shell, "apptainer")[preceding_calls:]
  assert len(new_calls) == 1 and new_calls[0]["python_args"][0] == "-"
  assert len(_training(board_shell)) == 1


@pytest.mark.parametrize("replacement", ["token", "slurm_job_id"])
def test_clean_exit_does_not_release_another_cache_owner(board_shell, replacement):
  assert _submit(board_shell).returncode == 0
  arguments = _arguments(board_shell)
  board_shell["env"]["MOCK_REPLACE_CACHE_OWNER"] = replacement
  result = _batch(board_shell, arguments)
  assert result.returncode == 1, (result.stdout, result.stderr)
  cache = _cache_record(arguments)
  lock = Path(cache["namespace"]) / "owner.lock"
  assert lock.is_file()
  assert json.loads(lock.read_text())[replacement] == "replacement-owner"
  assert cache["ownership_acquired"] is True
  assert cache["ownership_released"] is False


@pytest.mark.parametrize("failure", ["verification", "training", "sigterm"])
def test_cache_lock_is_retained_on_abnormal_exit_with_durable_evidence(
  board_shell, failure
):
  assert _submit(board_shell).returncode == 0
  arguments = _arguments(board_shell)
  control = {
    "verification": "MOCK_CACHE_VERIFY_EXIT",
    "training": "MOCK_TRAIN_EXIT",
    "sigterm": "MOCK_TRAIN_SIGTERM",
  }[failure]
  board_shell["env"][control] = "1"
  result = _batch(board_shell, arguments)
  assert result.returncode != 0
  cache = _cache_record(arguments)
  owner = Path(cache["namespace"]) / "owner.lock"
  assert json.loads(owner.read_text())["token"] == cache["owner"]["token"]
  assert cache["ownership_released"] is False
  assert cache["ownership_acquired"] is True
  durable = Path(arguments[11])
  assert (durable / "warp-cache.json").is_file()
  assert (durable / "phase-timings.jsonl").is_file()
  if failure == "verification":
    assert not _commands(board_shell, "skateboard.tools.train_board_mount")
  else:
    assert Path(_calls(board_shell, "cache_usage")[0]["marker"]).is_file()


def test_completed_physical_fail_releases_cache_ownership(board_shell):
  assert _submit(board_shell).returncode == 0
  arguments = _arguments(board_shell)
  board_shell["env"].update(MOCK_FINAL_RANDOM_EXIT="1", MOCK_FINAL_RANDOM_STRICT="58")
  result = _batch(board_shell, arguments)
  assert result.returncode == 1, (result.stdout, result.stderr)
  cache = _cache_record(arguments)
  assert cache["ownership_released"] is True
  assert not (Path(cache["namespace"]) / "owner.lock").exists()


@pytest.mark.parametrize(
  "location",
  ["outside", "run", "environment", "symlink", "group_writable", "world_writable"],
)
def test_unsafe_persistent_cache_roots_abort_before_training(board_shell, location):
  assert _submit(board_shell).returncode == 0
  arguments = _arguments(board_shell)
  root = board_shell["scratch"] / "custom-cache"
  target = None
  if location == "outside":
    root = board_shell["scratch"].parent / "outside-cache"
  elif location == "run":
    root = Path(arguments[10]) / "cache"
  elif location == "environment":
    root = board_shell["scratch"] / "skate/venv_c/cache"
  elif location == "symlink":
    target = board_shell["scratch"] / "cache-target"
    target.mkdir()
    root.symlink_to(target, target_is_directory=True)
  else:
    root.mkdir()
    root.chmod(0o770 if location == "group_writable" else 0o707)
  board_shell["env"]["MOUNT_WARP_CACHE_ROOT"] = str(root)
  result = _batch(board_shell, arguments)
  assert result.returncode != 0
  assert not _commands(board_shell, "skateboard.tools.train_board_mount")
  assert not _calls(board_shell, "cache_usage")
  if location == "symlink":
    assert target is not None
    assert not list(target.iterdir())


def test_configured_scratch_symlink_can_host_the_owned_persistent_cache(board_shell):
  alias = board_shell["scratch"].parent / "cluster-scratch"
  alias.symlink_to(board_shell["scratch"], target_is_directory=True)
  board_shell["env"]["SCRATCH"] = str(alias)
  assert _submit(board_shell).returncode == 0
  arguments = _arguments(board_shell)
  result = _batch(board_shell, arguments)
  assert result.returncode == 0, (result.stdout, result.stderr)
  cache = _cache_record(arguments)
  expected = board_shell["scratch"] / "pupper_board_mount/warp_cache"
  assert expected in Path(cache["namespace"]).parents
  assert cache["ownership_released"] is True
  assert Path(_calls(board_shell, "cache_usage")[0]["marker"]).is_file()


def _embedded_container_probe(name):
  script = BATCH.read_text()
  marker = '"${board_container[@]}" - "$board_run/' + name + '"'
  invocation = script[script.index(marker) :]
  return invocation.split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]


@pytest.fixture
def stub_probe_runtime(tmp_path, monkeypatch):
  root = tmp_path / "stub-warp"
  (root / "bin").mkdir(parents=True)
  (root / "native").mkdir()
  (root / "__init__.py").write_text("# fake module; never imported\n")
  (root / "bin/warp.so").write_bytes(b"tiny native binary stub")
  (root / "native/builtin.h").write_bytes(b"tiny native header stub")
  torch = ModuleType("torch")
  torch.__dict__.update(
    version=SimpleNamespace(cuda="12.8"),
    cuda=SimpleNamespace(
      is_available=lambda: True,
      get_device_name=lambda index: "stub GPU",
      get_device_capability=lambda index: (8, 9),
    ),
  )
  warp = ModuleType("warp")
  warp.__file__ = str(root / "__init__.py")
  initialized = []
  warp.__dict__.update(
    __version__="1.14.0",
    config=SimpleNamespace(kernel_cache_dir=str(tmp_path / "unused")),
    init=lambda: initialized.append(True),
    get_cuda_device_count=lambda: 1,
    get_cuda_toolkit_version=lambda: (12, 8),
    get_cuda_driver_version=lambda: (12, 8),
  )
  versions = {
    "torch": "2.8.0+cu128",
    "mujoco": "3.3.7",
    "mujoco-warp": "3.10.0.2",
    "warp-lang": "1.14.0+cu12",
    "rsl-rl-lib": "3.0.1",
  }
  monkeypatch.setitem(sys.modules, "torch", torch)
  monkeypatch.setitem(sys.modules, "warp", warp)
  monkeypatch.setattr(importlib.metadata, "version", lambda package: versions[package])
  monkeypatch.setattr(
    importlib.metadata,
    "distribution",
    lambda package: SimpleNamespace(
      read_text=lambda name: "installed-record-for-" + package
      if name == "RECORD"
      else None,
    ),
  )
  monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "stub-allocated")
  return SimpleNamespace(
    root=root, warp=warp, initialized=initialized, versions=versions
  )


def test_embedded_runtime_probe_fingerprints_native_binary_and_header_bytes(
  stub_probe_runtime, tmp_path, monkeypatch
):
  output = tmp_path / "runtime.json"
  monkeypatch.setattr(sys, "argv", ["-", str(output)])
  code = compile(
    _embedded_container_probe("runtime.json"), "board_mount_runtime_probe", "exec"
  )
  digests = []
  for changed in (None, "bin/warp.so", "native/builtin.h"):
    if changed:
      (stub_probe_runtime.root / changed).write_bytes(b"changed actual file content")
    exec(code, {"__name__": "__main__"})
    record = json.loads(output.read_text())
    identity = record["cache_identity"]
    expected = {
      name: _sha(stub_probe_runtime.root / name)
      for name in ("bin/warp.so", "native/builtin.h")
    }
    assert (
      identity["warp_build_sha256"]
      == hashlib.sha256(json.dumps(expected, sort_keys=True).encode()).hexdigest()
    )
    assert identity["versions"] == stub_probe_runtime.versions
    assert identity["gpu_arch"] == "sm89" and record["warp_version"] == "1.14.0"
    assert record["warp_native_files"] == 2
    assert identity["distribution_records"] == {
      package: hashlib.sha256(("installed-record-for-" + package).encode()).hexdigest()
      for package in stub_probe_runtime.versions
    }
    digests.append(identity["warp_build_sha256"])
  assert len(set(digests)) == 3
  assert len(stub_probe_runtime.initialized) == 3


@pytest.mark.parametrize(
  "case", ["valid", "wrong_env_base", "wrong_kernel_directory", "wrong_version"]
)
def test_embedded_cache_probe_checks_actual_resolved_base_and_version(
  stub_probe_runtime, tmp_path, monkeypatch, case
):
  base = tmp_path / "owned-cache/warp"
  kernel = base / "1.14.0"
  record = {"base_dir": str(base), "kernel_dir": str(kernel), "warp_version": "1.14.0"}
  output = tmp_path / "warp-cache.json"
  output.write_text(json.dumps(record))
  before = output.read_bytes()
  monkeypatch.setenv(
    "WARP_CACHE_PATH",
    str(tmp_path / "other-base") if case == "wrong_env_base" else str(base),
  )
  stub_probe_runtime.warp.config.kernel_cache_dir = (
    str(tmp_path / "other-kernel") if case == "wrong_kernel_directory" else str(kernel)
  )
  if case == "wrong_version":
    stub_probe_runtime.warp.__version__ = "1.15.0"
  monkeypatch.setattr(sys, "argv", ["-", str(output), "--verify-warp-cache"])
  code = compile(
    _embedded_container_probe("warp-cache.json"), "board_mount_cache_probe", "exec"
  )
  if case == "valid":
    exec(code, {"__name__": "__main__"})
    assert json.loads(output.read_text())["verified_kernel_dir"] == str(
      kernel.resolve()
    )
    assert not output.with_suffix(".tmp").exists()
  else:
    message = {
      "wrong_env_base": "did not receive the owned Warp cache base",
      "wrong_kernel_directory": "did not append the expected version",
      "wrong_version": "changed between runtime and cache probes",
    }[case]
    with pytest.raises(RuntimeError, match=message):
      exec(code, {"__name__": "__main__"})
    assert output.read_bytes() == before
  assert len(stub_probe_runtime.initialized) == (0 if case == "wrong_env_base" else 1)


def _embedded_allocation_time_probe():
  script = BATCH.read_text()
  section = script.split("# Capture the configured limit once", 1)[1]
  return section.split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]


@pytest.mark.parametrize(
  "case,stdout,expected_state,expected_seconds,expected_query",
  [
    (
      "override_30",
      "JobId=45678 TimeLimit=00:30:00 JobState=RUNNING\n",
      "known",
      1800,
      "ok",
    ),
    ("default_60", "JobId=45678 TimeLimit=01:00:00\n", "known", 3600, "ok"),
    ("days", "JobId=45678 TimeLimit=2-03:04:05\n", "known", 183845, "ok"),
    ("unlimited", "JobId=45678 TimeLimit=UNLIMITED\n", "unlimited", None, "ok"),
    ("unavailable", "", "unknown", None, "unavailable"),
    ("timeout", "", "unknown", None, "timeout"),
    ("failed", "JobId=45678 TimeLimit=01:00:00\n", "unknown", None, "failed"),
    (
      "missing_limit",
      "JobId=45678 JobState=RUNNING\n",
      "unknown",
      None,
      "invalid_response",
    ),
    (
      "malformed_limit",
      "JobId=45678 TimeLimit=not-a-duration\n",
      "unknown",
      None,
      "invalid_response",
    ),
    (
      "mismatched_job",
      "JobId=99999 TimeLimit=01:00:00\n",
      "unknown",
      None,
      "invalid_response",
    ),
    (
      "duplicate_job",
      "JobId=45678 JobId=45678 TimeLimit=01:00:00\n",
      "unknown",
      None,
      "invalid_response",
    ),
    (
      "duplicate_limit",
      "JobId=45678 TimeLimit=00:30:00 TimeLimit=01:00:00\n",
      "unknown",
      None,
      "invalid_response",
    ),
    (
      "multiple_lines",
      "JobId=45678 TimeLimit=00:30:00\nJobId=45678 TimeLimit=01:00:00\n",
      "unknown",
      None,
      "invalid_response",
    ),
    ("empty", "\n", "unknown", None, "invalid_response"),
  ],
)
def test_embedded_allocation_time_probe_is_single_bounded_observation(
  tmp_path,
  monkeypatch,
  case,
  stdout,
  expected_state,
  expected_seconds,
  expected_query,
):
  output = tmp_path / "allocation-time-limit.json"
  calls = []

  def fake_run(arguments, **kwargs):
    if "capture_output" in kwargs or "text" in kwargs:
      raise TypeError("Sherlock Python 3.6 does not support capture_output or text")
    calls.append((arguments, kwargs))
    if case == "unavailable":
      raise FileNotFoundError("scontrol is unavailable")
    if case == "timeout":
      raise subprocess.TimeoutExpired(arguments, 5)
    return subprocess.CompletedProcess(
      arguments, 1 if case == "failed" else 0, stdout, ""
    )

  monkeypatch.setattr(subprocess, "run", fake_run)
  monkeypatch.setattr(sys, "argv", ["-", str(output), "45678"])
  code = compile(
    _embedded_allocation_time_probe(), "board_mount_allocation_time_probe", "exec"
  )
  exec(code, {"__name__": "__main__"})
  assert calls == [
    (
      ["scontrol", "--oneliner", "show", "job", "45678"],
      {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "universal_newlines": True,
        "timeout": 5,
        "check": False,
      },
    )
  ]
  record = json.loads(output.read_text())
  assert record["schema_version"] == 1 and record["slurm_job_id"] == "45678"
  assert record["source"] == "scontrol_startup"
  assert isinstance(record["observed_utc"], str) and record["observed_utc"]
  assert record["state"] == expected_state
  assert record["time_limit_seconds"] == expected_seconds
  assert record["query_status"] == expected_query
  if expected_query == "ok":
    assert record["raw"] == next(
      token.split("=", 1)[1]
      for token in stdout.split()
      if token.startswith("TimeLimit=")
    )
  if expected_state == "unknown":
    assert record["time_limit_seconds"] is None
  if case in ("unavailable", "timeout", "failed"):
    assert record["raw"] is None


def test_allocation_time_metadata_is_queried_once_and_distinct_from_template(
  board_shell,
):
  _executable(
    board_shell["calls"].parent / "mock-bin/scontrol",
    """
    import json, os, sys
    with open(os.environ['MOCK_CALLS'], 'a') as stream:
        stream.write(json.dumps({'program': 'scontrol', 'args': sys.argv[1:]}) + '\\n')
    print('JobId=' + os.environ['SLURM_JOB_ID'] + ' TimeLimit=00:30:00 JobState=RUNNING')
    """,
  )
  assert _submit(board_shell).returncode == 0
  arguments = _arguments(board_shell)
  board_shell["env"].update(MOCK_FINAL_RANDOM_EXIT="1", MOCK_FINAL_RANDOM_STRICT="58")
  result = _batch(board_shell, arguments)
  assert result.returncode == 1, (result.stdout, result.stderr)
  assert _calls(board_shell, "scontrol") == [
    {"program": "scontrol", "args": ["--oneliner", "show", "job", "45678"]}
  ]
  run, durable = Path(arguments[10]), Path(arguments[11])
  observed = json.loads((run / "allocation-time-limit.json").read_text())
  assert observed["time_limit_seconds"] == 1800 and observed["state"] == "known"
  for directory in (run, durable):
    status = json.loads((directory / "status.json").read_text())
    assert status["status"] == "trained_audited"
    assert "requested_resources" not in status
    assert status["template_resources"]["time_limit_minutes"] == 60
    assert status["allocation_time_limit"] == observed
  assert json.loads((durable / "allocation-time-limit.json").read_text()) == observed
  hashes = json.loads((durable / "artifact-manifest.json").read_text())["sha256"]
  assert hashes["allocation-time-limit.json"] == _sha(
    durable / "allocation-time-limit.json"
  )
  assert len((run / "phase-timings.jsonl").read_text().splitlines()) > 5
  assert len(_training(board_shell)) == 1
  assert _cache_record(arguments)["ownership_released"] is True


def test_bootstrap_runs_bc_then_ppo_with_unchanged_canonical_inputs(board_shell):
  options = _bootstrap_options(board_shell)
  identities = {
    name: _sha(board_shell[name])
    for name in ("bootstrap_config", "canonical_policy", "canonical_checkpoint")
  }
  result = _submit(board_shell, *options)
  assert result.returncode == 0, result.stderr
  arguments = _arguments(board_shell)
  assert len(arguments) == 16
  assert arguments[12:] == [
    str(board_shell["bootstrap_config"]),
    identities["bootstrap_config"],
    str(board_shell["canonical_policy"]),
    identities["canonical_policy"],
  ]
  constraint = next(
    arg
    for arg in _calls(board_shell, "sbatch")[-1]["args"]
    if arg.startswith("--constraint=")
  )
  expected = json.loads(board_shell["bootstrap_config"].read_text())["resources"][
    "gpu_constraint"
  ]
  assert constraint == "--constraint=" + expected
  result = _batch(board_shell, arguments)
  assert result.returncode == 0, (result.stdout, result.stderr)
  run, durable = Path(arguments[10]), Path(arguments[11])
  helpers = _calls(board_shell, "bootstrap")
  assert [call["phase"] for call in helpers] == ["check", "prepare", "verify-ppo"]
  for call in helpers[:2]:
    command = call["args"]
    for flag, expected in (
      ("--config", str(run / "bootstrap-config.json")),
      ("--config-sha256", identities["bootstrap_config"]),
      ("--source", str(board_shell["local"] / "board_mount/source")),
      ("--source-archive-sha256", board_shell["source_sha"]),
      ("--checkpoint", str(board_shell["canonical_checkpoint"])),
      ("--checkpoint-sha256", identities["canonical_checkpoint"]),
      ("--policy", str(board_shell["canonical_policy"])),
      ("--policy-sha256", identities["canonical_policy"]),
    ):
      assert command[command.index(flag) + 1] == expected
  trainer_calls = _commands(board_shell, "skateboard.tools.train_board_mount")
  assert len(trainer_calls) == 1
  training = trainer_calls[0]
  for flag, expected in (
    ("--stage", "floor_fixed"),
    ("--iterations", "500"),
    ("--num-envs", "2048"),
    ("--seed", "10"),
    ("--save-interval", "10"),
    ("--easier-start-fraction", "0.2"),
    ("--checkpoint", str(run / "bootstrap/bc/model_bc.pt")),
  ):
    assert training[training.index(flag) + 1] == expected
  assert not _commands(board_shell, "mjlab.scripts.export_pupper_policy")
  audits = _commands(board_shell, "skateboard.tools.mount_audit")
  assert len(audits) == 4
  for command, trials, policy in zip(
    audits,
    (64, 1, 64, 1),
    [run / "bootstrap/bc/policy.json"] * 2 + [run / "train/policy.json"] * 2,
    strict=True,
  ):
    assert command[command.index("--policy") + 1] == str(policy)
    assert command[command.index("--num-envs") + 1] == str(trials)
    assert command[command.index("--seed") + 1] == "10"
    assert command[command.index("--criterion") + 1] == "physical"
  calls = [json.loads(line) for line in board_shell["calls"].read_text().splitlines()]
  checked = next(i for i, call in enumerate(calls) if call.get("phase") == "check")
  assert checked < next(
    i for i, call in enumerate(calls) if call["program"] == "apptainer"
  )
  verified = next(
    i for i, call in enumerate(calls) if call.get("phase") == "verify-ppo"
  )
  final = next(
    i
    for i, call in enumerate(calls)
    if str(run / "audit.json") in call.get("python_args", [])
  )
  assert verified < final
  status = json.loads((durable / "status.json").read_text())
  assert (
    status["status"] == "trained_audited" and status["bootstrap"]["enabled"] is True
  )
  assert status["qualified"] is False and status["hardware_ready"] is False
  for name, digest in identities.items():
    assert _sha(board_shell[name]) == digest
  manifest = json.loads((durable / "artifact-manifest.json").read_text())["sha256"]
  for name in (
    *BOOTSTRAP_REQUIRED_ARTIFACTS,
    "bootstrap/ppo_verification.json",
    "bootstrap-artifacts.json",
    "bootstrap-config.json",
    "bootstrap-result.json",
  ):
    assert manifest[name] == _sha(durable / name)


@pytest.mark.parametrize(
  "missing",
  [
    "--bootstrap-config",
    "--bootstrap-config-sha256",
    "--canonical-policy",
    "--canonical-policy-sha256",
  ],
)
def test_bootstrap_flags_are_all_or_none_before_submission(board_shell, missing):
  options = _bootstrap_options(board_shell)
  index = options.index(missing)
  del options[index : index + 2]
  result = _submit(board_shell, *options)
  assert result.returncode != 0
  assert not _calls(board_shell, "sbatch")


@pytest.mark.parametrize(
  "flag,value",
  [
    ("--stage", "one_foot_fixed"),
    ("--stage", "floor_free"),
    ("--iterations", "499"),
    ("--num-envs", "1024"),
    ("--seed", "11"),
    ("--save-interval", "50"),
    ("--easier-start-fraction", "0.25"),
  ],
)
def test_bootstrap_recipe_rejects_unapproved_overrides(board_shell, flag, value):
  options = _bootstrap_options(board_shell)
  options[options.index(flag) + 1] = value
  result = _submit(board_shell, *options)
  assert result.returncode != 0
  assert not _calls(board_shell, "sbatch")


@pytest.mark.parametrize("artifact", ["bootstrap_config", "canonical_policy"])
def test_bootstrap_hashed_input_change_after_submit_stops_before_gpu(
  board_shell, artifact
):
  assert _submit(board_shell, *_bootstrap_options(board_shell)).returncode == 0
  arguments = _arguments(board_shell)
  board_shell[artifact].write_text('{"changed": true}')
  result = _batch(board_shell, arguments)
  assert result.returncode != 0
  assert not _calls(board_shell, "apptainer")
  assert not _training(board_shell)


@pytest.mark.parametrize("argc", [13, 14, 15])
def test_incomplete_bootstrap_batch_signature_is_rejected(board_shell, argc):
  assert _submit(board_shell, *_bootstrap_options(board_shell)).returncode == 0
  result = _batch(board_shell, _arguments(board_shell)[:argc])
  assert result.returncode != 0
  assert not _calls(board_shell, "apptainer")


def test_bootstrap_helper_must_be_in_verified_source_archive(board_shell):
  options = _bootstrap_options(board_shell)
  del board_shell["files"]["skateboard/tools/board_bootstrap_pipeline.py"]
  _pack(board_shell)
  assert _submit(board_shell, *options).returncode == 0
  result = _batch(board_shell, _arguments(board_shell))
  assert result.returncode != 0
  assert not _calls(board_shell, "apptainer")


@pytest.mark.parametrize("phase", ["check", "prepare", "verify-ppo"])
def test_bootstrap_helper_failure_stops_next_phase_and_preserves_evidence(
  board_shell, phase
):
  assert _submit(board_shell, *_bootstrap_options(board_shell)).returncode == 0
  arguments = _arguments(board_shell)
  board_shell["env"]["MOCK_BOOTSTRAP_" + phase.upper().replace("-", "_") + "_EXIT"] = (
    "7"
  )
  result = _batch(board_shell, arguments)
  assert result.returncode == 7, (result.stdout, result.stderr)
  assert [call["phase"] for call in _calls(board_shell, "bootstrap")][-1] == phase
  assert len(_training(board_shell)) == (1 if phase == "verify-ppo" else 0)
  assert len(_commands(board_shell, "skateboard.tools.mount_audit")) == (
    2 if phase == "verify-ppo" else 0
  )
  if phase == "check":
    assert not _calls(board_shell, "apptainer")
  durable = Path(arguments[11])
  status = json.loads((durable / "status.json").read_text())
  assert status["status"] == "failed" and status["audits_completed"] is False
  assert status["bootstrap"]["enabled"] is True
  assert (durable / "bootstrap-config.json").is_file()
  assert (durable / "bootstrap-status.json").is_file()
  if phase == "verify-ppo":
    assert (durable / "checkpoints/model_50.pt").is_file()
    assert (durable / "bootstrap/ppo_verification.json").is_file()


@pytest.mark.parametrize(
  "invalid",
  ["missing", "checkpoint_hash", "policy_hash", "checkpoint_path", "policy_path"],
)
def test_bootstrap_result_must_bind_verified_bc_outputs_before_audit(
  board_shell, invalid
):
  assert _submit(board_shell, *_bootstrap_options(board_shell)).returncode == 0
  board_shell["env"]["MOCK_BOOTSTRAP_RESULT_INVALID"] = invalid
  result = _batch(board_shell, _arguments(board_shell))
  assert result.returncode != 0
  assert not _training(board_shell)
  assert not _commands(board_shell, "skateboard.tools.mount_audit")


@pytest.mark.parametrize(
  "invalid", ["hash", "traversal", "absolute", "symlink", "total", "limit"]
)
def test_bootstrap_bulk_receipt_cannot_claim_invalid_durable_artifacts(
  board_shell, invalid
):
  assert _submit(board_shell, *_bootstrap_options(board_shell)).returncode == 0
  arguments = _arguments(board_shell)
  board_shell["env"]["MOCK_BOOTSTRAP_RECEIPT_INVALID"] = invalid
  result = _batch(board_shell, arguments)
  assert result.returncode != 0
  assert not _training(board_shell)
  status = json.loads((Path(arguments[11]) / "status.json").read_text())
  assert status["status"] == "artifact_archive_failed"
  assert (Path(arguments[11]) / "bootstrap/bc/model_bc.pt").is_file()


def test_bootstrap_bulk_artifacts_use_their_own_size_cap(board_shell):
  assert _submit(board_shell, *_bootstrap_options(board_shell)).returncode == 0
  arguments = _arguments(board_shell)
  board_shell["env"]["MOCK_BOOTSTRAP_LARGE"] = "1"
  result = _batch(board_shell, arguments)
  assert result.returncode == 0, (result.stdout, result.stderr)
  durable = Path(arguments[11])
  receipt = json.loads((durable / "bootstrap-artifacts.json").read_text())
  assert 64 * 1024**2 < receipt["total_bytes"] < receipt["limit_bytes"]
  manifest = json.loads((durable / "artifact-manifest.json").read_text())["sha256"]
  assert manifest["bootstrap/demonstrations.npz"] == _sha(
    durable / "bootstrap/demonstrations.npz"
  )


def test_successful_bootstrap_prepare_requires_a_durable_artifact_receipt(board_shell):
  assert _submit(board_shell, *_bootstrap_options(board_shell)).returncode == 0
  arguments = _arguments(board_shell)
  board_shell["env"]["MOCK_BOOTSTRAP_RECEIPT_INVALID"] = "missing"
  result = _batch(board_shell, arguments)
  assert result.returncode != 0
  assert not _training(board_shell)
  assert not _commands(board_shell, "skateboard.tools.mount_audit")
  status = json.loads((Path(arguments[11]) / "status.json").read_text())
  assert status["status"] == "failed" and status["step"] == "bootstrap_prepare"


@pytest.mark.parametrize("artifact", BOOTSTRAP_REQUIRED_ARTIFACTS)
def test_bootstrap_receipt_must_cover_each_required_artifact_before_audits(
  board_shell, artifact
):
  assert _submit(board_shell, *_bootstrap_options(board_shell)).returncode == 0
  arguments = _arguments(board_shell)
  board_shell["env"]["MOCK_BOOTSTRAP_RECEIPT_OMIT"] = artifact
  result = _batch(board_shell, arguments)
  assert result.returncode != 0
  assert not _training(board_shell)
  assert not _commands(board_shell, "skateboard.tools.mount_audit")
  durable = Path(arguments[11])
  receipt = json.loads((durable / "bootstrap-artifacts.json").read_text())
  assert artifact not in receipt["sha256"]
  status = json.loads((durable / "status.json").read_text())
  assert status["status"] == "failed" and status["step"] == "bootstrap_prepare"


@pytest.mark.parametrize(
  "artifact",
  [
    "bootstrap/bc/model_bc.pt",
    "bootstrap/bc/policy.json",
    "bootstrap/canonical/model_498.pt",
    "bootstrap/canonical/policy.json",
  ],
)
def test_durable_bootstrap_identity_must_match_bc_result_and_canonical_inputs(
  board_shell, artifact
):
  assert _submit(board_shell, *_bootstrap_options(board_shell)).returncode == 0
  arguments = _arguments(board_shell)
  board_shell["env"]["MOCK_BOOTSTRAP_RECEIPT_MISMATCH"] = artifact
  result = _batch(board_shell, arguments)
  assert result.returncode != 0
  assert not _training(board_shell)
  assert not _commands(board_shell, "skateboard.tools.mount_audit")
  durable = Path(arguments[11])
  receipt = json.loads((durable / "bootstrap-artifacts.json").read_text())
  assert receipt["sha256"][artifact] == _sha(durable / artifact)
  status = json.loads((durable / "status.json").read_text())
  assert status["status"] == "failed" and status["step"] == "bootstrap_prepare"


@pytest.mark.parametrize(
  "budget,valid",
  [
    pytest.param("missing", False, id="missing"),
    pytest.param(None, False, id="null"),
    pytest.param(True, False, id="boolean"),
    pytest.param("4194304", False, id="string"),
    pytest.param(4194304.0, False, id="float"),
    pytest.param(0, False, id="zero"),
    pytest.param(1, False, id="one"),
    pytest.param(-1, False, id="negative"),
    pytest.param(4194304, True, id="selected-budget"),
    pytest.param(2, True, id="minimum-budget"),
  ],
)
def test_bootstrap_phase_log_budget_is_validated_before_submission(
  board_shell, budget, valid
):
  options = _bootstrap_options(board_shell)
  config_path = board_shell["bootstrap_config"]
  config = json.loads(config_path.read_text())
  if budget == "missing":
    config.pop("max_phase_log_bytes", None)
  else:
    config["max_phase_log_bytes"] = budget
  config_path.write_text(json.dumps(config))
  options[options.index("--bootstrap-config-sha256") + 1] = _sha(config_path)
  result = _submit(board_shell, *options)
  if valid:
    assert result.returncode == 0, result.stderr
    assert len(_calls(board_shell, "sbatch")) == 1
    assert _arguments(board_shell)[13] == _sha(config_path)
  else:
    assert result.returncode != 0
    assert (
      "Bootstrap phase log limit must be an integer of at least 2 bytes"
      in result.stderr
    )
    assert not _calls(board_shell, "sbatch")
  assert not _calls(board_shell, "apptainer")
