"""Isolated study shell contracts; all scheduler/container/model calls are fake.

Run with --noconftest. Temporary launcher copies replace the production input
digest with the digest of synthetic bytes; production identity checks stay live.
No torch, MuJoCo, Warp, policy, native checkpoint or simulator is loaded.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import test_board_mount_sherlock_scripts as h


ROOT = Path(__file__).resolve().parents[1]
STUDY = Path("skateboard/sherlock/studies/ground_landing_v2")
SELECTED_NATIVE_SHA = "78436047dff1296db83db8a09003ecbd3e6ab7fbb46314ed70f40629bcf847fd"
SELECTED_IMAGE_SHA = "26e5f060a2878348a99cb3329544d585d7809ec34a4cc9843dd631c6961acdb0"
CONSTRAINT = "|".join(
  "GPU_SKU:" + name
  for name in (
    "RTX_3090", "A40", "L40S", "A100_PCIE", "A100_SXM4", "H100_SXM5", "H200_SXM5"
  )
)


CALIBRATION_MOCK = textwrap.dedent("""\
if module == 'skateboard.tools.calibrate_board_landing':
    import hashlib, time
    output = pathlib.Path(value('--output-dir'))
    output.mkdir(parents=True, exist_ok=True)
    report_file = os.environ.get('MOCK_CALIBRATION_REPORT_FILE')
    if report_file:
        report = pathlib.Path(report_file).read_text()
        report = report.replace('__CHECKPOINT_SHA__', value('--checkpoint-sha256'))
        report = report.replace('__CHECKPOINT_PATH__', value('--checkpoint'))
        (output / 'calibration.json').write_text(report)
    print('synthetic calibration output', flush=True)
    mutation = os.environ.get('MOCK_CALIBRATION_MUTATE_INPUT')
    if mutation:
        provenance = json.loads((output.parent / 'input_policy_provenance.json').read_text())
        pathlib.Path(provenance[mutation]).write_bytes(b'changed during calibration')
    replacement = os.environ.get('MOCK_CALIBRATION_REPLACE_OWNER')
    if replacement:
        record = json.loads((output.parent / 'warp-cache.json').read_text())
        owner_path = pathlib.Path(record['namespace']) / 'owner.lock'
        owner = json.loads(owner_path.read_text())
        owner['token'] = replacement
        owner_path.write_text(json.dumps(owner))
    if os.environ.get('MOCK_CALIBRATION_ARCHIVE_FAILURE'):
        with (output.parent / 'oversized.json').open('wb') as stream:
            stream.truncate(64 * 1024**2)
    if os.environ.get('MOCK_CALIBRATION_SLEEP'):
        time.sleep(float(os.environ['MOCK_CALIBRATION_SLEEP']))
    sys.exit(int(os.environ.get('MOCK_CALIBRATION_EXIT', '0')))
""")

NATIVE_PROOF_MOCK = textwrap.indent(textwrap.dedent("""\
import hashlib
proof = dict(schema_version=1, checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    native_iteration=50, actor_updates_completed=2500, actor_updates_since_load=500,
    bc_optimizer_steps_completed=2000, bc_optimizer_steps_since_load=0,
    optimizer_state_count=17, adam_steps_each=[50000] * 17,
    optimizer_learning_rates=[0.0001], optimizer_moments_all_finite=True,
    common_step_counter=80000, readiness_state={'synthetic': True},
    objective_ppo_updates=dict(physical_legacy=1500, physical_and_rider_readiness_v1=500,
        physical_readiness_first_ground_landing_v2=500))
invalid = os.environ.get('MOCK_NATIVE_PROOF_INVALID')
if invalid == 'ppo_count': proof['actor_updates_completed'] = 2499
if invalid == 'bc_count': proof['bc_optimizer_steps_completed'] = 2500
if invalid == 'optimizer': proof['adam_steps_each'][0] = 49999
if invalid == 'objective_lineage': proof['objective_ppo_updates']['physical_legacy'] = 2000
record = json.loads((output / 'run.json').read_text())
record['final_native_state'] = proof
(output / 'run.json').write_text(json.dumps(record))
checkpoint.with_suffix('.proof.json').write_text(json.dumps(
    {'mismatch': True} if invalid == 'sidecar' else proof))
"""), "    ")


@pytest.fixture
def shell(tmp_path):
  setup = h.board_shell.__wrapped__(tmp_path)
  setup["checkpoint"] = h._checkpoint(setup)
  setup["checkpoint_sha"] = h._sha(setup["checkpoint"])
  driver = tmp_path / "isolated-study"
  driver.mkdir()
  original_selection = (ROOT / STUDY / "selection.json").read_bytes()
  selection = original_selection.replace(
    SELECTED_NATIVE_SHA.encode(), setup["checkpoint_sha"].encode()
  )
  selection_sha = hashlib.sha256(selection).hexdigest()
  original_selection_sha = hashlib.sha256(original_selection).hexdigest()
  setup["files"][str(STUDY / "selection.json")] = selection
  recipe = (ROOT / STUDY / "recipe.json").read_bytes()
  setup["files"][str(STUDY / "recipe.json")] = recipe
  (driver / "recipe.json").write_bytes(recipe)
  setup["files"]["skateboard/tools/calibrate_board_landing.py"] = b"# mocked calibration\n"
  substitutions = 0
  for name in ("submit.sh", "batch.sbatch", "study_runtime.py"):
    original = (ROOT / STUDY / name).read_text()
    substitutions += original.count(SELECTED_NATIVE_SHA)
    contents = original.replace(SELECTED_NATIVE_SHA, setup["checkpoint_sha"])
    contents = contents.replace(original_selection_sha, selection_sha)
    contents = contents.replace(
      SELECTED_IMAGE_SHA, h._sha(setup["scratch"] / "skate/pytorch.sif")
    )
    (driver / name).write_text(contents)
    setup["files"][str(STUDY / name)] = contents.encode()
  assert substitutions, "Synthetic input must replace an explicit production pin"
  setup["driver"] = driver
  mock_path = tmp_path / "mock-bin/apptainer"
  mock = mock_path.read_text()
  hook = "if module == 'mjlab.scripts.export_pupper_policy':"
  assert mock.count(hook) == 1
  mock = mock.replace(hook, CALIBRATION_MOCK + hook)
  audit_hook = "'nominal_audit.json': 'MOCK_FINAL_NOMINAL'}[output.name]"
  assert mock.count(audit_hook) == 1
  mock = mock.replace(
    audit_hook,
    "'nominal_audit.json': 'MOCK_FINAL_NOMINAL', "
    "'replication_seed11_audit.json': 'MOCK_REPLICATION_RANDOM', "
    "'replication_seed11_nominal_audit.json': 'MOCK_REPLICATION_NOMINAL'}[output.name]",
  )
  proof_hook = "    if not initial and os.environ.get('MOCK_ARCHIVE_FAILURE'):"
  assert mock.count(proof_hook) == 1
  mock = mock.replace(proof_hook, NATIVE_PROOF_MOCK + proof_hook)
  mock_path.write_text(mock)
  set_report(setup, calibration_report())
  h._pack(setup)
  return setup


def submit(shell, *extra, driver=None):
  return subprocess.run(
    [
      "bash", str((driver or shell["driver"]) / "submit.sh"),
      "--source-archive", str(shell["source_archive"]),
      "--source-sha256", shell["source_sha"],
      "--checkpoint", str(shell["checkpoint"]),
      "--checkpoint-sha256", shell["checkpoint_sha"],
      "--output-root", str(shell["scratch"] / "study-runs"),
      "--archive-root", str(shell["durable"]),
      *extra,
    ],
    env=shell["env"], text=True, capture_output=True, check=False,
  )


def arguments(shell):
  command = h._calls(shell, "sbatch")[-1]["args"]
  index = next(i for i, value in enumerate(command) if value.endswith("/batch.sbatch"))
  result = command[index + 1 :]
  assert len(result) == 6
  return result


def batch(shell, args):
  return subprocess.run(
    ["bash", str(shell["driver"] / "batch.sbatch"), *args],
    env=shell["env"], text=True, capture_output=True, check=False,
  )


def calibration_report(compatible=1):
  """Independent synthetic report for the declared calibration protocol."""
  components = {
    name: hashlib.sha256(("synthetic " + name).encode()).hexdigest()
    for name in (
      "actor_state_dict", "critic_state_dict", "optimizer_state_dict", "training_provenance"
    )
  }
  frozen_digest = hashlib.sha256(b"dict{")
  for key in sorted(components):
    for value in (key, components[key]):
      frozen_digest.update(b"str:" + json.dumps(value).encode() + b"\0")
  frozen_digest.update(b"}")
  summaries = {
    str(stage): {
      "worlds": count, "first_events": count, "compatible_first_events": 0,
      "physical_failures": 0, "timeouts": 0, "unfinished": 0,
    }
    for stage, count in ((0, 205), (1, 205), (2, 1638))
  }
  summaries["0"]["compatible_first_events"] = compatible
  trials = []
  for world in range(2048):
    stage = 0 if world < 205 else 1 if world < 410 else 2
    control = 100 if stage == 0 else 750
    accepted = world < compatible
    trials.append({
      "world": world, "reset_stage": stage, "scored_controls": control,
      "first_event": {
        "global_control": control, "compatible": accepted, "current_failure": False,
        "time_s": control * 0.02, "physical_dwell_s": 1.5,
        "readiness_dwell_s": 1.0, "foot_dwell_s": 1.0 if accepted else 0.0,
        "norm_errors_m": [0.005, 0.005] if accepted else [0.03, 0.03],
        "errors_xy_m": [[0.005, 0.0], [0.005, 0.0]] if accepted else [[0.03, 0.0], [0.03, 0.0]],
      },
      "terminal": {
        "global_control": control, "original_success": True,
        "physical_failure": False, "timeout": False,
      },
    })
  scored_rows = sum(trial["scored_controls"] for trial in trials)
  return {
    **json.loads((ROOT / STUDY / "recipe.json").read_text()),
    "schema_version": 1,
    "protocol_version": "frozen_native_ground_landing_calibration_v1",
    "checkpoint_sha256": "__CHECKPOINT_SHA__",
    "status": "completed", "ppo_updates": 0,
    "protocol": {
      "num_envs": 2048, "seed": 10, "easier_start_fraction": 0.2,
      "max_global_controls": 750, "step_dt": 0.02,
      "physics_substeps_per_control": 5, "expected_reset_stages": [0, 1, 2],
      "first_episode_only": True, "stochastic_policy": True,
    },
    "frozen_state": {
      "before_sha256": frozen_digest.hexdigest(), "after_sha256": frozen_digest.hexdigest(),
      "before_components": dict(components), "after_components": dict(components),
      "unchanged": True,
      "covered": [
        "actor_including_distribution_and_normalizer", "critic_including_normalizer",
        "optimizer_including_Adam_and_param_groups", "scheduler_learning_rate",
        "native_iteration_and_PPO_BC_lineage",
      ],
    },
    "errors": {"protocol": [], "configuration": [], "numerical": []},
    "work": {
      "global_controls": 750, "actor_forward_calls": 750,
      "actor_forward_rows": 1536000, "critic_forward_calls": 0,
      "physics_substeps": 7680000, "common_step_counter_before": 64000,
      "common_step_counter_after": 64750,
      "scored_first_episode_rows": scored_rows,
      "unscored_postreset_rows": 1536000 - scored_rows,
    },
    "first_episodes": {"by_stage": summaries, "trials": trials},
    "gate": {
      "passed": compatible >= 1,
      "compatible_stage0_first_events": compatible,
      "expected_stage_counts": {"0": 205, "1": 205, "2": 1638},
      "protocol_error_count": 0, "configuration_error_count": 0,
      "numerical_error_count": 0, "frozen_state_unchanged": True,
    },
  }


def set_report(shell, report):
  path = shell["driver"] / "mock-calibration-report.json"
  if report is None:
    shell["env"].pop("MOCK_CALIBRATION_REPORT_FILE", None)
  else:
    path.write_text(report if isinstance(report, str) else json.dumps(report))
    shell["env"]["MOCK_CALIBRATION_REPORT_FILE"] = str(path)


def launch(shell):
  result = submit(shell)
  assert result.returncode == 0, (result.stdout, result.stderr)
  args = arguments(shell)
  return batch(shell, args), Path(args[4]), Path(args[5])


def durable_status(durable):
  return json.loads((durable / "status.json").read_text())


def cache_status(durable):
  return json.loads((durable / "warp-cache.json").read_text())


def assert_owned_cache_retained(durable):
  cache = cache_status(durable)
  assert cache["ownership_acquired"] is True
  assert cache["ownership_released"] is False
  assert json.loads((Path(cache["namespace"]) / "owner.lock").read_text()) == cache["owner"]


def assert_archived_calibration(durable, *, gate):
  manifest = json.loads((durable / "artifact-manifest.json").read_text())["sha256"]
  names = ["calibration_process.json", "calibration.log", "calibration/calibration.json"]
  if gate:
    names.append("calibration_gate.json")
  for name in names:
    assert name in manifest
    assert h._sha(durable / name) == manifest[name]


def audit_signature(shell):
  return [
    (
      Path(call[call.index("--output") + 1]).name,
      call[call.index("--num-envs") + 1], call[call.index("--seed") + 1],
      "--nominal" in call, call[call.index("--criterion") + 1],
    )
    for call in h._commands(shell, "skateboard.tools.mount_audit")
  ]


@pytest.mark.parametrize("compatible", [0, 1])
def test_valid_fixture_matches_real_validator_and_selected_recipe(shell, compatible):
  spec = importlib.util.spec_from_file_location("isolated_study_validator", shell["driver"] / "study_runtime.py")
  runtime = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(runtime)
  report = calibration_report(compatible)
  report["checkpoint_sha256"] = shell["checkpoint_sha"]
  gate = runtime.validate_calibration(report, shell["checkpoint_sha"])
  assert gate["passed"] is (compatible == 1)
  recipe = report["ground_landing_objective"]
  assert recipe["version"] == "physical_readiness_first_ground_landing_v2"
  assert recipe["pose_lambda"] == 2.0
  assert recipe["ground_foot_reward_weight"] == 2.0
  assert recipe["ground_foot_sigma_m"] == 0.02
  assert recipe["ground_foot_max_norm_m"] == 0.01
  assert recipe["ground_foot_dwell_s"] == 1.0
  assert recipe["ground_foot_frame"] == "articulated_deck_body"
  assert recipe["ground_foot_target_xy_m"] == [
    [0.07595416091611859, -0.23546657859375608],
    [-0.07405522741767787, -0.2241114542525765],
  ]
  assert recipe["deployment_guard_changed"] is False


@pytest.mark.parametrize("fault", ["geometry", "clock"])
def test_event_geometry_and_clock_contradictions_are_rejected(shell, fault):
  spec = importlib.util.spec_from_file_location("isolated_study_event_validation", shell["driver"] / "study_runtime.py")
  runtime = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(runtime)
  report = calibration_report()
  report["checkpoint_sha256"] = shell["checkpoint_sha"]
  assert runtime.validate_calibration(report, shell["checkpoint_sha"])["passed"] is True
  event = report["first_episodes"]["trials"][0]["first_event"]
  if fault == "geometry":
    event["errors_xy_m"][0] = [0.5, 0.0]
  else:
    event["time_s"] += 0.02
  with pytest.raises(ValueError):
    runtime.validate_calibration(report, shell["checkpoint_sha"])


def test_dry_run_prints_fixed_allocation_without_writing_or_submitting(shell):
  result = submit(shell, "--dry-run")
  assert result.returncode == 0, (result.stdout, result.stderr)
  assert not h._calls(shell, "sbatch")
  assert not h._calls(shell, "apptainer")
  assert not (shell["scratch"] / "study-runs").exists()
  assert not shell["durable"].exists()
  assert "--partition=owners\\,gpu" in result.stdout or "--partition=owners,gpu" in result.stdout
  for item in ("--no-requeue", "--cpus-per-task=4", "--mem=16G", "--time=01:00:00"):
    assert item in result.stdout
  assert "--exclude" not in result.stdout


def test_submit_creates_only_scratch_and_pins_the_complete_selected_recipe(shell):
  result = submit(shell)
  assert result.returncode == 0, (result.stdout, result.stderr)
  calls = h._calls(shell, "sbatch")
  assert len(calls) == 1
  command = calls[0]["args"]
  assert all(
    value in command
    for value in (
      "--partition=owners,gpu", "--no-requeue", "--cpus-per-task=4",
      "--mem=16G", "--time=01:00:00", "--constraint=" + CONSTRAINT,
    )
  )
  assert command[command.index("-G") + 1] == "1"
  assert not any(value.startswith("--exclude") for value in command)
  args = arguments(shell)
  assert args[:4] == [
    str(shell["source_archive"]), shell["source_sha"],
    str(shell["checkpoint"]), shell["checkpoint_sha"],
  ]
  assert Path(args[4]).is_dir()
  assert not Path(args[5]).exists()


@pytest.mark.parametrize("flag", ["--source-sha256", "--checkpoint-sha256"])
def test_mismatched_digest_never_reaches_the_scheduler(shell, flag):
  result = submit(shell, flag, "0" * 64)
  assert result.returncode != 0
  assert not h._calls(shell, "sbatch")
  assert not (shell["scratch"] / "study-runs").exists()
  assert not shell["durable"].exists()


def test_unmodified_submit_rejects_a_different_but_self_consistent_native(shell):
  result = submit(shell, driver=ROOT / STUDY)
  assert result.returncode != 0
  assert not h._calls(shell, "sbatch")
  assert not h._calls(shell, "apptainer")


@pytest.mark.parametrize(
  "extra",
  [
    ("--iterations", "1"), ("--partition", "gpu"), ("--seed", "11"),
    ("--gpu-constraint", "GPU_SKU:A40"), ("--num-envs", "64"),
    ("--easier-start-fraction", "1"), ("--readiness-pose-lambda", "1"),
  ],
)
def test_study_does_not_accept_unregistered_recipe_overrides(shell, extra):
  result = submit(shell, *extra)
  assert result.returncode != 0
  assert not h._calls(shell, "sbatch")


@pytest.mark.parametrize("artifact", ["source_archive", "checkpoint"])
def test_input_mutation_after_submission_stops_before_any_container(shell, artifact):
  result = submit(shell)
  assert result.returncode == 0, result.stderr
  args = arguments(shell)
  shell[artifact].write_bytes(shell[artifact].read_bytes() + b"changed after submit")
  result = batch(shell, args)
  assert result.returncode != 0
  assert not h._calls(shell, "apptainer")
  assert not Path(args[5]).exists()


def test_scheduler_restart_cannot_reuse_the_run(shell):
  result = submit(shell)
  assert result.returncode == 0, result.stderr
  args = arguments(shell)
  shell["env"]["SLURM_RESTART_COUNT"] = "1"
  result = batch(shell, args)
  assert result.returncode != 0
  assert not h._calls(shell, "apptainer")
  assert not Path(args[5]).exists()


@pytest.mark.parametrize("problem", ["unlisted", "wrong_digest", "batch_mismatch"])
def test_source_manifest_and_executed_batch_are_verified_before_container(shell, problem):
  files = dict(shell["files"])
  manifest = None
  if problem == "unlisted":
    manifest = json.dumps({"sha256": {name: hashlib.sha256(data).hexdigest()
                                      for name, data in files.items()}}).encode()
    files["unlisted.txt"] = b"not covered"
  elif problem == "wrong_digest":
    manifest = json.dumps({"sha256": {name: "0" * 64 for name in files}}).encode()
  else:
    files[str(STUDY / "batch.sbatch")] += b"\n# different submitted bytes\n"
  h._pack(shell, files=files, manifest=manifest)
  result = submit(shell)
  assert result.returncode == 0, result.stderr
  args = arguments(shell)
  result = batch(shell, args)
  assert result.returncode != 0
  assert not h._calls(shell, "apptainer")
  status = json.loads((Path(args[5]) / "status.json").read_text())
  assert status["step"] == "source_verification"
  assert status["status"] == "failed"


@pytest.mark.parametrize("missing", ["study_runtime.py", "selection.json", "recipe.json", "calibrator"])
def test_incomplete_source_bundle_is_rejected_before_container(shell, missing):
  files = dict(shell["files"])
  name = (
    "skateboard/tools/calibrate_board_landing.py"
    if missing == "calibrator" else str(STUDY / missing)
  )
  del files[name]
  h._pack(shell, files=files)
  result = submit(shell)
  assert result.returncode == 0, result.stderr
  args = arguments(shell)
  result = batch(shell, args)
  assert result.returncode != 0
  assert not h._calls(shell, "apptainer")


def test_hash_consistent_but_unregistered_selection_cannot_launch(shell):
  files = dict(shell["files"])
  name = str(STUDY / "selection.json")
  selection = json.loads(files[name])
  selection["calibration"]["phase_wall_cap_s"] += 1
  files[name] = json.dumps(selection).encode()
  h._pack(shell, files=files)
  result = submit(shell)
  assert result.returncode == 0, result.stderr
  args = arguments(shell)
  result = batch(shell, args)
  assert result.returncode != 0
  assert not h._calls(shell, "apptainer")
  assert "selection" in result.stderr.lower()


def test_clean_pass_runs_fresh_500_ppo_then_all_six_unchanged_audits(shell):
  input_sha = h._sha(shell["checkpoint"])
  result, run, durable = launch(shell)
  assert result.returncode == 0, (result.stdout, result.stderr)
  smoke, train = h._commands(shell, "skateboard.tools.train_board_mount")
  assert "--smoke-test" in smoke and "--smoke-test" not in train
  for call in (smoke, train):
    assert call[call.index("--checkpoint") + 1] == str(shell["checkpoint"])
    assert call[call.index("--checkpoint-sha256") + 1] == input_sha
    assert "--ground-landing-objective" in call
    assert "--allow-readiness-v1-migration" in call
    assert float(call[call.index("--readiness-pose-lambda") + 1]) == 2.0
    assert call[call.index("--easier-start-fraction") + 1] == "0.2"
  for flag, value in (
    ("--iterations", "500"), ("--num-envs", "2048"), ("--seed", "10"),
    ("--save-interval", "10"),
  ):
    assert train[train.index(flag) + 1] == value
  calibration = h._commands(shell, "skateboard.tools.calibrate_board_landing")
  assert len(calibration) == 1
  assert calibration[0][calibration[0].index("--checkpoint") + 1] == str(shell["checkpoint"])
  calls = [call["python_args"] for call in h._calls(shell, "apptainer")]
  assert calls.index(smoke) < calls.index(calibration[0]) < calls.index(train)
  assert audit_signature(shell) == [
    ("input_audit.json", "64", "10", False, "physical"),
    ("input_nominal_audit.json", "1", "10", True, "physical"),
    ("audit.json", "64", "10", False, "physical"),
    ("nominal_audit.json", "1", "10", True, "physical"),
    ("replication_seed11_audit.json", "64", "11", False, "physical"),
    ("replication_seed11_nominal_audit.json", "1", "11", True, "physical"),
  ]
  audits = h._commands(shell, "skateboard.tools.mount_audit")
  assert calls.index(audits[1]) < calls.index(calibration[0])
  assert calls.index(train) < calls.index(audits[2])
  assert all("--ground-landing-telemetry" in call for call in audits)
  assert all("--ground-landing-objective" not in call for call in audits)
  status = durable_status(durable)
  assert status["status"] == "trained_audited"
  assert status["training_completed"] is True and status["audits_completed"] is True
  assert status["template_resources"]["time_limit_minutes"] == 60
  assert status["qualified"] is False and status["hardware_ready"] is False
  gate = json.loads((durable / "calibration_gate.json").read_text())
  assert gate["passed"] is True and gate["compatible_stage0_first_events"] == 1
  process = json.loads((durable / "calibration_process.json").read_text())
  assert process["status"] == "passed" and process["returncode"] == 0
  assert process["process_exited"] and process["process_group_quiescent"]
  assert_archived_calibration(durable, gate=True)
  cache = cache_status(durable)
  assert cache["ownership_released"] is True
  assert not (Path(cache["namespace"]) / "owner.lock").exists()
  assert h._sha(shell["checkpoint"]) == input_sha
  assert (durable / "checkpoints/model_50.pt").is_file()  # Synthetic native bytes.


def test_clean_negative_archives_and_stops_without_ppo_or_final_audits(shell):
  set_report(shell, calibration_report(compatible=0))
  result, _, durable = launch(shell)
  assert result.returncode == 0, (result.stdout, result.stderr)
  assert not h._training(shell)
  assert len(h._commands(shell, "skateboard.tools.calibrate_board_landing")) == 1
  assert len(audit_signature(shell)) == 2
  status = durable_status(durable)
  assert status["status"] == "calibration_negative"
  assert status["step"] == "calibration_complete_no_training"
  assert not status["training_completed"] and not status["audits_completed"]
  process = json.loads((durable / "calibration_process.json").read_text())
  assert process["status"] == "clean_negative" and process["returncode"] == 0
  assert process["process_exited"] and process["process_group_quiescent"]
  assert_archived_calibration(durable, gate=True)
  assert not list((durable / "checkpoints").glob("*.pt"))
  cache = cache_status(durable)
  assert cache["ownership_released"] is True
  assert cache["release_reason"] == "completed_calibration_negative"
  assert not (Path(cache["namespace"]) / "owner.lock").exists()


@pytest.mark.parametrize("exit_code", [2, 124, 143])
def test_pass_looking_report_from_failed_process_never_trains_or_releases_cache(shell, exit_code):
  shell["env"]["MOCK_CALIBRATION_EXIT"] = str(exit_code)
  result, _, durable = launch(shell)
  assert result.returncode != 0
  assert not h._training(shell) and len(audit_signature(shell)) == 2
  assert len(h._commands(shell, "skateboard.tools.calibrate_board_landing")) == 1
  process = json.loads((durable / "calibration_process.json").read_text())
  assert process["status"] == "error" and process["returncode"] == exit_code
  assert not (durable / "calibration_gate.json").exists()
  assert_archived_calibration(durable, gate=False)
  assert_owned_cache_retained(durable)


@pytest.mark.parametrize(
  "fault", ["missing", "malformed", "empty_stage", "numerical", "frozen_changed", "recipe",
            "wrong_input", "ppo_update", "unscored_work_missing", "false_pass",
            "false_compatible", "missing_world", "component_changed"]
)
def test_report_claim_alone_cannot_open_the_training_gate(shell, fault):
  report = calibration_report()
  if fault == "empty_stage":
    report["gate"]["expected_stage_counts"]["1"] = 0
  elif fault == "recipe":
    report["ground_landing_objective"]["ground_foot_max_norm_m"] = 0.02
  elif fault == "numerical":
    report["errors"]["numerical"] = ["nonfinite reward"]
  elif fault == "frozen_changed":
    report["frozen_state"]["after_sha256"] = "b" * 64
  elif fault == "wrong_input":
    report["checkpoint_sha256"] = "b" * 64
  elif fault == "ppo_update":
    report["ppo_updates"] = 1
  elif fault == "unscored_work_missing":
    report["work"]["unscored_postreset_rows"] = 0
  elif fault == "false_pass":
    report = calibration_report(0)
    report["gate"]["passed"] = True
  elif fault == "false_compatible":
    report["first_episodes"]["trials"][0]["first_event"]["foot_dwell_s"] = 0.0
  elif fault == "missing_world":
    report["first_episodes"]["trials"].pop()
  elif fault == "component_changed":
    report["frozen_state"]["after_components"]["optimizer_state_dict"] = "b" * 64
  set_report(shell, None if fault == "missing" else "not JSON" if fault == "malformed" else report)
  result, _, durable = launch(shell)
  assert result.returncode != 0
  assert not h._training(shell) and len(audit_signature(shell)) == 2
  assert not (durable / "calibration_gate.json").exists()
  process = json.loads((durable / "calibration_process.json").read_text())
  assert process["status"] == "error" and process["returncode"] == 0
  expected_error = {
    "missing": "FileNotFoundError", "malformed": "JSONDecodeError",
    "empty_stage": "Invalid nonnegative integer", "numerical": "reported protocol",
    "frozen_changed": "Frozen model/optimizer/normalizer", "recipe": "recipe differs",
    "wrong_input": "identity/completion", "ppo_update": "identity/completion",
    "unscored_work_missing": "omitted unscored", "false_pass": "verdict contradicts",
    "false_compatible": "compatibility contradicts", "missing_world": "report every first episode",
    "component_changed": "Frozen component proof",
  }[fault]
  assert expected_error in process["error"]
  assert_owned_cache_retained(durable)


@pytest.mark.parametrize("artifact", ["checkpoint", "policy"])
def test_calibration_cannot_mutate_the_input_before_fresh_training(shell, artifact):
  shell["env"]["MOCK_CALIBRATION_MUTATE_INPUT"] = artifact
  result, _, durable = launch(shell)
  assert result.returncode != 0
  assert not h._training(shell) and len(audit_signature(shell)) == 2
  process = json.loads((durable / "calibration_process.json").read_text())
  if artifact == "checkpoint":
    assert "changed during calibration" in process["error"]
  else:
    assert process["status"] == "passed"
    assert "Audited input changed after calibration: policy" in result.stderr
  assert_owned_cache_retained(durable)


def test_clean_negative_never_releases_a_replacement_cache_owner(shell):
  set_report(shell, calibration_report(compatible=0))
  shell["env"]["MOCK_CALIBRATION_REPLACE_OWNER"] = "another-job-owner"
  result, _, durable = launch(shell)
  assert result.returncode != 0 and not h._training(shell)
  assert durable_status(durable)["status"] == "cache_ownership_error"
  process = json.loads((durable / "calibration_process.json").read_text())
  assert process["status"] == "clean_negative"
  cache = cache_status(durable)
  assert cache["ownership_released"] is False
  owner = json.loads((Path(cache["namespace"]) / "owner.lock").read_text())
  assert owner["token"] == "another-job-owner"


def test_interrupted_training_keeps_completed_checkpoint_and_cache_owner(shell):
  shell["env"]["MOCK_TRAIN_SIGTERM"] = "1"
  result, _, durable = launch(shell)
  assert result.returncode == 143, (result.stdout, result.stderr)
  assert len(h._training(shell)) == 1 and len(audit_signature(shell)) == 2
  assert durable_status(durable)["status"] == "interrupted"
  assert (durable / "checkpoints/model_50.pt").is_file()
  assert_archived_calibration(durable, gate=True)
  assert_owned_cache_retained(durable)


def test_actual_phase_timeout_reaps_child_and_ignores_its_pass_report(shell, tmp_path, monkeypatch):
  """Short real process lifetime tests the helper; its workload is sleep only."""
  spec = importlib.util.spec_from_file_location(
    "isolated_study_timeout", shell["driver"] / "study_runtime.py"
  )
  runtime = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(runtime)
  monkeypatch.setattr(runtime, "WALL_CAP_SECONDS", 0.4)
  monkeypatch.setattr(runtime, "TERMINATION_GRACE_SECONDS", 0.1)
  run = tmp_path / "timeout-run"
  (run / "calibration").mkdir(parents=True)
  # The helper requires fresh outputs. The child, rather than the fixture,
  # publishes the plausible PASS before becoming unresponsive.
  (run / "calibration").rmdir()
  payload = tmp_path / "timeout-payload.json"
  payload.write_text(json.dumps(calibration_report()).replace("__CHECKPOINT_SHA__", shell["checkpoint_sha"]))
  script = (
    "import pathlib,sys,time; "
    "p=pathlib.Path(sys.argv[1]); p.parent.mkdir(); p.write_text(pathlib.Path(sys.argv[2]).read_text()); "
    "print('synthetic hanging calibration',flush=True); time.sleep(10)"
  )
  code = runtime.run_calibration(
    run, shell["checkpoint"], shell["checkpoint_sha"],
    [sys.executable, "-c", script, str(run / "calibration/calibration.json"), str(payload)],
  )
  assert code == 2
  process = json.loads((run / "calibration_process.json").read_text())
  assert process["status"] == "error" and "TimeoutError" in process["error"]
  assert process["process_exited"] and process["process_group_quiescent"]
  assert process["returncode"] != 0 and process["elapsed_seconds"] < 3
  assert (run / "calibration/calibration.json").is_file()
  assert not (run / "calibration_gate.json").exists()


def test_negative_archive_failure_is_visible_and_never_starts_ppo(shell):
  set_report(shell, calibration_report(compatible=0))
  shell["env"]["MOCK_CALIBRATION_ARCHIVE_FAILURE"] = "1"
  result, _, durable = launch(shell)
  assert result.returncode != 0 and not h._training(shell)
  status = durable_status(durable)
  assert status["status"] == "artifact_archive_failed" and status["step"] == "archive"
  # Archive failure is not a proved completed-negative branch.
  cache = status["warp_cache"]
  assert cache["ownership_released"] is False
  assert (Path(cache["namespace"]) / "owner.lock").exists()


@pytest.mark.parametrize(
  ("prefix", "expected_exit"),
  [("MOCK_INPUT_RANDOM", 0), ("MOCK_FINAL_RANDOM", 1), ("MOCK_REPLICATION_RANDOM", 0)],
)
def test_physical_failure_is_completed_evidence_and_seed11_remains_informative(shell, prefix, expected_exit):
  shell["env"][prefix + "_EXIT"] = "1"
  result, _, durable = launch(shell)
  assert result.returncode == expected_exit, (result.stdout, result.stderr)
  assert len(h._training(shell)) == 1 and len(audit_signature(shell)) == 6
  assert durable_status(durable)["status"] == "trained_audited"
  assert cache_status(durable)["ownership_released"] is True


@pytest.mark.parametrize("fault", ["ppo_count", "bc_count", "optimizer", "objective_lineage", "sidecar"])
def test_final_native_proof_rejects_wrong_work_before_final_audits(shell, fault):
  shell["env"]["MOCK_NATIVE_PROOF_INVALID"] = fault
  result, _, durable = launch(shell)
  assert result.returncode != 0
  assert len(h._training(shell)) == 1 and len(audit_signature(shell)) == 2
  assert (durable / "checkpoints/model_50.pt").is_file()
  assert "Final native" in result.stderr
  assert_owned_cache_retained(durable)
