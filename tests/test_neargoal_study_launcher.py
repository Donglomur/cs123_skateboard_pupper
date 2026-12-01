"""Near-goal acquisition shell contracts using synthetic native/report bytes.

Run with --noconftest. Scheduler, container, trainer and probes are mocked.
The earlier positive-gated study and its tests remain unchanged.
"""

from __future__ import annotations

import json
import importlib.util
import hashlib
from pathlib import Path
import textwrap

import pytest
import test_ground_landing_study_launcher as base
import test_ground_landing_host_compat as host


ROOT = Path(__file__).resolve().parents[1]
STUDY = Path("skateboard/sherlock/studies/near_goal_acquisition_v1")
PROFILE = "near_goal_80_10_10_v1"
MODULE = "skateboard.tools.probe_neargoal_acquisition"
LEGACY_REPORT = base.calibration_report
PARENT_PROOF_SHA = "0fc5a1525e89a0c1698df94b3dec61bd06567aab7fa97b07fd24594dccbd9bd1"
DIAGNOSTIC_COUNTS = (
  "physical_stable_controls", "readiness_controls", "safe_controls",
  "stable_and_ready_controls", "stable_and_safe_controls", "ready_and_safe_controls",
  "stable_ready_safe_controls", "both_within_10mm_controls", "qualified_both_within_10mm_controls",
)


PROBE_MOCK = textwrap.dedent("""\
if module == 'skateboard.tools.probe_neargoal_acquisition':
    output = pathlib.Path(value('--output-dir'))
    output.mkdir(parents=True, exist_ok=True)
    role = value('--role')
    prefix = 'MOCK_' + role.upper() + '_PROBE'
    report_file = os.environ.get(prefix + '_REPORT_FILE')
    if report_file:
        report = pathlib.Path(report_file).read_text()
        report = report.replace('__CHECKPOINT_SHA__', value('--checkpoint-sha256'))
        report = report.replace('__CHECKPOINT_PATH__', value('--checkpoint'))
        (output / 'probe.json').write_text(report)
    print('synthetic ' + role + ' near-goal probe', flush=True)
    if os.environ.get(prefix + '_MUTATE_INPUT'):
        pathlib.Path(value('--checkpoint')).write_bytes(b'changed during ' + role.encode() + b' probe')
    if os.environ.get(prefix + '_REPLACE_OWNER'):
        record = json.loads((output.parent / 'warp-cache.json').read_text())
        lock = pathlib.Path(record['namespace']) / 'owner.lock'
        owner = json.loads(lock.read_text())
        owner['token'] = 'replacement-owner'
        lock.write_text(json.dumps(owner))
    sys.exit(int(os.environ.get(prefix + '_EXIT', '0')))
""")

PROFILE_PROOF_MOCK = textwrap.indent(textwrap.dedent("""\
profile = json.loads(os.environ['MOCK_PROFILE_JSON'])
proof['reset_profile_state'] = dict(schema_version=1, configured_profile=profile,
    last_ppo_profile=profile, source_last_ppo_profile=None,
    source_checkpoint_sha256=value('--checkpoint-sha256'), actor_updates_since_load=500,
    profile_ppo_updates=dict(legacy_reset=2000, near_goal_80_10_10_v1=500),
    profile_ancestry=dict(checkpoint_sha256=value('--checkpoint-sha256'),
        proof_sha256='0fc5a1525e89a0c1698df94b3dec61bd06567aab7fa97b07fd24594dccbd9bd1'))
if os.environ.get('MOCK_PROFILE_PROOF_INVALID'):
    proof['reset_profile_state']['profile_ppo_updates']['near_goal_80_10_10_v1'] = 499
record['reset_profile'] = profile
exposure = json.loads(pathlib.Path(os.environ['MOCK_TRAINING_EXPOSURE_FILE']).read_text())
if os.environ.get('MOCK_EXPOSURE_INVALID') == 'window': exposure['completed_windows'].pop()
if os.environ.get('MOCK_EXPOSURE_INVALID') == 'total': exposure['stage_totals']['0']['safe_rows'] -= 1
exposure_path = output / 'training_exposure.json'
exposure_path.write_text(json.dumps(exposure))
record['training_exposure'] = dict(path=str(exposure_path),
    sha256=hashlib.sha256(exposure_path.read_bytes()).hexdigest())
"""), "    ")


@pytest.fixture
def shell(tmp_path, monkeypatch):
  # Reuse the established isolation harness, replacing only temporary test
  # source pins. No production digest check is disabled.
  monkeypatch.setattr(base, "STUDY", STUDY)
  monkeypatch.setattr(base, "CALIBRATION_MOCK", PROBE_MOCK)
  monkeypatch.setattr(base, "calibration_report", lambda: {})
  proof_hook = "    record['final_native_state'] = proof"
  assert base.NATIVE_PROOF_MOCK.count(proof_hook) == 1
  monkeypatch.setattr(base, "NATIVE_PROOF_MOCK", base.NATIVE_PROOF_MOCK.replace(proof_hook, PROFILE_PROOF_MOCK + proof_hook))
  setup = base.shell.__wrapped__(tmp_path)
  for name in ("profile.json",):
    contents = (ROOT / STUDY / name).read_bytes()
    setup["files"][str(STUDY / name)] = contents
    (setup["driver"] / name).write_bytes(contents)
  setup["files"]["skateboard/tools/probe_neargoal_acquisition.py"] = b"# mocked probe\n"
  setup["files"]["src/mjlab/scripts/export_pupper_policy.py"] = b"# mocked exporter\n"
  setup["files"]["src/mjlab/tasks/pupper_skate/mock_core.py"] = b"# mocked training core\n"
  fingerprint = hashlib.sha256()
  names = ["skateboard/tools/train_board_mount.py", "src/mjlab/scripts/export_pupper_policy.py"]
  names += [name for name in setup["files"] if name.startswith("src/mjlab/tasks/pupper_skate/") and name.endswith(".py")]
  for name in sorted(names):
    fingerprint.update(name.encode() + b"\0")
    fingerprint.update(setup["files"][name])
  setup["bindings"] = dict(final_source=True, trainer_source_fingerprint=fingerprint.hexdigest(),
    probe_source_sha256=hashlib.sha256(setup["files"]["skateboard/tools/probe_neargoal_acquisition.py"]).hexdigest())
  contents = json.dumps(setup["bindings"]).encode()
  setup["files"][str(STUDY / "source_bindings.json")] = contents
  (setup["driver"] / "source_bindings.json").write_bytes(contents)
  setup["env"]["MOCK_PROFILE_JSON"] = (ROOT / STUDY / "profile.json").read_text()
  exposure_path = setup["driver"] / "synthetic-training-exposure.json"
  exposure_path.write_text(json.dumps(training_exposure()))
  setup["env"]["MOCK_TRAINING_EXPOSURE_FILE"] = str(exposure_path)
  mock_path = tmp_path / "mock-bin/apptainer"
  mock_path.write_text(mock_path.read_text().replace("model_50.pt", "model_2492.pt").replace("native_iteration=50,", "native_iteration=2492,"))
  for role in ("parent", "candidate"):
    set_report(setup, role, probe_report(role, bindings=setup["bindings"]))
  base.h._pack(setup)
  return setup


def set_report(shell, role, report):
  flag = "MOCK_" + role.upper() + "_PROBE_REPORT_FILE"
  if report is None:
    shell["env"].pop(flag, None)
    return
  path = shell["driver"] / (role + "-report.json")
  payload = report if isinstance(report, str) else json.dumps(report)
  path.write_text(payload.replace(base.SELECTED_NATIVE_SHA, shell["checkpoint_sha"]))
  shell["env"][flag] = str(path)


def training_exposure():
  def stage(rows):
    return dict(control_rows=rows, physical_stable_rows=rows // 2,
      guard_ready_rows=rows // 4, safe_rows=rows, stable_ready_rows=rows // 4,
      stable_ready_safe_rows=rows // 4, both_feet_within_tolerance_rows=0,
      qualified_foot_rows=0, original_first_events=100 if rows else 0,
      compatible_first_events=0, incompatible_first_events=100 if rows else 0,
      physical_failure_rows=0, timeout_rows=0, terminal_rows=100 if rows else 0,
      reset_count=100 if rows else 0, stable_gated_foot_shaping_sum=rows * 0.125,
      integrated_foot_reward=rows * 0.125 * 0.04)

  windows = []
  for index in range(5):
    windows.append(dict(start_actual_ppo_exclusive=2000 + index * 100,
      end_actual_ppo_inclusive=2100 + index * 100, completed_updates=100,
      start_common_control_counter=64000 + index * 3200,
      end_common_control_counter=67200 + index * 3200, global_controls=3200,
      collected_controls_without_completed_update=0, closed_at_100_update_boundary=True,
      observed_partial_global_window=False,
      stage_statistics={"0": stage(5242880), "1": stage(655360), "2": stage(655360)}))
  initial = [1638, 205, 205]
  totals = {
    key: {name: sum(window["stage_statistics"][key][name] for window in windows)
          for name in windows[0]["stage_statistics"][key]}
    for key in ("0", "1", "2")
  }
  for key in totals:
    totals[key]["reset_count"] += initial[int(key)]
  return dict(schema_version=1, protocol="near_goal_training_exposure_v1",
    reset_profile=json.loads((ROOT / STUDY / "profile.json").read_text()),
    num_envs=2048, step_dt=0.02, rollout_controls_per_update=32, window_updates=100,
    start_actual_ppo=2000, end_actual_ppo=2500, completed_updates=500,
    common_counter_before=64000, common_counter_after_observation=80000,
    common_counter_after_environment=80000, global_controls=16000,
    observed_global_controls=16000, control_rows=32768000, observed_control_rows=32768000,
    unmeasured_control_rows=0, physics_substeps=163840000,
    physics_substeps_without_observed_control=0, collected_controls_without_completed_update=0,
    observed_controls_without_completed_update=0, simulation_counter_before=320000,
    simulation_counter_after=400000, stage_totals=totals, initial_reset_counts=initial,
    completed_windows=windows, current_window=dict(start_actual_ppo_exclusive=2500,
      end_actual_ppo_inclusive=2500, completed_updates=0, start_common_control_counter=80000,
      end_common_control_counter=80000, global_controls=0, collected_controls_without_completed_update=0,
      closed_at_100_update_boundary=False, observed_partial_global_window=False,
      stage_statistics={key: stage(0) for key in ("0", "1", "2")}))


def probe_report(role, compatible=0, bindings=None):
  report = LEGACY_REPORT(compatible)
  recipes = json.loads((ROOT / STUDY / "recipe.json").read_text())
  report.update(
    protocol_version="frozen_native_neargoal_acquisition_probe_v1", role=role,
    diagnostic_readiness_objective=recipes["native_readiness_objective"],
    native_readiness_objective=recipes[
      "native_readiness_objective" if role == "parent" else "ground_landing_objective"
    ],
    reset_profile=json.loads((ROOT / STUDY / "profile.json").read_text()),
    reset_stage_capture_verified=True,
  )
  bindings = bindings or json.loads((ROOT / STUDY / "source_bindings.json").read_text())
  report.update(source_sha256=bindings["trainer_source_fingerprint"], probe_source_sha256=bindings["probe_source_sha256"])
  report["protocol"].pop("easier_start_fraction")
  report["protocol"].update(reset_profile_name=PROFILE, termination="original_physical_and_rider_readiness_v1")
  common = 64000 if role == "parent" else 80000
  report["native_state"] = {
    "actor_updates_completed": 2000 if role == "parent" else 2500,
    "bc_optimizer_steps_completed": 2000, "optimizer_parameter_states": 17,
    "adam_steps": [40000 if role == "parent" else 50000] * 17,
    "native_iteration": 1993 if role == "parent" else 2492,
    "common_step_counter": common,
  }
  profile = report["reset_profile"]
  profile_state = None if role == "parent" else dict(
    schema_version=1, configured_profile=profile, last_ppo_profile=profile,
    source_last_ppo_profile=None, source_checkpoint_sha256=base.SELECTED_NATIVE_SHA,
    actor_updates_since_load=500,
    profile_ppo_updates=dict(legacy_reset=2000, near_goal_80_10_10_v1=500),
    profile_ancestry=dict(checkpoint_sha256=base.SELECTED_NATIVE_SHA, proof_sha256=PARENT_PROOF_SHA),
  )
  report["loaded_training_provenance"] = dict(
    board_aware_training_state=dict(
      actor_updates_completed=2000 if role == "parent" else 2500,
      bc_optimizer_steps_completed=2000, actor_updates_since_load=34 if role == "parent" else 500,
      source_checkpoint_sha256=base.SELECTED_NATIVE_SHA,
    ),
    board_mount_readiness=dict(configured_objective=report["native_readiness_objective"]),
    board_mount_reset_profile=profile_state,
  )
  report["work"]["common_step_counter_before"] = common
  report["work"]["common_step_counter_after"] = common + report["work"]["global_controls"]
  counts = {"0": 1638, "1": 205, "2": 205}
  summaries = {
    key: dict(worlds=value, first_events=value, compatible_first_events=0,
              physical_failures=0, timeouts=0, unfinished=0)
    for key, value in counts.items()
  }
  summaries["0"]["compatible_first_events"] = compatible
  for trial in report["first_episodes"]["trials"]:
    world = trial["world"]
    trial["reset_stage"] = 0 if world < 1638 else 1 if world < 1843 else 2
    accepted = trial["first_event"]["compatible"]
    trial["diagnostics"] = dict(
      physical_stable_controls=80, readiness_controls=50, safe_controls=trial["scored_controls"],
      stable_and_ready_controls=50, stable_and_safe_controls=80, ready_and_safe_controls=50,
      stable_ready_safe_controls=50, both_within_10mm_controls=50 if accepted else 0,
      qualified_both_within_10mm_controls=50 if accepted else 0,
      maximum_physical_dwell_s=1.5, maximum_readiness_dwell_s=1.0,
      maximum_qualified_foot_dwell_s=1.0 if accepted else 0.0,
      minimum_foot_norm_m=[0.005, 0.005] if accepted else [0.03, 0.03],
      minimum_simultaneous_max_norm_m=0.005 if accepted else 0.03,
      stable_gated_foot_shaping_sum=20.0, stable_gated_foot_shaping_reward_sum=0.8,
    )
  for stage, summary in summaries.items():
    trials = [trial for trial in report["first_episodes"]["trials"] if trial["reset_stage"] == int(stage)]
    summary.update(
      scored_controls=sum(trial["scored_controls"] for trial in trials),
      diagnostic_control_counts={key: sum(trial["diagnostics"][key] for trial in trials) for key in DIAGNOSTIC_COUNTS},
      stable_gated_foot_shaping_sum=sum(trial["diagnostics"]["stable_gated_foot_shaping_sum"] for trial in trials),
      stable_gated_foot_shaping_reward_sum=sum(trial["diagnostics"]["stable_gated_foot_shaping_reward_sum"] for trial in trials),
    )
  report["first_episodes"]["by_stage"] = summaries
  report["gate"].update(passed=True, expected_stage_counts=counts, positive_event_requirement=False)
  return report


def probes(shell):
  return base.h._commands(shell, MODULE)


def load_runtime(shell):
  spec = importlib.util.spec_from_file_location("near_goal_runtime", shell["driver"] / "study_runtime.py")
  runtime = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(runtime)
  return runtime


def report_for_shell(shell, role, compatible=0):
  report = json.loads(json.dumps(probe_report(role, compatible, shell["bindings"])).replace(base.SELECTED_NATIVE_SHA, shell["checkpoint_sha"]))
  report["checkpoint_sha256"] = shell["checkpoint_sha"]
  return report


def assert_probe_archived(durable, role, *, gate=True):
  manifest = json.loads((durable / "artifact-manifest.json").read_text())["sha256"]
  names = [role + "_probe_process.json", role + "_probe.log", role + "_probe/probe.json"]
  if gate:
    names.append(role + "_probe_gate.json")
  for name in names:
    assert name in manifest and base.h._sha(durable / name) == manifest[name]


def test_dry_run_creates_nothing_and_keeps_fixed_allocation(shell):
  base.test_dry_run_prints_fixed_allocation_without_writing_or_submitting(shell)


def test_submit_uses_selected_native_and_never_precreates_durable_run(shell):
  base.test_submit_creates_only_scratch_and_pins_the_complete_selected_recipe(shell)


@pytest.mark.parametrize("flag", ["--source-sha256", "--checkpoint-sha256"])
def test_mismatched_digest_never_reaches_scheduler(shell, flag):
  base.test_mismatched_digest_never_reaches_the_scheduler(shell, flag)


@pytest.mark.parametrize("artifact", ["source_archive", "checkpoint"])
def test_changed_input_stops_before_container(shell, artifact):
  base.test_input_mutation_after_submission_stops_before_any_container(shell, artifact)


@pytest.mark.parametrize(
  "extra",
  [("--iterations", "10"), ("--reset-profile", "legacy"),
   ("--easier-start-fraction", "0.2"), ("--partition", "gpu")],
)
def test_unselected_recipe_overrides_never_submit(shell, extra):
  base.test_study_does_not_accept_unregistered_recipe_overrides(shell, extra)


def test_host_helper_and_all_embedded_host_blocks_preserve_python36():
  directory = ROOT / STUDY
  for name in ("submit.sh", "batch.sbatch"):
    for source in host.host_heredocs(directory / name):
      host.assert_host36(source)
  host.assert_host36((directory / "study_runtime.py").read_text())


@pytest.mark.parametrize("role", ["parent", "candidate"])
@pytest.mark.parametrize("compatible", [0, 1])
def test_valid_probe_opens_integrity_gate_independent_of_positivity(shell, role, compatible):
  runtime = load_runtime(shell)
  report = report_for_shell(shell, role, compatible)
  gate = runtime.validate_probe(report, shell["checkpoint_sha"], role)
  assert gate["passed"] is True
  assert gate["positivity_required"] is False
  assert gate["compatible_stage0_first_events"] == compatible


@pytest.mark.parametrize(
  ("fault", "message"),
  [("wrong_role", "identity"), ("parent_clock", "work counters"),
   ("wrong_profile", "reset profile"), ("frozen_changed", "Frozen"),
   ("wrong_source", "source identity"), ("uncaptured_stages", "capture"),
   ("wrong_native_count", "native counters"), ("wrong_profile_ancestry", "profile metadata")],
)
def test_candidate_probe_rejects_role_state_or_protocol_substitution(shell, fault, message):
  runtime = load_runtime(shell)
  report = report_for_shell(shell, "candidate")
  assert runtime.validate_probe(report, shell["checkpoint_sha"], "candidate")["passed"]
  if fault == "wrong_role":
    report["role"] = "parent"
  elif fault == "parent_clock":
    report["work"]["common_step_counter_before"] = 64000
    report["work"]["common_step_counter_after"] = 64750
  elif fault == "wrong_profile":
    report["reset_profile"]["probabilities"] = [0.1, 0.1, 0.8]
  elif fault == "frozen_changed":
    report["frozen_state"]["unchanged"] = False
  elif fault == "wrong_source":
    report["source_sha256"] = "f" * 64
  elif fault == "uncaptured_stages":
    report["reset_stage_capture_verified"] = False
  elif fault == "wrong_native_count":
    report["native_state"]["actor_updates_completed"] = 2000
  elif fault == "wrong_profile_ancestry":
    report["loaded_training_provenance"]["board_mount_reset_profile"]["profile_ppo_updates"][PROFILE] = 499
  with pytest.raises(ValueError, match=message):
    runtime.validate_probe(report, shell["checkpoint_sha"], "candidate")


def test_zero_compatibility_parent_and_candidate_run_full_registered_pipeline(shell):
  original_sha = base.h._sha(shell["checkpoint"])
  result, run, durable = base.launch(shell)
  assert result.returncode == 0, (result.stdout, result.stderr)
  smoke, train = base.h._commands(shell, "skateboard.tools.train_board_mount")
  assert "--smoke-test" in smoke and smoke[smoke.index("--num-envs") + 1] == "2"
  for call in (smoke, train):
    assert call[call.index("--checkpoint") + 1] == str(shell["checkpoint"])
    assert call[call.index("--checkpoint-sha256") + 1] == original_sha
    assert call[call.index("--reset-profile") + 1] == PROFILE
    assert "--allow-reset-profile-migration" in call
    assert "--allow-readiness-v1-migration" in call
    assert "--ground-landing-objective" in call
    assert "--initialize-only" not in call
    if "--easier-start-fraction" in call:
      assert float(call[call.index("--easier-start-fraction") + 1]) == 0.0
  for flag, value in (("--iterations", "500"), ("--num-envs", "2048"),
                      ("--seed", "10"), ("--save-interval", "10")):
    assert train[train.index(flag) + 1] == value
  parent, candidate = probes(shell)
  assert parent[parent.index("--role") + 1] == "parent"
  assert candidate[candidate.index("--role") + 1] == "candidate"
  assert parent[parent.index("--checkpoint") + 1] == str(shell["checkpoint"])
  final_native = run / "train/model_2492.pt"
  assert candidate[candidate.index("--checkpoint") + 1] == str(final_native)
  assert candidate[candidate.index("--checkpoint-sha256") + 1] == base.h._sha(final_native)
  assert base.h._sha(final_native) != original_sha
  audits = base.h._commands(shell, "skateboard.tools.mount_audit")
  calls = [call["python_args"] for call in base.h._calls(shell, "apptainer")]
  assert calls.index(smoke) < calls.index(audits[1]) < calls.index(parent)
  assert calls.index(parent) < calls.index(train) < calls.index(candidate) < calls.index(audits[2])
  assert base.audit_signature(shell) == [
    ("input_audit.json", "64", "10", False, "physical"),
    ("input_nominal_audit.json", "1", "10", True, "physical"),
    ("audit.json", "64", "10", False, "physical"),
    ("nominal_audit.json", "1", "10", True, "physical"),
    ("replication_seed11_audit.json", "64", "11", False, "physical"),
    ("replication_seed11_nominal_audit.json", "1", "11", True, "physical"),
  ]
  assert all("--reset-profile" not in call for call in audits)
  assert all("--ground-landing-objective" not in call for call in audits)
  for role, common in (("parent", 64000), ("candidate", 80000)):
    gate = json.loads((durable / (role + "_probe_gate.json")).read_text())
    assert gate["passed"] is True and gate["positivity_required"] is False
    assert gate["compatible_stage0_first_events"] == 0
    report = json.loads((durable / (role + "_probe/probe.json")).read_text())
    assert report["work"]["common_step_counter_before"] == common
    assert gate["report_sha256"] == base.h._sha(durable / (role + "_probe/probe.json"))
    process = json.loads((durable / (role + "_probe_process.json")).read_text())
    assert process["status"] == "passed" and process["returncode"] == 0
    assert process["role"] == role and process["checkpoint_sha256"] == report["checkpoint_sha256"]
    assert process["process_exited"] and process["process_group_quiescent"]
    assert_probe_archived(durable, role)
  status = base.durable_status(durable)
  assert status["status"] == "trained_audited" and status["audits_completed"]
  assert status["training_completed"] and not status["qualified"]
  cache = base.cache_status(durable)
  assert cache["ownership_released"] is True
  assert not (Path(cache["namespace"]) / "owner.lock").exists()
  assert base.h._sha(shell["checkpoint"]) == original_sha


@pytest.mark.parametrize("role", ["parent", "candidate"])
@pytest.mark.parametrize("fault", ["exit2", "exit124", "malformed"])
def test_probe_error_stops_next_phase_and_retains_cache_and_completed_evidence(shell, role, fault):
  if fault == "malformed":
    set_report(shell, role, "not JSON")
  else:
    shell["env"]["MOCK_" + role.upper() + "_PROBE_EXIT"] = fault.removeprefix("exit")
  result, _, durable = base.launch(shell)
  assert result.returncode != 0
  assert len(base.h._training(shell)) == (0 if role == "parent" else 1)
  assert len(base.audit_signature(shell)) == 2
  assert len(probes(shell)) == (1 if role == "parent" else 2)
  process = json.loads((durable / (role + "_probe_process.json")).read_text())
  assert process["status"] == "error"
  assert "JSONDecodeError" in process["error"] if fault == "malformed" else "failed with exit" in process["error"]
  assert_probe_archived(durable, role, gate=False)
  base.assert_owned_cache_retained(durable)
  if role == "candidate":
    assert_probe_archived(durable, "parent")
    assert (durable / "checkpoints/model_2492.pt").is_file()


@pytest.mark.parametrize("role", ["parent", "candidate"])
def test_probe_cannot_mutate_its_native_input(shell, role):
  shell["env"]["MOCK_" + role.upper() + "_PROBE_MUTATE_INPUT"] = "1"
  result, _, durable = base.launch(shell)
  assert result.returncode != 0
  assert len(base.h._training(shell)) == (0 if role == "parent" else 1)
  assert len(base.audit_signature(shell)) == 2
  process = json.loads((durable / (role + "_probe_process.json")).read_text())
  assert "changed during probe" in process["error"]
  base.assert_owned_cache_retained(durable)


def test_training_preemption_preserves_parent_probe_and_saved_native(shell):
  shell["env"]["MOCK_TRAIN_SIGTERM"] = "1"
  result, _, durable = base.launch(shell)
  assert result.returncode == 143, (result.stdout, result.stderr)
  assert len(probes(shell)) == 1 and len(base.h._training(shell)) == 1
  assert len(base.audit_signature(shell)) == 2
  assert (durable / "checkpoints/model_2492.pt").is_file()
  status = base.durable_status(durable)
  assert status["status"] == "interrupted" and status["training_completed"] is False
  assert not (durable / "candidate_probe_process.json").exists()
  assert_probe_archived(durable, "parent")
  base.assert_owned_cache_retained(durable)


def test_completed_pipeline_never_releases_another_cache_owner(shell):
  shell["env"]["MOCK_CANDIDATE_PROBE_REPLACE_OWNER"] = "1"
  result, _, durable = base.launch(shell)
  assert result.returncode != 0
  assert base.durable_status(durable)["status"] == "cache_ownership_error"
  cache = base.cache_status(durable)
  owner = json.loads((Path(cache["namespace"]) / "owner.lock").read_text())
  assert owner["token"] == "replacement-owner"


@pytest.mark.parametrize("fault", ["ppo_count", "optimizer", "sidecar", "reset_profile"])
def test_bad_final_native_proof_stops_before_candidate_probe(shell, fault):
  if fault == "reset_profile":
    shell["env"]["MOCK_PROFILE_PROOF_INVALID"] = "1"
  else:
    shell["env"]["MOCK_NATIVE_PROOF_INVALID"] = fault
  result, _, durable = base.launch(shell)
  assert result.returncode != 0
  assert len(base.h._training(shell)) == 1 and len(probes(shell)) == 1
  assert len(base.audit_signature(shell)) == 2
  assert "Final native" in result.stderr
  assert (durable / "checkpoints/model_2492.pt").is_file()
  base.assert_owned_cache_retained(durable)


@pytest.mark.parametrize("fault", ["window", "total"])
def test_training_exposure_must_cover_all_500_updates_and_reconcile(shell, fault):
  shell["env"]["MOCK_EXPOSURE_INVALID"] = fault
  result, _, durable = base.launch(shell)
  assert result.returncode != 0
  assert len(base.h._training(shell)) == 1 and len(probes(shell)) == 1
  assert len(base.audit_signature(shell)) == 2
  assert "five 100-update windows" in result.stderr if fault == "window" else "do not reconcile" in result.stderr
  assert (durable / "train/training_exposure.json").is_file()
  base.assert_owned_cache_retained(durable)


def test_provisional_source_bindings_stop_before_any_container(shell):
  files = dict(shell["files"])
  key = str(STUDY / "source_bindings.json")
  value = json.loads(files[key])
  value["final_source"] = False
  files[key] = json.dumps(value).encode()
  base.h._pack(shell, files=files)
  result = base.submit(shell)
  assert result.returncode == 0
  result = base.batch(shell, base.arguments(shell))
  assert result.returncode != 0 and not base.h._calls(shell, "apptainer")
  assert "bindings" in result.stderr
