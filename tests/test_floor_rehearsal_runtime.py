"""Rehearsal evidence checks with synthetic bytes only; use --noconftest.

No tensor, checkpoint, simulator or model package is imported. The subprocess
boundary writes an existing synthetic JSON fixture; it executes no policy.
"""

import copy
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
import test_ground_landing_host_compat as host
import test_neargoal_study_launcher as old

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / 'skateboard/sherlock/studies/floor_rehearsal_v1/study_runtime.py'
NEAR = 'near_goal_80_10_10_v1'
TARGET = 'floor_rehearsal_20_10_70_v1'


def write(path, value):
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False))
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


@pytest.fixture
def case(tmp_path):
    directory = tmp_path / 'study'
    directory.mkdir()
    local_runtime = directory / 'study_runtime.py'
    local_runtime.write_bytes(RUNTIME.read_bytes())
    original = json.loads((ROOT / old.STUDY / 'recipe.json').read_text())
    ground, diagnostic = original['ground_landing_objective'], original['native_readiness_objective']
    near = json.loads((ROOT / old.STUDY / 'profile.json').read_text())
    profiles = {NEAR: near}
    for name, probabilities in (('floor_rehearsal_10_10_80_v1', [0.1, 0.1, 0.8]),
                                (TARGET, [0.2, 0.1, 0.7])):
        profiles[name] = dict(near, name=name, probabilities=probabilities)
    write(directory / 'recipe.json', ground)
    write(directory / 'diagnostic_recipe.json', diagnostic)
    write(directory / 'profiles.json', profiles)
    spec = importlib.util.spec_from_file_location('rehearsal_runtime_test', local_runtime)
    runtime = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    checkpoint = tmp_path / 'synthetic-parent.pt'
    checkpoint.write_bytes(b'synthetic ordinary bytes, never a native checkpoint')
    checkpoint_sha = runtime.digest(checkpoint)
    selection = dict(input=dict(actual_ppo=2500, native_iteration=2492,
        checkpoint=dict(path=str(checkpoint), sha256=checkpoint_sha)),
        training=dict(profile=TARGET, additional_ppo_updates=37, target_actual_ppo=2537),
        source=dict(trainer_fingerprint='a' * 64, probe_sha256='b' * 64))
    state = dict(schema_version=2, curriculum_stage='floor_free', policy_stage='floor_free',
        source_checkpoint_stage='floor_free', source_checkpoint_sha256=runtime.ANCESTRY['checkpoint_sha256'],
        actor_updates_completed=2500, actor_updates_since_load=500,
        scheduler_learning_rate=0.0001, status='ppo_candidate_unaudited', hardware_qualified=False,
        last_update_method='ppo', bc_optimizer_steps_completed=2000, bc_optimizer_steps_since_load=0,
        supervised_initialization=dict(provenance={'synthetic_test_only': True}, optimizer_steps=2000))
    readiness = dict(schema_version=2, configured_objective=ground, last_ppo_objective=ground,
        source_last_ppo_objective=diagnostic, source_checkpoint_sha256=state['source_checkpoint_sha256'],
        actor_updates_since_load=500, objective_ppo_updates=runtime.objective_counts(2500),
        objective_ancestry=runtime.ANCESTRY)
    profile = dict(schema_version=1, configured_profile=near, last_ppo_profile=near,
        source_last_ppo_profile=None, source_checkpoint_sha256=state['source_checkpoint_sha256'],
        actor_updates_since_load=500, profile_ppo_updates={'legacy_reset': 2000, NEAR: 500},
        profile_ancestry=runtime.ANCESTRY)
    parent = dict(verification='PASS', checkpoint_sha256=checkpoint_sha, native_iteration=2492,
        native_training_state=state, native_ground_landing_state=readiness,
        reset_profile_verification=dict(verification='PASS', checkpoint_sha256=checkpoint_sha, native=profile),
        ground_landing_objective_verification=dict(verification='PASS', checkpoint_sha256=checkpoint_sha, native=readiness),
        final_common_step_counter=80000, optimizer_parameter_states=17,
        optimizer_steps_after=[50000.0] * 17, optimizer_learning_rates=[0.0001],
        critic_and_optimizer_all_finite=True, trainer_sidecar_independently_matched=True,
        extra_inspector_field='permitted outside portable projection')
    selection['input']['independent_proof'] = write(tmp_path / 'input-proof.json', parent)
    return dict(runtime=runtime, selection=selection, parent=parent, profiles=profiles,
                ground=ground, diagnostic=diagnostic, directory=tmp_path)


def final_proof(case):
    runtime, selection = case['runtime'], case['selection']
    n = selection['training']['additional_ppo_updates']
    total, profile = 2500 + n, case['profiles'][selection['training']['profile']]
    source_sha = selection['input']['checkpoint']['sha256']
    readiness = dict(schema_version=2, configured_objective=case['ground'], last_ppo_objective=case['ground'],
        source_last_ppo_objective=case['ground'], source_checkpoint_sha256=source_sha,
        actor_updates_since_load=n, objective_ppo_updates=runtime.objective_counts(total),
        objective_ancestry=runtime.ANCESTRY)
    profile_state = dict(schema_version=2, configured_profile=profile, last_ppo_profile=profile,
        source_last_ppo_profile=case['profiles'][NEAR], source_checkpoint_sha256=source_sha,
        actor_updates_since_load=n,
        profile_ppo_updates={'legacy_reset': 2000, NEAR: 500, profile['name']: n},
        profile_ancestry=runtime.ANCESTRY,
        profile_transition=dict(source_profile=case['profiles'][NEAR], target_profile=profile,
            source_checkpoint_sha256=source_sha,
            source_proof_sha256=selection['input']['independent_proof']['sha256'],
            source_actual_ppo_updates=2500, source_profile_ppo_updates={'legacy_reset': 2000, NEAR: 500},
            source_objective_ppo_updates=runtime.objective_counts(2500)))
    return dict(schema_version=1, scope=runtime.TRAINER_SCOPE, checkpoint_sha256='c' * 64,
        native_iteration=2492 + n - 1, actor_updates_completed=total, actor_updates_since_load=n,
        bc_optimizer_steps_completed=2000, bc_optimizer_steps_since_load=0,
        optimizer_state_count=17, adam_steps_each=[20 * total] * 17,
        optimizer_learning_rates=[0.0001], optimizer_moments_all_finite=True,
        common_step_counter=32 * total, objective_ppo_updates=runtime.objective_counts(total),
        readiness_state=readiness, reset_profile_state=profile_state)


def report(case, role='parent', compatible=0):
    runtime, selection = case['runtime'], case['selection']
    value = old.probe_report('candidate', compatible)
    total = 2500 if role == 'parent' else selection['training']['target_actual_ppo']
    kind = 'independent' if role == 'parent' else 'trainer_sidecar'
    if role == 'parent':
        proof, descriptor = case['parent'], selection['input']['independent_proof']
        state, readiness = proof['native_training_state'], proof['native_ground_landing_state']
        profile = proof['reset_profile_verification']['native']
    else:
        proof = final_proof(case)
        descriptor = write(case['directory'] / 'candidate-proof.json', proof)
        state = copy.deepcopy(case['parent']['native_training_state'])
        state.update(actor_updates_completed=total, actor_updates_since_load=total - 2500,
            source_checkpoint_sha256=selection['input']['checkpoint']['sha256'], source_checkpoint_stage='floor_free')
        readiness, profile = proof['readiness_state'], proof['reset_profile_state']
    value.update(protocol_version='frozen_native_floor_rehearsal_probe_v1', role=role,
        checkpoint_sha256=proof['checkpoint_sha256'], native_readiness_objective=case['ground'],
        source_sha256=selection['source']['trainer_fingerprint'], probe_source_sha256=selection['source']['probe_sha256'],
        native_expectations=dict(ppo=total, bc=2000, adam=20 * total, common=32 * total,
            training_profile=NEAR if role == 'parent' else selection['training']['profile']),
        native_proof=dict(kind=kind, sha256=descriptor['sha256'], scope=runtime.PROOF_SCOPES[kind],
            independent_verification_required_after_training=True),
        validated_native_proof=runtime.project_proof(proof, descriptor, kind),
        loaded_training_provenance=dict(board_aware_training_state=copy.deepcopy(state),
            board_mount_readiness=copy.deepcopy(readiness), board_mount_reset_profile=copy.deepcopy(profile)))
    value['native_state'].update(actor_updates_completed=total, adam_steps=[20 * total] * 17,
        common_step_counter=32 * total, native_iteration=proof['native_iteration'])
    value['work'].update(common_step_counter_before=32 * total,
        common_step_counter_after=32 * total + value['work']['global_controls'])
    return value, descriptor


def exposure(case):
    selection = case['selection']
    n = selection['training']['additional_ppo_updates']
    value = old.training_exposure()
    prototype = value['completed_windows'][0]
    counts = ('control_rows', 'physical_stable_rows', 'guard_ready_rows', 'safe_rows',
        'stable_ready_rows', 'stable_ready_safe_rows', 'both_feet_within_tolerance_rows',
        'qualified_foot_rows', 'original_first_events', 'compatible_first_events',
        'incompatible_first_events', 'physical_failure_rows', 'timeout_rows', 'terminal_rows', 'reset_count')
    def window(start, updates, closed):
        item = copy.deepcopy(prototype)
        item.update(start_actual_ppo_exclusive=start, end_actual_ppo_inclusive=start + updates,
            completed_updates=updates, start_common_control_counter=32 * start,
            end_common_control_counter=32 * (start + updates), global_controls=32 * updates,
            closed_at_100_update_boundary=closed, observed_partial_global_window=False)
        # Deliberately give all synthetic rows to stage2; no chance-distribution gate.
        for stage, stats in item['stage_statistics'].items():
            stats.update({key: 0 for key in counts})
            stats.update(stable_gated_foot_shaping_sum=0.0, integrated_foot_reward=0.0)
            if stage == '2':
                stats['control_rows'] = 65536 * updates
                stats['safe_rows'] = 65536 * updates
        return item
    windows = [window(2500 + index * 100, 100, True) for index in range(n // 100)]
    tail = window(2500 + n - n % 100, n % 100, False)
    totals = {stage: {key: sum(w['stage_statistics'][stage][key] for w in windows + [tail])
                     for key in tail['stage_statistics'][stage]} for stage in ('0', '1', '2')}
    for stage in totals:
        totals[stage]['reset_count'] += value['initial_reset_counts'][int(stage)]
    value.update(protocol='floor_rehearsal_training_exposure_v1',
        reset_profile=case['profiles'][selection['training']['profile']], start_actual_ppo=2500,
        end_actual_ppo=2500 + n, completed_updates=n, common_counter_before=80000,
        common_counter_after_observation=32 * (2500 + n), common_counter_after_environment=32 * (2500 + n),
        global_controls=32 * n, observed_global_controls=32 * n, control_rows=65536 * n,
        observed_control_rows=65536 * n, physics_substeps=327680 * n,
        simulation_counter_after=value['simulation_counter_before'] + 160 * n,
        stage_totals=totals, completed_windows=windows, current_window=tail)
    return value


@pytest.mark.parametrize('n', [1, 37, 100, 250])
def test_dynamic_endpoint_and_partial_exposure_are_valid(case, n):
    case['selection']['training'].update(additional_ppo_updates=n, target_actual_ppo=2500 + n)
    native = final_proof(case)
    case['runtime'].validate_final_native(native, native['checkpoint_sha256'], case['selection'])
    case['runtime'].validate_exposure(exposure(case), case['selection'], case['profiles'][TARGET])


@pytest.mark.parametrize('role', ['parent', 'candidate'])
@pytest.mark.parametrize('profile', ['floor_rehearsal_10_10_80_v1', TARGET])
def test_valid_both_roles_keep_diagnostic_near_reset_and_zero_positive_gate(case, role, profile):
    case['selection']['training']['profile'] = profile
    value, descriptor = report(case, role)
    gate = case['runtime'].validate_probe(value, value['checkpoint_sha256'], role, case['selection'], descriptor)
    assert gate['passed'] is True
    assert gate['compatible_stage0_first_events'] == 0
    assert gate['positivity_required'] is False


@pytest.mark.parametrize('fault', ['profile_ancestry', 'proof_kind', 'proof_projection', 'native_count',
                                 'diagnostic_distribution', 'frozen_normalizer', 'unscored_work'])
def test_candidate_report_rejects_protocol_and_proof_corruption(case, fault):
    value, descriptor = report(case, 'candidate')
    if fault == 'profile_ancestry':
        value['loaded_training_provenance']['board_mount_reset_profile']['profile_transition']['source_proof_sha256'] = 'd' * 64
    elif fault == 'proof_kind':
        value['native_proof']['kind'] = 'independent'
    elif fault == 'proof_projection':
        value['validated_native_proof']['adam_steps_each'][0] -= 1
    elif fault == 'native_count':
        value['native_state']['actor_updates_completed'] -= 1
    elif fault == 'diagnostic_distribution':
        value['reset_profile'] = case['profiles'][TARGET]
    elif fault == 'frozen_normalizer':
        value['frozen_state']['after_components']['actor_state_dict'] = 'd' * 64
    else:
        value['work']['unscored_postreset_rows'] += 2048
    with pytest.raises(ValueError):
        case['runtime'].validate_probe(value, value['checkpoint_sha256'], 'candidate', case['selection'], descriptor)


@pytest.mark.parametrize('fault', ['missing_tail', 'window_gap', 'totals', 'extra_physics'])
def test_exposure_rejects_lost_partial_window_or_unaccounted_work(case, fault):
    case['selection']['training'].update(additional_ppo_updates=250, target_actual_ppo=2750)
    value = exposure(case)
    if fault == 'missing_tail':
        value['current_window']['completed_updates'] = 0
    elif fault == 'window_gap':
        value['completed_windows'][1]['start_actual_ppo_exclusive'] += 1
    elif fault == 'totals':
        value['stage_totals']['2']['safe_rows'] -= 1
    else:
        value['simulation_counter_after'] += 1
    with pytest.raises(ValueError):
        case['runtime'].validate_exposure(value, case['selection'], case['profiles'][TARGET])


@pytest.mark.parametrize('fault', ['invalid_lr', 'bc_reset', 'relabelled_updates', 'wrong_input', 'wrong_proof'])
def test_final_native_rejects_state_reset_or_ancestry_relabelling(case, fault):
    value = final_proof(case)
    if fault == 'invalid_lr':
        value['optimizer_learning_rates'] = [0.0]
    elif fault == 'bc_reset':
        value['bc_optimizer_steps_completed'] = 0
    elif fault == 'relabelled_updates':
        value['reset_profile_state']['profile_ppo_updates']['legacy_reset'] += 1
    elif fault == 'wrong_input':
        value['reset_profile_state']['profile_transition']['source_checkpoint_sha256'] = 'd' * 64
    else:
        value['reset_profile_state']['profile_transition']['source_proof_sha256'] = 'd' * 64
    with pytest.raises(ValueError):
        case['runtime'].validate_final_native(value, value['checkpoint_sha256'], case['selection'])


@pytest.mark.parametrize('final_rate', [0.00005, 0.0001, 0.001])
def test_candidate_chain_accepts_consistent_adaptive_learning_rate(case, final_rate):
    runtime, selection = case['runtime'], case['selection']
    value, descriptor = report(case, 'candidate')
    proof = final_proof(case)
    proof['optimizer_learning_rates'] = [final_rate]
    descriptor = write(Path(descriptor['path']), proof)
    value['native_proof']['sha256'] = descriptor['sha256']
    value['validated_native_proof'] = runtime.project_proof(proof, descriptor, 'trainer_sidecar')
    state = value['loaded_training_provenance']['board_aware_training_state']
    state['scheduler_learning_rate'] = final_rate
    projected = runtime.validate_final_native(proof, proof['checkpoint_sha256'], selection)
    assert projected['scheduler_learning_rate'] == final_rate
    assert case['parent']['native_training_state']['scheduler_learning_rate'] == 0.0001
    assert runtime.validate_probe(value, value['checkpoint_sha256'], 'candidate', selection, descriptor)['passed']
    # A consistent sidecar alone must not hide a different actual native LR.
    state['scheduler_learning_rate'] = final_rate * 2
    with pytest.raises(ValueError, match='loaded native provenance'):
        runtime.validate_probe(value, value['checkpoint_sha256'], 'candidate', selection, descriptor)


@pytest.mark.parametrize('rates', [[], [0.0], [-0.1], [True], [float('nan')],
                                  [float('inf')], [0.0001, 0.001]])
def test_final_native_rejects_invalid_or_inconsistent_learning_rates(case, rates):
    proof = final_proof(case)
    proof['optimizer_learning_rates'] = rates
    with pytest.raises(ValueError):
        case['runtime'].validate_final_native(proof, proof['checkpoint_sha256'], case['selection'])


def test_parent_scheduler_and_optimizer_mismatch_still_rejected(case):
    case['parent']['optimizer_learning_rates'] = [0.001]
    case['selection']['input']['independent_proof'] = write(
        case['directory'] / 'input-proof.json', case['parent'])
    proof = final_proof(case)
    with pytest.raises(ValueError, match='learning rates'):
        case['runtime'].validate_final_native(proof, proof['checkpoint_sha256'], case['selection'])


def test_parent_accepts_actual_preempted_since_load_not_assumed500(case):
    parent, runtime = case['parent'], case['runtime']
    for state in (parent['native_training_state'], parent['native_ground_landing_state'],
                  parent['reset_profile_verification']['native']):
        state['actor_updates_since_load'] = 34
        state['source_checkpoint_sha256'] = 'd' * 64
    parent['native_ground_landing_state']['source_last_ppo_objective'] = case['ground']
    parent['reset_profile_verification']['native']['source_last_ppo_profile'] = case['profiles'][NEAR]
    case['selection']['input']['independent_proof'] = write(case['directory'] / 'input-proof.json', parent)
    value, descriptor = report(case)
    assert runtime.validate_probe(value, value['checkpoint_sha256'], 'parent', case['selection'], descriptor)['passed']


def test_input_proof_bytes_must_match_pin(case):
    value, descriptor = report(case)
    Path(descriptor['path']).write_text('{}')
    with pytest.raises(ValueError, match='SHA binding'):
        case['runtime'].validate_probe(value, value['checkpoint_sha256'], 'parent', case['selection'])


def test_fake_separate_probe_process_archives_integrity_only_gate(case):
    runtime, selection = case['runtime'], case['selection']
    run = case['directory'] / 'run'
    run.mkdir()
    value, _ = report(case)
    source = case['directory'] / 'synthetic-report.json'
    source.write_text(json.dumps(value))
    command = [sys.executable, '-c',
        'import pathlib,sys; p=pathlib.Path(sys.argv[1]); p.mkdir(); (p/"probe.json").write_bytes(pathlib.Path(sys.argv[2]).read_bytes())',
        str(run / 'parent_probe'), str(source)]
    assert runtime.run_probe(run, Path(selection['input']['checkpoint']['path']),
        selection['input']['checkpoint']['sha256'], 'parent', command, selection, 'e' * 64) == 0
    process = json.loads((run / 'parent_probe_process.json').read_text())
    gate = json.loads((run / 'parent_probe_gate.json').read_text())
    assert process['status'] == 'passed' and process['process_group_quiescent']
    assert gate['passed'] and gate['selection_sha256'] == 'e' * 64
    with pytest.raises(ValueError, match='preexisting'):
        runtime.run_probe(run, Path(selection['input']['checkpoint']['path']),
            selection['input']['checkpoint']['sha256'], 'parent', command, selection)


def test_failed_fake_process_cannot_leave_success_gate(case):
    runtime, selection = case['runtime'], case['selection']
    run = case['directory'] / 'failed-run'
    run.mkdir()
    assert runtime.run_probe(run, Path(selection['input']['checkpoint']['path']),
        selection['input']['checkpoint']['sha256'], 'parent',
        [sys.executable, '-c', 'raise SystemExit(7)'], selection) == 2
    assert not (run / 'parent_probe_gate.json').exists()
    status = json.loads((run / 'parent_probe_process.json').read_text())
    assert status['status'] == 'error' and status['returncode'] == 7
    assert status['process_exited'] and status['process_group_quiescent']


def test_host36_grammar_and_safe_help_without_selection_import(tmp_path):
    host.assert_host36(RUNTIME.read_text())
    result = subprocess.run([sys.executable, str(RUNTIME), '--help'], cwd=tmp_path,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    assert result.returncode == 0, result.stderr
    assert '--selection-sha256' in result.stdout
    assert not list(tmp_path.iterdir())
