#!/usr/bin/env python3
"""Bound and validate diagnostic near-goal probes; Python 3.6+ stdlib only.

Exit 0 means valid diagnostics, regardless of compatibility count; every other
exit stops the pipeline. This file never loads a model or starts Slurm.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import selectors
import signal
import subprocess
import time

WALL_CAP_SECONDS = 900
TERMINATION_GRACE_SECONDS = 5
MAX_LOG_BYTES = 8 * 1024**2
MAX_REPORT_BYTES = 32 * 1024**2
INPUT_SHA = "78436047dff1296db83db8a09003ecbd3e6ab7fbb46314ed70f40629bcf847fd"
DIAGNOSTIC_COUNTS = ('physical_stable_controls', 'readiness_controls', 'safe_controls',
                     'stable_and_ready_controls', 'stable_and_safe_controls',
                     'ready_and_safe_controls', 'stable_ready_safe_controls',
                     'both_within_10mm_controls', 'qualified_both_within_10mm_controls')


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key: " + key)
        result[key] = value
    return result


def read_json(path):
    if path.is_symlink() or path.stat().st_size > MAX_REPORT_BYTES:
        raise ValueError("Report must be an ordinary bounded JSON file")
    return json.loads(path.read_text(), object_pairs_hook=unique_keys,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def integer(value, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError("Invalid nonnegative integer counter")
    return value


def finite_nonnegative(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("Invalid nonnegative numerical diagnostic")
    return value


def validate_diagnostics(values, controls):
    for key in DIAGNOSTIC_COUNTS:
        if integer(values[key]) > controls:
            raise ValueError("Probe diagnostic counts exceed first-episode controls")
    for key in ('maximum_physical_dwell_s', 'maximum_readiness_dwell_s', 'maximum_qualified_foot_dwell_s'):
        if finite_nonnegative(values[key]) > (controls + 1) * 0.02:
            raise ValueError("Probe diagnostic dwell exceeds first-episode exposure")
    minima = values['minimum_foot_norm_m']
    if type(minima) is not list or len(minima) != 2:
        raise ValueError("Probe diagnostics require both ground-foot minima")
    for value in minima + [values['minimum_simultaneous_max_norm_m']]:
        finite_nonnegative(value)
    for combined, components in (
            ('stable_and_ready_controls', ('physical_stable_controls', 'readiness_controls')),
            ('stable_and_safe_controls', ('physical_stable_controls', 'safe_controls')),
            ('ready_and_safe_controls', ('readiness_controls', 'safe_controls')),
            ('stable_ready_safe_controls', ('stable_and_ready_controls', 'stable_and_safe_controls', 'ready_and_safe_controls')),
            ('qualified_both_within_10mm_controls', ('stable_ready_safe_controls', 'both_within_10mm_controls'))):
        if values[combined] > min(values[key] for key in components):
            raise ValueError("Probe joint predicate counts contradict their components")
    shaping = finite_nonnegative(values['stable_gated_foot_shaping_sum'])
    reward = finite_nonnegative(values['stable_gated_foot_shaping_reward_sum'])
    if shaping > controls * (1 + 1e-6) or not math.isclose(reward, 0.04 * shaping, rel_tol=1e-6, abs_tol=1e-8):
        raise ValueError("Probe diagnostic shaping/reward accounting is inconsistent")


def validate_training_exposure(report, profile):
    expected = dict(schema_version=1, protocol='near_goal_training_exposure_v1',
        num_envs=2048, step_dt=0.02, rollout_controls_per_update=32, window_updates=100,
        start_actual_ppo=2000, end_actual_ppo=2500, completed_updates=500,
        common_counter_before=64000, common_counter_after_observation=80000,
        common_counter_after_environment=80000, global_controls=16000,
        observed_global_controls=16000, control_rows=32768000,
        observed_control_rows=32768000, unmeasured_control_rows=0,
        physics_substeps=163840000, physics_substeps_without_observed_control=0,
        collected_controls_without_completed_update=0,
        observed_controls_without_completed_update=0)
    if any(type(report.get(k)) is not type(v) or report[k] != v for k, v in expected.items()):
        raise ValueError("Training exposure differs from the selected completed 500 updates")
    if json.dumps(report.get('reset_profile'), sort_keys=True) != json.dumps(profile, sort_keys=True):
        raise ValueError("Training exposure reset profile differs from selection")
    if (integer(report['simulation_counter_after']) - integer(report['simulation_counter_before'])) * 2048 != 163840000:
        raise ValueError("Training simulation counters disagree with actual substeps")
    count_names = ('control_rows', 'physical_stable_rows', 'guard_ready_rows', 'safe_rows',
        'stable_ready_rows', 'stable_ready_safe_rows', 'both_feet_within_tolerance_rows',
        'qualified_foot_rows', 'original_first_events', 'compatible_first_events',
        'incompatible_first_events', 'physical_failure_rows', 'timeout_rows', 'terminal_rows')

    def stage_statistics(stages, rows):
        if type(stages) is not dict or set(stages) != {'0', '1', '2'}:
            raise ValueError("Training exposure requires all reset labels")
        if sum(integer(value['control_rows']) for value in stages.values()) != rows:
            raise ValueError("Training stage control rows do not sum to observed work")
        for values in stages.values():
            for key in count_names:
                if integer(values[key]) > values['control_rows']:
                    raise ValueError("Training predicate count exceeds its observed stage rows")
            integer(values['reset_count'])
            if values['compatible_first_events'] + values['incompatible_first_events'] != values['original_first_events']:
                raise ValueError("Training first-event categories do not reconcile")
            shaping = finite_nonnegative(values['stable_gated_foot_shaping_sum'])
            reward = finite_nonnegative(values['integrated_foot_reward'])
            if (shaping > values['control_rows'] * (1 + 1e-6)
                    or not math.isclose(reward, shaping * 0.04, rel_tol=1e-6, abs_tol=1e-8)):
                raise ValueError("Training shaping/reward totals do not reconcile")

    totals = report['stage_totals']
    stage_statistics(totals, 32768000)
    initial = report['initial_reset_counts']
    if type(initial) is not list or len(initial) != 3:
        raise ValueError("Training initial reset counts are incomplete")
    for value in initial:
        integer(value)
    windows = report['completed_windows']
    if type(windows) is not list or len(windows) != 5:
        raise ValueError("Training must report all five 100-update windows")
    for index, window in enumerate(windows):
        window_expected = dict(start_actual_ppo_exclusive=2000 + index * 100,
            end_actual_ppo_inclusive=2100 + index * 100, completed_updates=100,
            start_common_control_counter=64000 + index * 3200,
            end_common_control_counter=67200 + index * 3200, global_controls=3200,
            collected_controls_without_completed_update=0,
            closed_at_100_update_boundary=True, observed_partial_global_window=False)
        if any(type(window.get(k)) is not type(v) or window[k] != v for k, v in window_expected.items()):
            raise ValueError("Training exposure window has gaps or invented work")
        stage_statistics(window['stage_statistics'], 6553600)
    current = report['current_window']
    current_expected = dict(start_actual_ppo_exclusive=2500, end_actual_ppo_inclusive=2500,
        completed_updates=0, start_common_control_counter=80000, end_common_control_counter=80000,
        global_controls=0, collected_controls_without_completed_update=0,
        closed_at_100_update_boundary=False, observed_partial_global_window=False)
    if any(type(current.get(k)) is not type(v) or current[k] != v for k, v in current_expected.items()):
        raise ValueError("Completed training has unexpected residual exposure")
    stage_statistics(current['stage_statistics'], 0)
    for stage, total in totals.items():
        for key in count_names + ('reset_count',):
            summed = sum(window['stage_statistics'][stage][key] for window in windows)
            summed += current['stage_statistics'][stage][key]
            if key == 'reset_count':
                summed += initial[int(stage)]
            if total[key] != summed:
                raise ValueError("Training exposure windows do not reconcile with stage totals")
        for key in ('stable_gated_foot_shaping_sum', 'integrated_foot_reward'):
            summed = sum(window['stage_statistics'][stage][key] for window in windows)
            summed += current['stage_statistics'][stage][key]
            if not math.isclose(total[key], summed, rel_tol=1e-6, abs_tol=1e-8):
                raise ValueError("Training reward windows do not reconcile with stage totals")


def validate_probe(report, checkpoint_sha, role):
    if (role not in ('parent', 'candidate') or report.get('role') != role
            or type(report.get('schema_version')) is not int or report['schema_version'] != 1
            or report.get('protocol_version') != 'frozen_native_neargoal_acquisition_probe_v1'
            or report.get('checkpoint_sha256') != checkpoint_sha
            or report.get('status') != 'completed'
            or type(report.get('ppo_updates')) is not int or report['ppo_updates'] != 0):
        raise ValueError("Probe identity/completion/zero-update proof mismatch")
    recipes = read_json(Path(__file__).with_name('recipe.json'))
    expected_recipes = dict(ground_landing_objective=recipes['ground_landing_objective'],
                           diagnostic_readiness_objective=recipes['native_readiness_objective'],
                           native_readiness_objective=recipes['native_readiness_objective'] if role == 'parent' else recipes['ground_landing_objective'])
    for key, expected_recipe in expected_recipes.items():
        if json.dumps(report.get(key), sort_keys=True, allow_nan=False) != json.dumps(expected_recipe, sort_keys=True, allow_nan=False):
            raise ValueError("Probe recipe differs from the frozen study: " + key)
    profile = read_json(Path(__file__).with_name('profile.json'))
    if json.dumps(report.get('reset_profile'), sort_keys=True) != json.dumps(profile, sort_keys=True):
        raise ValueError("Probe reset profile differs from the selected study")
    bindings = read_json(Path(__file__).with_name('source_bindings.json'))
    if bindings.get('final_source') is not True:
        raise ValueError("Probe source bindings have not been frozen")
    for reported, bound in (('source_sha256', 'trainer_source_fingerprint'), ('probe_source_sha256', 'probe_source_sha256')):
        if not re.fullmatch(r'[0-9a-f]{64}', bindings[bound]) or report.get(reported) != bindings[bound]:
            raise ValueError("Probe source identity differs from the frozen study")
    if report.get('reset_stage_capture_verified') is not True:
        raise ValueError("Probe reset labels lack independent capture verification")
    native = report['native_state']
    native_expected = dict(actor_updates_completed=2000 if role == 'parent' else 2500,
                          bc_optimizer_steps_completed=2000, optimizer_parameter_states=17,
                          common_step_counter=64000 if role == 'parent' else 80000)
    if any(integer(native[key]) != value for key, value in native_expected.items()):
        raise ValueError("Probe native counters do not match the selected role")
    steps = native['adam_steps']
    if type(steps) is not list or len(steps) != 17 or any(integer(step) != (40000 if role == 'parent' else 50000) for step in steps):
        raise ValueError("Probe native Adam state does not match the selected role")
    integer(native['native_iteration'])
    provenance = report['loaded_training_provenance']
    if type(provenance) is not dict or set(provenance) != {'board_aware_training_state', 'board_mount_readiness', 'board_mount_reset_profile'}:
        raise ValueError("Probe omitted saved native training provenance")
    state = provenance['board_aware_training_state']
    if (integer(state['actor_updates_completed']) != native_expected['actor_updates_completed']
            or integer(state['bc_optimizer_steps_completed']) != 2000
            or provenance['board_mount_readiness']['configured_objective'] != expected_recipes['native_readiness_objective']):
        raise ValueError("Probe saved training provenance differs from native role")
    profile_state = provenance['board_mount_reset_profile']
    if role == 'parent':
        if profile_state is not None:
            raise ValueError("Selected parent must retain its unprofiled native ancestry")
    else:
        since = integer(state['actor_updates_since_load'])
        if since > 500 or type(profile_state) is not dict:
            raise ValueError("Candidate profile update ancestry is invalid")
        expected_profile_state = dict(schema_version=1, configured_profile=profile,
            last_ppo_profile=profile, source_last_ppo_profile=profile if 500 - since else None,
            source_checkpoint_sha256=state['source_checkpoint_sha256'], actor_updates_since_load=since,
            profile_ppo_updates={'legacy_reset': 2000, 'near_goal_80_10_10_v1': 500},
            profile_ancestry=dict(checkpoint_sha256=INPUT_SHA,
                proof_sha256='0fc5a1525e89a0c1698df94b3dec61bd06567aab7fa97b07fd24594dccbd9bd1'))
        if json.dumps(profile_state, sort_keys=True) != json.dumps(expected_profile_state, sort_keys=True):
            raise ValueError("Candidate profile metadata disagrees with native ancestry")
    expected = dict(num_envs=2048, seed=10, reset_profile_name="near_goal_80_10_10_v1",
                    max_global_controls=750, step_dt=0.02, physics_substeps_per_control=5,
                    expected_reset_stages=[0, 1, 2], first_episode_only=True,
                    stochastic_policy=True, termination='original_physical_and_rider_readiness_v1')
    protocol = report['protocol']
    if any(type(protocol.get(k)) is not type(v) or protocol[k] != v for k, v in expected.items()):
        raise ValueError("Probe protocol differs from the selected study")
    frozen = report['frozen_state']
    before, after = frozen['before_sha256'], frozen['after_sha256']
    if (not isinstance(before, str) or not re.fullmatch(r'[0-9a-f]{64}', before)
            or before != after or frozen.get('unchanged') is not True):
        raise ValueError("Frozen model/optimizer/normalizer proof failed")
    components = frozen['before_components']
    if (type(components) is not dict
            or set(components) != {'actor_state_dict', 'critic_state_dict', 'optimizer_state_dict', 'training_provenance'}
            or components != frozen['after_components']
            or any(type(v) is not str or not re.fullmatch(r'[0-9a-f]{64}', v) for v in components.values())):
        raise ValueError("Frozen component proof is incomplete or changed")
    # Reproduce the probe's typed metadata hash, without importing torch.
    component_digest = hashlib.sha256(b'dict{')
    for key in sorted(components, key=lambda key: (type(key).__name__, repr(key))):
        for item in (key, components[key]):
            component_digest.update(b'str:' + json.dumps(item, allow_nan=False).encode() + b'\0')
    component_digest.update(b'}')
    if component_digest.hexdigest() != before:
        raise ValueError("Aggregate frozen digest disagrees with component digests")
    covered = ['actor_including_distribution_and_normalizer', 'critic_including_normalizer',
               'optimizer_including_Adam_and_param_groups', 'scheduler_learning_rate',
               'native_iteration_and_PPO_BC_lineage']
    if frozen.get('covered') != covered:
        raise ValueError("Frozen proof does not cover the complete selected native state")
    errors = report['errors']
    if any(errors.get(key) != [] for key in ('protocol', 'configuration', 'numerical')):
        raise ValueError("Probe reported protocol/configuration/numerical errors")
    work = report['work']
    controls = integer(work['global_controls'], 1)
    if controls > 750:
        raise ValueError("Probe exceeded global control cap")
    rows = 2048 * controls
    expected_work = dict(actor_forward_calls=controls, actor_forward_rows=rows,
                         critic_forward_calls=0, physics_substeps=rows * 5,
                         common_step_counter_before=64000 if role == "parent" else 80000,
                         common_step_counter_after=(64000 if role == "parent" else 80000) + controls)
    if any(integer(work[k]) != v for k, v in expected_work.items()):
        raise ValueError("Probe work counters are inconsistent")
    if integer(work['scored_first_episode_rows']) + integer(work['unscored_postreset_rows']) != rows:
        raise ValueError("Probe omitted unscored batch work")
    gate = report['gate']
    counts = gate['expected_stage_counts']
    if set(counts) != {'0', '1', '2'} or sum(integer(v, 1) for v in counts.values()) != 2048:
        raise ValueError("Expected initial reset stages are empty/missing/inconsistent")
    stages = report['first_episodes']['by_stage']
    if set(stages) != set(counts) or any(integer(stages[k]['worlds'], 1) != counts[k] for k in counts):
        raise ValueError("Reset-stage gate disagrees with first-episode record")
    trials = report['first_episodes']['trials']
    if type(trials) is not list or len(trials) != 2048:
        raise ValueError("Probe must report every first episode")
    observed = {stage: dict(worlds=0, first_events=0, compatible_first_events=0,
                           physical_failures=0, timeouts=0, unfinished=0)
                for stage in ('0', '1', '2')}
    diagnostic_totals = {stage: dict(scored_controls=0,
        diagnostic_control_counts=dict.fromkeys(DIAGNOSTIC_COUNTS, 0),
        stable_gated_foot_shaping_sum=0.0, stable_gated_foot_shaping_reward_sum=0.0)
        for stage in ('0', '1', '2')}
    scored = 0
    for world, trial in enumerate(trials):
        if integer(trial['world']) != world or type(trial['reset_stage']) is not int or trial['reset_stage'] not in (0, 1, 2):
            raise ValueError("First-episode world identity or initial stage mismatch")
        summary = observed[str(trial['reset_stage'])]
        summary['worlds'] += 1
        scored_controls = integer(trial['scored_controls'], 1)
        if scored_controls > controls:
            raise ValueError("World scored beyond the global control count")
        scored += scored_controls
        diagnostics = trial['diagnostics']
        validate_diagnostics(diagnostics, scored_controls)
        totals = diagnostic_totals[str(trial['reset_stage'])]
        totals['scored_controls'] += scored_controls
        for key in DIAGNOSTIC_COUNTS:
            totals['diagnostic_control_counts'][key] += diagnostics[key]
        for key in ('stable_gated_foot_shaping_sum', 'stable_gated_foot_shaping_reward_sum'):
            totals[key] += diagnostics[key]
        event, terminal = trial['first_event'], trial['terminal']
        if event is not None:
            if (integer(event['global_control'], 1) > controls
                    or type(event['compatible']) is not bool or type(event['current_failure']) is not bool
                    or terminal is None or terminal['original_success'] is not True
                    or terminal['global_control'] != event['global_control']):
                raise ValueError("First eligible event and first terminal outcome disagree")
            if (type(event['norm_errors_m']) is not list or len(event['norm_errors_m']) != 2
                    or type(event['errors_xy_m']) is not list or len(event['errors_xy_m']) != 2
                    or any(type(row) is not list or len(row) != 2 for row in event['errors_xy_m'])):
                raise ValueError("First-event ground-foot geometry must describe both XY positions")
            for value in [event['time_s'], event['physical_dwell_s'], event['readiness_dwell_s'], event['foot_dwell_s'], *event['norm_errors_m']]:
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError("First-event telemetry contains invalid numerical values")
            if any(type(v) not in (int, float) or not math.isfinite(v) for row in event['errors_xy_m'] for v in row):
                raise ValueError("First-event XY error contains invalid numerical values")
            if any(not math.isclose(norm, math.hypot(*xy), rel_tol=1e-6, abs_tol=1e-9)
                   for norm, xy in zip(event['norm_errors_m'], event['errors_xy_m'])):
                raise ValueError("First-event norm errors disagree with XY geometry")
            if not math.isclose(event['time_s'], event['global_control'] * 0.02, rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError("First-event time disagrees with global control")
            # Match the shared native/v2 dwell tolerance; do not tune the recipe.
            if event['physical_dwell_s'] < 1.5 - 1e-6 or event['readiness_dwell_s'] < 1.0 - 1e-6:
                raise ValueError("First original eligible event has incomplete original dwells")
            compatible_event = (event['foot_dwell_s'] >= 1.0 - 1e-6
                                and max(event['norm_errors_m']) <= 0.01
                                and not event['current_failure'])
            if (event['compatible'] != compatible_event
                    or terminal['physical_failure'] is not event['current_failure']):
                raise ValueError("First-event compatibility contradicts dwell, placement or failure")
            summary['first_events'] += 1
            summary['compatible_first_events'] += int(event['compatible'])
        if terminal is None:
            summary['unfinished'] += 1
        else:
            if (integer(terminal['global_control'], 1) != scored_controls
                    or type(terminal['physical_failure']) is not bool or type(terminal['timeout']) is not bool):
                raise ValueError("First terminal telemetry or scored controls disagree")
            summary['physical_failures'] += int(terminal['physical_failure'])
            summary['timeouts'] += int(terminal['timeout'])
    if scored != work['scored_first_episode_rows']:
        raise ValueError("First-episode rows disagree with total work")
    if any(integer(stages[stage][key]) != value for stage, totals in observed.items() for key, value in totals.items()):
        raise ValueError("Stage summaries disagree with individual first episodes")
    for stage, totals in diagnostic_totals.items():
        if (integer(stages[stage]['scored_controls']) != totals['scored_controls']
                or set(stages[stage]['diagnostic_control_counts']) != set(DIAGNOSTIC_COUNTS)
                or any(integer(stages[stage]['diagnostic_control_counts'][key]) != totals['diagnostic_control_counts'][key] for key in DIAGNOSTIC_COUNTS)):
            raise ValueError("Stage diagnostic counts disagree with individual first episodes")
        for key in ('stable_gated_foot_shaping_sum', 'stable_gated_foot_shaping_reward_sum'):
            if not math.isclose(finite_nonnegative(stages[stage][key]), totals[key], rel_tol=1e-6, abs_tol=1e-8):
                raise ValueError("Stage shaping totals disagree with individual first episodes")
    compatible = integer(stages['0']['compatible_first_events'])
    if compatible > counts['0'] or gate.get('positive_event_requirement') is not False:
        raise ValueError("Probe must preserve diagnostic-only compatibility semantics")
    for key in ('protocol_error_count', 'configuration_error_count', 'numerical_error_count'):
        if integer(gate[key]) != 0:
            raise ValueError("Gate contains errors")
    if gate.get('frozen_state_unchanged') is not True:
        raise ValueError("Gate omitted frozen-state proof")
    passed = True  # New acquisition probe: integrity gate, never a positivity gate.
    if type(gate.get('passed')) is not bool or gate['passed'] != passed:
        raise ValueError("Gate verdict contradicts independently checked conditions")
    return dict(passed=passed, compatible_stage0_first_events=compatible,
                expected_stage_counts=counts, protocol_error_count=0,
                configuration_error_count=0, numerical_error_count=0,
                frozen_state_unchanged=True, recipe_verified=True, positivity_required=False, role=role)


class StudyInterrupted(Exception):
    pass


def group_exists(pid):
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        return False
    return True


def stop_process(process):
    if group_exists(process.pid):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=TERMINATION_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
    if group_exists(process.pid):
        os.killpg(process.pid, signal.SIGKILL)


def run_probe(run, checkpoint, checkpoint_sha, role, command):
    if role not in ("parent", "candidate"):
        raise ValueError("Unknown probe role")
    prefix = role + "_probe"
    if (role == "parent" and checkpoint_sha != INPUT_SHA) or digest(checkpoint) != checkpoint_sha:
        raise ValueError("Probe requires the selected intact native input")
    if not command:
        raise ValueError("Missing separate probe process command")
    for name in (prefix + '_process.json', prefix + '_gate.json', prefix + '.log', prefix):
        if (run / name).exists():
            raise ValueError("Refusing preexisting probe artifacts")
    process = None
    record = dict(schema_version=1, status='starting', wall_cap_seconds=WALL_CAP_SECONDS,
                  termination_grace_seconds=TERMINATION_GRACE_SECONDS,
                  checkpoint_sha256=checkpoint_sha, role=role, command=command,
                  process_exited=False, process_group_quiescent=False, returncode=None)
    started = time.monotonic()
    child_start = resource.getrusage(resource.RUSAGE_CHILDREN)
    old_handlers = {}

    def interrupted(signum, frame):
        raise StudyInterrupted(f'interrupted by signal {signum}')

    try:
        for sig in (signal.SIGTERM, signal.SIGINT):
            old_handlers[sig] = signal.signal(sig, interrupted)
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        record.update(pid=process.pid, status='running')
        write_json(run / (prefix + '_process.json'), record)
        selector = selectors.DefaultSelector()
        selector.register(process.stdout, selectors.EVENT_READ)
        logged = 0
        with (run / (prefix + '.log')).open('xb') as log:
            while selector.get_map():
                if time.monotonic() - started >= WALL_CAP_SECONDS - TERMINATION_GRACE_SECONDS:
                    raise TimeoutError("Probe reached phase wall cap; no PPO permitted")
                for key, _ in selector.select(timeout=0.1):
                    chunk = os.read(key.fd, 65536)
                    if not chunk:
                        selector.unregister(key.fileobj)
                        continue
                    if logged + len(chunk) > MAX_LOG_BYTES:
                        raise ValueError("Probe phase log exceeded bounded archive limit")
                    log.write(chunk)
                    logged += len(chunk)
        remaining = max(0.001, WALL_CAP_SECONDS - TERMINATION_GRACE_SECONDS - (time.monotonic() - started))
        process.wait(timeout=remaining)
        if group_exists(process.pid):
            raise RuntimeError("Probe process left a live process group")
        if process.returncode != 0:
            raise RuntimeError(f"Probe process failed with exit {process.returncode}")
        if digest(checkpoint) != checkpoint_sha:
            raise ValueError("Input native checkpoint changed during probe")
        report = read_json(run / prefix / 'probe.json')
        gate = validate_probe(report, checkpoint_sha, role)
        gate.update(schema_version=1, process_exited=True, process_group_quiescent=True,
                    report_sha256=digest(run / prefix / 'probe.json'),
                    checkpoint_sha256=checkpoint_sha,
                    scope='Diagnostic integrity only; no positive-event, coverage, handoff or deployment gate')
        write_json(run / (prefix + '_gate.json'), gate)
        record['status'] = 'passed'
        return 0
    except BaseException as error:
        record.update(status='error', error=f'{type(error).__name__}: {error}')
        if process is not None:
            stop_process(process)
        return 2
    finally:
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
        if process is not None:
            record.update(process_exited=process.poll() is not None,
                          process_group_quiescent=not group_exists(process.pid),
                          returncode=process.returncode)
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        record.update(elapsed_seconds=time.monotonic() - started,
                      child_user_cpu_seconds=usage.ru_utime - child_start.ru_utime,
                      child_system_cpu_seconds=usage.ru_stime - child_start.ru_stime)
        write_json(run / (prefix + '_process.json'), record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['probe'])
    parser.add_argument('--role', required=True, choices=['parent', 'candidate'])
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--checkpoint-sha256', required=True)
    # Preserve the complete container argv without shell interpretation.
    import sys
    # --help is a safe host syntax/import probe before any GPU work. Probe
    # still requires a command after --, validated by run_probe.
    divider = sys.argv.index('--') if '--' in sys.argv else len(sys.argv)
    args = parser.parse_args(sys.argv[1:divider])
    raise SystemExit(run_probe(args.run_dir, args.checkpoint,
                               args.checkpoint_sha256, args.role, sys.argv[divider + 1:]))


if __name__ == '__main__':
    main()
