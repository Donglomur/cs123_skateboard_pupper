#!/usr/bin/env python3
"""Bound and validate the isolated study calibration; Python 3.6+ stdlib only.

Exit 0 permits fresh training, 10 is a valid scientific negative, and every
other exit forbids training. This file never loads a model or starts Slurm.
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
MAX_REPORT_BYTES = 16 * 1024**2
INPUT_SHA = "78436047dff1296db83db8a09003ecbd3e6ab7fbb46314ed70f40629bcf847fd"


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


def validate_calibration(report, checkpoint_sha):
    if (type(report.get('schema_version')) is not int or report['schema_version'] != 1
            or report.get('protocol_version') != 'frozen_native_ground_landing_calibration_v1'
            or report.get('checkpoint_sha256') != checkpoint_sha
            or report.get('status') != 'completed'
            or type(report.get('ppo_updates')) is not int or report['ppo_updates'] != 0):
        raise ValueError("Calibration identity/completion/zero-update proof mismatch")
    recipes = read_json(Path(__file__).with_name('recipe.json'))
    for key in ('ground_landing_objective', 'native_readiness_objective'):
        if json.dumps(report.get(key), sort_keys=True, allow_nan=False) != json.dumps(recipes[key], sort_keys=True, allow_nan=False):
            raise ValueError("Calibration recipe differs from the frozen study: " + key)
    expected = dict(num_envs=2048, seed=10, easier_start_fraction=0.2,
                    max_global_controls=750, step_dt=0.02, physics_substeps_per_control=5,
                    expected_reset_stages=[0, 1, 2], first_episode_only=True,
                    stochastic_policy=True)
    protocol = report['protocol']
    if any(type(protocol.get(k)) is not type(v) or protocol[k] != v for k, v in expected.items()):
        raise ValueError("Calibration protocol differs from the selected study")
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
    # Reproduce the calibrator's typed metadata hash, without importing torch.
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
        raise ValueError("Calibration reported protocol/configuration/numerical errors")
    work = report['work']
    controls = integer(work['global_controls'], 1)
    if controls > 750:
        raise ValueError("Calibration exceeded global control cap")
    rows = 2048 * controls
    expected_work = dict(actor_forward_calls=controls, actor_forward_rows=rows,
                         critic_forward_calls=0, physics_substeps=rows * 5,
                         common_step_counter_before=64000,
                         common_step_counter_after=64000 + controls)
    if any(integer(work[k]) != v for k, v in expected_work.items()):
        raise ValueError("Calibration work counters are inconsistent")
    if integer(work['scored_first_episode_rows']) + integer(work['unscored_postreset_rows']) != rows:
        raise ValueError("Calibration omitted unscored batch work")
    gate = report['gate']
    counts = gate['expected_stage_counts']
    if set(counts) != {'0', '1', '2'} or sum(integer(v, 1) for v in counts.values()) != 2048:
        raise ValueError("Expected initial reset stages are empty/missing/inconsistent")
    stages = report['first_episodes']['by_stage']
    if set(stages) != set(counts) or any(integer(stages[k]['worlds'], 1) != counts[k] for k in counts):
        raise ValueError("Reset-stage gate disagrees with first-episode record")
    trials = report['first_episodes']['trials']
    if type(trials) is not list or len(trials) != 2048:
        raise ValueError("Calibration must report every first episode")
    observed = {stage: dict(worlds=0, first_events=0, compatible_first_events=0,
                           physical_failures=0, timeouts=0, unfinished=0)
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
    compatible = integer(gate['compatible_stage0_first_events'])
    if compatible != integer(stages['0']['compatible_first_events']) or compatible > counts['0']:
        raise ValueError("Stage0 compatibility gate disagrees with first events")
    for key in ('protocol_error_count', 'configuration_error_count', 'numerical_error_count'):
        if integer(gate[key]) != 0:
            raise ValueError("Gate contains errors")
    if gate.get('frozen_state_unchanged') is not True:
        raise ValueError("Gate omitted frozen-state proof")
    passed = compatible >= 1
    if type(gate.get('passed')) is not bool or gate['passed'] != passed:
        raise ValueError("Gate verdict contradicts independently checked conditions")
    return dict(passed=passed, compatible_stage0_first_events=compatible,
                expected_stage_counts=counts, protocol_error_count=0,
                configuration_error_count=0, numerical_error_count=0,
                frozen_state_unchanged=True, recipe_verified=True)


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


def run_calibration(run, checkpoint, checkpoint_sha, command):
    if checkpoint_sha != INPUT_SHA or digest(checkpoint) != checkpoint_sha:
        raise ValueError("Calibration requires the selected intact native input")
    if not command:
        raise ValueError("Missing separate calibration process command")
    for name in ('calibration_process.json', 'calibration_gate.json', 'calibration.log', 'calibration'):
        if (run / name).exists():
            raise ValueError("Refusing preexisting calibration artifacts")
    process = None
    record = dict(schema_version=1, status='starting', wall_cap_seconds=WALL_CAP_SECONDS,
                  termination_grace_seconds=TERMINATION_GRACE_SECONDS,
                  checkpoint_sha256=checkpoint_sha, command=command,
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
        write_json(run / 'calibration_process.json', record)
        selector = selectors.DefaultSelector()
        selector.register(process.stdout, selectors.EVENT_READ)
        logged = 0
        with (run / 'calibration.log').open('xb') as log:
            while selector.get_map():
                if time.monotonic() - started >= WALL_CAP_SECONDS - TERMINATION_GRACE_SECONDS:
                    raise TimeoutError("Calibration reached phase wall cap; no PPO permitted")
                for key, _ in selector.select(timeout=0.1):
                    chunk = os.read(key.fd, 65536)
                    if not chunk:
                        selector.unregister(key.fileobj)
                        continue
                    if logged + len(chunk) > MAX_LOG_BYTES:
                        raise ValueError("Calibration phase log exceeded bounded archive limit")
                    log.write(chunk)
                    logged += len(chunk)
        remaining = max(0.001, WALL_CAP_SECONDS - TERMINATION_GRACE_SECONDS - (time.monotonic() - started))
        process.wait(timeout=remaining)
        if group_exists(process.pid):
            raise RuntimeError("Calibration process left a live process group")
        if process.returncode != 0:
            raise RuntimeError(f"Calibration process failed with exit {process.returncode}")
        if digest(checkpoint) != checkpoint_sha:
            raise ValueError("Input native checkpoint changed during calibration")
        report = read_json(run / 'calibration/calibration.json')
        gate = validate_calibration(report, checkpoint_sha)
        gate.update(schema_version=1, process_exited=True, process_group_quiescent=True,
                    report_sha256=digest(run / 'calibration/calibration.json'),
                    checkpoint_sha256=checkpoint_sha,
                    scope='Possibility gate only; no coverage, handoff or deployment qualification')
        write_json(run / 'calibration_gate.json', gate)
        record['status'] = 'passed' if gate['passed'] else 'clean_negative'
        return 0 if gate['passed'] else 10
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
        write_json(run / 'calibration_process.json', record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['calibrate'])
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--checkpoint-sha256', required=True)
    # Preserve the complete container argv without shell interpretation.
    import sys
    # --help is a safe host syntax/import probe before any GPU work. Calibration
    # still requires a command after --, validated by run_calibration.
    divider = sys.argv.index('--') if '--' in sys.argv else len(sys.argv)
    args = parser.parse_args(sys.argv[1:divider])
    raise SystemExit(run_calibration(args.run_dir, args.checkpoint,
                                     args.checkpoint_sha256, sys.argv[divider + 1:]))


if __name__ == '__main__':
    main()
