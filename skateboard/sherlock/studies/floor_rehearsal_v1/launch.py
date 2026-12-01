"""One-shot batch submission or admission of an already attended allocation.

Python 3.6 standard library only. No scheduler polling, allocation creation in
foreground mode, installation, automatic retry or detached processes.
"""
import argparse
import datetime
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

from selection import digest, load_selection, need, path, verify_entry_bytes

HERE = Path(__file__).resolve().parent


def write_json(filename, value):
    target = Path(filename)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(target)


def duration(value):
    match = re.fullmatch(r"(?:(\d+)-)?(\d+):([0-5]\d):([0-5]\d)", value)
    need(match is not None, "Scheduler TimeLimit must be finite days-hours:minutes:seconds")
    days, hours, minutes, seconds = (int(item or 0) for item in match.groups())
    return ((days * 24 + hours) * 60 + minutes) * 60 + seconds


def format_duration(seconds):
    return "%02d:%02d:%02d" % (seconds // 3600, seconds // 60 % 60, seconds % 60)


def memory_mib(value):
    match = re.fullmatch(r"([0-9]+)([KMGTP]?)", value)
    need(match is not None, "Unsupported scheduler memory units")
    number, suffix = int(match.group(1)), match.group(2)
    divisor = 1024 if suffix == "K" else 1
    multiplier = {"": 1, "K": 1, "M": 1, "G": 1024, "T": 1024 ** 2, "P": 1024 ** 3}[suffix]
    need(number * multiplier % divisor == 0, "Scheduler memory is not an exact MiB count")
    return number * multiplier // divisor


def _tokens(raw):
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    need(len(lines) == 1, "Expected exactly one scheduler record")
    values = {}
    for key, value in re.findall(r"(?:^|\s)([A-Za-z][A-Za-z0-9_]*)=(\S*)", lines[0]):
        need(key not in values, "Duplicate scheduler field: " + key)
        values[key] = value
    return values


def _gpu_count(values):
    # AllocTRES's untyped gres/gpu count is authoritative. Typed entries describe
    # the same devices and must not be added a second time.
    totals = re.findall(r"(?:^|,)gres/gpu=(\d+)(?:,|$)", values.get("AllocTRES", ""))
    if totals:
        need(len(totals) == 1, "Ambiguous allocated GPU total")
        return int(totals[0])
    text = values.get("TresPerNode", "")
    parts = [item for item in text.split(",") if item.startswith("gres/gpu:")]
    need(len(parts) == 1 and re.fullmatch(r"gres/gpu:(?:[A-Za-z0-9_.-]+:)?\d+", parts[0]),
         "Scheduler did not expose an unambiguous GPU allocation")
    return int(parts[0].rsplit(":", 1)[1])


def validate_scheduler(raw, selection, environment, mode):
    values = _tokens(raw)
    job = environment["SLURM_JOB_ID"]
    user = environment["USER"]
    execution = selection["execution"]
    need(values.get("JobId") == job, "Scheduler returned a different job")
    owner = values.get("UserId", "").split("(", 1)[0]
    need(owner == user, "Allocation is not owned by the current user")
    need(values.get("JobState") == "RUNNING", "Allocation must already be running")
    need(values.get("Requeue") == "0" and values.get("Restarts") == "0", "Allocation requeue/restart state is not admitted")
    expected_batch = "0" if mode == "foreground" else "1"
    need(values.get("BatchFlag") == expected_batch, "Wrong actual allocation mechanism")
    partition = values.get("Partition")
    need(partition in execution["partition"].split(","), "Actual partition was not selected")
    need((mode == "foreground" and partition == "dev") or (mode == "batch" and partition != "dev"),
         "Interactive-only partition/mode mismatch")
    cpus_text = values.get("NumCPUs", "")
    need(re.fullmatch(r"[1-9][0-9]*", cpus_text), "Missing allocated CPU count")
    cpus = int(cpus_text)
    need(values.get("NumNodes") == "1", "Study requires one allocated node")
    memory_text = values.get("MinMemoryNode")
    if memory_text is not None:
        memory = memory_mib(memory_text)
    else:
        match = re.search(r"(?:^|,)mem=([^,]+)", values.get("AllocTRES", ""))
        need(match is not None, "Missing allocated node-memory count")
        memory = memory_mib(match.group(1))
    gpus = _gpu_count(values)
    wall = duration(values.get("TimeLimit", ""))
    for actual, wanted, label in ((cpus, execution["cpus"], "CPU"),
                                  (memory, execution["memory_mib"], "host memory"),
                                  (gpus, execution["gpus"], "GPU"),
                                  (wall, execution["wall_seconds"], "allocation time limit")):
        need(actual == wanted, "Actual " + label + " differs from the selection")
    # sh_dev may report Features=(null). This is an observation, not evidence
    # that a requested feature filter was applied. The container preflight
    # verifies the actual GPU name against actual_gpu_name_pattern separately.
    return dict(partition=partition, cpus=cpus, memory_mib=memory, gpus=gpus,
                time_limit_seconds=wall, features=values.get("Features"), owner=owner,
                batch_flag=int(expected_batch), requeue=False, restarts=0,
                node_list=values.get("NodeList"), start_time=values.get("StartTime"),
                end_time=values.get("EndTime"), submit_time=values.get("SubmitTime"))


def scheduler_command(command, run=subprocess.run):
    result = run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                 universal_newlines=True, timeout=10, check=False)
    need(result.returncode == 0, "Scheduler command failed; no automatic retry: " + " ".join(command))
    return result


def admit(selection, selection_path, selection_sha, mode, run_dir, durable_dir,
          environment=None, run=subprocess.run):
    environment = dict(os.environ if environment is None else environment)
    job = environment.get("SLURM_JOB_ID", "")
    user = environment.get("USER", "")
    need(re.fullmatch(r"[1-9][0-9]*", job), "Requires the current Slurm allocation")
    need(user and environment.get("SLURM_JOB_USER") == user, "Current allocation owner environment must match USER")
    need(environment.get("SLURM_RESTART_COUNT", "0") == "0", "Automatic requeue is forbidden")
    need(bool(environment.get("CUDA_VISIBLE_DEVICES")), "Allocation exposes no CUDA device")
    need(mode in ("foreground", "batch"), "Invalid allocation admission mode")
    need(selection["execution"]["mode"] == ("attended_dev" if mode == "foreground" else "batch"),
         "Selection does not authorize this launch mechanism")
    update_command = None
    if mode == "foreground":
        update_command = ["scontrol", "update", "JobId=" + job, "Requeue=0"]
        scheduler_command(update_command, run=run)
    query_command = ["scontrol", "--oneliner", "show", "job", job]
    result = scheduler_command(query_command, run=run)
    observed = validate_scheduler(result.stdout, selection, environment, mode)
    return dict(schema_version=1, selection_sha256=selection_sha,
                selection_path=str(Path(selection_path).resolve()), slurm_job_id=job,
                mode=selection["execution"]["mode"], requested_resources=selection["execution"],
                observed_resources=observed, actual_step_id=environment.get("SLURM_STEP_ID"),
                requeue_verified_false=True, query_count=1, admitted=True,
                run_dir=str(run_dir), durable_dir=str(durable_dir),
                observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                command=query_command, scheduler_raw=result.stdout,
                scheduler_update_command=update_command,
                scheduler_update_returncode=0 if update_command else None,
                entry_sha256=selection["source"]["entry_sha256"],
                gpu_name_verified=False, gpu_verification_required_in_container_preflight=True,
                foreground_invocation_requirement="exec bash launch_foreground.sh in the allocation shell" if mode == "foreground" else None)


def run_paths(selection, run_dir=None, durable_dir=None):
    need((run_dir is None) == (durable_dir is None), "Run and durable paths must be supplied together")
    if run_dir is None:
        name = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-floor_rehearsal_v1-" + str(os.getpid())
        run_dir = str(Path(selection["storage"]["scratch_root"]) / name)
        durable_dir = str(Path(selection["storage"]["durable_root"]) / name)
    path(run_dir, "run directory")
    path(durable_dir, "durable directory")
    local, durable = Path(run_dir).resolve(), Path(durable_dir).resolve()
    need(local.parent == Path(selection["storage"]["scratch_root"]).resolve()
         and durable.parent == Path(selection["storage"]["durable_root"]).resolve()
         and local.name == durable.name, "Run paths must be matching direct children of the selected roots")
    need(not durable.exists(), "Refusing an existing durable run")
    return local, durable


def batch_command(selection, selection_path, selection_sha, run_dir, durable_dir, directory=HERE):
    execution = selection["execution"]
    need(execution["mode"] == "batch" and "dev" not in execution["partition"].split(","),
         "dev cannot be submitted through sbatch")
    command = ["sbatch", "--parsable", "--partition=" + execution["partition"], "--no-requeue",
               "--nodes=1", "-G", "1", "--cpus-per-task=" + str(execution["cpus"]),
               "--mem=" + str(execution["memory_mib"]) + "M",
               "--time=" + format_duration(execution["wall_seconds"])]
    if execution["constraint"] is not None:
        command.append("--constraint=" + execution["constraint"])
    command.extend(["--job-name=pupper_floor_rehearsal_v1", "--output=" + str(run_dir / "slurm-%j.out"),
                    str(directory / "batch.sbatch"), str(directory), "--selection", str(selection_path),
                    "--selection-sha256", selection_sha, "--run-dir", str(run_dir),
                    "--durable-dir", str(durable_dir)])
    return command


def submit(selection, selection_path, selection_sha, dry_run=False, run=subprocess.run):
    run_dir, durable_dir = run_paths(selection)
    command = batch_command(selection, selection_path, selection_sha, run_dir, durable_dir)
    if dry_run:
        print(" ".join(shlex.quote(item) for item in command))
        return 0
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir()
    write_json(run_dir / "submission.json", dict(schema_version=1, command=command,
               selection_sha256=selection_sha, mode="batch", status="submitting"))
    try:
        result = run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                     universal_newlines=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError) as error:
        write_json(run_dir / "submission.json", dict(schema_version=1, command=command,
                   selection_sha256=selection_sha, mode="batch", status="submission_unknown_no_retry",
                   error=str(error)))
        raise
    record = dict(schema_version=1, command=command, selection_sha256=selection_sha,
                  mode="batch", returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
    if result.returncode:
        record["status"] = "submission_failed_no_retry"
        write_json(run_dir / "submission.json", record)
        raise ValueError("Submission failed; retained scratch receipt; no retry")
    job = result.stdout.strip().split(";", 1)[0]
    if re.fullmatch(r"[1-9][0-9]*", job) is None:
        record["status"] = "submission_unknown_no_retry"
        write_json(run_dir / "submission.json", record)
        raise ValueError("Malformed sbatch result; inspect manually, never resubmit automatically")
    record.update(status="submitted", slurm_job_id=job)
    write_json(run_dir / "submission.json", record)
    (run_dir / "job-id.txt").write_text(job + "\n")
    print("Submitted " + job + "\nRun: " + str(run_dir) + "\nDurable: " + str(durable_dir))
    return 0


def execute_pipeline(args, selection, environment=None, run=subprocess.run, execve=os.execve):
    environment = dict(os.environ if environment is None else environment)
    if args.mode == "batch":
        need(args.run_dir is not None and args.durable_dir is not None, "Batch admission needs submitted run paths")
    run_dir, durable_dir = run_paths(selection, args.run_dir, args.durable_dir)
    need(args.mode == "batch" or not run_dir.exists(), "Foreground run must be fresh")
    need(not (run_dir / "allocation-admission.json").exists()
         and not (run_dir / "status.json").exists(), "Refusing an already admitted run")
    record = admit(selection, args.selection, args.selection_sha256, args.mode,
                   run_dir, durable_dir, environment=environment, run=run)
    run_dir.mkdir(parents=True, exist_ok=True)
    # An atomic claim protects even simultaneous attempts using one submitted
    # scratch directory. No automatic recovery/reuse of this claim is allowed.
    (run_dir / ".admission-lock").mkdir()
    admission = run_dir / "allocation-admission.json"
    write_json(admission, record)
    command = ["bash", str(HERE / "pipeline.sh"), "--selection", str(Path(args.selection).resolve()),
               "--selection-sha256", args.selection_sha256, "--run-dir", str(run_dir),
               "--durable-dir", str(durable_dir), "--admission", str(admission)]
    # Preserve foreground lifetime; do not spawn a background supervisor.
    execve("/bin/bash", command, environment)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("submit", "foreground", "batch", "validate"))
    parser.add_argument("--selection", required=True)
    parser.add_argument("--selection-sha256", required=True)
    parser.add_argument("--run-dir")
    parser.add_argument("--durable-dir")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--entry-script")
    args = parser.parse_args(argv)
    need(not args.dry_run or args.mode == "submit", "Dry-run is only supported for batch command rendering")
    need(args.mode == "batch" or args.run_dir is None and args.durable_dir is None,
         "Only submitted batch admission accepts explicit run paths")
    selection = load_selection(args.selection, args.selection_sha256)
    verify_entry_bytes(selection)
    if args.mode != "validate":
        expected_entry = {"submit": "submit_batch.sh", "foreground": "launch_foreground.sh", "batch": "batch.sbatch"}[args.mode]
        need(args.entry_script is not None and digest(args.entry_script) == selection["source"]["entry_sha256"][expected_entry],
             "Actual invoked entry script differs from the pinned source")
    if args.mode == "validate":
        print("Selection and entry bytes valid; no allocation or scientific work performed")
        return 0
    if args.mode == "submit":
        return submit(selection, Path(args.selection).resolve(), args.selection_sha256, args.dry_run)
    return execute_pipeline(args, selection)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        print("Rehearsal launch refused: " + str(error), file=sys.stderr)
        raise SystemExit(2)
