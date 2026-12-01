#!/usr/bin/env bash
# Isolated near-goal acquisition; diagnostic probes do not require positivity.
# Generic product launchers are unchanged; archive these exact bytes.
#SBATCH --partition=owners,gpu
#SBATCH --no-requeue
#SBATCH -G 1
#SBATCH --constraint=GPU_SKU:RTX_3090|GPU_SKU:A40|GPU_SKU:L40S|GPU_SKU:A100_PCIE|GPU_SKU:A100_SXM4|GPU_SKU:H100_SXM5|GPU_SKU:H200_SXM5
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
set -euo pipefail
# Some launch contexts omit BASH_SOURCE; $0 still names the submitted script.
# Capture its path before helper calls, retaining the exact-file integrity check.
board_batch_script=${BASH_SOURCE[0]:-$0}
[[ -n "${SLURM_JOB_ID:-}" && -n "${CUDA_VISIBLE_DEVICES:-}" ]] || { printf 'Requires a Slurm GPU allocation\n' >&2; exit 2; }
[[ "${SLURM_RESTART_COUNT:-0}" == 0 ]] || { printf 'No automatic requeue; resume in a fresh run\n' >&2; exit 2; }
(($# == 6)) || { printf 'Use isolated near_goal_acquisition_v1/submit.sh\n' >&2; exit 2; }
board_archive=$1 board_sha=$2 board_checkpoint=$3 board_checkpoint_sha=$4
board_run=$5 board_durable=$6
board_stage=floor_free board_iterations=500 board_envs=2048 board_seed=10 board_save=10 board_easier=0
board_readiness=1 board_pose_lambda=2.0
board_readiness_args=(--readiness-objective --readiness-pose-lambda 2.0
  --ground-landing-objective --allow-readiness-v1-migration --checkpoint-sha256 "$board_checkpoint_sha"
  --reset-profile near_goal_80_10_10_v1 --allow-reset-profile-migration)
board_bootstrap=0 board_bootstrap_config= board_bootstrap_sha= board_canonical_policy= board_canonical_sha=
[[ "$board_checkpoint_sha" == 78436047dff1296db83db8a09003ecbd3e6ab7fbb46314ed70f40629bcf847fd ]] || {
  printf 'Requires selected actual2000 full native checkpoint\n' >&2; exit 2;
}
board_image=${MOUNT_IMAGE:-${SCRATCH:?}/skate/pytorch.sif}
board_environment=${MOUNT_ENVIRONMENT:-${SCRATCH:?}/skate/venv_c}
board_local=${L_SCRATCH_JOB:?}/near_goal_acquisition_v1
board_source=$board_local/source
board_cache_root=${MOUNT_WARP_CACHE_ROOT:-${SCRATCH:?}/pupper_board_mount/warp_cache}
board_cache_namespace=
board_step=preflight board_state=running board_train_complete=0 board_audits_complete=0
[[ "$board_stage" =~ ^(settle_fixed|one_foot_fixed|floor_fixed|floor_free)$ ]] || exit 2
[[ "$board_iterations" =~ ^[1-9][0-9]*$ && "$board_envs" =~ ^[1-9][0-9]*$ && "$board_save" =~ ^[1-9][0-9]*$ && "$board_seed" =~ ^(0|[1-9][0-9]*)$ ]] || exit 2
[[ "$board_stage" == settle_fixed || -n "$board_checkpoint" ]] || exit 2
[[ "$board_stage" == floor_free && "$board_seed" == 10 && "$board_envs" == 2048 && "$board_save" == 10 && "$board_easier" == 0 && "$board_bootstrap" == 0 && -n "$board_checkpoint" ]] || {
  printf 'Resume profile requires floor_free, checkpoint, seed10, 2048envs, save10, explicitnearprofile, legacy easier0 and no BC bootstrap\n' >&2; exit 2;
}
case "$board_stage" in
  settle_fixed) board_audit_stage=board-settle-fixed; board_task=Mjlab-SkateSplit-MountBoardSettle-Pupper-v3 ;;
  one_foot_fixed) board_audit_stage=board-one-foot-fixed; board_task=Mjlab-SkateSplit-MountBoardOneFoot-Pupper-v3 ;;
  floor_fixed) board_audit_stage=board-floor-fixed; board_task=Mjlab-SkateSplit-MountBoardFixed-Pupper-v3 ;;
  floor_free) board_audit_stage=board-floor-free; board_task=Mjlab-SkateSplit-MountBoard-Pupper-v3 ;;
esac
python3 - "$board_archive" "$board_sha" "$board_checkpoint" "$board_checkpoint_sha" \
  "$board_easier" "$board_run" "$board_durable" "$board_image" "$board_environment" "$board_local" "$board_stage" \
  "$board_bootstrap_config" "$board_bootstrap_sha" "$board_canonical_policy" "$board_canonical_sha" \
  "$board_iterations" "$board_envs" "$board_seed" "$board_save" "$board_readiness" "$board_pose_lambda" <<'PY'
import hashlib, math, os, pathlib, re, sys
(archive, sha, checkpoint, checkpoint_sha, easier, run, durable, image, env, local, stage,
 config, config_sha, policy, policy_sha, iterations, envs, seed, save, readiness, pose_lambda) = sys.argv[1:]
if readiness == "1" and not (math.isfinite(float(pose_lambda)) and 0 <= float(pose_lambda) < 11):
    raise ValueError("Readiness pose lambda must be finite in [0,11)")
for text in (archive, run, durable, image, env, local) + tuple(p for p in (checkpoint, config, policy) if p):
    if not text.startswith("/") or any(c in text for c in (":", "\n", ",")):
        raise ValueError("Paths must be absolute without colon, comma or newline")
for text, expected in ((archive, sha), (checkpoint, checkpoint_sha), (config, config_sha), (policy, policy_sha)):
    if not text and not expected:
        continue
    if not text or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("Every input needs its path and lowercase SHA-256")
    if hashlib.sha256(pathlib.Path(text).read_bytes()).hexdigest() != expected:
        raise ValueError("Input SHA-256 mismatch: " + text)
if checkpoint and not checkpoint.endswith(".pt"):
    raise ValueError("Checkpoint must end in .pt")
if easier and not (math.isfinite(float(easier)) and 0 <= float(easier) < 1):
    raise ValueError("Invalid easier-start fraction")
if stage == "settle_fixed" and float(easier or 0) != 0:
    raise ValueError("settle_fixed has no earlier curriculum stage")
if config and ((stage, iterations, envs, seed, save) != ("floor_fixed", "500", "2048", "10", "10") or float(easier or 0) != 0.2 or not checkpoint):
    raise ValueError("Bootstrap requires the selected floor_fixed 500/2048/10/10/0.2 recipe and canonical checkpoint")
durable_path = pathlib.Path(durable).resolve()
for root in ("/scratch", "/lscratch", os.environ.get("SCRATCH"),
             os.environ.get("GROUP_SCRATCH"), os.environ.get("L_SCRATCH_JOB"), run):
    if root and (durable_path == pathlib.Path(root).resolve() or pathlib.Path(root).resolve() in durable_path.parents):
        raise ValueError("Durable results must be outside scratch/run storage")
if not pathlib.Path(image).is_file() or not pathlib.Path(env, "bin/python").is_symlink():
    raise ValueError("Existing image/environment missing; no automatic installation")
PY
[[ ! -e "$board_run/status.json" && ! -e "$board_run/train" && ! -e "$board_local" && ! -e "$board_durable" ]] || {
  printf 'Refusing existing run/local/durable directory; use a fresh run\n' >&2; exit 2;
}
command -v apptainer >/dev/null
mkdir -p "$board_run" "$(dirname "$board_durable")"
mkdir "$board_run/.board-job-lock" "$board_durable" "$board_local"
mkdir "$board_local/tmp" "$board_local/cache" "$board_source" "$board_durable/checkpoints"

board_status() {
  python3 - "$board_run" "$board_durable" "$board_state" "$board_step" "$1" \
    "$board_stage" "$board_task" "$board_iterations" "$board_envs" "$board_seed" "$board_save" \
    "$board_easier" "$board_archive" "$board_sha" "$board_checkpoint" "$board_checkpoint_sha" \
    "$board_train_complete" "$board_audits_complete" "$board_source" "$board_image" "$board_environment" \
    "$board_bootstrap" "$board_bootstrap_sha" "$board_canonical_policy" "$board_canonical_sha" "$board_readiness" "$board_pose_lambda" <<'PY'
import datetime, json, os, pathlib, sys, time
(run, durable, state, step, code, stage, task, iterations, envs, seed, interval,
 easier, archive, sha, checkpoint, checkpoint_sha, trained, audited, source, image, environment,
 bootstrap, bootstrap_sha, canonical_policy, canonical_sha, readiness, pose_lambda) = sys.argv[1:]
record = dict(schema_version=1, status=state, step=step, exit_code=int(code),
    stage=stage, task_id=task, iterations=int(iterations), num_envs=int(envs), seed=int(seed),
    save_interval=int(interval), easier_start_fraction_override=float(easier) if easier else None,
    source_archive=archive, source_archive_sha256=sha, source=source,
    container_image=image, python_environment=environment,
    checkpoint=checkpoint or None, checkpoint_sha256=checkpoint_sha or None,
    run_dir=run, archive_dir=durable, checkpoint_archive_dir=str(pathlib.Path(durable)/"checkpoints"),
    slurm_job_id=os.environ["SLURM_JOB_ID"], slurm_partition=os.environ.get("SLURM_JOB_PARTITION"),
    cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), automatic_requeue=False,
    template_resources=dict(gpus=1, cpus=4, memory_gb=16, time_limit_minutes=60),
    allocated_cpus=os.environ.get("SLURM_CPUS_PER_TASK"), allocated_memory_mb=os.environ.get("SLURM_MEM_PER_NODE"),
    automatic_stage_advancement=False, training_completed=trained == "1", audits_completed=audited == "1",
    qualified=False, hardware_ready=False, handoff="not_evaluated",
    updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
record["study"] = dict(name="near_goal_acquisition_v1", probe_wall_cap_s_each=900,
    diagnostic_probes_required=True, initial_compatibility_required=False,
    reset_profile="near_goal_80_10_10_v1", expected_actual_PPO=2500, expected_BC=2000)
record["development_replication"] = dict(seed=11, random_trials=64, nominal_trials=1,
    reports=["replication_seed11_audit.json", "replication_seed11_nominal_audit.json"],
    gate_seed=int(seed), informative_only=True, protected_evaluation=False,
    all_requested_audits_completed=audited == "1")
record["bootstrap"] = dict(enabled=bootstrap == "1", config_sha256=bootstrap_sha or None,
    canonical_policy=canonical_policy or None, canonical_policy_sha256=canonical_sha or None)
record["readiness_training"] = dict(enabled=readiness == "1",
    pose_lambda=float(pose_lambda) if readiness == "1" else None,
    smoke_uses_input_checkpoint=True, scope="training_only")
for name in ("status", "manifest", "result"):
    metadata = pathlib.Path(run, "bootstrap-" + name + ".json")
    if metadata.is_file():
        try:
            record["bootstrap"][name] = json.loads(metadata.read_text())
        except (OSError, ValueError):
            record["bootstrap"][name] = {"unreadable": True}
record["allocation_time_limit"] = dict(schema_version=1,
    slurm_job_id=os.environ["SLURM_JOB_ID"], source="scontrol_startup", observed_utc=None,
    state="unknown", time_limit_seconds=None, raw=None, query_status="not_recorded")
try:
    allocation = json.loads(pathlib.Path(run, "allocation-time-limit.json").read_text())
    if isinstance(allocation, dict):
        record["allocation_time_limit"] = allocation
except (OSError, ValueError):
    pass  # Optional metadata must not prevent status/report preservation.
status_path = pathlib.Path(run, "status.json")
previous = json.loads(status_path.read_text()) if status_path.is_file() else {}
now = time.monotonic()
start = previous.get("started_monotonic_s", now)
changed = (previous.get("step"), previous.get("status")) != (step, state)
record.update(started_monotonic_s=start, elapsed_s=now-start,
    phase_started_monotonic_s=now if changed else previous["phase_started_monotonic_s"])
if changed:
    with pathlib.Path(run, "phase-timings.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(step=step, status=state, utc=record["updated_utc"],
            monotonic_s=now, elapsed_s=now-start, previous_step=previous.get("step"),
            previous_step_elapsed_s=now-previous["phase_started_monotonic_s"] if previous else None)) + "\n")
for name in ("input_policy_provenance", "stage_gate", "parent_probe_process", "parent_probe_gate", "candidate_probe_process", "candidate_probe_gate"):
    path = pathlib.Path(run, name + ".json")
    if path.is_file():
        record[name] = json.loads(path.read_text())
cache = pathlib.Path(run, "warp-cache.json")
if cache.is_file():
    record["warp_cache"] = json.loads(cache.read_text())
for root in (run, durable):
    path = pathlib.Path(root, "status.json")
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
PY
}
board_archive_reports() {
  python3 - "$board_run" "$board_durable" <<'PY'
import hashlib, json, pathlib, re, shutil, sys
source, target = map(pathlib.Path, sys.argv[1:])
names = [p.name for p in source.glob("*.json")] + ["source-archive.txt", "partition.txt", "job-id.txt", "phase-timings.jsonl", "host-runtime-help.txt"]
names += ["baseline/policy.json", "baseline/run.json", "train/policy.json", "train/run.json", "train/training_exposure.json", "smoke/smoke.json", "parent_probe/probe.json", "parent_probe.log", "candidate_probe/probe.json", "candidate_probe.log"]
names += [str(p.relative_to(source)) for p in (source / "train").glob("model_*.proof.json")]
files = [(name, source / name) for name in names if (source / name).is_file()]
size = sum(path.stat().st_size for _, path in files)
if size > 128 * 1024**2 or shutil.disk_usage(target).free < size + 16 * 1024**2:
    raise RuntimeError("Insufficient durable space or report bundle exceeds 128 MiB")
hashes = {}
for name, path in files:
    destination = target / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    shutil.copyfile(path, temporary)
    temporary.replace(destination)
    hashes[name] = hashlib.sha256(destination.read_bytes()).hexdigest()
for path in sorted((target / "checkpoints").rglob("*.pt")):
    hashes[str(path.relative_to(target))] = hashlib.sha256(path.read_bytes()).hexdigest()
bulk_receipt = source / "bootstrap-artifacts.json"
if bulk_receipt.is_file():
    bulk = json.loads(bulk_receipt.read_text())
    config = json.loads((source / "bootstrap-config.json").read_text())
    if (not isinstance(bulk, dict) or not isinstance(bulk.get("sha256"), dict)
        or type(bulk.get("total_bytes")) is not int or bulk["total_bytes"] < 0
        or type(bulk.get("limit_bytes")) is not int or bulk["limit_bytes"] <= 0
        or bulk["limit_bytes"] != config.get("max_durable_bootstrap_bytes")
        or bulk["total_bytes"] > bulk["limit_bytes"]):
        raise ValueError("Invalid bootstrap bulk artifact receipt/limit")
    total = 0
    verified = {}
    for name, expected in bulk["sha256"].items():
        relative = pathlib.PurePosixPath(name)
        if (relative.is_absolute() or len(relative.parts) < 2 or relative.parts[0] != "bootstrap"
            or ".." in relative.parts or relative.as_posix() != name or "\\" in name
            or not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected)):
            raise ValueError("Invalid bootstrap artifact path/digest")
        path = target / relative
        if not path.is_file() or target.resolve() not in path.resolve().parents:
            raise ValueError("Bootstrap artifact escapes durable storage")
        candidate = target
        for part in relative.parts:
            candidate = candidate / part
            if candidate.is_symlink():
                raise ValueError("Bootstrap bulk artifacts must not traverse symlinks")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError("Bootstrap durable artifact SHA-256 mismatch: " + name)
        total += path.stat().st_size
        verified[name] = expected
    if total != bulk["total_bytes"]:
        raise ValueError("Bootstrap durable artifact byte count mismatch")
    hashes.update(verified)
manifest = target / "artifact-manifest.json"
temporary = manifest.with_suffix(".tmp")
temporary.write_text(json.dumps({"sha256": hashes, "scope": "durable reports and completed checkpoints"}, indent=2) + "\n")
temporary.replace(manifest)
PY
}
board_finish() {
  local board_code=$?
  local board_cache_release_reason=
  trap - EXIT TERM INT
  if [[ "$board_state" == running ]]; then board_state=failed; fi
  # Completed audits and a proved terminal collection eligibility failure have
  # no cache writers. Interruptions and unproved failures still retain ownership.
  if [[ "$board_state" == trained_audited ]]; then
    board_cache_release_reason=completed_training_and_audits
  elif [[ "$board_state" == failed && "$board_step" == bootstrap_prepare && "$board_bootstrap" == 1 && -n "$board_cache_namespace" ]] &&
      python3 "$board_source/skateboard/tools/board_bootstrap_pipeline.py" cache-release-check \
        --run-dir "$board_run" --durable-dir "$board_durable" \
        --config-sha256 "$board_bootstrap_sha" --source-archive-sha256 "$board_sha"; then
    board_cache_release_reason=completed_bootstrap_eligibility_failure
  fi
  if [[ -n "$board_cache_release_reason" && -n "$board_cache_namespace" ]]; then
    if ! python3 - "$board_run/warp-cache.json" "$board_cache_release_reason" <<'PY'
import json, pathlib, sys
path = pathlib.Path(sys.argv[1])
record = json.loads(path.read_text())
lock = pathlib.Path(record["namespace"], "owner.lock")
if lock.is_symlink() or json.loads(lock.read_text()) != record["owner"]:
    raise RuntimeError("Warp cache ownership changed; refusing to release another owner")
lock.unlink()
record["ownership_released"] = True
record["release_reason"] = sys.argv[2]
temporary = path.with_suffix(".tmp")
temporary.write_text(json.dumps(record, indent=2) + "\n")
temporary.replace(path)
PY
    then
      board_code=1
      board_state=cache_ownership_error
    fi
  fi
  board_status "$board_code" || board_code=1
  if ! board_archive_reports; then
    board_code=1
    board_state=artifact_archive_failed
    board_step=archive
    board_status "$board_code" || true
  fi
  printf 'State %s; scratch %s; durable %s\n' "$board_state" "$board_run" "$board_durable"
  exit "$board_code"
}
trap board_finish EXIT
trap 'board_state=interrupted; exit 143' TERM
trap 'board_state=interrupted; exit 130' INT
# Capture the configured limit once, including sbatch overrides or amendments
# before startup. This is an observation, not the original resource request.
# Optional scheduler metadata never retries or blocks training on a probe failure.
if ! python3 - "$board_run/allocation-time-limit.json" "$SLURM_JOB_ID" <<'PY'
import datetime, json, pathlib, re, subprocess, sys
path, job_id = pathlib.Path(sys.argv[1]), sys.argv[2]
record = dict(schema_version=1, slurm_job_id=job_id, source="scontrol_startup",
    observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    state="unknown", time_limit_seconds=None, raw=None, query_status="unavailable")
try:
    result = subprocess.run(["scontrol", "--oneliner", "show", "job", job_id],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
        timeout=5, check=False)
except subprocess.TimeoutExpired:
    record["query_status"] = "timeout"
except OSError:
    pass
else:
    record["query_status"] = "failed" if result.returncode else "invalid_response"
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    if not result.returncode and len(lines) == 1:
        jobs = re.findall(r"(?:^|\s)JobId=(\S+)", lines[0])
        limits = re.findall(r"(?:^|\s)TimeLimit=(\S+)", lines[0])
        if jobs == [job_id] and len(limits) == 1:
            raw = record["raw"] = limits[0]
            match = re.fullmatch(r"(?:(\d+)-)?(\d+):([0-5]\d):([0-5]\d)", raw)
            if raw == "UNLIMITED":
                record.update(state="unlimited", query_status="ok")
            elif match:
                days, hours, minutes, seconds = (int(value or 0) for value in match.groups())
                record.update(state="known", query_status="ok",
                    time_limit_seconds=((days * 24 + hours) * 60 + minutes) * 60 + seconds)
temporary = path.with_suffix(".tmp")
temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
temporary.replace(path)
PY
then
  printf 'Could not preserve optional startup allocation limit; status will report unknown\n' >&2
fi
board_status 0
hostname
if command -v sh_quota >/dev/null; then sh_quota; fi

board_step=source_verification
board_status 0
python3 - "$board_archive" "$board_sha" "$board_source" "$board_run" "$board_batch_script" "$board_bootstrap" <<'PY'
import hashlib, json, pathlib, re, shutil, sys, tarfile
archive, expected_sha, directory, run, batch, bootstrap = sys.argv[1:]
source = pathlib.Path(directory)
if hashlib.sha256(pathlib.Path(archive).read_bytes()).hexdigest() != expected_sha:
    raise ValueError("Source archive changed before extraction")
seen = set()
with tarfile.open(archive, "r:gz") as tar:
    for member in tar.getmembers():
        name = member.name
        while name.startswith("./"):
            name = name[2:]
        if not name and member.isdir():
            continue
        path = pathlib.PurePosixPath(name)
        if (not path.parts or path.is_absolute() or ".." in path.parts or "\\" in name
                or path.as_posix() != name.rstrip("/") or name in seen
                or not (member.isfile() or member.isdir())):
            raise ValueError("Unsafe or duplicate archive member: " + member.name)
        seen.add(name)
        destination = source / path
        if member.isdir():
            destination.mkdir(parents=True, exist_ok=True)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as reader, destination.open("xb") as writer:
                shutil.copyfileobj(reader, writer)
def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate manifest key: " + key)
        result[key] = value
    return result
manifest = source / "source-manifest.json"
record = json.loads(manifest.read_bytes(), object_pairs_hook=unique_keys)
hashes = record.get("sha256")
if not isinstance(hashes, dict) or not hashes:
    raise ValueError("Source manifest requires a nonempty sha256 mapping")
actual = {str(p.relative_to(source)) for p in source.rglob("*") if p.is_file()} - {"source-manifest.json"}
if actual != set(hashes):
    raise ValueError("Manifest must cover every extracted source file exactly")
for name, expected in hashes.items():
    relative = pathlib.PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts or relative.as_posix() != name or "\\" in name:
        raise ValueError("Noncanonical manifest path")
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("Invalid source digest")
    if hashlib.sha256((source / relative).read_bytes()).hexdigest() != expected:
        raise ValueError("Source digest mismatch: " + name)
required = {"skateboard/tools/train_board_mount.py", "skateboard/tools/mount_audit.py",
            "skateboard/sherlock/studies/near_goal_acquisition_v1/batch.sbatch",
            "skateboard/sherlock/studies/near_goal_acquisition_v1/submit.sh",
            "skateboard/sherlock/studies/near_goal_acquisition_v1/study_runtime.py",
            "skateboard/sherlock/studies/near_goal_acquisition_v1/selection.json",
            "skateboard/sherlock/studies/near_goal_acquisition_v1/recipe.json",
            "skateboard/tools/probe_neargoal_acquisition.py",
            "skateboard/sherlock/studies/near_goal_acquisition_v1/profile.json",
            "skateboard/sherlock/studies/near_goal_acquisition_v1/source_bindings.json",
            "skateboard/policies/split_steer_v6_max0.3_policy.json"}
if bootstrap == "1":
    required.add("skateboard/tools/board_bootstrap_pipeline.py")
if not required <= actual:
    raise ValueError("Missing required source entrypoints or rider policy")
if (source / "skateboard/sherlock/studies/near_goal_acquisition_v1/batch.sbatch").read_bytes() != pathlib.Path(batch).read_bytes():
    raise ValueError("Submitted batch script differs from the immutable source archive")
selection = source / "skateboard/sherlock/studies/near_goal_acquisition_v1/selection.json"
if hashlib.sha256(selection.read_bytes()).hexdigest() != "54294e73b07f3bddc13e25d2f57adc748cb1c0255de5011fa38133e8ad8043d0":
    raise ValueError("Study selection differs from the registered root selection")
bindings_path = source / "skateboard/sherlock/studies/near_goal_acquisition_v1/source_bindings.json"
bindings = json.loads(bindings_path.read_text())
fingerprint = hashlib.sha256()
training_files = [source / "skateboard/tools/train_board_mount.py", source / "src/mjlab/scripts/export_pupper_policy.py"]
training_files += list((source / "src/mjlab/tasks/pupper_skate").rglob("*.py"))
for path in sorted(training_files):
    fingerprint.update(path.relative_to(source).as_posix().encode() + b"\0")
    fingerprint.update(path.read_bytes())
if (bindings.get("final_source") is not True
    or bindings.get("trainer_source_fingerprint") != fingerprint.hexdigest()
    or bindings.get("probe_source_sha256") != hashlib.sha256((source / "skateboard/tools/probe_neargoal_acquisition.py").read_bytes()).hexdigest()):
    raise ValueError("Near-goal source bindings are missing, provisional or mismatched")
shutil.copyfile(bindings_path, pathlib.Path(run, "source_bindings.json"))
shutil.copyfile(selection, pathlib.Path(run, "study_selection.json"))
shutil.copyfile(manifest, pathlib.Path(run, "source-manifest.json"))
pathlib.Path(run, "bootstrap.json").write_text(json.dumps({
    "source_archive": archive, "source_archive_sha256": expected_sha,
    "verified_source_files": len(hashes), "staging": "allocated node-local scratch",
    "source_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
}, indent=2) + "\n")
PY
if ((board_bootstrap)); then
  board_step=bootstrap_check
  board_status 0
  python3 - "$board_bootstrap_config" "$board_bootstrap_sha" "$board_run/bootstrap-config.json" <<'PY'
import hashlib, pathlib, sys
source, expected, destination = sys.argv[1:]
contents = pathlib.Path(source).read_bytes()
if hashlib.sha256(contents).hexdigest() != expected:
    raise ValueError("Bootstrap configuration changed before staging")
with pathlib.Path(destination).open("xb") as stream:
    stream.write(contents)
PY
  board_bootstrap_args=(--config "$board_run/bootstrap-config.json" --config-sha256 "$board_bootstrap_sha"
    --source "$board_source" --source-archive-sha256 "$board_sha"
    --checkpoint "$board_checkpoint" --checkpoint-sha256 "$board_checkpoint_sha"
    --policy "$board_canonical_policy" --policy-sha256 "$board_canonical_sha"
    --run-dir "$board_run" --durable-dir "$board_durable")
  python3 "$board_source/skateboard/tools/board_bootstrap_pipeline.py" check "${board_bootstrap_args[@]}"
fi
# Compile/import the host-only supervisor before cache ownership or GPU work.
# Sherlock's host python3 is 3.6; the container Python remains unchanged.
board_step=host_runtime_check
board_status 0
python3 "$board_source/skateboard/sherlock/studies/near_goal_acquisition_v1/study_runtime.py" \
  --help > "$board_run/host-runtime-help.txt"
board_build_container() {
board_container=(apptainer exec --nv --cleanenv
  --bind "$board_local:$board_local:rw" --bind "$board_source:$board_source:ro"
  --bind "$board_environment:$board_environment:ro" --bind "$board_run:$board_run:rw"
  --bind "$board_durable:$board_durable:rw")
if [[ -n "$board_checkpoint" ]]; then board_container+=(--bind "$(dirname "$board_checkpoint"):$(dirname "$board_checkpoint"):ro"); fi
if ((board_bootstrap)); then
  board_container+=(--bind "$(dirname "$board_canonical_policy"):$(dirname "$board_canonical_policy"):ro")
fi
if [[ -n "$board_cache_namespace" ]]; then
  board_container+=(--bind "$board_cache_namespace:$board_cache_namespace:rw")
fi
board_container+=("$board_image" env "PYTHONPATH=$board_source/src:$board_source"
  PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 "SLURM_JOB_ID=$SLURM_JOB_ID"
  "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" GIT_PYTHON_REFRESH=quiet WANDB_MODE=offline MUJOCO_GL=egl
  "OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}" "OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}"
  "MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}" "XDG_CACHE_HOME=$board_local/cache" "TMPDIR=$board_local/tmp"
  "WARP_CACHE_PATH=${board_cache_namespace:-$board_local/cache}/warp"
  "$board_environment/bin/python")
}
board_build_container
cd "$board_source"
board_step=gpu_preflight
board_status 0
"${board_container[@]}" - "$board_run/runtime.json" <<'PY'
import hashlib, importlib.metadata, json, os, pathlib, platform, sys, torch, warp as wp
assert torch.cuda.is_available(), "No CUDA device"
wp.init()
assert wp.get_cuda_device_count() > 0, "No Warp CUDA device"
print("GPU:", torch.cuda.get_device_name(0))
versions = {package: importlib.metadata.version(package)
    for package in ("torch", "mujoco", "mujoco-warp", "warp-lang", "rsl-rl-lib")}
print(versions)
def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()
warp_root = pathlib.Path(wp.__file__).resolve().parent
native_files = sorted(p for folder in (warp_root / "bin", warp_root / "native")
                      for p in folder.rglob("*") if p.is_file())
if not native_files:
    raise RuntimeError("Cannot fingerprint installed Warp native build/headers")
native_hashes = {str(p.relative_to(warp_root)): digest(p) for p in native_files}
distribution_records = {}
for package in versions:
    distribution = importlib.metadata.distribution(package)
    contents = distribution.read_text("RECORD") or distribution.read_text("METADATA")
    if not contents:
        raise RuntimeError("Missing installed distribution identity: " + package)
    distribution_records[package] = hashlib.sha256(contents.encode()).hexdigest()
identity = dict(versions=versions, python_version=platform.python_version(),
    torch_cuda=torch.version.cuda, warp_toolkit=wp.get_cuda_toolkit_version(),
    warp_driver=wp.get_cuda_driver_version(),
    gpu_arch="sm" + "".join(map(str, torch.cuda.get_device_capability(0))),
    warp_build_sha256=hashlib.sha256(json.dumps(native_hashes, sort_keys=True).encode()).hexdigest(),
    distribution_records=distribution_records)
pathlib.Path(sys.argv[1]).write_text(json.dumps(dict(versions=versions,
    gpu=torch.cuda.get_device_name(0), torch_cuda=torch.version.cuda,
    cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
    warp_version=wp.__version__, cache_identity=identity,
    warp_native_files=len(native_hashes)), indent=2) + "\n")
PY
board_step=warp_cache_acquire
board_status 0
board_cache_namespace=$(python3 - "$board_cache_root" "$board_run" "$board_image" \
  "$board_environment" "$board_local" <<'PY'
import datetime, hashlib, json, os, pathlib, re, shutil, socket, stat, sys, tempfile, uuid
root_text, run_text, image_text, environment_text, local_text = sys.argv[1:]
root, run, image, environment, local = map(pathlib.Path, sys.argv[1:])
scratch_lexical = pathlib.Path(os.path.abspath(os.environ["SCRATCH"]))
scratch = scratch_lexical.resolve(strict=True)
if not root.is_absolute() or any(c in root_text for c in (":", ",", "\n")):
    raise ValueError("Warp cache root must be an absolute path without colon/comma/newline")
resolved = root.resolve()
if scratch not in resolved.parents:
    raise ValueError("Warp cache must be inside owned SCRATCH, not its root")
for other in (run, image, environment, local):
    other = other.resolve()
    if resolved == other or other in resolved.parents or resolved in other.parents:
        raise ValueError("Warp cache overlaps runtime, image, environment or job-local storage")
def owned_directory(path):
    if path.is_symlink():
        raise ValueError("Warp cache directories must not be symlinks")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.stat()
    if info.st_uid != os.getuid() or info.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        raise ValueError("Warp cache directories must be owned and not group/world writable")
# Reject symlink aliases below SCRATCH, including aliases that resolve inside it.
lexical = pathlib.Path(os.path.abspath(root))
for candidate in (lexical, *lexical.parents):
    if candidate in (scratch, scratch_lexical):
        break
    if candidate.is_symlink():
        raise ValueError("Warp cache path must not traverse symlinks")
owned_directory(resolved)
for candidate in resolved.parents:
    if candidate == scratch:
        break
    owned_directory(candidate)
root = resolved
def canonical(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()
def image_identity(path):
    info = path.stat()
    return dict(path=str(path.resolve(strict=True)), device=info.st_dev, inode=info.st_ino,
        size=info.st_size, mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)
image_stat = image_identity(image)
receipt_directory = root / "image-identities"
owned_directory(receipt_directory)
receipt = receipt_directory / (hashlib.sha256(canonical(image_stat)).hexdigest() + ".json")
if receipt.is_symlink():
    raise ValueError("Image identity receipt must not be a symlink")
reused = receipt.exists()
if reused:
    image_record = json.loads(receipt.read_text())
    if image_record.get("stat_identity") != image_stat or not re.fullmatch(r"[0-9a-f]{64}", image_record.get("image_sha256", "")):
        raise ValueError("Invalid cached image identity receipt")
else:
    image_record = dict(stat_identity=image_stat, image_sha256=digest(image))
    if image_identity(image) != image_stat:
        raise RuntimeError("Container image changed while hashing")
    # Publish only complete receipts, never a partially written JSON file.
    descriptor, temporary = tempfile.mkstemp(prefix=".image-", dir=receipt_directory)
    try:
        with os.fdopen(descriptor, "w") as stream:
            stream.write(json.dumps(image_record, indent=2) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, receipt)
        except FileExistsError:
            if json.loads(receipt.read_text()) != image_record:
                raise RuntimeError("Container image identity receipt conflict")
    finally:
        os.unlink(temporary)
image_record.update(receipt_reused=reused, receipt_path=str(receipt))
(run / "image-identity.json").write_text(json.dumps(image_record, indent=2) + "\n")
runtime = json.loads((run / "runtime.json").read_text())
identity = runtime["cache_identity"]
version = runtime["warp_version"]
if (not isinstance(identity, dict) or not re.fullmatch(r"sm[0-9]+", identity.get("gpu_arch", ""))
    or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:[.+-][A-Za-z0-9_.-]+)?", version)
    or not re.fullmatch(r"[0-9a-f]{64}", identity.get("warp_build_sha256", ""))):
    raise ValueError("Invalid runtime cache identity")
cache_identity = dict(schema_version=1, image_sha256=image_record["image_sha256"],
    python_environment=str(environment.resolve()), runtime=identity)
key = hashlib.sha256(canonical(cache_identity)).hexdigest()
namespace = root / key / identity["gpu_arch"]
owned_directory(namespace.parent)
owned_directory(namespace)
lock = namespace / "owner.lock"
owner = dict(token=uuid.uuid4().hex, slurm_job_id=os.environ["SLURM_JOB_ID"],
    hostname=socket.gethostname(), pid=os.getpid(), run_dir=str(run),
    acquired_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
base = namespace / "warp"
kernel = base / version
record = dict(schema_version=1, cache_key=key, cache_identity=cache_identity,
    namespace=str(namespace), base_dir=str(base), kernel_dir=str(kernel), warp_version=version,
    owner=owner, ownership_acquired=False, ownership_released=False,
    removed_abandoned_build_dirs=[])
def publish_record():
    path = run / "warp-cache.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n")
    temporary.replace(path)
publish_record()
# Every visible lock already contains its complete owner identity. Exclusive
# hard-link creation cannot overwrite even an empty file/directory from a crash.
descriptor, temporary_owner = tempfile.mkstemp(prefix=".owner-", dir=namespace)
try:
    with os.fdopen(descriptor, "w") as stream:
        stream.write(json.dumps(owner, indent=2) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(temporary_owner, lock)
    except FileExistsError:
        raise RuntimeError("Warp cache already has an owner; do not clear its lock until the previous Slurm job is confirmed ended: " + str(lock)) from None
finally:
    os.unlink(temporary_owner)
record["ownership_acquired"] = True
publish_record()
owned_directory(base)
owned_directory(kernel)
# An operator must already have cleared any old owner after confirming job end.
# Only abandoned build directories are discarded; published modules remain.
removed = []
for candidate in kernel.iterdir():
    if re.search(r"_p[0-9]+_t[0-9]+$", candidate.name):
        if candidate.is_symlink() or not candidate.is_dir():
            raise ValueError("Unexpected Warp temporary-build entry")
        shutil.rmtree(candidate)
        removed.append(candidate.name)
record["removed_abandoned_build_dirs"] = removed
publish_record()
print(namespace)
PY
)
python3 - "$board_run/image-identity.json" <<'PYIMAGE'
import json, pathlib, sys
if json.loads(pathlib.Path(sys.argv[1]).read_text())["image_sha256"] != "26e5f060a2878348a99cb3329544d585d7809ec34a4cc9843dd631c6961acdb0":
    raise ValueError("The selected read-only container image changed")
PYIMAGE
board_build_container
board_step=warp_cache_verify
board_status 0
"${board_container[@]}" - "$board_run/warp-cache.json" --verify-warp-cache <<'PY'
import json, os, pathlib, sys, warp as wp
path = pathlib.Path(sys.argv[1])
record = json.loads(path.read_text())
if os.environ.get("WARP_CACHE_PATH") != record["base_dir"]:
    raise RuntimeError("Container did not receive the owned Warp cache base")
wp.init()
if pathlib.Path(wp.config.kernel_cache_dir).resolve() != pathlib.Path(record["kernel_dir"]).resolve():
    raise RuntimeError("Warp did not append the expected version to its cache base")
if wp.__version__ != record["warp_version"]:
    raise RuntimeError("Warp changed between runtime and cache probes")
record["verified_kernel_dir"] = str(pathlib.Path(wp.config.kernel_cache_dir).resolve())
temporary = path.with_suffix(".tmp")
temporary.write_text(json.dumps(record, indent=2) + "\n")
temporary.replace(path)
PY
board_train=("${board_container[@]}" -m skateboard.tools.train_board_mount)
board_input_expected_sha=$board_checkpoint_sha
board_input_expected_policy_sha=
if ((board_bootstrap)); then
  board_step=bootstrap_prepare
  board_status 0
  "${board_container[@]}" -m skateboard.tools.board_bootstrap_pipeline prepare "${board_bootstrap_args[@]}"
  python3 - "$board_run" "$board_checkpoint_sha" "$board_canonical_sha" <<'PY'
import hashlib, json, pathlib, re, sys
run = pathlib.Path(sys.argv[1])
record = json.loads((run / "bootstrap-result.json").read_text())
for key, name in (("checkpoint", "model_bc.pt"), ("policy", "policy.json")):
    path = pathlib.Path(record[key])
    expected = record[key + "_sha256"]
    if (not path.is_absolute() or path != run / "bootstrap/bc" / name or path.is_symlink()
        or not path.is_file() or path.resolve() != run.resolve() / "bootstrap/bc" / name
        or not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected)
        or hashlib.sha256(path.read_bytes()).hexdigest() != expected):
        raise ValueError("Invalid BC bootstrap output identity: " + key)
if not isinstance(json.loads((run / "bootstrap/bc/policy.json").read_text()), dict):
    raise ValueError("BC bootstrap policy must be a JSON object")
receipt = json.loads((run / "bootstrap-artifacts.json").read_text())
required = {
    "bootstrap/bc/model_bc.pt", "bootstrap/bc/policy.json", "bootstrap/bc/report.json",
    "bootstrap/randomized/eligible.npz", "bootstrap/randomized/rejected.npz",
    "bootstrap/randomized/manifest.json", "bootstrap/nominal/manifest.json",
    "bootstrap/canonical/model_498.pt", "bootstrap/canonical/policy.json",
}
if not isinstance(receipt, dict) or not isinstance(receipt.get("sha256"), dict) or not required <= set(receipt["sha256"]):
    raise ValueError("Successful bootstrap requires a complete durable artifact receipt")
bound = {
    "bootstrap/bc/model_bc.pt": record["checkpoint_sha256"],
    "bootstrap/bc/policy.json": record["policy_sha256"],
    "bootstrap/canonical/model_498.pt": sys.argv[2],
    "bootstrap/canonical/policy.json": sys.argv[3],
}
if any(receipt["sha256"][name] != expected for name, expected in bound.items()):
    raise ValueError("Bootstrap durable receipt does not match BC/canonical input identities")
PY
  board_input_checkpoint="$board_run/bootstrap/bc/model_bc.pt"
  board_input_policy="$board_run/bootstrap/bc/policy.json"
  board_input_expected_sha=$(python3 - "$board_run/bootstrap-result.json" <<'PY'
import json, pathlib, sys
print(json.loads(pathlib.Path(sys.argv[1]).read_text())["checkpoint_sha256"])
PY
)
  board_input_expected_policy_sha=$(python3 - "$board_run/bootstrap-result.json" <<'PY'
import json, pathlib, sys
print(json.loads(pathlib.Path(sys.argv[1]).read_text())["policy_sha256"])
PY
)
else
board_step=smoke_test
board_status 0
board_smoke_args=(--stage "$board_stage" --iterations 1 --num-envs 2 --seed "$board_seed"
  --device cuda:0 --output-dir "$board_run/smoke" --smoke-test --checkpoint "$board_checkpoint"
  --easier-start-fraction "$board_easier")
if ((board_readiness)); then board_smoke_args+=("${board_readiness_args[@]}"); fi
"${board_train[@]}" "${board_smoke_args[@]}"
board_step=input_export
board_status 0
if [[ -n "$board_checkpoint" ]]; then
  board_input_checkpoint=$board_checkpoint
  board_input_policy=$board_run/input_policy.json
  "${board_container[@]}" -m mjlab.scripts.export_pupper_policy "$board_task" \
    --checkpoint-file "$board_checkpoint" --output "$board_input_policy" --device cuda:0
else
  "${board_train[@]}" --stage "$board_stage" --iterations 1 --num-envs 4 --seed "$board_seed" \
    --device cuda:0 --output-dir "$board_run/baseline" --initialize-only \
    --checkpoint-archive-dir "$board_durable/checkpoints/baseline"
  board_input_checkpoint=$board_run/baseline/model_0.pt
  board_input_policy=$board_run/baseline/policy.json
fi
fi
python3 - "$board_input_checkpoint" "$board_input_policy" "$board_input_expected_sha" "$board_run/input_policy_provenance.json" "$board_input_expected_policy_sha" <<'PY'
import hashlib, json, pathlib, sys
checkpoint, policy, expected, output, expected_policy = sys.argv[1:]
checkpoint_sha = hashlib.sha256(pathlib.Path(checkpoint).read_bytes()).hexdigest()
if expected and checkpoint_sha != expected:
    raise ValueError("Input checkpoint changed during export")
policy_bytes = pathlib.Path(policy).read_bytes()
if expected_policy and hashlib.sha256(policy_bytes).hexdigest() != expected_policy:
    raise ValueError("BC bootstrap policy changed before input audits")
if not isinstance(json.loads(policy_bytes), dict):
    raise ValueError("Exported policy must be a JSON object")
pathlib.Path(output).write_text(json.dumps(dict(checkpoint=checkpoint, checkpoint_sha256=checkpoint_sha,
    policy=policy, policy_sha256=hashlib.sha256(policy_bytes).hexdigest(), audit_backend="exported_json"), indent=2) + "\n")
PY
board_audit() {
  local board_policy=$1 board_report=$2 board_trials=$3 board_nominal=$4 board_exit=0
  local board_audit_seed=${5:-$board_seed}
  local board_args=(--stage "$board_audit_stage" --policy "$board_policy" --output "$board_report"
    --num-envs "$board_trials" --seed "$board_audit_seed" --device cuda:0 --criterion physical
    --ground-landing-telemetry
    --rider-policy "$board_source/skateboard/policies/split_steer_v6_max0.3_policy.json")
  if [[ "$board_nominal" == 1 ]]; then board_args+=(--nominal); fi
  "${board_container[@]}" -m skateboard.tools.mount_audit "${board_args[@]}" || board_exit=$?
  python3 - "$board_report" "$board_policy" "$board_audit_stage" "$board_task" \
    "$board_audit_seed" "$board_trials" "$board_nominal" "$board_exit" <<'PY'
import json, pathlib, sys
path, policy, stage, task, seed, trials, nominal, code = sys.argv[1:]
report = json.loads(pathlib.Path(path).read_text())
metrics = report.get("metrics", {})
verdict = metrics.get("physical_verdict")
if not (int(code) in (0, 1) and verdict in ("PASS", "FAIL")
    and int(code) == (0 if verdict == "PASS" else 1)
    and report.get("stage") == stage and report.get("task") == task
    and report.get("criterion") == "physical" and metrics.get("criterion") == "physical"
    and metrics.get("verdict") == verdict and report.get("seed") == int(seed)
    and metrics.get("num_trials") == int(trials)
    and pathlib.Path(report.get("policy", "")).resolve() == pathlib.Path(policy).resolve()
    and report.get("entry_protocol", {}).get("nominal") is (nominal == "1")):
    raise RuntimeError("Audit execution failed or report is incomplete/mismatched")
print(pathlib.Path(path).name + ": " + verdict)
PY
}
board_step=input_audits
board_status 0
board_audit "$board_input_policy" "$board_run/input_audit.json" 64 0
board_audit "$board_input_policy" "$board_run/input_nominal_audit.json" 1 1
# Record both baseline files and verify neither changed before training.
python3 - "$board_run/input_policy_provenance.json" <<'PY'
import hashlib, json, pathlib, sys
record = json.loads(pathlib.Path(sys.argv[1]).read_text())
for key in ("checkpoint", "policy"):
    if hashlib.sha256(pathlib.Path(record[key]).read_bytes()).hexdigest() != record[key + "_sha256"]:
        raise ValueError("Audited input changed before training: " + key)
PY
board_archive_reports
board_probe() {
  local board_probe_role=$1 board_probe_checkpoint=$2 board_probe_sha=$3
  board_step="${board_probe_role}_probe"
  board_status 0
  python3 "$board_source/skateboard/sherlock/studies/near_goal_acquisition_v1/study_runtime.py" probe \
    --role "$board_probe_role" --run-dir "$board_run" --checkpoint "$board_probe_checkpoint" \
    --checkpoint-sha256 "$board_probe_sha" -- \
    "${board_container[@]}" -m skateboard.tools.probe_neargoal_acquisition \
    --checkpoint "$board_probe_checkpoint" --checkpoint-sha256 "$board_probe_sha" \
    --output-dir "$board_run/${board_probe_role}_probe" --role "$board_probe_role" --device cuda:0
  board_archive_reports
}
# This NEW acquisition study requires valid diagnostics, not prior compatibility.
board_probe parent "$board_input_checkpoint" "$board_checkpoint_sha"
# Fresh train process resumes the original native state, never diagnostic state.
python3 - "$board_run/input_policy_provenance.json" <<'PYINPUT'
import hashlib, json, pathlib, sys
record = json.loads(pathlib.Path(sys.argv[1]).read_text())
for key in ("checkpoint", "policy"):
    if hashlib.sha256(pathlib.Path(record[key]).read_bytes()).hexdigest() != record[key + "_sha256"]:
        raise ValueError("Audited input changed after parent probe: " + key)
PYINPUT
board_step=training
board_status 0
board_train_args=(--stage "$board_stage" --iterations "$board_iterations" --num-envs "$board_envs"
  --seed "$board_seed" --device cuda:0 --output-dir "$board_run/train" --checkpoint "$board_input_checkpoint"
  --save-interval "$board_save" --checkpoint-archive-dir "$board_durable/checkpoints")
if [[ -n "$board_easier" ]]; then board_train_args+=(--easier-start-fraction "$board_easier"); fi
if ((board_readiness)); then board_train_args+=("${board_readiness_args[@]}"); fi
"${board_train[@]}" "${board_train_args[@]}"
python3 - "$board_run/train" "$board_durable/checkpoints" "$board_run/checkpoint_provenance.json" \
  "$board_source/skateboard/sherlock/studies/near_goal_acquisition_v1/profile.json" "$board_checkpoint_sha" <<'PY'
import hashlib, json, pathlib, re, runpy, sys
training, durable, output, profile_path = map(pathlib.Path, sys.argv[1:5])
input_sha = sys.argv[5]
record = json.loads((training / "run.json").read_text())
checkpoint = pathlib.Path(record["checkpoint_output"])
if (not checkpoint.is_absolute() or checkpoint.resolve().parent != training.resolve()
        or not re.fullmatch(r"model_[0-9]+\.pt", checkpoint.name)):
    raise ValueError("Final checkpoint must be an absolute train/model_N.pt path")
digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
proof = record["final_native_state"]
expected = dict(schema_version=1, actor_updates_completed=2500,
    actor_updates_since_load=500, bc_optimizer_steps_completed=2000,
    bc_optimizer_steps_since_load=0, optimizer_state_count=17, common_step_counter=80000)
if any(type(proof.get(k)) is not type(v) or proof[k] != v for k, v in expected.items()):
    raise ValueError("Final native update counts differ from the selected full-state continuation")
if (proof.get("checkpoint_sha256") != digest
    or proof.get("adam_steps_each") != [50000] * 17
    or any(type(v) is not int for v in proof["adam_steps_each"])
    or proof.get("optimizer_moments_all_finite") is not True
    or proof.get("objective_ppo_updates") != dict(physical_legacy=1500,
        physical_and_rider_readiness_v1=500, physical_readiness_first_ground_landing_v2=500)):
    raise ValueError("Final native optimizer/objective proof does not match selected work")
proof_path = checkpoint.with_suffix(".proof.json")
if json.loads(proof_path.read_text()) != proof:
    raise ValueError("Final native proof sidecar differs from train/run.json")
profile = json.loads(profile_path.read_text())
expected_profile_state = dict(schema_version=1, configured_profile=profile,
    last_ppo_profile=profile, source_last_ppo_profile=None,
    source_checkpoint_sha256=input_sha, actor_updates_since_load=500,
    profile_ppo_updates=dict(legacy_reset=2000, near_goal_80_10_10_v1=500),
    profile_ancestry=dict(checkpoint_sha256=input_sha,
        proof_sha256="0fc5a1525e89a0c1698df94b3dec61bd06567aab7fa97b07fd24594dccbd9bd1"))
if json.dumps(proof.get("reset_profile_state"), sort_keys=True) != json.dumps(expected_profile_state, sort_keys=True):
    raise ValueError("Final native reset profile does not match selected training ancestry")
if record.get("reset_profile") != profile:
    raise ValueError("Training run metadata omitted the selected reset profile")
exposure_path = training / "training_exposure.json"
exposure_record = record["training_exposure"]
if (pathlib.Path(exposure_record["path"]).resolve() != exposure_path.resolve()
    or hashlib.sha256(exposure_path.read_bytes()).hexdigest() != exposure_record["sha256"]):
    raise ValueError("Training exposure artifact identity mismatch")
helper = runpy.run_path(str(profile_path.with_name("study_runtime.py")), run_name="near_goal_exposure_check")
helper["validate_training_exposure"](json.loads(exposure_path.read_text()), profile)
saved = durable / checkpoint.name
if hashlib.sha256(saved.read_bytes()).hexdigest() != digest:
    raise ValueError("Final durable checkpoint does not match the training output")
output.write_text(json.dumps(dict(checkpoint=str(checkpoint), durable_checkpoint=str(saved),
    sha256=digest), indent=2) + "\n")
PY
if ((board_bootstrap)); then
  board_step=bootstrap_verify_ppo
  board_status 0
  "${board_container[@]}" -m skateboard.tools.board_bootstrap_pipeline verify-ppo \
    --run-dir "$board_run" --durable-dir "$board_durable"
fi
board_train_complete=1
board_final_checkpoint=$(python3 - "$board_run/checkpoint_provenance.json" <<'PYFINAL'
import json, pathlib, sys
print(json.loads(pathlib.Path(sys.argv[1]).read_text())["checkpoint"])
PYFINAL
)
board_final_sha=$(python3 - "$board_run/checkpoint_provenance.json" <<'PYFINAL'
import json, pathlib, sys
print(json.loads(pathlib.Path(sys.argv[1]).read_text())["sha256"])
PYFINAL
)
board_probe candidate "$board_final_checkpoint" "$board_final_sha"
board_step=final_audits
board_status 0
board_audit "$board_run/train/policy.json" "$board_run/audit.json" 64 0
board_audit "$board_run/train/policy.json" "$board_run/nominal_audit.json" 1 1
# Additional development measurement only. The original gate and exit below
# continue to consume audit.json/nominal_audit.json at the unchanged seed10.
board_step=development_replication_seed11
board_status 0
board_audit "$board_run/train/policy.json" "$board_run/replication_seed11_audit.json" 64 0 11
board_audit "$board_run/train/policy.json" "$board_run/replication_seed11_nominal_audit.json" 1 1 11
board_audits_complete=1
board_step=stage_gate
board_status 0
python3 - "$board_run" "$board_stage" <<'PY'
import json, math, pathlib, sys
run = pathlib.Path(sys.argv[1])
random = json.loads((run / "audit.json").read_text())["metrics"]
nominal = json.loads((run / "nominal_audit.json").read_text())["metrics"]
count = random.get("strict_physical_accepted_trials")
limits = random.get("joint_limit_trials")
saturation = random.get("torque_saturated_fraction_per_trial")
if (type(count) is not int or not 0 <= count <= 64 or type(limits) is not int or not 0 <= limits <= 64
    or not isinstance(saturation, list) or len(saturation) != 64
    or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in saturation)):
    raise ValueError("Missing/invalid strict per-trial stage-gate diagnostics")
if (random["physical_verdict"] == "PASS") != (count == 64 and limits == 0 and max(saturation) <= 0.05):
    raise ValueError("Physical verdict contradicts strict stage-gate diagnostics")
passed = count >= 58 and limits == 0 and max(saturation) <= 0.05 and nominal["physical_verdict"] == "PASS"
record = dict(stage=sys.argv[2], diagnostic_gate_passed=passed, strict_physical_accepted_trials=count,
    required_strict_trials=58, num_trials=64, joint_limit_trials=limits,
    max_torque_saturated_fraction=max(saturation), nominal_physical_verdict=nominal["physical_verdict"],
    random_physical_verdict=random["physical_verdict"], qualified=False, automatic_advancement=False,
    scope="Single-stage development diagnostic; owner review required, no full-mount/handoff/hardware qualification")
(run / "stage_gate.json").write_text(json.dumps(record, indent=2) + "\n")
PY
board_state=trained_audited
board_step=complete
# Keep strict physical audit failures visible even when the >=58/64 curriculum
# diagnostic is satisfied. The owner, not shell control flow, selects advancement.
python3 - "$board_run/audit.json" "$board_run/nominal_audit.json" <<'PY'
import json, pathlib, sys
sys.exit(0 if all(json.loads(pathlib.Path(p).read_text())["metrics"]["physical_verdict"] == "PASS" for p in sys.argv[1:]) else 1)
PY
