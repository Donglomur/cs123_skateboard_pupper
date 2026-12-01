#!/usr/bin/env bash
# Shared foreground pipeline. Allocation is admitted by launch.py, never here.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
board_entry_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
board_selection= board_selection_sha= board_run= board_durable= board_admission=
while (($#)); do
  (($# >= 2)) || { printf 'Missing pipeline argument\n' >&2; exit 2; }
  case "$1" in
    --selection) board_selection=$2 ;; --selection-sha256) board_selection_sha=$2 ;;
    --run-dir) board_run=$2 ;; --durable-dir) board_durable=$2 ;;
    --admission) board_admission=$2 ;; *) printf 'Unknown pipeline argument\n' >&2; exit 2 ;;
  esac
  shift 2
done
[[ -n "${SLURM_JOB_ID:-}" && -n "${CUDA_VISIBLE_DEVICES:-}" && "${SLURM_RESTART_COUNT:-0}" == 0 ]] || {
  printf 'Requires an admitted fresh Slurm GPU allocation\n' >&2; exit 2;
}
board_helper() {
  python3 "$board_entry_dir/pipeline_helpers.py" "$@" --selection "$board_selection" \
    --selection-sha256 "$board_selection_sha" --run-dir "$board_run" --durable-dir "$board_durable"
}
board_assignments=$(board_helper environment --admission "$board_admission")
# Generated only by the pinned helper: fixed names with shlex.quote values.
eval "$board_assignments"
board_stage=floor_free board_envs=2048 board_seed=10 board_save=10 board_easier=0
board_task=Mjlab-SkateSplit-MountBoard-Pupper-v3 board_audit_stage=board-floor-free
board_local=${L_SCRATCH_JOB:?}/floor_rehearsal_v1
board_source=$board_local/source
board_cache_namespace=
board_step=preflight board_state=running board_train_complete=0 board_audits_complete=0
board_readiness_args=(--readiness-objective --readiness-pose-lambda 2.0
  --ground-landing-objective --checkpoint-sha256 "$board_checkpoint_sha"
  --reset-profile "$board_profile" --allow-reset-profile-transition
  --reset-profile-transition-proof "$board_input_proof"
  --reset-profile-transition-proof-sha256 "$board_input_proof_sha")
[[ ! -e "$board_local" && ! -e "$board_durable" ]] || { printf 'Refusing existing local/durable run\n' >&2; exit 2; }
[[ -f "$board_image" && -L "$board_environment/bin/python" ]] || { printf 'Existing read-only runtime missing\n' >&2; exit 2; }
command -v apptainer >/dev/null
mkdir -p "$board_run" "$(dirname "$board_durable")"
mkdir "$board_run/.board-job-lock" "$board_durable" "$board_local"
mkdir "$board_local/tmp" "$board_local/cache" "$board_source" "$board_durable/checkpoints"
cp "$board_selection" "$board_run/study_selection.json"
cp "$board_input_proof" "$board_run/input_native_proof.json"
# Use the archived exact selection throughout, including container probes.
board_selection="$board_run/study_selection.json"
board_status() {
  python3 - "$board_run" "$board_durable" "$board_state" "$board_step" "$1" \
    "$board_selection" "$board_selection_sha" "$board_admission" "$board_train_complete" "$board_audits_complete" <<'PY'
import datetime, json, os, pathlib, sys, time
run,durable,state,step,code,selection_path,selection_sha,admission_path,trained,audited=sys.argv[1:]
selection=json.loads(pathlib.Path(selection_path).read_text())
admission=json.loads(pathlib.Path(admission_path).read_text())
record=dict(schema_version=1,status=state,step=step,exit_code=int(code),stage='floor_free',
    task_id='Mjlab-SkateSplit-MountBoard-Pupper-v3',iterations=selection['training']['additional_ppo_updates'],
    num_envs=2048,seed=10,save_interval=10,easier_start_fraction_override=0,
    source_archive=selection['source']['archive']['path'],source_archive_sha256=selection['source']['archive']['sha256'],
    checkpoint=selection['input']['checkpoint']['path'],checkpoint_sha256=selection['input']['checkpoint']['sha256'],
    run_dir=run,archive_dir=durable,checkpoint_archive_dir=str(pathlib.Path(durable)/'checkpoints'),
    slurm_job_id=os.environ['SLURM_JOB_ID'],slurm_partition=admission['observed_resources'].get('partition'),
    allocation_admission=admission,requested_resources=admission['requested_resources'],
    observed_resources=admission['observed_resources'],launch_mode=admission['mode'],
    selection_sha256=selection_sha,automatic_requeue=False,automatic_stage_advancement=False,
    training_completed=trained=='1',audits_completed=audited=='1',qualified=False,hardware_ready=False,
    handoff='not_evaluated',updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
record['study']=dict(name='floor_rehearsal_v1',initial_only=True,probe_wall_cap_s_each=900,
    diagnostic_probes_required=True,initial_compatibility_required=False,
    reset_profile=selection['training']['profile'],expected_actual_PPO=selection['training']['target_actual_ppo'],
    expected_BC=2000,independent_candidate_verification_required_after_terminal=True)
record['development_replication']=dict(seed=11,random_trials=64,nominal_trials=1,gate_seed=10,
    informative_only=True,protected_evaluation=False,all_requested_audits_completed=audited=='1')
previous_path=pathlib.Path(run,'status.json')
previous=json.loads(previous_path.read_text()) if previous_path.is_file() else {}
now=time.monotonic(); start=previous.get('started_monotonic_s',now)
changed=(previous.get('step'),previous.get('status'))!=(step,state)
record.update(started_monotonic_s=start,elapsed_s=now-start,
    phase_started_monotonic_s=now if changed else previous['phase_started_monotonic_s'])
if changed:
    with pathlib.Path(run,'phase-timings.jsonl').open('a') as stream:
        stream.write(json.dumps(dict(step=step,status=state,utc=record['updated_utc'],monotonic_s=now,
            elapsed_s=now-start,previous_step=previous.get('step'),
            previous_step_elapsed_s=now-previous['phase_started_monotonic_s'] if previous else None))+'\n')
for name in ('input_policy_provenance','stage_gate','checkpoint_provenance','parent_probe_process',
             'parent_probe_gate','candidate_probe_process','candidate_probe_gate'):
    path=pathlib.Path(run,name+'.json')
    if path.is_file(): record[name]=json.loads(path.read_text())
cache=pathlib.Path(run,'warp-cache.json')
if cache.is_file(): record['warp_cache']=json.loads(cache.read_text())
for root in (run,durable):
    path=pathlib.Path(root,'status.json'); temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n'); temporary.replace(path)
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
for path in sorted(p for p in (target / "checkpoints").rglob("*") if p.is_file() and p.suffix in (".pt", ".json")):
    hashes[str(path.relative_to(target))] = hashlib.sha256(path.read_bytes()).hexdigest()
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
board_status 0
board_step=host_runtime_check
board_status 0
python3 "$board_entry_dir/study_runtime.py" --help > "$board_run/host-runtime-help.txt"
board_step=source_verification
board_status 0
board_helper stage --source "$board_source"
# Entry helper bytes have now been matched to the immutable archive.
board_entry_dir="$board_source/skateboard/sherlock/studies/floor_rehearsal_v1"
board_build_container() {
board_container=(apptainer exec --nv --cleanenv
  --bind "$board_local:$board_local:rw" --bind "$board_source:$board_source:ro"
  --bind "$board_environment:$board_environment:ro" --bind "$board_run:$board_run:rw"
  --bind "$board_durable:$board_durable:rw"
  --bind "$(dirname "$board_checkpoint"):$(dirname "$board_checkpoint"):ro"
  --bind "$(dirname "$board_input_proof"):$(dirname "$board_input_proof"):ro")
if [[ -n "$board_cache_namespace" ]]; then board_container+=(--bind "$board_cache_namespace:$board_cache_namespace:rw"); fi
board_container+=("$board_image" env "PYTHONPATH=$board_source/src:$board_source"
  PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 "SLURM_JOB_ID=$SLURM_JOB_ID"
  "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" GIT_PYTHON_REFRESH=quiet WANDB_MODE=offline MUJOCO_GL=egl
  "OMP_NUM_THREADS=$board_cpus" "OPENBLAS_NUM_THREADS=$board_cpus" "MKL_NUM_THREADS=$board_cpus"
  "XDG_CACHE_HOME=$board_local/cache" "TMPDIR=$board_local/tmp"
  "WARP_CACHE_PATH=${board_cache_namespace:-$board_local/cache}/warp" "$board_environment/bin/python")
}
board_build_container
cd "$board_source"
board_step=gpu_preflight
board_status 0
"${board_container[@]}" - "$board_run/runtime.json" "$board_selection" <<'PY'
import hashlib, importlib.metadata, json, os, pathlib, platform, re, sys, torch, warp as wp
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
selected=json.loads(pathlib.Path(sys.argv[2]).read_text())
if re.fullmatch(selected['execution']['actual_gpu_name_pattern'], torch.cuda.get_device_name(0)) is None:
    raise ValueError('Observed GPU name differs from selected actual-GPU policy')
environment_identity={key:identity[key] for key in ('versions','python_version','distribution_records')}
environment_sha=hashlib.sha256(json.dumps(environment_identity,sort_keys=True,separators=(',',':')).encode()).hexdigest()
if environment_sha != selected['execution']['environment_identity_sha256']:
    raise ValueError('Read-only environment identity changed')
pathlib.Path(sys.argv[1]).write_text(json.dumps(dict(versions=versions,
    gpu=torch.cuda.get_device_name(0), torch_cuda=torch.version.cuda,
    cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
    warp_version=wp.__version__, cache_identity=identity,
    warp_native_files=len(native_hashes), environment_identity_sha256=environment_sha), indent=2) + "\n")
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
python3 - "$board_run/image-identity.json" "$board_selection" <<'PYIMAGE'
import json, pathlib, sys
if json.loads(pathlib.Path(sys.argv[1]).read_text())["image_sha256"] != json.loads(pathlib.Path(sys.argv[2]).read_text())["execution"]["image"]["sha256"]:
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
board_step=smoke_test
board_status 0
"${board_train[@]}" --stage "$board_stage" --iterations 1 --num-envs 2 --seed 10 \
  --device cuda:0 --output-dir "$board_run/smoke" --smoke-test --checkpoint "$board_checkpoint" \
  --easier-start-fraction 0 "${board_readiness_args[@]}"
board_step=input_export
board_status 0
board_input_checkpoint=$board_checkpoint
board_input_policy=$board_run/input_policy.json
# Export in a separate process without configuring the untrained rehearsal profile.
"${board_container[@]}" -m mjlab.scripts.export_pupper_policy "$board_task" \
  --checkpoint-file "$board_checkpoint" --output "$board_input_policy" --device cuda:0
board_helper input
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
  local board_probe_total=$4 board_probe_profile=$5 board_probe_kind=$6 board_probe_proof=$7 board_probe_proof_sha=$8
  board_step="${board_probe_role}_probe"
  board_status 0
  python3 "$board_entry_dir/study_runtime.py" probe \
    --selection "$board_selection" --selection-sha256 "$board_selection_sha" \
    --role "$board_probe_role" --run-dir "$board_run" --checkpoint "$board_probe_checkpoint" \
    --checkpoint-sha256 "$board_probe_sha" -- \
    "${board_container[@]}" -m skateboard.tools.probe_neargoal_acquisition \
    --protocol frozen_native_floor_rehearsal_probe_v1 \
    --checkpoint "$board_probe_checkpoint" --checkpoint-sha256 "$board_probe_sha" \
    --output-dir "$board_run/${board_probe_role}_probe" --role "$board_probe_role" --device cuda:0 \
    --expected-ppo-updates "$board_probe_total" --expected-bc-steps 2000 \
    --expected-adam-steps "$((20 * board_probe_total))" --expected-common-controls "$((32 * board_probe_total))" \
    --expected-training-profile "$board_probe_profile" --native-proof-kind "$board_probe_kind" \
    --native-proof "$board_probe_proof" --native-proof-sha256 "$board_probe_proof_sha"
  board_archive_reports
}
board_probe parent "$board_input_checkpoint" "$board_checkpoint_sha" 2500 near_goal_80_10_10_v1 \
  independent "$board_input_proof" "$board_input_proof_sha"
# Fresh native training process; diagnostic clocks/RNG never become training input.
python3 - "$board_run/input_policy_provenance.json" <<'PY'
import hashlib,json,pathlib,sys
record=json.loads(pathlib.Path(sys.argv[1]).read_text())
for key in ('checkpoint','policy'):
    if hashlib.sha256(pathlib.Path(record[key]).read_bytes()).hexdigest()!=record[key+'_sha256']:
        raise ValueError('Audited input changed after parent probe: '+key)
PY
board_step=training
board_status 0
"${board_train[@]}" --stage "$board_stage" --iterations "$board_iterations" --num-envs 2048 \
  --seed 10 --device cuda:0 --output-dir "$board_run/train" --checkpoint "$board_input_checkpoint" \
  --save-interval 10 --checkpoint-archive-dir "$board_durable/checkpoints" \
  --easier-start-fraction 0 "${board_readiness_args[@]}"
board_helper final
board_train_complete=1
board_final_values=$(python3 - "$board_run/checkpoint_provenance.json" <<'PY'
import json,pathlib,shlex,sys
record=json.loads(pathlib.Path(sys.argv[1]).read_text())
for key,value in dict(board_final_checkpoint=record['checkpoint'],board_final_sha=record['sha256'],
    board_final_proof=record['native_proof']['path'],board_final_proof_sha=record['native_proof']['sha256']).items():
    print(key+'='+shlex.quote(value))
PY
)
eval "$board_final_values"
board_probe candidate "$board_final_checkpoint" "$board_final_sha" "$board_final_total" "$board_profile" \
  trainer_sidecar "$board_final_proof" "$board_final_proof_sha"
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
