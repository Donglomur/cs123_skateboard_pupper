#!/usr/bin/env bash
# Sherlock features verified using sh_part and sh_node_feat on 2026-11-30.
# Submit using submit_mount.sh, which creates a unique output directory first.
# Existing source, image and environment are never modified by this job.
# Preemption recovery is explicit: submit a fresh run with an intact .pt
# checkpoint and the desired ADDITIONAL iterations. Never restart this output
# directory; train_mount.py intentionally refuses to overwrite an existing run.
#SBATCH --partition=gpu
#SBATCH --no-requeue
#SBATCH -G 1
#SBATCH --constraint=GPU_GEN:AMP|GPU_GEN:HPR|GPU_GEN:LOV
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
set -euo pipefail

[[ -n "${SLURM_JOB_ID:-}" ]] || { printf 'Run this through sbatch, not on a login node\n' >&2; exit 2; }
[[ -n "${CUDA_VISIBLE_DEVICES:-}" ]] || { printf 'Slurm did not expose CUDA_VISIBLE_DEVICES; refusing to select a GPU\n' >&2; exit 2; }
(($# >= 7 && $# <= 22)) || { printf 'Use submit_mount.sh to supply the job arguments\n' >&2; exit 2; }
mount_source=$1
mount_stage=$2
mount_iterations=$3
mount_num_envs=$4
mount_run_dir=$5
mount_archive_dir=$6
mount_checkpoint=$7
mount_initialize_split_mean=${8:-0}
mount_action_std=${9:-}
mount_freeze_actor_normalizer=${10:-0}
mount_learning_rate=${11:-}
mount_learning_rate_schedule=${12:-}
mount_learning_epochs=${13:-}
mount_num_steps_per_env=${14:-}
mount_discount_factor=${15:-}
mount_entropy_coefficient=${16:-}
mount_desired_kl=${17:-}
mount_num_mini_batches=${18:-}
mount_save_interval=${19:-}
mount_nominal_anchor_fraction=${20:-}
mount_reference_critic_warmup_iterations=${21:-}
mount_freeze_normalizers_after_warmup=${22:-}
mount_image=${MOUNT_IMAGE:-${SCRATCH:?}/skate/pytorch.sif}
mount_environment=${MOUNT_ENVIRONMENT:-${SCRATCH:?}/skate/venv_c}
mount_local_dir=${L_SCRATCH_JOB:?}/pupper_mount
mount_step=preflight
mount_state=running
mount_finalized=0
mount_audit_exit=0
mount_input_audit_exit=
mount_random_audit_exit=
mount_reference_entry_failed=0

mount_validate_positive_float() {
  python3 - "$1" "$2" <<'PY'
import math, sys
try:
    value = float(sys.argv[2])
except ValueError:
    value = float("nan")
if not math.isfinite(value) or value <= 0:
    print(sys.argv[1] + " must be finite and positive", file=sys.stderr)
    sys.exit(2)
PY
}
mount_validate_pilot_control() {
  python3 - "$1" "$2" <<'PY'
import math, sys
name, text = sys.argv[1:]
integer_minimum = {"--num-steps-per-env": 1, "--num-mini-batches": 1,
                   "--save-interval": 1, "--reference-critic-warmup-iterations": 0}
try:
    if name in integer_minimum:
        valid = int(text) >= integer_minimum[name]
    else:
        value = float(text)
        valid = math.isfinite(value) and {
            "--discount-factor": 0 < value <= 1,
            "--entropy-coefficient": value >= 0,
            "--desired-kl": value > 0,
            "--nominal-anchor-fraction": 0 <= value < 1,
        }[name]
except (ValueError, OverflowError):
    valid = False
if not valid:
    print(name + " has an invalid value", file=sys.stderr)
    sys.exit(2)
PY
}
mount_pilot_names=(--num-steps-per-env --discount-factor --entropy-coefficient --desired-kl
  --num-mini-batches --save-interval --nominal-anchor-fraction --reference-critic-warmup-iterations)
mount_pilot_values=("$mount_num_steps_per_env" "$mount_discount_factor" "$mount_entropy_coefficient"
  "$mount_desired_kl" "$mount_num_mini_batches" "$mount_save_interval"
  "$mount_nominal_anchor_fraction" "$mount_reference_critic_warmup_iterations")
for mount_pilot_index in "${!mount_pilot_names[@]}"; do
  if [[ -n "${mount_pilot_values[$mount_pilot_index]}" ]]; then
    mount_validate_pilot_control "${mount_pilot_names[$mount_pilot_index]}" "${mount_pilot_values[$mount_pilot_index]}" || exit 2
  fi
done
if [[ -n "$mount_action_std" ]]; then
  mount_validate_positive_float --action-std "$mount_action_std" || exit 2
fi
if [[ -n "$mount_learning_rate" ]]; then
  mount_validate_positive_float --learning-rate "$mount_learning_rate" || exit 2
fi
if [[ -n "$mount_learning_rate_schedule" && "$mount_learning_rate_schedule" != fixed && "$mount_learning_rate_schedule" != adaptive ]]; then
  printf '%s\n' '--learning-rate-schedule must be fixed or adaptive' >&2
  exit 2
fi
if [[ -n "$mount_learning_epochs" && ! "$mount_learning_epochs" =~ ^[1-9][0-9]*$ ]]; then
  printf '%s\n' '--learning-epochs must be a positive integer' >&2
  exit 2
fi
[[ "$mount_stage" =~ ^(settle|one-foot|mount|mount-reference)$ ]] || exit 2
[[ -z "$mount_freeze_normalizers_after_warmup" || "$mount_freeze_normalizers_after_warmup" == 0 || "$mount_freeze_normalizers_after_warmup" == 1 ]] || exit 2
python3 - "$mount_stage" "$mount_nominal_anchor_fraction" \
  "$mount_reference_critic_warmup_iterations" "$mount_freeze_normalizers_after_warmup" \
  "$mount_freeze_actor_normalizer" <<'PY' || exit 2
import sys
stage, anchors, warmup, freeze, freeze_actor = sys.argv[1:]
if (float(anchors or 0) > 0 or int(warmup or 0) > 0 or freeze != "") and stage != "mount-reference":
    print("Reference warmup, anchors and post-warmup freezing require mount-reference", file=sys.stderr)
    sys.exit(2)
if int(warmup or 0) > 0 and freeze_actor == "1":
    print("Critic warmup must calibrate both normalizers; omit --freeze-actor-normalizer", file=sys.stderr)
    sys.exit(2)
PY
[[ "$mount_initialize_split_mean" == 0 || "$mount_initialize_split_mean" == 1 ]] || exit 2
[[ "$mount_freeze_actor_normalizer" == 0 || "$mount_freeze_actor_normalizer" == 1 ]] || exit 2
if ((mount_freeze_actor_normalizer)) && [[ -z "$mount_checkpoint" ]]; then
  printf '%s\n' '--freeze-actor-normalizer requires a checkpoint' >&2
  exit 2
fi
if ((mount_initialize_split_mean)) && [[ "$mount_stage" != settle || -n "$mount_checkpoint" ]]; then
  printf '%s\n' '--initialize-split-mean requires settle without a checkpoint' >&2
  exit 2
fi
if [[ "$mount_stage" != settle && -z "$mount_checkpoint" ]]; then
  printf 'Stage %s requires a mounting checkpoint\n' "$mount_stage" >&2
  exit 2
fi
[[ "$mount_iterations" =~ ^[1-9][0-9]*$ && "$mount_num_envs" =~ ^[1-9][0-9]*$ ]] || exit 2
for mount_path in "$mount_source" "$mount_run_dir" "$mount_archive_dir" "$mount_image" "$mount_environment" "$mount_local_dir"; do
  [[ "$mount_path" = /* && "$mount_path" != *:* && "$mount_path" != *$'\n'* ]] || {
    printf 'Expected absolute paths without colon/newline: %s\n' "$mount_path" >&2; exit 2;
  }
done
[[ -f "$mount_image" && -L "$mount_environment/bin/python" ]] || {
  printf 'Existing container/environment missing; no automatic installation attempted\n' >&2; exit 2;
}
[[ -z "$mount_checkpoint" || ( "$mount_checkpoint" = /* && "$mount_checkpoint" = *.pt && -f "$mount_checkpoint" && "$mount_checkpoint" != *:* && "$mount_checkpoint" != *$'\n'* ) ]] || exit 2
if [[ "${SLURM_RESTART_COUNT:-0}" != 0 || -e "$mount_run_dir/status.json" || -e "$mount_run_dir/train" ]]; then
  printf 'Refusing to restart an existing run. Submit a fresh run with --checkpoint and additional iterations.\n' >&2
  exit 2
fi
command -v apptainer >/dev/null
mkdir -p "$mount_run_dir" "$mount_local_dir/tmp" "$mount_local_dir/cache"

mount_write_status() {
  python3 - "$mount_run_dir/status.json" "$mount_state" "$mount_step" "$mount_stage" \
    "$mount_source" "$mount_run_dir" "$mount_archive_dir" "$1" \
    "$mount_initialize_split_mean" "$mount_checkpoint" "$mount_action_std" \
    "$mount_freeze_actor_normalizer" "$mount_input_audit_exit" \
    "$mount_learning_rate" "$mount_learning_rate_schedule" "$mount_learning_epochs" \
    "$mount_random_audit_exit" "$mount_reference_entry_failed" \
    "$mount_num_steps_per_env" "$mount_discount_factor" "$mount_entropy_coefficient" \
    "$mount_desired_kl" "$mount_num_mini_batches" "$mount_save_interval" \
    "$mount_nominal_anchor_fraction" "$mount_reference_critic_warmup_iterations" \
    "$mount_freeze_normalizers_after_warmup" <<'PY'
import datetime, json, os, pathlib, sys
(path, state, step, stage, source, output, archive, code, initialized,
 checkpoint, action_std, freeze_normalizer, input_audit_exit,
 learning_rate, learning_rate_schedule, learning_epochs,
 random_audit_exit, reference_entry_failed,
 num_steps_per_env, discount_factor, entropy_coefficient, desired_kl,
 num_mini_batches, save_interval, nominal_anchor_fraction, critic_warmup_iterations,
 freeze_after_warmup) = sys.argv[1:]
record = {
    "status": state, "step": step, "stage": stage,
    "task_id": {
        "settle": "Mjlab-SkateSplit-MountSettle-Pupper-v3",
        "one-foot": "Mjlab-SkateSplit-MountOneFoot-Pupper-v3",
        "mount": "Mjlab-SkateSplit-Mount-Pupper-v3",
        "mount-reference": "Mjlab-SkateSplit-MountReference-Pupper-v3",
    }[stage],
    "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    "slurm_partition": os.environ.get("SLURM_JOB_PARTITION"),
    "automatic_requeue": False,
    "initialize_split_mean": initialized == "1",
    "action_std_override": float(action_std) if action_std else None,
    "freeze_actor_normalizer": freeze_normalizer == "1",
    "learning_rate_override": float(learning_rate) if learning_rate else None,
    "learning_rate_schedule_override": learning_rate_schedule or None,
    "learning_epochs_override": int(learning_epochs) if learning_epochs else None,
    "num_steps_per_env_override": int(num_steps_per_env) if num_steps_per_env else None,
    "discount_factor_override": float(discount_factor) if discount_factor else None,
    "entropy_coefficient_override": float(entropy_coefficient) if entropy_coefficient else None,
    "desired_kl_override": float(desired_kl) if desired_kl else None,
    "num_mini_batches_override": int(num_mini_batches) if num_mini_batches else None,
    "save_interval_override": int(save_interval) if save_interval else None,
    "nominal_anchor_fraction_override": float(nominal_anchor_fraction) if nominal_anchor_fraction else None,
    "reference_critic_warmup_iterations_override": int(critic_warmup_iterations) if critic_warmup_iterations else None,
    "freeze_normalizers_after_warmup_override": None if freeze_after_warmup == "" else freeze_after_warmup == "1",
    "input_audit_exit_code": int(input_audit_exit) if input_audit_exit else None,
    "randomized_physical_audit_exit_code": int(random_audit_exit) if random_audit_exit else None,
    "reference_entry_audits_failed": reference_entry_failed == "1",
    "resume_checkpoint": checkpoint or None,
    "source": source, "output_dir": output, "archive_dir": archive,
    "exit_code": int(code), "hardware_ready": False,
    "updated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
}
provenance_path = pathlib.Path(output) / "input_policy_provenance.json"
if stage == "mount-reference" and provenance_path.is_file():
    provenance = json.loads(provenance_path.read_text())
    record.update(
        input_audit_backend="exported_json",
        input_checkpoint_sha256=provenance["checkpoint_sha256"],
        input_exported_json_sha256=provenance["exported_json_sha256"],
    )
destination = pathlib.Path(path)
temporary = destination.with_suffix(".tmp")
temporary.write_text(json.dumps(record, indent=2) + "\n")
temporary.replace(destination)
PY
}
mount_finish() {
  local mount_exit_code=$1
  if ((mount_exit_code != 0 && mount_finalized == 0)); then
    mount_state=failed
    mount_write_status "$mount_exit_code" || true
    printf 'Job failed during %s; logs/checkpoints remain in %s\n' "$mount_step" "$mount_run_dir" >&2
  fi
}
trap 'mount_finish "$?"' EXIT
mount_write_status 0
hostname
printf 'Job %s, stage %s, source %s\n' "$SLURM_JOB_ID" "$mount_stage" "$mount_source"
sh_quota
python3 - "$mount_source" "$mount_run_dir/source-manifest.json" <<'PY'
import hashlib, json, pathlib, re, sys
source, output = map(pathlib.Path, sys.argv[1:])
source = source.resolve(strict=True)

def source_file(path):
    resolved = path.resolve(strict=True)
    try:
        resolved.relative_to(source)
    except ValueError:
        raise ValueError("Manifest path escapes source directory: " + str(path)) from None
    if not resolved.is_file():
        raise ValueError("Manifest path is not a file: " + str(path))
    return resolved

def unique_keys(pairs):
    record = {}
    for key, value in pairs:
        if key in record:
            raise ValueError("Duplicate source manifest key: " + key)
        record[key] = value
    return record

supplied = source / "source-manifest.json"
if supplied.exists() or supplied.is_symlink():
    manifest_bytes = source_file(supplied).read_bytes()
    manifest = json.loads(manifest_bytes, object_pairs_hook=unique_keys)
    hashes = manifest.get("sha256") if isinstance(manifest, dict) else None
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError("Source manifest must contain a nonempty sha256 mapping")
    for name, expected in hashes.items():
        relative = pathlib.PurePosixPath(name)
        if (not relative.parts or relative.is_absolute() or ".." in relative.parts
                or relative.as_posix() != name or "\\" in name or "\0" in name):
            raise ValueError("Manifest path must be a canonical relative path: " + name)
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
            raise ValueError("Invalid manifest SHA-256 for " + name)
        digest = hashlib.sha256()
        with source_file(source / relative).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected.lower():
            raise ValueError("Source manifest SHA-256 mismatch: " + name)
    output.write_bytes(manifest_bytes)
    print("Verified source manifest: " + str(len(hashes)) + " files")
else:
    relative_paths = [
        "pyproject.toml", "uv.lock", "skateboard/tools/train_mount.py",
        "skateboard/tools/mount_audit.py", "skateboard/sherlock/mount.sbatch",
        "skateboard/sherlock/submit_mount.sh",
        "src/mjlab/scripts/export_pupper_policy.py",
        "src/mjlab/tasks/pupper/export.py",
        "src/mjlab/tasks/pupper_gait/export.py",
        "src/mjlab/tasks/pupper_skate/pupper_skate_mount_env_cfg.py",
        "src/mjlab/tasks/pupper_skate/mdp/mount.py",
        "src/mjlab/tasks/pupper_skate/mdp/mount_reference.py",
        "src/mjlab/tasks/pupper_skate/pupper_skate_mount_reference_env_cfg.py",
        "src/mjlab/tasks/pupper_skate/data/mount_reference_v1.json",
        "src/mjlab/tasks/pupper_skate/data/mount_reference_v1_teacher.npz",
        "src/mjlab/tasks/pupper_skate/rl.py",
        "src/mjlab/tasks/pupper_skate/reference_learning.py",
        "src/mjlab/tasks/pupper_skate/reference_training_mixture.py",
        "src/mjlab/tasks/pupper_skate/config/__init__.py",
        "src/mjlab/asset_zoo/robots/pupper_v3/pupper_constants.py",
        "src/mjlab/asset_zoo/robots/mini_cruiser/skateboard_constants.py",
    ]
    hashes = {name: hashlib.sha256((source / name).read_bytes()).hexdigest()
              for name in relative_paths if (source / name).is_file()}
    output.write_text(json.dumps({
        "source": str(source), "scope": "mount entrypoints/configuration; not a full source snapshot",
        "sha256": hashes,
    }, indent=2) + "\n")
PY

# Source/env bind mounts are read-only. Large/repeated I/O goes to the run
# directory on SCRATCH; reconstructible caches go to job-local SSD storage.
mount_container=(apptainer exec --nv --cleanenv
  --bind "$mount_source:$mount_source:ro"
  --bind "$mount_environment:$mount_environment:ro"
  --bind "$mount_run_dir:$mount_run_dir:rw"
  --bind "$mount_local_dir:$mount_local_dir:rw")
if [[ -n "$mount_checkpoint" ]]; then
  mount_checkpoint_dir=$(dirname "$mount_checkpoint")
  mount_container+=(--bind "$mount_checkpoint_dir:$mount_checkpoint_dir:ro")
fi
mount_container+=("$mount_image" env
  "PYTHONPATH=$mount_source/src" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
  "SLURM_JOB_ID=$SLURM_JOB_ID"
  GIT_PYTHON_REFRESH=quiet WANDB_MODE=offline MUJOCO_GL=egl
  "OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}"
  "OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}"
  "MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}"
  "XDG_CACHE_HOME=$mount_local_dir/cache" "TMPDIR=$mount_local_dir/tmp")
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  mount_container+=("CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES")
fi
mount_container+=("$mount_environment/bin/python")

mount_reference_entry_audit() {
  local mount_entry_policy=$1
  local mount_entry_output=$2
  local mount_home_seconds=$3
  local mount_entry_exit=0
  "${mount_container[@]}" "$mount_source/skateboard/tools/mount_audit.py" \
    --stage mount-reference --policy "$mount_entry_policy" \
    --output "$mount_entry_output" --num-envs 1 --seed 10 \
    --criterion combined --nominal --home-hold-seconds "$mount_home_seconds" \
    --rider-policy "$mount_source/skateboard/policies/split_steer_v6_max0.3_policy.json" || mount_entry_exit=$?
  python3 - "$mount_entry_output" "$mount_entry_policy" "$mount_home_seconds" "$mount_entry_exit" <<'PY'
import json, pathlib, sys
path, policy, seconds, code = sys.argv[1:]
if int(code) != 0:
    raise RuntimeError("Reference entry audit did not pass (exit " + code + ")")
with open(path) as stream:
    report = json.load(stream)
metrics = report.get("metrics", {})
entry = report.get("entry_protocol", {})
hold = entry.get("home_hold", {})
if not (
    report.get("stage") == "mount-reference"
    and report.get("task") == "Mjlab-SkateSplit-MountReference-Pupper-v3"
    and report.get("criterion") == "combined"
    and report.get("seed") == 10
    and pathlib.Path(report.get("policy", "")).resolve() == pathlib.Path(policy).resolve()
    and metrics.get("num_trials") == 1
    and metrics.get("criterion") == "combined"
    and all(metrics.get(key) == "PASS" for key in
            ("verdict", "physical_verdict", "guard_verdict", "combined_verdict"))
    and entry.get("nominal") is True
    and entry.get("home_hold_seconds") == float(seconds)
    and hold.get("completed") is True
    and hold.get("failed_trials") == 0
):
    raise RuntimeError("Reference entry report is incomplete, mismatched, or not a combined PASS")
print("Reference entry combined PASS: nominal, HOME hold " + seconds + " s")
PY
}

"${mount_container[@]}" - <<'PY'
import importlib.metadata, os, torch, warp as wp
assert torch.cuda.is_available(), "No CUDA GPU visible inside container"
wp.init()
assert wp.get_cuda_device_count() > 0, "Warp cannot see a CUDA GPU"
print("GPU:", torch.cuda.get_device_name(0))
print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
for package in ("torch", "mujoco", "mujoco-warp", "warp-lang", "rsl-rl-lib"):
    print(package, importlib.metadata.version(package))
PY

mount_step=tests
mount_write_status 0
mount_pytest_status=0
"${mount_container[@]}" -c 'import importlib.util, sys; sys.exit(0 if importlib.util.find_spec("pytest") else 77)' || mount_pytest_status=$?
case "$mount_pytest_status" in
  0)
    "${mount_container[@]}" -m pytest -q -p no:cacheprovider \
      "$mount_source/tests/test_pupper_skate_mount.py" \
      "$mount_source/tests/test_skate_mount_audit.py" ;;
  77)
    printf 'SKIPPED pytest: not installed in the reused environment; GPU smoke/training/audit still run.\n'
    printf '%s\n' 'pytest unavailable in reused environment' > "$mount_run_dir/tests-skipped.txt" ;;
  *) exit "$mount_pytest_status" ;;
esac

mount_step=smoke_test
mount_write_status 0
"${mount_container[@]}" "$mount_source/skateboard/tools/train_mount.py" \
  --stage "$mount_stage" --iterations 1 --num-envs 4 \
  --output-dir "$mount_run_dir/smoke" --device cuda:0 --smoke-test

if [[ -n "$mount_checkpoint" ]]; then
  mount_input_audit_policy=$mount_checkpoint
  if [[ "$mount_stage" == mount-reference ]]; then
    mount_step=input_export
    mount_write_status 0
    mount_input_audit_policy="$mount_run_dir/input_policy.json"
    mount_input_checkpoint_sha=$(python3 - "$mount_checkpoint" <<'PY'
import hashlib, pathlib, sys
print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())
PY
)
    "${mount_container[@]}" -m mjlab.scripts.export_pupper_policy \
      Mjlab-SkateSplit-MountReference-Pupper-v3 \
      --checkpoint-file "$mount_checkpoint" --output "$mount_input_audit_policy" \
      --device cuda:0
    python3 - "$mount_checkpoint" "$mount_input_audit_policy" \
      "$mount_run_dir/input_policy_provenance.json" "$mount_input_checkpoint_sha" <<'PY'
import hashlib, json, pathlib, sys
checkpoint, policy, destination = map(pathlib.Path, sys.argv[1:4])
checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
if checkpoint_sha != sys.argv[4]:
    raise RuntimeError("Input checkpoint changed while it was being exported")
policy_bytes = policy.read_bytes()
if not isinstance(json.loads(policy_bytes), dict):
    raise RuntimeError("Public exporter did not produce a JSON policy object")
record = {
    "stage": "mount-reference", "task_id": "Mjlab-SkateSplit-MountReference-Pupper-v3",
    "checkpoint": str(checkpoint), "checkpoint_sha256": checkpoint_sha,
    "exported_json": str(policy),
    "exported_json_sha256": hashlib.sha256(policy_bytes).hexdigest(),
    "exporter": "mjlab.scripts.export_pupper_policy", "audit_backend": "exported_json",
}
destination.write_text(json.dumps(record, indent=2) + "\n")
PY
    mount_step=input_nominal_audit
    mount_write_status 0
    if ! mount_reference_entry_audit "$mount_input_audit_policy" "$mount_run_dir/input_nominal_audit.json" 0; then
      mount_reference_entry_failed=1
      exit 1
    fi
    mount_step=input_home_hold_audit
    mount_write_status 0
    if ! mount_reference_entry_audit "$mount_input_audit_policy" "$mount_run_dir/input_home_hold_audit.json" 1; then
      mount_reference_entry_failed=1
      exit 1
    fi
  fi
  mount_step=input_audit
  mount_input_audit_exit=0
  mount_write_status 0
  "${mount_container[@]}" "$mount_source/skateboard/tools/mount_audit.py" \
    --stage "$mount_stage" --policy "$mount_input_audit_policy" \
    --output "$mount_run_dir/input_audit.json" --num-envs 64 --seed 10 \
    --criterion physical \
    --rider-policy "$mount_source/skateboard/policies/split_steer_v6_max0.3_policy.json" || mount_input_audit_exit=$?
  # A physical FAIL is useful baseline evidence. Runtime failures or missing/
  # mismatched reports are not a baseline and must not trigger training.
  python3 - "$mount_run_dir/input_audit.json" "$mount_stage" \
    "$mount_input_audit_policy" "$mount_input_audit_exit" <<'PY'
import json, pathlib, sys
path, stage, checkpoint, code = sys.argv[1:]
code = int(code)
if code not in (0, 1):
    raise RuntimeError("Input audit execution failed with exit code " + str(code))
with open(path) as stream:
    report = json.load(stream)
metrics = report.get("metrics", {})
verdict = metrics.get("physical_verdict")
if stage == "mount-reference" and report.get("task") != "Mjlab-SkateSplit-MountReference-Pupper-v3":
    raise RuntimeError("Input audit task does not match the reference-residual task")
if not (
    report.get("stage") == stage
    and report.get("criterion") == "physical"
    and report.get("seed") == 10
    and pathlib.Path(report.get("policy", "")).resolve() == pathlib.Path(checkpoint).resolve()
    and metrics.get("num_trials") == 64
    and metrics.get("criterion") == "physical"
    and verdict in ("PASS", "FAIL")
    and metrics.get("verdict") == verdict
    and code == (0 if verdict == "PASS" else 1)
):
    raise RuntimeError("Input audit report is incomplete or mismatched; refusing to train")
print("Input physical audit: " + verdict + "; matched baseline recorded before fine-tuning")
PY
fi

mount_step=training
mount_write_status 0
if [[ "$mount_stage" == mount-reference ]]; then
  python3 - "$mount_run_dir/input_policy_provenance.json" <<'PY'
import hashlib, json, pathlib, sys
record = json.loads(pathlib.Path(sys.argv[1]).read_text())
for key, digest in (("checkpoint", "checkpoint_sha256"), ("exported_json", "exported_json_sha256")):
    if hashlib.sha256(pathlib.Path(record[key]).read_bytes()).hexdigest() != record[digest]:
        raise RuntimeError("Audited input changed before training: " + key)
PY
fi
mount_train_args=(--stage "$mount_stage" --iterations "$mount_iterations"
  --num-envs "$mount_num_envs" --output-dir "$mount_run_dir/train" --device cuda:0)
if [[ -n "$mount_checkpoint" ]]; then
  mount_train_args+=(--checkpoint "$mount_checkpoint")
fi
if ((mount_initialize_split_mean)); then
  mount_train_args+=(--initialize-split-mean)
fi
if [[ -n "$mount_action_std" ]]; then
  mount_train_args+=(--action-std "$mount_action_std")
fi
if ((mount_freeze_actor_normalizer)); then
  mount_train_args+=(--freeze-actor-normalizer)
fi
if [[ -n "$mount_learning_rate" ]]; then
  mount_train_args+=(--learning-rate "$mount_learning_rate")
fi
if [[ -n "$mount_learning_rate_schedule" ]]; then
  mount_train_args+=(--learning-rate-schedule "$mount_learning_rate_schedule")
fi
if [[ -n "$mount_learning_epochs" ]]; then
  mount_train_args+=(--learning-epochs "$mount_learning_epochs")
fi
for mount_pilot_index in "${!mount_pilot_names[@]}"; do
  if [[ -n "${mount_pilot_values[$mount_pilot_index]}" ]]; then
    mount_train_args+=("${mount_pilot_names[$mount_pilot_index]}" "${mount_pilot_values[$mount_pilot_index]}")
  fi
done
if [[ "$mount_freeze_normalizers_after_warmup" == 1 ]]; then
  mount_train_args+=(--freeze-normalizers-after-warmup)
elif [[ "$mount_freeze_normalizers_after_warmup" == 0 ]]; then
  mount_train_args+=(--no-freeze-normalizers-after-warmup)
fi
"${mount_container[@]}" "$mount_source/skateboard/tools/train_mount.py" "${mount_train_args[@]}"

if [[ "$mount_stage" == mount-reference ]]; then
  mount_step=nominal_audit
  mount_write_status 0
  if ! mount_reference_entry_audit "$mount_run_dir/train/policy.json" "$mount_run_dir/nominal_audit.json" 0; then
    mount_reference_entry_failed=1
  fi
  mount_step=home_hold_audit
  mount_write_status 0
  if ! mount_reference_entry_audit "$mount_run_dir/train/policy.json" "$mount_run_dir/home_hold_audit.json" 1; then
    mount_reference_entry_failed=1
  fi
fi

mount_step=audit
mount_write_status 0
[[ -s "$mount_run_dir/train/policy.json" ]] || {
  printf 'Training did not export train/policy.json; inspect the training log\n' >&2; exit 1;
}
"${mount_container[@]}" "$mount_source/skateboard/tools/mount_audit.py" \
  --stage "$mount_stage" --policy "$mount_run_dir/train/policy.json" \
  --output "$mount_run_dir/audit.json" --num-envs 64 --seed 10 \
  --criterion physical \
  --rider-policy "$mount_source/skateboard/policies/split_steer_v6_max0.3_policy.json" || mount_audit_exit=$?
if [[ ! -s "$mount_run_dir/audit.json" ]]; then
  printf 'Audit did not produce a report; retaining training artifacts for inspection\n' >&2
  if ((mount_audit_exit == 0)); then
    mount_audit_exit=1
  fi
fi
mount_random_audit_exit=$mount_audit_exit
if ((mount_reference_entry_failed && mount_audit_exit == 0)); then
  mount_audit_exit=1
fi
if ((mount_audit_exit != 0)); then
  printf 'Audit failed (exit %s); results will be archived, but do not advance the curriculum.\n' "$mount_audit_exit" >&2
fi

mount_step=archive
mount_write_status 0
# Archive only small policy/report/status artifacts. Never copy tensorboard
# logs or training trees to HOME. A failed quota/free-space check leaves all
# results on SCRATCH and fails visibly instead of claiming durable retention.
python3 - "$mount_run_dir" "$mount_archive_dir" <<'PY'
import json, os, pathlib, shutil, sys
run, archive = map(pathlib.Path, sys.argv[1:])
for name in ("SCRATCH", "GROUP_SCRATCH", "L_SCRATCH", "L_SCRATCH_JOB"):
    temporary_root = os.environ.get(name)
    if temporary_root and os.path.commonpath((str(archive.resolve()), os.path.realpath(temporary_root))) == os.path.realpath(temporary_root):
        raise RuntimeError("Archive must be on persistent storage, not " + name)
artifacts = [(run / "train/policy.json", "policy.json"),
             (run / "train/run.json", "run.json"),
             (run / "source-manifest.json", "source-manifest.json")]
if (run / "audit.json").is_file():
    artifacts.append((run / "audit.json", "audit.json"))
if (run / "input_audit.json").is_file():
    artifacts.append((run / "input_audit.json", "input_audit.json"))
for name in ("input_policy.json", "input_policy_provenance.json",
             "input_nominal_audit.json", "input_home_hold_audit.json",
             "nominal_audit.json", "home_hold_audit.json"):
    if (run / name).is_file():
        artifacts.append((run / name, name))
for path, _ in artifacts:
    with path.open() as stream:
        json.load(stream)
total = sum(path.stat().st_size for path, _ in artifacts)
if total > 32 * 1024 * 1024:
    raise RuntimeError("Policy/report exceed the 32 MiB small-artifact archive cap")
archive.mkdir(parents=True, exist_ok=True)
if shutil.disk_usage(archive).free < max(2 * total, 64 * 1024 * 1024):
    raise RuntimeError("Insufficient filesystem space for persistent results")
for path, name in artifacts:
    temporary = archive / (name + ".tmp")
    shutil.copyfile(path, temporary)  # Quota errors propagate; source is retained.
    temporary.replace(archive / name)
(archive / "scratch-run.txt").write_text(str(run) + "\n")
PY
mount_state=completed
if ((mount_audit_exit != 0)); then
  mount_state=completed_audit_failed
fi
mount_step=complete
mount_write_status "$mount_audit_exit"
cp "$mount_run_dir/status.json" "$mount_archive_dir/status.json"
mount_finalized=1
printf 'Training finished; aggregate audit exit code %s. Read randomized physical and entry/guard reports separately; completion is not hardware approval.\n' "$mount_audit_exit"
printf 'Full outputs: %s\nDurable policy/report: %s\n' "$mount_run_dir" "$mount_archive_dir"
printf 'Retain any needed training checkpoints outside SCRATCH before its 90-day purge.\n'
exit "$mount_audit_exit"
