#!/usr/bin/env bash
# Submit one bounded curriculum slice; source packaging is a separate owner action.
set -euo pipefail

board_usage() {
  cat <<'EOF'
Usage: bash skateboard/sherlock/submit_board_mount.sh --source-archive ABS.tar.gz --source-sha256 SHA [options]
  --stage settle_fixed|one_foot_fixed|floor_fixed|floor_free (default: settle_fixed)
  --iterations N           Additional actor iterations (default: 500)
  --num-envs N             Parallel training environments (default: 2048)
  --seed N                 Training/development audit seed (default: 10)
  --save-interval N        Durable checkpoint interval (default: 50)
  --easier-start-fraction F  Optional finite fraction in [0,1)
  --checkpoint ABS.pt --checkpoint-sha256 SHA  Matching board-aware resume input
  --readiness-objective --readiness-pose-lambda F
                           Optional floor_free checkpoint continuation, no BC bootstrap;
                           both flags required, finite 0<=F<11 with no default
  --bootstrap-config ABS.json --bootstrap-config-sha256 SHA
  --canonical-policy ABS.json --canonical-policy-sha256 SHA
                           All four opt in to the reviewed floor_fixed BC bootstrap;
                           requires 500 iterations, 2048 envs, seed 10, save 10, fraction 0.2
  --partition gpu|owners,gpu (default: gpu)
  --output-root ABS        Scratch run root (default: $SCRATCH/pupper_board_mount)
  --archive-root ABS       Durable run root (default: $GROUP_HOME/$USER/pupper_board_mount/results)
  --dry-run                Print the command; create nothing and submit nothing

Requests 1 A40/L40S GPU, 4 CPUs, 16 GB RAM, and 60 minutes. No automatic
requeue or stage advancement. After preemption, use a fresh run and the latest
intact durable checkpoint; iterations are ADDITIONAL work, not a target total.
Bootstrap requests the reviewed RTX 3090/A40/L40S/A100/H100/H200 feature list
with the same resource limits. Its BC output is audited and passed to PPO;
the canonical checkpoint and policy remain immutable inputs.
Readiness options affect training and its same-batch ten-control checkpoint smoke
only. Exports, physical/guard audits, stage defaults and resources are unchanged.
Every source file must be listed in source-manifest.json's sha256 mapping.
Archive symlinks/hardlinks are rejected; materialize source links when packaging.
Fresh settle initializes a constant-SKATE baseline, audits it, then trains.
Later stages require a checkpoint. Input/output audits use the same JSON backend,
64 first trials plus one nominal trial. A completed physical FAIL permits learning.
The stage gate is diagnostic: >=58/64 strict retained trials, zero joint-limit
trials, no trial over 5% saturation, and nominal physical PASS. It does not qualify
full mounting, rider handoff, or hardware deployment; the owner reviews advancement.
The existing $SCRATCH/skate/{pytorch.sif,venv_c} is reused read-only (overrides:
MOUNT_IMAGE/MOUNT_ENVIRONMENT). No installs. Logs remain on SCRATCH; completed
checkpoints are atomically copied to the durable run by the training runner.
EOF
}
board_archive= board_sha= board_checkpoint= board_checkpoint_sha=
board_bootstrap_config= board_bootstrap_sha= board_canonical_policy= board_canonical_sha=
board_bootstrap=0
board_stage=settle_fixed board_iterations=500 board_envs=2048 board_seed=10
board_save=50 board_easier= board_partition=gpu board_dry=0
board_readiness=0 board_pose_lambda=
board_output_root=${SCRATCH:+$SCRATCH/pupper_board_mount}
board_archive_root=${GROUP_HOME:+$GROUP_HOME/${USER:?}/pupper_board_mount/results}
board_archive_root=${board_archive_root:-${HOME:?}/pupper_board_mount_results}
while (($#)); do
  case "$1" in
    --help|-h) board_usage; exit 0 ;;
    --dry-run) board_dry=1; shift ;;
    --readiness-objective) board_readiness=1; shift ;;
    --source-archive|--source-sha256|--stage|--iterations|--num-envs|--seed|--save-interval|--easier-start-fraction|--checkpoint|--checkpoint-sha256|--partition|--output-root|--archive-root|--bootstrap-config|--bootstrap-config-sha256|--canonical-policy|--canonical-policy-sha256|--readiness-pose-lambda)
      (($# >= 2)) || { printf 'Missing value for %s\n' "$1" >&2; exit 2; }
      [[ -n "$2" ]] || { printf 'Empty value for %s\n' "$1" >&2; exit 2; }
      case "$1" in
        --source-archive) board_archive=$2 ;; --source-sha256) board_sha=$2 ;;
        --stage) board_stage=$2 ;; --iterations) board_iterations=$2 ;;
        --num-envs) board_envs=$2 ;; --seed) board_seed=$2 ;;
        --save-interval) board_save=$2 ;; --easier-start-fraction) board_easier=$2 ;;
        --checkpoint) board_checkpoint=$2 ;; --checkpoint-sha256) board_checkpoint_sha=$2 ;;
        --partition) board_partition=$2 ;; --output-root) board_output_root=$2 ;;
        --archive-root) board_archive_root=$2 ;;
        --readiness-pose-lambda) board_pose_lambda=$2 ;;
        --bootstrap-config) board_bootstrap_config=$2 ;; --bootstrap-config-sha256) board_bootstrap_sha=$2 ;;
        --canonical-policy) board_canonical_policy=$2 ;; --canonical-policy-sha256) board_canonical_sha=$2 ;;
      esac
      shift 2 ;;
    *) printf 'Unknown argument: %s\n' "$1" >&2; exit 2 ;;
  esac
done
[[ "$board_stage" =~ ^(settle_fixed|one_foot_fixed|floor_fixed|floor_free)$ ]] || exit 2
[[ "$board_partition" == gpu || "$board_partition" == owners,gpu ]] || exit 2
[[ "$board_iterations" =~ ^[1-9][0-9]*$ && "$board_envs" =~ ^[1-9][0-9]*$ && "$board_save" =~ ^[1-9][0-9]*$ && "$board_seed" =~ ^(0|[1-9][0-9]*)$ ]] || exit 2
[[ "$board_stage" == settle_fixed || -n "$board_checkpoint" ]] || { printf 'Later stages require --checkpoint\n' >&2; exit 2; }
if [[ -n "$board_bootstrap_config$board_bootstrap_sha$board_canonical_policy$board_canonical_sha" ]]; then
  [[ -n "$board_bootstrap_config" && -n "$board_bootstrap_sha" && -n "$board_canonical_policy" && -n "$board_canonical_sha" ]] || {
    printf 'Bootstrap config and canonical policy require all four path/hash flags\n' >&2; exit 2;
  }
  board_bootstrap=1
fi
if ((board_readiness)); then
  [[ -n "$board_pose_lambda" ]] || { printf 'Readiness objective requires explicit --readiness-pose-lambda\n' >&2; exit 2; }
  [[ "$board_stage" == floor_free && -n "$board_checkpoint" && "$board_bootstrap" == 0 ]] || {
    printf 'Readiness training requires floor_free, a checkpoint, and no BC bootstrap\n' >&2; exit 2;
  }
else
  [[ -z "$board_pose_lambda" ]] || { printf '--readiness-pose-lambda requires --readiness-objective\n' >&2; exit 2; }
fi
python3 - "$board_archive" "$board_sha" "$board_checkpoint" "$board_checkpoint_sha" \
  "$board_easier" "$board_output_root" "$board_archive_root" "$board_stage" \
  "$board_bootstrap_config" "$board_bootstrap_sha" "$board_canonical_policy" "$board_canonical_sha" \
  "$board_iterations" "$board_envs" "$board_seed" "$board_save" "$board_readiness" "$board_pose_lambda" <<'PY'
import hashlib, json, math, pathlib, re, sys
(archive, sha, checkpoint, checkpoint_sha, easier, output, durable, stage,
 config, config_sha, policy, policy_sha, iterations, envs, seed, save, readiness, pose_lambda) = sys.argv[1:]
if readiness == "1" and not (math.isfinite(float(pose_lambda)) and 0 <= float(pose_lambda) < 11):
    raise ValueError("Readiness pose lambda must be finite in [0,11)")
for name in (archive, output, durable) + tuple(p for p in (checkpoint, config, policy) if p):
    if not name.startswith("/") or any(c in name for c in (":", "\n", ",")):
        raise ValueError("Paths must be absolute without colon, comma or newline")
for name, expected in ((archive, sha), (checkpoint, checkpoint_sha), (config, config_sha), (policy, policy_sha)):
    if not name and not expected:
        continue
    if not name or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("Every input needs its path and lowercase SHA-256")
    path = pathlib.Path(name)
    if not path.is_file():
        raise ValueError("Missing input: " + name)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Input SHA-256 mismatch: " + name)
if checkpoint and not checkpoint.endswith(".pt"):
    raise ValueError("Checkpoint must end in .pt")
if easier and not (math.isfinite(float(easier)) and 0 <= float(easier) < 1):
    raise ValueError("--easier-start-fraction must be finite and in [0,1)")
if stage == "settle_fixed" and float(easier or 0) != 0:
    raise ValueError("settle_fixed has no earlier curriculum stage")
if config:
    if (stage, iterations, envs, seed, save) != ("floor_fixed", "500", "2048", "10", "10") or float(easier or 0) != 0.2 or not checkpoint:
        raise ValueError("Bootstrap requires floor_fixed, 500 additional updates, 2048 envs, seed/save 10, fraction 0.2 and a canonical checkpoint")
    record = json.loads(pathlib.Path(config).read_text())
    if not isinstance(record, dict) or record.get("schema_version") != 1 or record.get("stage") != stage or not record.get("study_id"):
        raise ValueError("Invalid bootstrap configuration")
    required = {
        "collection": "nominal_seed nominal_worlds random_seed random_worlds train_world_ids heldout_world_ids controls physics_steps prefix_controls nominal_wall_seconds random_wall_seconds min_eligible_train min_eligible_heldout cpu_threads device",
        "bc": "steps batch_size_per_group learning_rate seed threads device wall_seconds",
        "assets": "collector collection_template trajectory verification rider",
    }
    for section, keys in required.items():
        if not isinstance(record.get(section), dict) or any(record[section].get(key) is None for key in keys.split()):
            raise ValueError("Incomplete bootstrap configuration section: " + section)
    expected = {
        "resources": dict(gpus=1, cpus=4, memory_gb=16, wall_seconds=3600,
            gpu_constraint="GPU_SKU:RTX_3090|GPU_SKU:A40|GPU_SKU:L40S|GPU_SKU:A100_PCIE|GPU_SKU:A100_SXM4|GPU_SKU:H100_SXM5|GPU_SKU:H200_SXM5"),
        "ppo": dict(additional_updates=500, num_envs=2048, num_steps_per_env=32, seed=10, easier_start_fraction=0.2, save_interval=10),
        "audits": dict(random_worlds=64, nominal_worlds=1, seed=10, criterion="physical"),
    }
    for section, values in expected.items():
        if not isinstance(record.get(section), dict) or any(type(record[section].get(k)) is not type(v) or record[section][k] != v for k, v in values.items()):
            raise ValueError("Bootstrap configuration does not match selected " + section)
    if type(record.get("max_durable_bootstrap_bytes")) is not int or record["max_durable_bootstrap_bytes"] <= 0:
        raise ValueError("Bootstrap durable artifact limit must be positive")
    if type(record.get("max_phase_log_bytes")) is not int or record["max_phase_log_bytes"] < 2:
        raise ValueError("Bootstrap phase log limit must be an integer of at least 2 bytes")
PY
board_script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
board_name="$(date -u +%Y%m%dT%H%M%SZ)-${board_stage}-$$"
board_run="$board_output_root/$board_name"
board_durable="$board_archive_root/$board_name"
board_constraint='GPU_SKU:A40|GPU_SKU:L40S'
if ((board_bootstrap)); then
  board_constraint='GPU_SKU:RTX_3090|GPU_SKU:A40|GPU_SKU:L40S|GPU_SKU:A100_PCIE|GPU_SKU:A100_SXM4|GPU_SKU:H100_SXM5|GPU_SKU:H200_SXM5'
fi
board_cmd=(sbatch --parsable --partition="$board_partition" --no-requeue
  -G 1 --cpus-per-task=4 --mem=16G --time=01:00:00 --constraint="$board_constraint"
  --job-name="pupper_board_$board_stage" --output="$board_run/slurm-%j.out"
  "$board_script_dir/board_mount.sbatch" "$board_archive" "$board_sha"
  "$board_stage" "$board_iterations" "$board_envs" "$board_seed" "$board_save"
  "$board_easier" "$board_checkpoint" "$board_checkpoint_sha" "$board_run" "$board_durable")
if ((board_bootstrap)); then
  board_cmd+=("$board_bootstrap_config" "$board_bootstrap_sha" "$board_canonical_policy" "$board_canonical_sha")
fi
if ((board_readiness)); then
  board_cmd+=(--readiness-objective "$board_pose_lambda")
fi
if ((board_dry)); then
  printf '%q ' "${board_cmd[@]}"; printf '\n'; exit 0
fi
command -v sbatch >/dev/null || { printf 'sbatch unavailable; run on Sherlock\n' >&2; exit 2; }
mkdir -p "$board_output_root"
mkdir "$board_run"
printf '%s\n' "$board_archive" > "$board_run/source-archive.txt"
printf '%s\n' "$board_partition" > "$board_run/partition.txt"
if ! board_job=$("${board_cmd[@]}"); then
  printf 'Submission failed; preparation retained at %s\n' "$board_run" >&2; exit 1
fi
board_job=${board_job%%;*}
[[ "$board_job" =~ ^[0-9]+$ ]] || { printf 'Unexpected sbatch response: %s\n' "$board_job" >&2; exit 1; }
printf '%s\n' "$board_job" > "$board_run/job-id.txt"
printf 'Submitted %s\nRun: %s\nDurable checkpoints: %s/checkpoints\n' "$board_job" "$board_run" "$board_durable"
printf 'Inspect squeue -j %s no more often than once per minute; no automatic resubmission.\n' "$board_job"
