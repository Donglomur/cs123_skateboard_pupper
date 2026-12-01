#!/usr/bin/env bash
# Run on Sherlock after staging a NEW source checkout. This never syncs source
# or changes the existing skateboard environment. --dry-run never submits.
set -euo pipefail

mount_usage() {
  cat <<'EOF'
Usage: bash skateboard/sherlock/submit_mount.sh --source ABS_PATH [options]

  --stage settle|one-foot|mount   Curriculum stage (default: settle)
  --partition gpu|owners,gpu     Scheduler partitions (default: gpu)
  --iterations N                Additional PPO iterations (default: 1500)
  --num-envs N                  Parallel environments (default: 2048)
  --checkpoint ABS_PATH         Prior stage's .pt training checkpoint
  --initialize-split-mean        Initialize fresh settle actor at the split target
  --action-std FLOAT             Override action noise with a finite positive value
  --freeze-actor-normalizer      Keep checkpoint actor normalization fixed (requires --checkpoint)
  --learning-rate FLOAT          Override PPO learning rate (finite and positive)
  --learning-rate-schedule fixed|adaptive
                                Override PPO learning-rate schedule
  --learning-epochs INT          Override PPO epochs per update (positive integer)
  --output-root ABS_PATH        Run storage (default: $SCRATCH/pupper_mount)
  --archive-root ABS_PATH       Small durable results (default: $GROUP_HOME/$USER/pupper_mount/results)
  --dry-run                     Print the sbatch command without creating/submitting a run

The batch requests one Ampere/Hopper/Ada GPU, 4 CPUs, 32 GB RAM, and 2 hours.
owners,gpu permits checkpointed preemption. Jobs never automatically requeue.
After preemption, submit a fresh run using --checkpoint /path/to/model_N.pt
for the latest intact checkpoint. Set --iterations to the additional work
desired; do not blindly repeat the original iteration count. PPO saves every
100 iterations. --initialize-split-mean is only for settle without a checkpoint.
--action-std also works with --checkpoint: the runner resets noise after loading.
Omitting it preserves the configured or checkpoint action noise.
Learning-rate/epoch overrides are optional; checkpoint learning-rate overrides
are reapplied by the runner after loading the optimizer state.
Checkpoint runs receive matched physical audits before and after training
(64 environments, seed 10). A completed baseline FAIL permits fine-tuning;
an incomplete or failed audit execution stops the job before training.
It reuses $SCRATCH/skate/pytorch.sif and $SCRATCH/skate/venv_c read-only.
Override those existing paths with MOUNT_IMAGE and MOUNT_ENVIRONMENT.
Training logs/checkpoints stay on SCRATCH; policy/audit/status JSON are archived.
SCRATCH files, including the existing environment, are purged after 90 days
without content modification. Preserve needed checkpoints outside SCRATCH.
EOF
}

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

mount_source=
mount_stage=settle
mount_partition=gpu
mount_iterations=1500
mount_num_envs=2048
mount_checkpoint=
mount_initialize_split_mean=0
mount_action_std=
mount_action_std_supplied=0
mount_freeze_actor_normalizer=0
mount_learning_rate=
mount_learning_rate_supplied=0
mount_learning_rate_schedule=
mount_learning_rate_schedule_supplied=0
mount_learning_epochs=
mount_learning_epochs_supplied=0
mount_output_root=${SCRATCH:+$SCRATCH/pupper_mount}
mount_archive_root=${GROUP_HOME:+$GROUP_HOME/${USER:?}/pupper_mount/results}
mount_archive_root=${mount_archive_root:-${HOME:?}/pupper_mount_results}
mount_dry_run=0
while (($#)); do
  case "$1" in
    --help|-h) mount_usage; exit 0 ;;
    --dry-run) mount_dry_run=1; shift ;;
    --initialize-split-mean) mount_initialize_split_mean=1; shift ;;
    --freeze-actor-normalizer) mount_freeze_actor_normalizer=1; shift ;;
    --source|--stage|--partition|--iterations|--num-envs|--checkpoint|--action-std|--learning-rate|--learning-rate-schedule|--learning-epochs|--output-root|--archive-root)
      (($# >= 2)) || { printf 'Missing value for %s\n' "$1" >&2; exit 2; }
      case "$1" in
        --source) mount_source=$2 ;;
        --stage) mount_stage=$2 ;;
        --partition) mount_partition=$2 ;;
        --iterations) mount_iterations=$2 ;;
        --num-envs) mount_num_envs=$2 ;;
        --checkpoint) mount_checkpoint=$2 ;;
        --action-std) mount_action_std=$2; mount_action_std_supplied=1 ;;
        --learning-rate) mount_learning_rate=$2; mount_learning_rate_supplied=1 ;;
        --learning-rate-schedule) mount_learning_rate_schedule=$2; mount_learning_rate_schedule_supplied=1 ;;
        --learning-epochs) mount_learning_epochs=$2; mount_learning_epochs_supplied=1 ;;
        --output-root) mount_output_root=$2 ;;
        --archive-root) mount_archive_root=$2 ;;
      esac
      shift 2 ;;
    *) printf 'Unknown argument: %s\n' "$1" >&2; mount_usage >&2; exit 2 ;;
  esac
done

if ((mount_action_std_supplied)); then
  mount_validate_positive_float --action-std "$mount_action_std" || exit 2
fi
if ((mount_learning_rate_supplied)); then
  mount_validate_positive_float --learning-rate "$mount_learning_rate" || exit 2
fi
if ((mount_learning_rate_schedule_supplied)) && [[ "$mount_learning_rate_schedule" != fixed && "$mount_learning_rate_schedule" != adaptive ]]; then
  printf '%s\n' '--learning-rate-schedule must be fixed or adaptive' >&2
  exit 2
fi
if ((mount_learning_epochs_supplied)) && [[ ! "$mount_learning_epochs" =~ ^[1-9][0-9]*$ ]]; then
  printf '%s\n' '--learning-epochs must be a positive integer' >&2
  exit 2
fi
[[ "$mount_stage" =~ ^(settle|one-foot|mount)$ ]] || { printf 'Invalid stage\n' >&2; exit 2; }
[[ "$mount_partition" == gpu || "$mount_partition" == owners,gpu ]] || {
  printf 'Partition must be gpu or owners,gpu\n' >&2; exit 2;
}
if ((mount_initialize_split_mean)) && [[ "$mount_stage" != settle || -n "$mount_checkpoint" ]]; then
  printf '%s\n' '--initialize-split-mean requires settle without --checkpoint' >&2
  exit 2
fi
if ((mount_freeze_actor_normalizer)) && [[ -z "$mount_checkpoint" ]]; then
  printf '%s\n' '--freeze-actor-normalizer requires --checkpoint' >&2
  exit 2
fi
[[ "$mount_iterations" =~ ^[1-9][0-9]*$ && "$mount_num_envs" =~ ^[1-9][0-9]*$ ]] || {
  printf 'Iterations and num-envs must be positive integers\n' >&2; exit 2;
}
[[ "$mount_source" = /* && -d "$mount_source" ]] || {
  printf '%s\n' '--source must name an existing absolute source directory' >&2; exit 2;
}
mount_source=$(cd "$mount_source" && pwd -P)
for mount_file in skateboard/tools/train_mount.py skateboard/tools/mount_audit.py skateboard/sherlock/mount.sbatch; do
  [[ -f "$mount_source/$mount_file" ]] || { printf 'Missing %s/%s\n' "$mount_source" "$mount_file" >&2; exit 2; }
done
[[ "$mount_output_root" = /* && "$mount_archive_root" = /* ]] || {
  printf 'Output/archive roots must be absolute; set SCRATCH or --output-root\n' >&2; exit 2;
}
if [[ -n "$mount_checkpoint" ]]; then
  [[ "$mount_checkpoint" = /* && "$mount_checkpoint" = *.pt && -f "$mount_checkpoint" ]] || {
    printf 'Checkpoint must name an existing absolute .pt file\n' >&2; exit 2;
  }
fi
if [[ "$mount_stage" != settle && -z "$mount_checkpoint" ]]; then
  printf 'Stage %s requires --checkpoint from the previous stage\n' "$mount_stage" >&2
  exit 2
fi
mount_run_name="$(date -u +%Y%m%dT%H%M%SZ)-${mount_stage}-$$"
mount_run_dir="$mount_output_root/$mount_run_name"
mount_cmd=(sbatch --parsable --job-name="pupper_mount_$mount_stage"
  --partition="$mount_partition" --no-requeue
  --output="$mount_run_dir/slurm-%j.out" --chdir="$mount_source"
  "$mount_source/skateboard/sherlock/mount.sbatch" "$mount_source" "$mount_stage"
  "$mount_iterations" "$mount_num_envs" "$mount_run_dir"
  "$mount_archive_root/$mount_run_name" "$mount_checkpoint" "$mount_initialize_split_mean"
  "$mount_action_std" "$mount_freeze_actor_normalizer" "$mount_learning_rate"
  "$mount_learning_rate_schedule" "$mount_learning_epochs")
if ((mount_dry_run)); then
  printf '%q ' "${mount_cmd[@]}"
  printf '\n'
  exit 0
fi
command -v sbatch >/dev/null || { printf 'sbatch not found; run this on Sherlock\n' >&2; exit 2; }
mkdir -p "$mount_run_dir"
printf '%s\n' "$mount_source" > "$mount_run_dir/source-path.txt"
printf '%s\n' "$mount_stage" > "$mount_run_dir/stage.txt"
printf '%s\n' "$mount_partition" > "$mount_run_dir/partition.txt"
if ((mount_action_std_supplied)); then
  printf '%s\n' "$mount_action_std" > "$mount_run_dir/action-std.txt"
fi
if ! mount_job_id=$("${mount_cmd[@]}"); then
  printf 'Submission failed; preparation files remain in %s\n' "$mount_run_dir" >&2
  exit 1
fi
mount_job_id=${mount_job_id%%;*}
[[ "$mount_job_id" =~ ^[0-9]+$ ]] || { printf 'Unexpected sbatch response: %s\n' "$mount_job_id" >&2; exit 1; }
printf '%s\n' "$mount_job_id" > "$mount_run_dir/job-id.txt"
printf 'Submitted job %s\nRun: %s\n' "$mount_job_id" "$mount_run_dir"
printf 'Check with: squeue -j %s (at least 60 seconds between checks)\n' "$mount_job_id"
