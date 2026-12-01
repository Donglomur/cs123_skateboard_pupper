#!/usr/bin/env bash
# One explicitly selected first-event ground-foot learning study.
set -euo pipefail
study_archive= study_sha= study_checkpoint= study_checkpoint_sha= study_dry=0
study_output=${SCRATCH:+$SCRATCH/pupper_board_mount}
study_durable=${GROUP_HOME:+$GROUP_HOME/${USER:?}/pupper_board_mount/results}
while (($#)); do
  case "$1" in
    --help|-h)
      cat <<'EOF'
Usage: bash submit.sh --source-archive ABS.tar.gz --source-sha256 SHA --checkpoint ABS.pt --checkpoint-sha256 SHA [--output-root ABS] [--archive-root ABS] [--dry-run]
Isolated near-goal acquisition study; previous positive-gated study is unchanged.
One owners,gpu job, 1 GPU, 4 CPUs, 16 GiB, 60 minutes, no requeue/retry.
Existing image/environment read only; no installs or pending durable RUN directory.
Input: pinned actual2000/BC2000 full native readiness-v1 checkpoint.
Host3.6 check -> smoke2x10 -> input64+1seed10 -> parent diagnostic frozen probe.
A valid probe permits FRESH full-native500PPO even with zero compatible events.
Exactv2 objective, explicit near_goal_80_10_10_v1 reset profile, 2048envs,
seed10, save10, full optimizer/normalizer state and unchanged BC2000.
Final native/export -> candidate same probe -> original64+1seed10 plus64+1seed11.
Each probe:2048worlds,750controls,900s cap, allfirstepisodes/fullbatchwork counted.
Both probes require protocol/source/config/numerical/frozen-state integrity.
Compatibility rates are diagnostics, not entry gates or runtime qualification.
No rider handoff, walking, protected evaluation or hardware qualification claimed.
EOF
      exit 0 ;;
    --dry-run) study_dry=1; shift ;;
    --source-archive|--source-sha256|--checkpoint|--checkpoint-sha256|--output-root|--archive-root)
      (($# >= 2)) && [[ -n "$2" ]] || { printf 'Missing value for %s\n' "$1" >&2; exit 2; }
      case "$1" in
        --source-archive) study_archive=$2 ;; --source-sha256) study_sha=$2 ;;
        --checkpoint) study_checkpoint=$2 ;; --checkpoint-sha256) study_checkpoint_sha=$2 ;;
        --output-root) study_output=$2 ;; --archive-root) study_durable=$2 ;;
      esac
      shift 2 ;;
    *) printf 'Unknown argument: %s\n' "$1" >&2; exit 2 ;;
  esac
done
python3 - "$study_archive" "$study_sha" "$study_checkpoint" "$study_checkpoint_sha" "$study_output" "$study_durable" <<'PY'
import hashlib, pathlib, re, sys
archive, sha, checkpoint, native_sha, output, durable = sys.argv[1:]
selected = "78436047dff1296db83db8a09003ecbd3e6ab7fbb46314ed70f40629bcf847fd"
if native_sha != selected:
    raise ValueError("This initial study requires the selected actual2000 full native checkpoint")
for name in (archive, checkpoint, output, durable):
    if not name.startswith('/') or any(c in name for c in (':', ',', '\n')):
        raise ValueError("Paths must be absolute without colon, comma or newline")
for name, expected in ((archive, sha), (checkpoint, native_sha)):
    if not re.fullmatch(r'[0-9a-f]{64}', expected):
        raise ValueError("Each input requires its lowercase SHA-256")
    digest = hashlib.sha256()
    with pathlib.Path(name).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError("Input SHA-256 mismatch: " + name)
if not checkpoint.endswith('.pt'):
    raise ValueError("Native checkpoint must end in .pt")
PY
study_script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
study_name="$(date -u +%Y%m%dT%H%M%SZ)-near_goal_acquisition_v1-$$"
study_run="$study_output/$study_name"
study_archive_run="$study_durable/$study_name"
study_constraints='GPU_SKU:RTX_3090|GPU_SKU:A40|GPU_SKU:L40S|GPU_SKU:A100_PCIE|GPU_SKU:A100_SXM4|GPU_SKU:H100_SXM5|GPU_SKU:H200_SXM5'
study_command=(sbatch --parsable --partition=owners,gpu --no-requeue -G 1
  --cpus-per-task=4 --mem=16G --time=01:00:00 --constraint="$study_constraints"
  --job-name=pupper_near_goal_acquisition_v1 --output="$study_run/slurm-%j.out"
  "$study_script_dir/batch.sbatch" "$study_archive" "$study_sha"
  "$study_checkpoint" "$study_checkpoint_sha" "$study_run" "$study_archive_run")
if ((study_dry)); then printf '%q ' "${study_command[@]}"; printf '\n'; exit 0; fi
command -v sbatch >/dev/null || { printf 'sbatch unavailable; run on Sherlock\n' >&2; exit 2; }
mkdir -p "$study_output"
mkdir "$study_run"
printf '%s\n' "$study_archive" > "$study_run/source-archive.txt"
printf '%s\n' 'owners,gpu' > "$study_run/partition.txt"
if ! study_job=$("${study_command[@]}"); then
  printf 'Submission failed; preparation retained at %s\n' "$study_run" >&2; exit 1
fi
study_job=${study_job%%;*}
[[ "$study_job" =~ ^[0-9]+$ ]] || { printf 'Unexpected sbatch response: %s\n' "$study_job" >&2; exit 1; }
printf '%s\n' "$study_job" > "$study_run/job-id.txt"
printf 'Submitted %s\nRun: %s\nDurable: %s\n' "$study_job" "$study_run" "$study_archive_run"
printf 'Inspect no more often than once per minute; no automatic resubmission.\n'
