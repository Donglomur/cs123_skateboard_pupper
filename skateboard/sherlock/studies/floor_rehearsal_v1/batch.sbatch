#!/usr/bin/env bash
# Resources are required in the bound root selection and explicit sbatch argv.
#SBATCH --no-requeue
set -euo pipefail
# Slurm runs a spooled script, so its directory is not the frozen entry directory.
(($# >= 1)) && [[ "$1" == /* ]] || { printf 'Missing frozen entry directory\n' >&2; exit 2; }
study_dir=$1
shift
exec python3 "$study_dir/launch.py" batch --entry-script "${BASH_SOURCE[0]}" "$@"
