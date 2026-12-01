#!/usr/bin/env bash
# Explicit normal-batch submission only; dev is an attended allocation.
set -euo pipefail
study_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
exec python3 "$study_dir/launch.py" submit --entry-script "${BASH_SOURCE[0]}" "$@"
