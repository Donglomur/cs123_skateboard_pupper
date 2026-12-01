#!/usr/bin/env bash
# In the attended allocation shell invoke: exec bash launch_foreground.sh ...
# An ordinary child-shell invocation cannot close its parent allocation shell.
set -euo pipefail
study_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
exec python3 "$study_dir/launch.py" foreground --entry-script "${BASH_SOURCE[0]}" "$@"
