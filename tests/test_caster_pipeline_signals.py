"""Run the production shell stage functions with harmless local child scripts.

No Slurm, container, GPU, simulator, or training process is started. These cases
exercise the signal races that previously allowed PPO to start after a stop.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

PIPELINE = Path(__file__).parents[1] / "skateboard/caster_mount/bootstrap_pipeline.sh"


def run_stages(
  tmp_path: Path, *, signal_between: bool = False, signal_from_child: bool = False
) -> subprocess.CompletedProcess[str]:
  source = PIPELINE.read_text()
  signal_function = source.split("caster_child=\n", 1)[1].split(
    "caster_preserve() {", 1
  )[0]
  stage_function = source.split("caster_exec() {\n", 1)[1].split(
    "\ncaster_exec -m ", 1
  )[0]
  child = tmp_path / "child.sh"
  child.write_text("""#!/usr/bin/env bash
set -euo pipefail
trap ':' USR1
printf '%s\\n' "$1" >> "$TEST_STAGE_LOG"
if [[ "$1" == first && "$TEST_CHILD_SIGNAL" == 1 ]]; then
  kill -USR1 "$PPID"
  # Give the waiting parent time to forward its warning. This child then exits
  # normally, as BC can when warned after its final cooperative stop check.
  sleep 0.05 || true
fi
printf 'usable candidate\\n' > "$TEST_STAGE_LOG.$1.candidate"
exit 0
""")
  harness = tmp_path / "stages.sh"
  harness.write_text(
    "#!/usr/bin/env bash\nset -euo pipefail\ncaster_child=\n"
    + signal_function
    + "trap caster_signal USR1 TERM INT\n"
    + 'caster_container=(bash "$TEST_CHILD_SCRIPT")\n'
    + "caster_exec() {\n"
    + stage_function
    + "\ncaster_exec first\n"
    + ('[[ -z "$caster_child" ]]\nkill -USR1 "$$"\n' if signal_between else "")
    + "caster_exec second\n"
  )
  return subprocess.run(
    ["bash", str(harness)],
    text=True,
    capture_output=True,
    timeout=10,
    env={
      **os.environ,
      "TEST_STAGE_LOG": str(tmp_path / "calls"),
      "TEST_CHILD_SCRIPT": str(child),
      "TEST_CHILD_SIGNAL": "1" if signal_from_child else "0",
    },
  )


def test_signal_between_stages_prevents_next_stage(tmp_path):
  result = run_stages(tmp_path, signal_between=True)
  assert result.returncode == 75, result.stderr
  assert (tmp_path / "calls").read_text().splitlines() == ["first"]
  assert (tmp_path / "calls.first.candidate").read_text() == "usable candidate\n"
  assert not (tmp_path / "calls.second.candidate").exists()


def test_late_signal_and_successful_child_exit_still_stop_pipeline(tmp_path):
  result = run_stages(tmp_path, signal_from_child=True)
  assert result.returncode == 75, result.stderr
  assert (tmp_path / "calls").read_text().splitlines() == ["first"]
  # The child survived forwarding and finished successfully; the parent's
  # latched warning, rather than a child failure, prevents the second stage.
  assert (tmp_path / "calls.first.candidate").exists()
  assert not (tmp_path / "calls.second.candidate").exists()


def test_no_signal_runs_both_stages(tmp_path):
  result = run_stages(tmp_path)
  assert result.returncode == 0, result.stderr
  assert (tmp_path / "calls").read_text().splitlines() == ["first", "second"]
