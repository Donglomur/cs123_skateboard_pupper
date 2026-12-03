"""Exercise the real batch entry with a recording container stand-in, no ML."""

import hashlib
import io
import json
import os
import subprocess
import tarfile
from pathlib import Path

import pytest

PIPELINE = (
  Path(__file__).parents[1] / "skateboard/caster_mount/qualification_pipeline.sh"
)


@pytest.mark.parametrize("resume", [False, True])
def test_nounset_zero_or_one_resume_argument_reaches_container(tmp_path, resume):
  archive = tmp_path / "source.tgz"
  payload = b"shell regression only; no simulator or policy"
  with tarfile.open(archive, "w:gz") as bundle:
    info = tarfile.TarInfo("fixture.txt")
    info.size = len(payload)
    bundle.addfile(info, io.BytesIO(payload))
  digest = hashlib.sha256(archive.read_bytes()).hexdigest()
  scratch, group, local = (tmp_path / name for name in ("scratch", "group", "local"))
  run = scratch / "pupper_caster_mount/runs/shell_case"
  if resume:
    run.mkdir(parents=True)
    (run / "batch.json").write_text("{}")
  mock_bin = tmp_path / "bin"
  mock_bin.mkdir()
  recorder = mock_bin / "apptainer"
  recorder.write_text(
    "#!/bin/bash\nset -eu\n"
    "exec python3 - \"$@\" <<'PY'\n"
    "import json,os,pathlib,sys\n"
    "pathlib.Path(os.environ['CAPTURE_ARGV']).write_text(json.dumps(sys.argv[1:]))\n"
    "PY\n"
  )
  recorder.chmod(0o755)
  capture = tmp_path / "container_argv.json"
  command = ["/bin/bash", str(PIPELINE), str(archive), digest, "shell_case"]
  if resume:
    command.append("--resume")
  result = subprocess.run(
    command,
    text=True,
    capture_output=True,
    timeout=15,
    env={
      **os.environ,
      "PATH": str(mock_bin) + os.pathsep + os.environ["PATH"],
      "SCRATCH": str(scratch),
      "GROUP_HOME": str(group),
      "L_SCRATCH_JOB": str(local),
      "USER": "shell_test",
      "SLURM_JOB_ID": "shell_test_job",
      "CUDA_VISIBLE_DEVICES": "0",
      "CAPTURE_ARGV": str(capture),
    },
  )
  assert result.returncode == 0, result.stderr
  argv = json.loads(capture.read_text())
  assert argv.count("--resume") == int(resume)
  assert "" not in argv
  assert argv[-1] == ("--resume" if resume else "360")
  assert any(arg.endswith("qualification_batch.py") for arg in argv)
  assert (local / "qualification_shell_case/source/fixture.txt").read_bytes() == payload
