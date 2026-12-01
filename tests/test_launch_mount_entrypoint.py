"""The repository entry point forwards only; tests never start the robot stack."""

import importlib.util
import subprocess
import sys
from pathlib import Path
from unittest import mock

ENTRY = Path(__file__).parents[1] / "skateboard" / "deploy" / "launch_mount.py"
spec = importlib.util.spec_from_file_location("mount_launch_entrypoint", ENTRY)
assert spec is not None and spec.loader is not None
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


def test_help_does_not_need_deploy_checkout_or_run_anything(capsys):
  with mock.patch.object(launcher.subprocess, "run") as run:
    assert launcher.main(["--help"]) == 0
    run.assert_not_called()
  assert "--check" in capsys.readouterr().out


def test_missing_patch_reports_setup_without_applying_it(tmp_path, capsys):
  with mock.patch.object(launcher.subprocess, "run") as run:
    assert (
      launcher.main(
        [
          "--deploy-repo",
          str(tmp_path),
          "--mount",
          "mount.json",
          "--rider",
          "ride.json",
          "--check",
        ]
      )
      == 1
    )
    run.assert_not_called()
  assert "Nothing was installed or launched" in capsys.readouterr().err
  assert list(tmp_path.iterdir()) == []


def test_forwarding_preserves_relative_policy_paths_and_caller_cwd(tmp_path):
  (tmp_path / "launch_mount.py").write_text("# fixture only\n")
  (tmp_path / "mount_policy_validation.py").write_text("# fixture only\n")
  options = [
    "--mount",
    "policies/mount.json",
    "--rider",
    "policies/rider.json",
    "--check",
  ]
  before = Path.cwd()
  with mock.patch.object(
    launcher.subprocess, "run", return_value=subprocess.CompletedProcess([], 7)
  ) as run:
    assert launcher.main(["--deploy-repo", str(tmp_path), *options]) == 7
    run.assert_called_once_with(
      [sys.executable, str(tmp_path / "launch_mount.py"), *options], check=False
    )
  assert Path.cwd() == before
