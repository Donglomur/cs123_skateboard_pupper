#!/usr/bin/env python3
"""Forward the mount launch/check command to a patched on-robot deploy checkout.

This entry point never applies patches, installs software, or activates a policy.
The companion command validates the pair; --check performs no ROS calls.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(
    description=__doc__, add_help=False, allow_abbrev=False
  )
  parser.add_argument(
    "--deploy-repo", type=Path, default=Path.home() / "pupper_gait_deploy"
  )
  parser.add_argument("--help", "-h", action="store_true")
  args, forwarded = parser.parse_known_args(argv)
  if args.help or not forwarded:
    parser.print_help()
    print(
      "\nForwarded options: --mount FILE --rider FILE [--check] [--base-config FILE] [--auto-handoff]"
    )
    print(
      "Without --check, the companion starts one gamepad stack with policy controllers inactive."
    )
    return 0 if args.help else 2
  deploy = args.deploy_repo.expanduser().resolve()
  command = deploy / "launch_mount.py"
  if not command.is_file() or not (deploy / "mount_policy_validation.py").is_file():
    patch = Path(__file__).resolve().parent / "pupper_mount.patch"
    print(
      "Mount launch support is not installed in the deploy checkout.\n"
      f"One-time setup: review/apply {patch} to {deploy}, then build its controller.\n"
      f"  git -C {shlex.quote(str(deploy))} apply {shlex.quote(str(patch))}\n"
      f"  cd {shlex.quote(str(deploy))} && python3 install.py\n"
      "See skateboard/deploy/MOUNT_HANDOFF.md. Nothing was installed or launched.",
      file=sys.stderr,
    )
    return 1
  try:
    # Do not change cwd: relative mount/rider/config paths belong to the caller.
    return subprocess.run(
      [sys.executable, str(command), *forwarded], check=False
    ).returncode
  except OSError as exc:
    print(f"Could not run the mount launcher: {exc}", file=sys.stderr)
    return 1


if __name__ == "__main__":
  raise SystemExit(main())
