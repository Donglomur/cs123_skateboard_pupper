#!/usr/bin/env python3
"""Run the board-aware simulator button workflow; use --help for examples."""

import sys

# --check must not leave Python caches in the repository it is checking.
sys.dont_write_bytecode = True

# Disable bytecode writes before importing the read-only check entrypoint.
from board_handoff.cli import main  # noqa: E402

if __name__ == "__main__":
  raise SystemExit(main())
