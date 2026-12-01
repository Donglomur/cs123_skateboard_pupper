#!/usr/bin/env python3
"""Render a captured simulator button trial without running its controller."""

import sys

sys.dont_write_bytecode = True

from board_handoff.replay_video import main  # noqa: E402

if __name__ == "__main__":
  raise SystemExit(main())
