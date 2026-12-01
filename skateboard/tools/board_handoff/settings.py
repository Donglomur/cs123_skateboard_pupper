"""Portable command settings; importing this module does not load a runtime."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RunConfig:
  sim_repo: Path
  deploy_repo: Path
  mount_path: Path | None
  rider_path: Path
  output_dir: Path
  cache_dir: Path
  compiler: str = "c++"
  seed: int = 10
  button_mode: str = "auto"
  events: tuple[dict, ...] = ()
  events_path: Path | None = None
  events_sha256: str | None = None
  max_wall_seconds: float = 300.0
  max_control_steps: int = 1400
  max_physics_steps: int = 7000
  record_replay: bool = False
  live_device: str | None = None
  gamepad_id: int | None = None
  entry_mode: str = "nominal"
  walk_policy_path: Path | None = None
  walk_library_path: Path | None = None
  walk_manifest_path: Path | None = None
