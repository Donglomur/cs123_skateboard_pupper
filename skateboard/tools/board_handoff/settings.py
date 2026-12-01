"""Portable command settings; importing this module does not load a runtime."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DEFAULT_STARTUP_PROFILE = "standard_2s_v1"
FADE_20MS_PROFILE = "board_mount_fade_20ms_sim_v1"
STARTUP_PROFILES = (DEFAULT_STARTUP_PROFILE, FADE_20MS_PROFILE)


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
  startup_profile: str = DEFAULT_STARTUP_PROFILE
  walk_policy_path: Path | None = None
  walk_library_path: Path | None = None
  walk_manifest_path: Path | None = None

  @property
  def mount_fade_s(self) -> float:
    if self.startup_profile == DEFAULT_STARTUP_PROFILE:
      return 2.0
    if self.startup_profile == FADE_20MS_PROFILE and self.entry_mode in ("nominal", "walking"):
      return 0.02
    raise ValueError("unknown startup profile or 20ms profile outside full mount entry")
