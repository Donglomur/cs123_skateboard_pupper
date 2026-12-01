"""Portable command settings; importing this module does not load a runtime."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DEFAULT_STARTUP_PROFILE = "standard_2s_v1"
FADE_20MS_PROFILE = "board_mount_fade_20ms_sim_v1"
PREPARED_WALKING_PROFILE = "walking_prepared_measured_q_20ms_sim_v1"
PREPARED_MOUNT_POLICY_SHA256 = (
  "9dd6d0ec1439ad7b8935a11b366545de04769c8ac8d46f6d170015734c9d52cc"
)
STARTUP_PROFILES = (
  DEFAULT_STARTUP_PROFILE,
  FADE_20MS_PROFILE,
  PREPARED_WALKING_PROFILE,
)
DEFAULT_RIDER_CONTROL_PROFILE = "nominal_neutral"
YAW_HOLD_PROFILE = "board_relative_yaw_hold_v1"
RIDER_CONTROL_PROFILES = (DEFAULT_RIDER_CONTROL_PROFILE, YAW_HOLD_PROFILE)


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
  rider_control_profile: str = DEFAULT_RIDER_CONTROL_PROFILE
  walk_policy_path: Path | None = None
  walk_library_path: Path | None = None
  walk_manifest_path: Path | None = None

  @property
  def prepared_walking_entry(self) -> bool:
    if self.startup_profile != PREPARED_WALKING_PROFILE:
      return False
    if self.entry_mode != "walking" or self.rider_control_profile != YAW_HOLD_PROFILE:
      raise ValueError(
        "prepared measured-q startup requires full walking entry and board-relative yaw hold"
      )
    return True

  @property
  def mount_fade_s(self) -> float:
    if self.startup_profile == DEFAULT_STARTUP_PROFILE:
      return 2.0
    if self.startup_profile == FADE_20MS_PROFILE and self.entry_mode in (
      "nominal",
      "walking",
    ):
      return 0.02
    if self.prepared_walking_entry:
      return 0.02
    raise ValueError("unknown startup profile or 20ms profile outside full mount entry")

  @property
  def board_relative_yaw_hold(self) -> bool:
    if self.rider_control_profile == DEFAULT_RIDER_CONTROL_PROFILE:
      return False
    if self.rider_control_profile == YAW_HOLD_PROFILE and self.entry_mode in (
      "nominal",
      "walking",
    ):
      return True
    raise ValueError(
      "unknown rider control profile or yaw hold outside full mount entry"
    )


def controller_protocol(config: RunConfig) -> str:
  """Closed protocol names distinguish feedback from the original neutral test."""
  if config.prepared_walking_entry:
    return "board_aware_cpp_walking_prepared_measured_q_board_relative_yaw_hold_v1"
  if config.board_relative_yaw_hold:
    return (
      "board_aware_cpp_walking_board_relative_yaw_hold_v1"
      if config.entry_mode == "walking"
      else "board_aware_cpp_board_relative_yaw_hold_v1"
    )
  if config.entry_mode == "walking-preparation":
    return "board_aware_cpp_walking_preparation_v2"
  if config.entry_mode == "walking":
    return (
      "board_aware_cpp_walking_fade20ms_handoff_v1"
      if config.startup_profile == FADE_20MS_PROFILE
      else "board_aware_cpp_walking_neutral_handoff_v2"
    )
  return (
    "board_aware_cpp_fade20ms_sim_handoff_v1"
    if config.startup_profile == FADE_20MS_PROFILE
    else "board_aware_cpp_live_neutral_handoff_v1"
    if config.button_mode == "live"
    else "board_aware_cpp_nominal_neutral_handoff_v1"
  )
