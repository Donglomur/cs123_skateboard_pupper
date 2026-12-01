"""Read-only preflight and portable entrypoint for simulator button handoff."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import types
from pathlib import Path
from typing import Any

from .settings import (
  DEFAULT_RIDER_CONTROL_PROFILE,
  DEFAULT_STARTUP_PROFILE,
  PREPARED_MOUNT_POLICY_SHA256,
  PREPARED_WALKING_PROFILE,
  RIDER_CONTROL_PROFILES,
  STARTUP_PROFILES,
  RunConfig,
  controller_protocol,
)

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_SIM_REPO = PACKAGE_DIR.parents[2]
DT = 0.02
TASK = "Mjlab-SkateSplit-MountBoard-Pupper-v3"
ENTRY_MODES = ("nominal", "walking", "walking-preparation")
# The first WALKING target is committed at tick 200; Mount eligibility checks
# that committed phase before preparing the next control, at tick 201.
WALK_MOUNT_FIRST_TICK = 201
# Source/profile and local build admission replace a single machine's dylib hash.
# The explicit setup command is separate; preflight never compiles or loads it.
WALK_POLICY_SHA256 = "647f45d4020a4890014063ca71515231a7bd2477d9aff927571b521fc39a5833"
JOINT_NAMES = [
  f"leg_{position}_{side}_{joint}"
  for position in ("front", "back")
  for side in ("r", "l")
  for joint in (1, 2, 3)
]


def require(condition, message):
  if not condition:
    raise ValueError(message)


def sha(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolved(value):
  return Path(value).expanduser().resolve()


def default_cache_dir():
  base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")).expanduser()
  return (base / "pupper-board-handoff").resolve()


def load_controller_contract():
  return json.loads((PACKAGE_DIR / "controller_contract.json").read_text())


def finite_json_snapshot(path):
  """Parse and identify exactly one UTF-8 byte snapshot, never two file reads."""
  payload = Path(path).read_bytes()

  def reject_constant(value):
    raise ValueError(f"nonfinite JSON constant: {value}")

  value = json.loads(payload.decode("utf-8"), parse_constant=reject_constant)

  def check(item):
    if type(item) in (int, float):
      try:
        valid = math.isfinite(float(item))
      except (OverflowError, ValueError):
        valid = False
      require(valid, "JSON numbers must be finite")
    elif isinstance(item, list):
      for child in item:
        check(child)
    elif isinstance(item, dict):
      for child in item.values():
        check(child)

  check(value)
  return value, hashlib.sha256(payload).hexdigest()


def load_events(path, *, with_sha=False, entry_mode="nominal", max_control_steps=1400):
  """A 50 Hz button stream on the global, uninterrupted plant clock."""
  require(entry_mode in ENTRY_MODES, "unknown entry mode")
  request_tick = 50 if entry_mode == "nominal" else 450
  horizon = 28.0 if entry_mode == "nominal" else max_control_steps * DT
  value, digest = finite_json_snapshot(path)
  require(
    isinstance(value, dict)
    and type(value.get("version")) is int
    and value["version"] == 1
    and set(value) == {"version", "events"},
    "button file needs exactly version:1 and events",
  )
  events = value["events"]
  require(
    isinstance(events, list) and bool(events), "button events must be a nonempty list"
  )
  result, previous_tick, seen, levels, square_rises = [], -1, set(), {}, []
  for event in events:
    require(
      isinstance(event, dict) and set(event) == {"time_s", "button", "pressed"},
      "each button event needs time_s, button and pressed",
    )
    now, button, pressed = event["time_s"], event["button"], event["pressed"]
    require(
      type(now) in (int, float) and 0 <= now < horizon and math.isfinite(now),
      f"button time_s must be finite and in [0,{horizon:g})",
    )
    tick = round(now / DT)
    require(
      abs(now - tick * DT) <= 1e-9, "button events must lie on the 20 ms control grid"
    )
    require(
      button in ("square", "l1", "estop") and type(pressed) is bool,
      "button must be square, l1 or estop; pressed must be boolean",
    )
    require(
      tick >= previous_tick and (tick, button) not in seen,
      "button events must be chronological with no duplicate button at one tick",
    )
    require(
      levels.get(button, False) != pressed, "button events must change the button level"
    )
    previous_tick = tick
    seen.add((tick, button))
    levels[button] = pressed
    if button == "square" and pressed:
      square_rises.append(tick)
    result.append({"tick": tick, "button": button, "pressed": pressed})
  if entry_mode == "walking":
    require(
      len(square_rises) == 1 and square_rises[0] >= WALK_MOUNT_FIRST_TICK,
      "walking events require exactly one Mount press at tick 201 (4.02 s) or later, after the first WALKING target commits",
    )
  else:
    require(
      square_rises == [request_tick],
      f"this protocol requires exactly one Square press at time_s={request_tick * DT:.1f}",
    )
  return (tuple(result), digest) if with_sha else tuple(result)


def parse_config(argv=None):
  parser = argparse.ArgumentParser(
    description=(
      "Validate or run a nominal MuJoCo board-aware mount to real v6/v13 rider. "
      "--check is read-only; choose automated events or live local buttons. "
      "Walking entry is opt-in and developmental; no robot hardware is used."
    )
  )
  parser.add_argument(
    "--sim-repo",
    type=Path,
    default=DEFAULT_SIM_REPO,
    help="simulator repository (default: repository containing this command)",
  )
  parser.add_argument(
    "--deploy-repo",
    type=Path,
    required=True,
    help="companion checkout containing the board-aware controller patch",
  )
  parser.add_argument(
    "--mount",
    type=Path,
    help="contract-4 floor_free mount JSON; omitted only for walking-preparation",
  )
  parser.add_argument(
    "--entry-mode",
    choices=ENTRY_MODES,
    default="nominal",
    help="nominal: existing HOME entry; walking: native walker then mount; walking-preparation: alignment and C++ HOLD of acknowledged HOME, checked before inference",
  )
  parser.add_argument(
    "--walk-policy",
    type=Path,
    help="pinned legacy walking JSON for a walking entry mode",
  )
  parser.add_argument(
    "--startup-profile",
    choices=STARTUP_PROFILES,
    default=DEFAULT_STARTUP_PROFILE,
    help="explicit simulator startup profile; prepared walking adds 75 HOME settling controls before measured-q HOLD and a calibrated placement check",
  )
  parser.add_argument(
    "--rider-control-profile",
    choices=RIDER_CONTROL_PROFILES,
    default=DEFAULT_RIDER_CONTROL_PROFILE,
    help="explicit rider feedback profile; board-relative yaw hold is distinct from the original zero-command test",
  )
  parser.add_argument(
    "--walk-library", type=Path, help="existing reviewed native walking shared library"
  )
  parser.add_argument(
    "--walk-manifest",
    type=Path,
    help="existing successful native walking admission receipt",
  )
  parser.add_argument(
    "--walk-backend",
    type=Path,
    help="admitted backend receipt from explicit setup; replaces --walk-library/--walk-manifest",
  )
  parser.add_argument(
    "--rider", type=Path, required=True, help="actual capped v6 or v13 JSON"
  )
  parser.add_argument(
    "--output", type=Path, required=True, help="new per-run output directory"
  )
  parser.add_argument(
    "--cache-dir",
    type=Path,
    default=None,
    help="external compiled bridge cache (default: XDG_CACHE_HOME/pupper-board-handoff)",
  )
  parser.add_argument("--compiler", default="c++", help="C++17 compiler executable")
  parser.add_argument(
    "--seed", type=int, default=10, help="nominal simulation seed (default: 10)"
  )
  parser.add_argument(
    "--buttons",
    choices=("auto", "events", "live"),
    default=None,
    help="auto: simulated operator; events: button JSON; live: local keyboard/gamepad",
  )
  parser.add_argument(
    "--device", choices=("keyboard", "gamepad"), help="required for --buttons live"
  )
  parser.add_argument(
    "--gamepad-id", type=int, help="explicit GLFW device index 0..15 for live gamepad"
  )
  parser.add_argument(
    "--events",
    type=Path,
    help="version-1 button events JSON; requires --buttons events",
  )
  parser.add_argument(
    "--max-wall-seconds",
    type=float,
    default=None,
    help="per-run wall limit, including compilation/setup (default: 300; preparation: 180)",
  )
  parser.add_argument(
    "--max-control-steps",
    type=int,
    default=None,
    help="explicit control-step cap (default: 1400; preparation: 650; prepared walking: 1975)",
  )
  parser.add_argument(
    "--max-physics-steps",
    type=int,
    default=None,
    help="explicit physics-step cap (default: 7000; preparation: 3250; prepared walking: 9875)",
  )
  parser.add_argument(
    "--record-replay",
    action="store_true",
    help="record complete poses and private model for later offline video",
  )
  parser.add_argument(
    "--check",
    action="store_true",
    help="validate without compiling, writing or constructing a simulator",
  )
  args = parser.parse_args(argv)
  preparation = args.entry_mode == "walking-preparation"
  walking = args.entry_mode != "nominal"
  require(
    (args.mount is None) == preparation,
    "--mount is required except in walking-preparation, which accepts no mount policy",
  )
  if args.walk_backend is not None:
    require(
      walking
      and args.walk_policy is not None
      and args.walk_library is None
      and args.walk_manifest is None,
      "--walk-backend requires walking mode and --walk-policy; do not combine legacy artifact flags",
    )
    from skateboard.tools.legacy_walk.native_package import verify_admitted_backend

    verified = verify_admitted_backend(
      resolved(args.walk_backend), resolved(args.walk_policy)
    )
    args.walk_manifest = verified.manifest_path
    args.walk_library = verified.library_path
  walking_paths = (args.walk_policy, args.walk_library, args.walk_manifest)
  require(
    all(path is not None for path in walking_paths)
    if walking
    else all(path is None for path in walking_paths),
    "walking requires --walk-policy and --walk-backend (or explicit library/admission paths); nominal accepts none",
  )
  wall_limit = (
    args.max_wall_seconds
    if args.max_wall_seconds is not None
    else (180.0 if preparation else 300.0)
  )
  control_limit = (
    args.max_control_steps
    if args.max_control_steps is not None
    else (
      650
      if preparation
      else 1975
      if args.startup_profile == PREPARED_WALKING_PROFILE
      else 1400
    )
  )
  physics_limit = (
    args.max_physics_steps
    if args.max_physics_steps is not None
    else (
      3250
      if preparation
      else 9875
      if args.startup_profile == PREPARED_WALKING_PROFILE
      else 7000
    )
  )
  require(
    args.buttons is not None or args.check,
    "running requires --buttons auto, events or live",
  )
  require(args.seed >= 0, "seed must be nonnegative")
  require(
    math.isfinite(wall_limit) and wall_limit > 0,
    "max-wall-seconds must be finite and positive",
  )
  require(control_limit > 0 and physics_limit > 0, "step limits must be positive")
  if preparation:
    require(
      control_limit <= 650 and physics_limit <= 3250 and wall_limit <= 180,
      "walking-preparation is capped at 650 controls, 3250 physics steps and 180 s",
    )
  require(bool(args.compiler.strip()), "compiler must be a nonempty executable name")
  require(
    (args.buttons == "events") == (args.events is not None),
    "--buttons events and --events must be supplied together",
  )
  require(
    (args.buttons == "live") == (args.device is not None),
    "--buttons live requires --device; other modes do not accept --device",
  )
  require(
    (args.device == "gamepad") == (args.gamepad_id is not None),
    "--device gamepad requires --gamepad-id; other devices do not accept it",
  )
  require(
    args.gamepad_id is None or 0 <= args.gamepad_id <= 15,
    "--gamepad-id must be in 0..15",
  )
  event_path = resolved(args.events) if args.events is not None else None
  events, events_hash = (
    load_events(
      event_path,
      with_sha=True,
      entry_mode=args.entry_mode,
      max_control_steps=control_limit,
    )
    if event_path is not None
    else ((), None)
  )
  config = RunConfig(
    sim_repo=resolved(args.sim_repo),
    deploy_repo=resolved(args.deploy_repo),
    mount_path=resolved(args.mount) if args.mount is not None else None,
    rider_path=resolved(args.rider),
    output_dir=resolved(args.output),
    cache_dir=resolved(args.cache_dir)
    if args.cache_dir is not None
    else default_cache_dir(),
    compiler=args.compiler,
    seed=args.seed,
    button_mode=args.buttons or "auto",
    events=events,
    events_path=event_path,
    events_sha256=events_hash,
    max_wall_seconds=wall_limit,
    max_control_steps=control_limit,
    max_physics_steps=physics_limit,
    record_replay=args.record_replay,
    live_device=args.device,
    gamepad_id=args.gamepad_id,
    entry_mode=args.entry_mode,
    startup_profile=args.startup_profile,
    rider_control_profile=args.rider_control_profile,
    walk_policy_path=resolved(args.walk_policy) if walking else None,
    walk_library_path=resolved(args.walk_library) if walking else None,
    walk_manifest_path=resolved(args.walk_manifest) if walking else None,
  )
  _ = (
    config.mount_fade_s
  )  # Validate closed profile, including direct mode compatibility.
  _ = config.board_relative_yaw_hold
  return config, args.check


def load_validator(deploy_repo):
  """Load the already hash-verified stdlib validator without writing pycache."""
  path = deploy_repo / "mount_policy_validation.py"
  payload = path.read_bytes()
  require(
    hashlib.sha256(payload).hexdigest()
    == load_controller_contract()["files"]["mount_policy_validation.py"],
    "companion validator changed before it could be loaded",
  )
  module = types.ModuleType("_portable_board_handoff_validator")
  module.__file__ = str(path)
  exec(compile(payload, str(path), "exec"), module.__dict__)
  return module


def source_paths(config):
  paths = {
    p.resolve()
    for p in (config.sim_repo / "src").rglob("*")
    if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
  }
  paths.update(
    p.resolve()
    for p in PACKAGE_DIR.rglob("*")
    if p.is_file()
    and "__pycache__" not in p.parts
    and p.suffix in (".py", ".cpp", ".json")
  )
  paths.update(
    (config.sim_repo / name).resolve()
    for name in ("skateboard/tools/mount_audit.py", "pyproject.toml", "uv.lock")
  )
  paths.add(PACKAGE_DIR.parent / "button_mount.py")
  if config.entry_mode != "nominal":
    for name in ("legacy_walk", "teleop_mount"):
      directory = PACKAGE_DIR.parent / name
      require(directory.is_dir(), f"walking source package is missing: {name}")
      paths.update(
        path.resolve()
        for path in directory.rglob("*")
        if path.is_file()
        and "__pycache__" not in path.parts
        and path.suffix in (".py", ".cpp", ".h", ".json")
      )
  paths.update(
    config.deploy_repo / name for name in load_controller_contract()["files"]
  )
  return paths


def walking_preflight(config):
  """Check relocated source/build/golden admission without loading its library."""
  from skateboard.tools.legacy_walk.native_package import verify_admitted_backend

  artifacts = (
    config.walk_policy_path,
    config.walk_library_path,
    config.walk_manifest_path,
  )
  require(
    None not in artifacts and len(set(artifacts)) == 3,
    "walking policy, library and receipt must be three distinct artifact paths",
  )
  verified = verify_admitted_backend(config.walk_manifest_path, config.walk_policy_path)
  require(
    verified.library_path == config.walk_library_path,
    "walking library differs from its admitted backend receipt",
  )
  return {
    "policy_path": str(config.walk_policy_path),
    "policy_sha256": WALK_POLICY_SHA256,
    "library_path": str(verified.library_path),
    "library_sha256": verified.library_sha256,
    "binding_manifest_path": str(verified.manifest_path),
    "binding_manifest_sha256": verified.manifest_sha256,
    "source_manifest_sha256": verified.source_manifest_sha256,
    "backend": "source-pinned admitted native Eigen float32; no fallback or runtime build",
    "control_hz": 50,
    "history": {"frames": 20, "frame_size": 36, "order": "newest_first"},
    "scope": "Exact 18-vector native reference admission; no directional, mount or hardware qualification",
  }, dict(verified.tracked)


def preflight(config):
  """Check paths, immutable controller interface and policy pair without writes."""
  fade_s = config.mount_fade_s
  yaw_hold = config.board_relative_yaw_hold
  prepared_walking = config.prepared_walking_entry
  require(config.entry_mode in ENTRY_MODES, "unknown entry mode")
  preparation = config.entry_mode == "walking-preparation"
  require(
    (config.mount_path is None) == preparation,
    "only walking-preparation omits the mount policy",
  )
  require(
    platform.system() in ("Darwin", "Linux"), "host bridge supports macOS and Linux"
  )
  required = [
    config.sim_repo / "src/mjlab/tasks/pupper_skate/mdp/mount_board_aware.py",
    config.sim_repo / "skateboard/tools/mount_audit.py",
    config.sim_repo / "pyproject.toml",
    config.sim_repo / "uv.lock",
  ]
  require(
    all(path.is_file() for path in required),
    "--sim-repo lacks the board-aware simulator/task source",
  )
  require(
    not config.output_dir.exists(),
    "--output must be a new directory; existing runs are never overwritten",
  )
  require(
    config.output_dir != config.cache_dir
    and config.output_dir not in config.cache_dir.parents
    and config.cache_dir not in config.output_dir.parents,
    "--output and --cache-dir must not overlap",
  )
  for root in (config.sim_repo, config.deploy_repo, PACKAGE_DIR.parents[2]):
    require(
      config.cache_dir != root and root not in config.cache_dir.parents,
      "--cache-dir must be outside simulator, deploy and package source trees",
    )
  for source_dir in (
    config.sim_repo / "src",
    config.sim_repo / "skateboard/tools",
    config.deploy_repo,
    PACKAGE_DIR,
  ):
    require(
      config.output_dir != source_dir and source_dir not in config.output_dir.parents,
      "--output cannot be inside controller or simulator source directories",
    )
  contract = load_controller_contract()
  for relative, expected in contract["files"].items():
    path = config.deploy_repo / relative
    require(
      path.is_file() and sha(path) == expected,
      f"companion source mismatch: {relative}; apply the matching board-aware controller patch",
    )
  validator = load_validator(config.deploy_repo)
  mount, mount_hash = (
    (None, None) if preparation else finite_json_snapshot(config.mount_path)
  )
  if prepared_walking:
    require(
      mount_hash == PREPARED_MOUNT_POLICY_SHA256,
      "prepared measured-q startup requires its calibrated, unchanged mount policy",
    )
  rider, rider_hash = finite_json_snapshot(config.rider_path)
  require(
    (preparation or isinstance(mount, dict)) and isinstance(rider, dict),
    "policies must be JSON objects",
  )
  if not preparation:
    require(
      mount.get("contract_version") == 4,
      "--mount must be a board-aware contract-4 export",
    )
    validator.validate_mount_pair(
      mount, rider, mount.get("board_aware_mount", {}).get("joint_names")
    )
  labels = [
    name
    for name, expected in contract["rider_sha256"].items()
    if rider_hash == expected
  ]
  require(
    len(labels) == 1, "--rider must be the shipped capped v6 or v13 policy, unchanged"
  )
  if preparation:
    # The companion validator is byte-pinned above. Its rider-only contract is
    # reused directly; inventing a mount policy to validate a pair is forbidden.
    validator._policy_contract(rider, JOINT_NAMES, "rider", mounting=False)
  walking, walking_snapshots = (
    walking_preflight(config) if config.entry_mode != "nominal" else (None, {})
  )
  paths = source_paths(config) | {config.rider_path} | set(walking_snapshots)
  if config.mount_path is not None:
    paths.add(config.mount_path)
  if config.events_path is not None:
    paths.add(config.events_path)
  require(
    not any(
      config.output_dir == path or config.output_dir in path.parents for path in paths
    ),
    "--output must not contain an input or source file",
  )
  tracked = {path: sha(path) for path in sorted(paths)}
  snapshots = {config.rider_path: rider_hash, **walking_snapshots}
  if config.mount_path is not None:
    snapshots[config.mount_path] = mount_hash
  snapshots.update(
    {
      config.deploy_repo / name: expected
      for name, expected in contract["files"].items()
    }
  )
  if config.events_path is not None:
    require(config.events_sha256 is not None, "button file snapshot digest is missing")
    snapshots[config.events_path] = config.events_sha256
  for path, expected in snapshots.items():
    require(tracked[path] == expected, f"input changed during preflight: {path}")
    tracked[path] = expected
  # bridge.py defers NumPy and compiler loading; this operation is stdlib-only.
  from .bridge import Bridge

  probe = Bridge(config.deploy_repo, config.cache_dir, compiler=config.compiler).probe()
  require(
    probe.get("compiler_available", False),
    "C++17 compiler was not found; install one before running",
  )
  manifest: dict[str, Any] = {
    "format_version": 1,
    "protocol": controller_protocol(config),
    "task": TASK,
    "seed": config.seed,
    "nominal": True,
    "startup_profile": config.startup_profile,
    "rider_control_profile": config.rider_control_profile,
    "board_relative_yaw_hold": yaw_hold,
    "mount_fade_s": fade_s,
    "sim_repo": str(config.sim_repo),
    "deploy_repo": str(config.deploy_repo),
    "mount": None
    if preparation
    else {"path": str(config.mount_path), "sha256": mount_hash},
    "rider": {"label": labels[0], "path": str(config.rider_path), "sha256": rider_hash},
    "buttons": {
      "mode": config.button_mode,
      "clock": "50Hz ticks from beginning of HOME settle",
      "events": list(config.events),
      "source_path": None if config.events_path is None else str(config.events_path),
      "source_sha256": config.events_sha256,
    },
    "budget": {
      "max_control_steps": config.max_control_steps,
      "max_physics_steps": config.max_physics_steps,
      "max_wall_seconds": config.max_wall_seconds,
    },
    "replay_capture": {
      "enabled": config.record_replay,
      "schema_version": 1,
      "purpose": "offline recorded-pose replay; no dynamics continuation",
    },
    "source_hashes": {str(path): digest for path, digest in tracked.items()},
    "bridge_probe": probe,
    "scope": "Nominal simulator diagnostic; interface validation is not physical success or hardware qualification",
  }
  if prepared_walking:
    from skateboard.tools.teleop_mount.entry import PreparedEntryEnvelope

    calibration = PreparedEntryEnvelope().metadata()
    manifest["prepared_entry_calibration"] = calibration
    manifest["prepared_entry_calibration_sha256"] = hashlib.sha256(
      json.dumps(
        calibration, sort_keys=True, separators=(",", ":"), allow_nan=False
      ).encode("utf-8")
    ).hexdigest()
  if config.button_mode == "live":
    manifest["buttons"].update(
      device=config.live_device,
      gamepad_id=config.gamepad_id,
      pause="physics pauses after 50 HOME steps until a fresh Square/M press",
      freshness="local monotonic poll age; no HID packet timestamp",
    )
    manifest["scope"] = (
      "Interactive nominal simulation; no deterministic qualification, walking "
      "teleoperation, steering or hardware readiness claim"
    )
  if config.entry_mode != "nominal":
    manifest.update(
      protocol=controller_protocol(config),
      entry_mode=config.entry_mode,
      walking=walking,
      entry={
        "plant_reset": "initial reset only; one continuous plant through walking, alignment and C++ control",
        "history": "walking 20x36, mount 4x67 and rider 20x48 remain separate",
        "alignment_controls": 100,
        "cpp_hold_controls": 100,
        "handoff_start_mode": "committed_home_v1",
        "hold_target_source": "immediately preceding acknowledged float32 HOME command; actual measured q validated separately",
        "cpp_clock": "committed C++ controls times 0.02, activated at local zero",
        "post_hold_gate": "unchanged source reset placement envelope, physical dwell and effort limits; checked before mount inference",
        "post_hold_gate_evaluation": (
          "read-only terminal preview; no next prepare, observation or control step"
          if preparation
          else "actual policy-entry boundary immediately before first mount inference"
        ),
        "preparation_scope": "native 0.45 m reach and physical stability; not learned coverage",
        "preparation_observation_horizon_s": (
          15.0 if preparation else max(15.0, config.max_control_steps * DT + DT)
        ),
        "mount_deadline_s": 15.0,
        "mount_deadline_origin": "first mount inference; never extended by preparation",
        "hold_only": preparation,
        "mount_inference_allowed": not preparation,
      },
      development_profile={
        "version": "nominal_walk_mount_development_v1",
        "body_command_caps": {"vx_m_s": 0.10, "vy_m_s": 0.05, "yaw_rad_s": 0.25},
        "stick_deadzone": 0.05,
        "wall_deadman_s": 0.25,
        "release_walk_enable": "zero commands; stabilization continues",
        "mount_request_gate": "after the first WALKING target commits",
        "earliest_mount_tick": WALK_MOUNT_FIRST_TICK,
        "earliest_mount_time_s": round(WALK_MOUNT_FIRST_TICK * DT, 2),
        "directional_tracking_qualified": False,
      },
      scope=(
        "Prepared-HOME walking entry diagnostic: terminal geometry, physical dwell and effort compatibility before inference; no mount or rider inference, learned mounting, directional tracking or hardware qualification"
        if preparation
        else "Developmental walking-to-mount simulator flow; no randomized, directional tracking or hardware qualification"
      ),
    )
    manifest["buttons"]["clock"] = (
      "50Hz global plant ticks from initial walking activation"
    )
    manifest["buttons"]["automatic_mount_tick"] = (
      450 if config.button_mode == "auto" else None
    )
    if prepared_walking:
      manifest["entry"].update(
        home_settle_controls=75,
        home_settle_gains={"kp": 7.5, "kd": 0.25},
        handoff_start_mode="measured_q",
        hold_target_source="actual measured q after 75 acknowledged exact-HOME settling controls; held for 100 C++ controls",
        post_hold_gate="fixed prepared-nominal placement reference, unchanged 0.01 m XY/0.05 rad yaw half-widths, physical dwell and effort limits; checked before mount inference",
        automatic_prefix_controls=725 if config.button_mode == "auto" else None,
        automatic_capture_control=625 if config.button_mode == "auto" else None,
      )
    if config.button_mode == "live":
      manifest["buttons"].update(
        pause="none; walking and stabilization continue while waiting for Mount",
        walking_enable="keyboard Space / gamepad RB",
        walking_axes="keyboard W/S forward, A/D left, Q/E yaw; gamepad (-leftY,-leftX,-rightX)",
      )
  if yaw_hold:
    manifest["scope"] += (
      "; explicit board-relative yaw feedback with neutral operator input, "
      "not the original zero-command rider qualification"
    )
    manifest["yaw_hold"] = {
      "enabled": True,
      "execution": "shared C++ controller, RIDING and armed with neutral raw sticks",
      "error": "gravity-horizontal signed board-forward minus body-forward heading",
      "kp": 1.0,
      "filter_tau_s": 0.1,
      "control_period_s": DT,
      "command_clip_rad_s": 0.08,
      "slew_rate_rad_s2": 0.2,
      "required_board_freshness_s": 0.1,
      "activation": "first active acknowledged frame validates source with zero filter and command",
      "state_commit": "filter and output commit only after all-joint target acknowledgement",
      "invalid_source": "latched FAULT; no silent neutral fallback",
      "raw_requested_commands": [0.0, 0.0, 0.0],
      "policy_weights_and_gait_reference_unchanged": True,
    }
  result = {
    "mount": mount,
    "rider": rider,
    "rider_label": labels[0],
    "tracked": tracked,
    "manifest": manifest,
    "bridge_probe": probe,
  }
  if walking is not None:
    result["walking"] = walking
  return result


def main(argv=None):
  try:
    config, check = parse_config(argv)
    data = preflight(config)
    if check:
      print(
        json.dumps(
          {
            "interface_check_passed": True,
            "record_replay": config.record_replay,
            "physics_steps": 0,
            "writes": 0,
            "rider": data["rider_label"],
            "button_mode": config.button_mode,
            "mount_sha256": (
              None
              if data["manifest"]["mount"] is None
              else data["manifest"]["mount"]["sha256"]
            ),
            "controller": load_controller_contract()["controller"],
            "scope": data["manifest"]["scope"],
          },
          indent=2,
        )
      )
      return 0
    from .runtime import execute

    status = execute(config, data)
    print(
      json.dumps(
        {
          "result": (
            "ENTRY_PREPARATION_CRITERIA_MET"
            if status == 0
            else "ENTRY_PREPARATION_NOT_MET"
          )
          if config.entry_mode == "walking-preparation"
          else (
            ("INTERACTIVE_CRITERIA_MET" if status == 0 else "INTERACTIVE_NOT_MET")
            if config.button_mode == "live"
            else ("PASS" if status == 0 else "FAIL")
          ),
          "report": str(config.output_dir / "report.json"),
          "scope": data["manifest"]["scope"],
        },
        indent=2,
      )
    )
    return status
  except (ValueError, OSError, KeyError, TypeError, RuntimeError) as error:
    print(f"button handoff refused: {error}", file=sys.stderr)
    return 2
