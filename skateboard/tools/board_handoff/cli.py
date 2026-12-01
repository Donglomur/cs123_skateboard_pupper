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

from .settings import RunConfig

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_SIM_REPO = PACKAGE_DIR.parents[2]
DT = 0.02
TASK = "Mjlab-SkateSplit-MountBoard-Pupper-v3"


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


def load_events(path, *, with_sha=False):
  """A 50 Hz software-button stream, measured from initial HOME settling."""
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
      type(now) in (int, float) and 0 <= now < 28 and math.isfinite(now),
      "button time_s must be finite and in [0,28)",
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
  require(
    square_rises == [50],
    "this protocol requires exactly one Square press at time_s=1.0",
  )
  return (tuple(result), digest) if with_sha else tuple(result)


def parse_config(argv=None):
  parser = argparse.ArgumentParser(
    description=(
      "Validate or run a nominal MuJoCo board-aware mount to real v6/v13 rider. "
      "--check is read-only; choose automated events or live local buttons. "
      "No robot hardware, walking teleoperation or steering is used."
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
    "--mount", type=Path, required=True, help="contract-4 floor_free mount JSON"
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
    default=300.0,
    help="per-run wall limit, including compilation/setup (default: 300)",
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
  require(
    args.buttons is not None or args.check,
    "running requires --buttons auto, events or live",
  )
  require(args.seed >= 0, "seed must be nonnegative")
  require(
    math.isfinite(args.max_wall_seconds) and args.max_wall_seconds > 0,
    "max-wall-seconds must be finite and positive",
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
    load_events(event_path, with_sha=True) if event_path is not None else ((), None)
  )
  config = RunConfig(
    sim_repo=resolved(args.sim_repo),
    deploy_repo=resolved(args.deploy_repo),
    mount_path=resolved(args.mount),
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
    max_wall_seconds=args.max_wall_seconds,
    record_replay=args.record_replay,
    live_device=args.device,
    gamepad_id=args.gamepad_id,
  )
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
  paths.update(
    config.deploy_repo / name for name in load_controller_contract()["files"]
  )
  return paths


def preflight(config):
  """Check paths, immutable controller interface and policy pair without writes."""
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
  mount, mount_hash = finite_json_snapshot(config.mount_path)
  rider, rider_hash = finite_json_snapshot(config.rider_path)
  require(
    isinstance(mount, dict) and isinstance(rider, dict), "policies must be JSON objects"
  )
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
  paths = source_paths(config) | {config.mount_path, config.rider_path}
  if config.events_path is not None:
    paths.add(config.events_path)
  require(
    not any(
      config.output_dir == path or config.output_dir in path.parents for path in paths
    ),
    "--output must not contain an input or source file",
  )
  tracked = {path: sha(path) for path in sorted(paths)}
  snapshots = {config.mount_path: mount_hash, config.rider_path: rider_hash}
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
    "protocol": (
      "board_aware_cpp_live_neutral_handoff_v1"
      if config.button_mode == "live"
      else "board_aware_cpp_nominal_neutral_handoff_v1"
    ),
    "task": TASK,
    "seed": config.seed,
    "nominal": True,
    "sim_repo": str(config.sim_repo),
    "deploy_repo": str(config.deploy_repo),
    "mount": {"path": str(config.mount_path), "sha256": mount_hash},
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
  return {
    "mount": mount,
    "rider": rider,
    "rider_label": labels[0],
    "tracked": tracked,
    "manifest": manifest,
    "bridge_probe": probe,
  }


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
            "mount_sha256": data["manifest"]["mount"]["sha256"],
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
            "INTERACTIVE_CRITERIA_MET" if status == 0 else "INTERACTIVE_NOT_MET"
          )
          if config.button_mode == "live"
          else ("PASS" if status == 0 else "FAIL"),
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
