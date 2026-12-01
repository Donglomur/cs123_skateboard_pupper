"""Portable one-attempt simulator handoff runtime; stdlib-only on import.

The physical loop is parameterized from corrected run_board_handoff_v2.py,
d917f77cbe10ff6d3151664ac3d0cf9d06fb6ddf2f0857892010bf11f5cddf3b.
The original 49bdea11b9e1da802ef19fb00cf3a40ceb48ff51c71cb311b2aa077acf0cc63b
diagnostic remains frozen; v2 reads the native failure buffer before the first step.
Physical predicates, gain/timing values, C++ ownership and target acknowledgments
remain unchanged. CLI preflight supplies immutable input/source fingerprints;
this module never selects policies or constructs an environment during checks.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import signal
import sys
import time
import traceback
from contextlib import ExitStack
from pathlib import Path
from typing import Any, cast

PROTOCOL = "board_aware_cpp_nominal_neutral_handoff_v1"
TASK = "Mjlab-SkateSplit-MountBoard-Pupper-v3"
DT, PHYSICS_DT = 0.02, 0.004
HOME_SETTLE_S, HOLD_S, FADE_S = 1.0, 2.0, 2.0
DEADLINE_S, GOAL_DWELL_S, RETENTION_S, NEUTRAL_S = 15.0, 1.5, 10.0, 0.3


def sha(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
  if not condition:
    raise ValueError(message)


def rider_observation_horizon(riding_at):
  """One plant step past either endpoint; never extend the C++ deadline."""
  return max(DEADLINE_S, riding_at + RETENTION_S) + DT


def finish_walking_preparation(walking, budget, frame, operator, *, wall_now, report):
  """Report the final measured entry verdict without a 651st command or inference."""
  from dataclasses import asdict

  verdict = walking.preview_policy_entry(
    budget.control_steps, frame, operator, wall_now=wall_now
  )
  snapshot = walking.snapshot()
  report["entry_gate_result"] = {
    **asdict(verdict),
    "control_steps": budget.control_steps,
    "physics_steps": budget.physics_steps,
    "coordinator": snapshot,
    "physical": walking.physical_state(),
    "scope": "read-only preparation verdict before the real first-inference gate",
  }
  report["entry_preparation_criteria_met"] = bool(
    verdict.allowed
    and budget.control_steps == 650
    and budget.physics_steps == 3250
    and snapshot["mount_requests"] == 1
    and snapshot["cpp_committed_controls"] == 100
    and walking.native_stats()["calls_completed"] == 350
    and walking.last_handoff_input is None
    and report["preparation_final_75_standing"]
    and report["preparation_saturation_pass"]
  )
  report["status"] = "completed"


class Budget:
  """Count attempted native steps; reject before each physics call."""

  def __init__(self, limits, interrupt_file=None, clock=time.monotonic):
    self.limits, self.interrupt_file, self.clock = limits, interrupt_file, clock
    self.started = clock()
    self.control_steps = self.physics_steps = 0
    self.interrupted = None
    self.health_check = None

  def check(self):
    if self.interrupted or (self.interrupt_file and self.interrupt_file.exists()):
      raise InterruptedError(self.interrupted or "interrupt sentinel exists")
    if self.clock() - self.started >= self.limits["max_wall_seconds"]:
      raise TimeoutError("configured wall budget exhausted")
    if self.health_check is not None:
      self.health_check()
      # Live polling/logging can itself spend wall time or receive a stop. Do
      # not issue another physical step merely because it was fresh on entry.
      if self.interrupted or (self.interrupt_file and self.interrupt_file.exists()):
        raise InterruptedError(self.interrupted or "interrupt sentinel exists")
      if self.clock() - self.started >= self.limits["max_wall_seconds"]:
        raise TimeoutError("configured wall budget exhausted")

  def control(self):
    self.check()
    if self.control_steps >= self.limits["max_control_steps"]:
      raise RuntimeError("configured control-step budget exhausted")
    self.control_steps += 1

  def physics(self):
    self.check()
    if self.physics_steps >= self.limits["max_physics_steps"]:
      raise RuntimeError("configured physics-step budget exhausted")
    self.physics_steps += 1

  def remaining(self):
    """Wall allowance for blocking setup operations, including builds."""
    self.check()
    return max(0.0, self.limits["max_wall_seconds"] - (self.clock() - self.started))


def json_safe(value):
  if isinstance(value, dict):
    return {str(k): json_safe(v) for k, v in value.items()}
  if isinstance(value, (tuple, list)):
    return [json_safe(v) for v in value]
  if isinstance(value, Path):
    return str(value)
  if hasattr(value, "tolist"):
    return json_safe(value.tolist())
  if isinstance(value, float) and not math.isfinite(value):
    return None
  return value


def write_json(path, value):
  Path(path).write_text(json.dumps(json_safe(value), indent=2, allow_nan=False) + "\n")


def walking_startup_options(config):
  """Select only the closed prepared profile; old walking keeps its command anchor."""
  if config.prepared_walking_entry:
    from skateboard.tools.teleop_mount.entry import PreparedEntryEnvelope

    return {
      "handoff_start_mode": "measured_q",
      "home_settle_controls": 75,
      "policy_entry_envelope": PreparedEntryEnvelope(),
    }
  return {"handoff_start_mode": "committed_home_v1"}


def preparation_effort_pass(counts, *, home_settle_controls=0):
  required = {"home_alignment": 100, "measured_hold": 100}
  if home_settle_controls:
    required["home_settle"] = home_settle_controls
  total = sum(value["samples"] for value in counts.values())
  return bool(
    total
    and sum(value["saturated_samples"] for value in counts.values()) / total <= 0.05
    and all(
      counts.get(name, {}).get("samples") == count
      and counts[name]["saturated_samples"] / count <= 0.05
      for name, count in required.items()
    )
  )


class ButtonEvents:
  """Replay already-normalized software button levels on absolute ticks.

  A held L1 remains held; it never becomes a second rising edge. Applying
  events cannot change controller state. Only the C++ controller can accept
  an L1 edge, and physical acceptance is evaluated independently.
  """

  def __init__(self, events):
    self.events = tuple(dict(event) for event in events)
    self.index, self.last_tick = 0, -1
    self.levels = {"square": False, "l1": False, "estop": False}
    previous, seen = -1, set()
    for event in self.events:
      tick, button, pressed = (event.get(k) for k in ("tick", "button", "pressed"))
      require(
        type(tick) is int and tick >= 0 and tick >= previous,
        "button events must use ordered nonnegative integer ticks",
      )
      require(
        button in self.levels and type(pressed) is bool,
        "button event requires square/l1/estop and boolean pressed",
      )
      require((tick, button) not in seen, "duplicate button event on one tick")
      seen.add((tick, button))
      previous = cast(int, tick)  # require() above checks the decoded JSON type.

  def advance(self, tick):
    require(
      type(tick) is int and tick >= self.last_tick, "button clock moved backwards"
    )
    changes, rises = [], []
    while self.index < len(self.events) and self.events[self.index]["tick"] <= tick:
      event = self.events[self.index]
      previous = self.levels[event["button"]]
      self.levels[event["button"]] = event["pressed"]
      changes.append(dict(event))
      if event["pressed"] and not previous:
        rises.append(event["button"])
      self.index += 1
    self.last_tick = tick
    return {**self.levels, "tick": tick, "changes": changes, "rises": rises}


def _build_bridge(config, report, budget):
  # Import/build is deferred until the exclusive attempt and manifest exist.
  if getattr(config, "entry_mode", "nominal") == "nominal":
    from .bridge import Bridge
  else:
    # The frozen coordinator ports use the canonical package namespace. Keep
    # their ctypes input structures and the bridge's argtypes in that namespace.
    launcher_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(launcher_root))
    from skateboard.tools.board_handoff.bridge import Bridge

    require(
      Path(sys.modules[Bridge.__module__].__file__).resolve()
      == launcher_root / "skateboard/tools/board_handoff/bridge.py",
      "walking bridge was imported from another source tree",
    )

  bridge = Bridge(config.deploy_repo, config.cache_dir, compiler=config.compiler)

  # The compiler runs in its own process group. Raising here lets Bridge's
  # BaseException cleanup terminate that group immediately, instead of
  # waiting for compilation to finish before the next physics budget check.
  def interrupt_build(signum, _frame):
    budget.interrupted = f"signal {signum} during bridge build"
    raise InterruptedError(budget.interrupted)

  handlers = {}
  try:
    for sig in (signal.SIGINT, signal.SIGTERM):
      handlers[sig] = signal.signal(sig, interrupt_build)
    bridge.build(timeout_s=budget.remaining())
  finally:
    for sig, handler in handlers.items():
      signal.signal(sig, handler)
  probe = bridge.probe()
  require(
    probe["cache_valid"] and probe.get("library_sha256"),
    "compiled bridge cache is not valid",
  )
  report["bridge_build"] = probe
  for name in ("library_path", "manifest_path"):
    path = Path(probe[name])
    actual = sha(path)
    require(
      path not in report["source_hashes"] or report["source_hashes"][path] == actual,
      "bridge cache artifact collides with a different tracked input or manifest",
    )
    report["source_hashes"][path] = actual
  require(
    report["source_hashes"][Path(probe["library_path"])] == probe["library_sha256"],
    "compiled bridge changed while recording its identity",
  )
  return bridge


def _start_replay(config, loaded, report, raw, budget):
  """Opt-in copies only; the default path does not import recording code."""
  if not config.record_replay:
    return None
  from .replay_capture import ReplayCapture

  manifest = loaded["manifest"]
  recorder = ReplayCapture(
    raw,
    Path(config.output_dir) / "replay",
    control_dt_s=DT,
    max_control_steps=config.max_control_steps,
    provenance={
      "protocol": manifest.get("protocol", PROTOCOL),
      "task": TASK,
      "seed": config.seed,
      "nominal": True,
      "mount": manifest["mount"],
      "rider": manifest["rider"],
      "mount_training_state": (loaded["mount"] or {}).get(
        "board_aware_training_state", {}
      ),
      "mount_skill": (loaded["mount"] or {}).get("mount_skill", {}),
      "runtime": report["runtime"],
    },
  )
  recorder.capture(budget.control_steps, budget.physics_steps)
  return recorder


def _finish_replay(recorder, config, report):
  """Bind the saved bundle without masking an existing trial failure."""
  if recorder is None:
    return True
  try:
    report["replay"] = recorder.finish(
      Path(config.output_dir) / "trace.jsonl",
      Path(config.output_dir) / "manifest.json",
    )
  except Exception as error:
    report["replay"] = {
      "enabled": True,
      "capture_complete": False,
      "error": repr(error),
    }
  complete = report["replay"].get("capture_complete") is True
  if not complete and report.get("status") == "completed":
    report["status"] = "failed"
    report["error"] = "Replay recording is incomplete; inspect report.replay"
  return complete


def _start_live(config, raw, budget, report, mount):
  if config.button_mode != "live":
    return None
  from .live_session import LiveSession

  return LiveSession(raw, config, budget, report, mount)


def _live_guard(original, live):
  return original if live is None else live.guard(original)


def _fault_live_actor(live, actor):
  if live is not None and live.stop_reason:
    actor.fail(live.stop_reason)


def execute(config, preflight_data):
  """Reserve a new output directory, then execute exactly one bounded trial.

  The CLI owns read-only preflight. Its JSON policies and source fingerprints
  are rechecked after reservation and after the run. Setup/build failures
  consume this attempt; neither this function nor the CLI retries it.
  """
  entry_mode = getattr(config, "entry_mode", "nominal")
  output = Path(config.output_dir)
  output.mkdir(parents=True, exist_ok=False)
  manifest = cast(dict[str, Any], json_safe(preflight_data["manifest"]))
  manifest_text = json.dumps(manifest, indent=2, allow_nan=False) + "\n"
  manifest_sha = hashlib.sha256(manifest_text.encode()).hexdigest()
  with (output / "attempt.json").open("x") as stream:
    json.dump(
      {
        "protocol": manifest.get("protocol", PROTOCOL),
        "attempt_consumed": True,
        "no_automatic_retry": True,
        "manifest_sha256": manifest_sha,
      },
      stream,
    )
    stream.write("\n")
  with (output / "manifest.json").open("x") as stream:
    stream.write(manifest_text)
  limits = {
    "max_trials": 1,
    "max_control_steps": config.max_control_steps,
    "max_physics_steps": config.max_physics_steps,
    "max_wall_seconds": config.max_wall_seconds,
  }
  budget = Budget(limits)
  tracked = {Path(p): h for p, h in preflight_data["tracked"].items()}
  tracked[output / "manifest.json"] = manifest_sha
  report: dict[str, Any] = {
    "protocol": preflight_data["manifest"]["protocol"],
    "status": "setup_failed",
    "passed": False,
    "attempt_consumed": True,
    "manifest_sha256": manifest_sha,
    "trial": {"seed": config.seed, "nominal": True, "task": TASK, "num_envs": 1},
    "button_mode": config.button_mode,
    "startup_profile": config.startup_profile,
    "rider_control_profile": config.rider_control_profile,
    "board_relative_yaw_hold": config.board_relative_yaw_hold,
    "rider_label": preflight_data["rider_label"],
    "scope": "One nominal simulator diagnostic; no randomized, learned-skill, ROS or hardware qualification.",
    "limits": [
      "Ideal fresh simulated timestamps and true simulated guard proprioception; estimator/transport parity is unverified.",
      "Native noisy board actor measurements are captured once; no camera estimator is implemented.",
      "50 Hz policy / 4 ms physics is not ROS timing or hardware startup parity.",
    ],
    "protocol_seconds": {
      "home_settle": HOME_SETTLE_S,
      "measured_hold": HOLD_S,
      "fade": config.mount_fade_s,
      "mount_deadline": DEADLINE_S,
      "physical_dwell": GOAL_DWELL_S,
      "neutral_arm": NEUTRAL_S,
      "rider_retention": RETENTION_S,
    },
    "budget": limits,
    "source_hashes": tracked,
    "source_hashes_unchanged": False,
  }
  if config.board_relative_yaw_hold:
    report["scope"] = preflight_data["manifest"]["scope"]
    report["yaw_hold"] = preflight_data["manifest"]["yaw_hold"]
  if entry_mode != "nominal":
    report["scope"] = preflight_data["manifest"]["scope"]
    report["protocol_seconds"]["home_settle"] = 0.0
    report["protocol_seconds"]["home_alignment"] = 2.0
    report["entry_mode"] = entry_mode
  if config.prepared_walking_entry:
    report["protocol_seconds"]["home_settle"] = 1.5
    for key in ("prepared_entry_calibration", "prepared_entry_calibration_sha256"):
      report[key] = preflight_data["manifest"][key]
  if config.button_mode == "live":
    report.update(
      interactive_criteria_met=False,
      evaluation_mode="interactive_not_deterministic_qualification",
      scope=preflight_data["manifest"]["scope"],
    )
    report["limits"][0] = (
      "Joystick freshness is local monotonic poll age; device transport latency "
      "is unverified. Board and proprioception still come from simulation."
    )
  bridge = None
  handlers = {}
  try:
    for sig in (signal.SIGINT, signal.SIGTERM):
      handlers[sig] = signal.signal(
        sig, lambda signum, _frame: setattr(budget, "interrupted", f"signal {signum}")
      )
    for path, expected in tracked.items():
      require(sha(path) == expected, f"source changed since preflight: {path}")
    budget.check()
    require(config.button_mode in ("auto", "events", "live"), "unknown button mode")
    events = (
      config.events
      if config.button_mode == "events"
      else ()
      if config.button_mode == "live"
      else (
        {
          "tick": (450 if entry_mode != "nominal" else round(HOME_SETTLE_S / DT)),
          "button": "square",
          "pressed": True,
        },
        {
          "tick": (451 if entry_mode != "nominal" else round(HOME_SETTLE_S / DT) + 1),
          "button": "square",
          "pressed": False,
        },
      )
    )
    buttons = ButtonEvents(events)
    bridge = _build_bridge(config, report, budget)
    budget.check()
    for path, expected in tracked.items():
      require(sha(path) == expected, f"source changed during bridge setup: {path}")
    run_trial(config, preflight_data, budget, report, bridge, buttons)
  except BaseException as error:
    report["error"] = repr(error)
    report["traceback"] = traceback.format_exc()
    report["passed"] = False
    if report["status"] != "setup_failed":
      report["status"] = (
        "interrupted"
        if isinstance(error, (KeyboardInterrupt, InterruptedError))
        else "failed"
      )
  finally:
    for sig, handler in handlers.items():
      signal.signal(sig, handler)
    try:
      report["source_hashes_unchanged"] = all(
        sha(path) == expected for path, expected in tracked.items()
      )
    except OSError:
      report["source_hashes_unchanged"] = False
    report["passed"] = bool(report["passed"] and report["source_hashes_unchanged"])
    if config.button_mode == "live":
      report["interactive_criteria_met"] = bool(
        report.get("interactive_criteria_met")
        and report["source_hashes_unchanged"]
        and report["status"] == "completed"
      )
      report["passed"] = False
    report["control_steps_attempted"] = budget.control_steps
    report["physics_steps_attempted"] = budget.physics_steps
    report["wall_seconds"] = budget.clock() - budget.started
    write_json(output / "report.json", report)
  if entry_mode == "walking-preparation":
    report["entry_preparation_criteria_met"] = bool(
      report.get("entry_preparation_criteria_met")
      and report["source_hashes_unchanged"]
      and report["status"] == "completed"
    )
    write_json(output / "report.json", report)
    return 0 if report["entry_preparation_criteria_met"] else 1
  outcome = (
    report["interactive_criteria_met"]
    if config.button_mode == "live"
    else report["passed"]
  )
  return 0 if outcome else 1


def run_trial(config, loaded, budget, report, bridge, buttons):
  """The only function permitted to import and run the simulator."""
  REPO, DEPLOY = Path(config.sim_repo), Path(config.deploy_repo)
  # Refuse cached modules before adding the requested source tree; changing
  # sys.path cannot repair a simulator already imported from another tree.
  for name, module in tuple(sys.modules.items()):
    if name == "mjlab" or name.startswith("mjlab."):
      origin = getattr(module, "__file__", None)
      require(
        origin is not None and Path(origin).resolve().is_relative_to(REPO / "src"),
        f"preloaded {name} comes from another simulator tree",
      )
  os.environ["FORCE_CPU"] = "1"
  sys.path[:0] = [str(REPO / "src"), str(REPO / "skateboard/tools")]
  # Keep NumPy as the first runtime import after selecting CPU and source paths.
  import numpy as np  # noqa: I001
  import torch
  import mjlab
  import mjlab.tasks  # noqa: F401
  import mount_audit
  from mjlab.actuator import BuiltinPositionActuator
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg
  from mjlab.tasks.pupper.export import json_forward
  from mjlab.tasks.pupper_skate.mdp import mount_board_aware as core
  from mjlab.tasks.pupper_skate.mdp.mount import mount_metrics
  from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import PUPPER_EFFORT_LIMIT
  from .measurements import CaptureBoardMeasurements
  from .actor import BoardAwareHandoffActor
  from .target_transport import ExactTargetTransport

  require(
    Path(mjlab.__file__).resolve().is_relative_to(REPO / "src"),  # pyright: ignore[reportArgumentType]
    "wrong installed native task source",
  )
  require(
    Path(mount_audit.__file__).resolve() == REPO / "skateboard/tools/mount_audit.py",
    "wrong audit module",
  )
  require(mount_audit.TASKS["board-floor-free"] == TASK, "native registry task changed")
  from .cli import load_validator

  validator = load_validator(DEPLOY)
  torch.set_num_threads(2)
  report["runtime"] = {
    "python": sys.version,
    "platform": platform.platform(),
    "numpy": np.__version__,
    "torch": torch.__version__,
    "native_source": str(Path(mjlab.__file__).resolve()),  # pyright: ignore[reportArgumentType]
  }
  from importlib.metadata import PackageNotFoundError, version

  for package in ("mujoco", "mujoco-warp", "warp-lang", "rsl-rl-lib", "tensordict"):
    try:
      report["runtime"][package] = version(package)
    except PackageNotFoundError:
      report["runtime"][package] = None
  entry_mode = getattr(config, "entry_mode", "nominal")
  mount, rider = loaded["mount"], loaded["rider"]
  walking_entry = entry_mode != "nominal"
  walking = None
  if mount is None:
    # This is the explicit HOLD-only entry diagnostic, never a synthetic policy.
    from skateboard.tools.legacy_walk.contract import HOME, JOINT_NAMES, LOWER, UPPER

    home, lower, upper = (np.asarray(v, np.float32) for v in (HOME, LOWER, UPPER))
    joint_names = JOINT_NAMES
  else:
    joint_names = tuple(mount["board_aware_mount"]["joint_names"])
  if mount is not None:
    home = np.asarray(mount["default_joint_pos"], np.float32)
    lower, upper = (
      np.asarray(mount[k], np.float32)
      for k in ("joint_lower_limits", "joint_upper_limits")
    )
  rider_default = np.asarray(rider["default_joint_pos"], np.float64)
  histories = {
    "mount": [],
    "rider": [],
    "mount_control_step": [],
    "rider_control_step": [],
  }
  # Closures below run only after construction; their frozen sensor equations
  # intentionally remain independent of optional setup/cleanup bookkeeping.
  raw = cast(Any, None)
  env = cast(Any, None)
  actor = original_audit = transport = None
  replay_recorder = None
  live_session = None
  original_result = None
  riding_at = armed_at = confirmed_at = None
  accepted_confirmation_eligible = False
  previous_l1 = False
  button_log = []
  report["button_edges_and_acceptances"] = button_log
  full_dwell = final_dwell = 0.0
  goal_seen = contact_lost = stability_lost = False
  total_samples = limit_samples = saturation_samples = 0
  peak_torque = 0.0
  inference_start = last_post_inference = None
  current_record = None
  startup_safety = {
    phase: {
      "samples": 0,
      "joint_limit_samples": 0,
      "saturated_samples": 0,
      "peak_torque_fraction": 0.0,
    }
    for phase in ("home_settle", "measured_hold")
  }
  report["pre_inference_safety"] = startup_safety
  trace_file = (Path(config.output_dir) / "trace.jsonl").open("x")

  def arr(value):
    return value.detach().cpu().numpy().copy()

  def emit(record):
    trace_file.write(json.dumps(json_safe(record), allow_nan=False) + "\n")
    trace_file.flush()

  def guard_inputs():
    robot = raw.scene["robot"]
    return {
      "tilt_rad": float(
        np.arccos(np.clip(-arr(robot.data.projected_gravity_b)[0, 2], -1, 1))
      ),
      "angular_speed_rad_s": float(
        np.linalg.norm(arr(robot.data.root_link_ang_vel_b)[0])
      ),
      "max_joint_speed_rad_s": float(np.max(np.abs(arr(robot.data.joint_vel)[0]))),
      "max_pose_error_rad": float(
        np.max(np.abs(arr(robot.data.joint_pos)[0] - rider_default))
      ),
      "imu_age_s": 0.0,
      "joy_age_s": 0.0,
    }

  def physical_state():
    robot, board = raw.scene["robot"], raw.scene["board"]
    metrics = {k: arr(v)[0] for k, v in mount_metrics(raw).items()}
    predicates = {
      "deck_contacts": bool(metrics["deck_contacts"].all()),
      "ground_contacts": bool(metrics["ground_contacts"].all()),
      "yaw": bool(abs(metrics["yaw_error"]) < 0.08),
      "offset_x": bool(abs(metrics["offset_error"][0]) < 0.04),
      "offset_y": bool(abs(metrics["offset_error"][1]) < 0.025),
      "joint_rms": bool(metrics["joint_rms"] < 0.3),
      "tilt": bool(np.max(np.abs(metrics["body_tilt"])) < 0.15),
      "board_speed": bool(metrics["board_speed"] < 0.08),
      "robot_speed": bool(metrics["robot_speed"] < 0.10),
      "robot_angular_speed": bool(metrics["robot_angular_speed"] < 0.3),
      "board_angular_speed": bool(metrics["board_angular_speed"] < 0.3),
      "no_body_collision": not bool(metrics["body_collision"]),
    }
    require(
      all(predicates.values()) == bool(metrics["stable"]),
      "physical goal predicate decomposition drifted",
    )
    q, dq, bounds = (
      arr(robot.data.joint_pos)[0],
      arr(robot.data.joint_vel)[0],
      arr(robot.data.joint_pos_limits)[0],
    )
    effort = arr(robot.data.actuator_force)[0]
    contacts = {}
    for name in (
      "deck_feet_contact",
      "ground_feet_contact",
      "mount_shell_on_deck",
      "mount_shell_on_ground",
    ):
      data = raw.scene[name].data
      contacts[name] = {
        field: arr(value)[0]
        for field in ("found", "force", "normal", "pos", "dist")
        if (value := getattr(data, field, None)) is not None
      }
    return {
      "physical_metrics": metrics,
      "physical_predicates": predicates,
      "contact_sensor_data": contacts,
      "root": arr(robot.data.root_link_pose_w)[0],
      "q": q,
      "dq": dq,
      "board": arr(board.data.root_link_pose_w)[0],
      "actuator_force": effort,
      "joint_limit": bool(
        np.any((q < bounds[:, 0] - 1e-4) | (q > bounds[:, 1] + 1e-4))
      ),
      "torque_fraction": float(np.max(np.abs(effort)) / PUPPER_EFFORT_LIMIT),
      "joint_speed": float(np.max(np.abs(dq))),
      "failure": bool(
        (
          raw.reset_terminated
          if hasattr(raw, "reset_terminated")
          else raw.termination_manager.terminated
        )[0]
      ),
      "terminations": {
        k: bool(raw.termination_manager.get_term(k)[0])
        for k in raw.termination_manager.active_terms
      },
    }

  def step(action):
    budget.control()
    result = env.step(torch.as_tensor(action, dtype=torch.float32, device=raw.device))
    if replay_recorder is not None:
      replay_recorder.capture(budget.control_steps, budget.physics_steps)
    if live_session is not None:
      live_session.frame(raw)
    return result

  def count_startup(phase, state):
    safety = startup_safety[phase]
    safety["samples"] += 1
    safety["joint_limit_samples"] += int(state["joint_limit"])
    safety["saturated_samples"] += int(state["torque_fraction"] >= 0.95)
    safety["peak_torque_fraction"] = max(
      safety["peak_torque_fraction"], state["torque_fraction"]
    )

  def startup_phase_passed(phase):
    safety = startup_safety[phase]
    return bool(
      safety["samples"]
      and not safety["joint_limit_samples"]
      and safety["saturated_samples"] / safety["samples"] <= 0.05
    )

  try:
    with ExitStack() as stack:
      stack.enter_context(torch.no_grad())
      capture = stack.enter_context(CaptureBoardMeasurements(core))
      cfg = load_env_cfg(TASK, play=True)
      cfg.scene.num_envs, cfg.seed = 1, config.seed
      mount_audit.configure_entry(cfg, nominal=True)
      dwell = mount_audit.configure_audit(cfg)
      require(
        abs(dwell - GOAL_DWELL_S) < 1e-12, "unchanged physical goal dwell must be 1.5 s"
      )
      mount_audit.board_audit_context(TASK, cfg)
      budget.check()
      raw = cast(Any, ManagerBasedRlEnv(cfg=cfg, device="cpu"))
      stack.callback(raw.close)
      # Guard each of the five actual physics calls, including settle.
      native_physics_step = raw.sim.step

      def bounded_physics_step(*args, **kwargs):
        budget.physics()
        return native_physics_step(*args, **kwargs)

      raw.sim.step = bounded_physics_step
      stack.callback(setattr, raw.sim, "step", native_physics_step)
      env = cast(Any, RslRlVecEnvWrapper(raw, clip_actions=None))  # sole reset
      board_context = cast(
        Any, mount_audit.board_audit_context(TASK, cfg, raw.scene["board"])
      )
      require(board_context["full_floor_free_board"], "actual board is not floor-free")
      report["board_context"] = board_context
      report["readiness_guard_profile"] = mount_audit.BOARD_GUARD_PROFILE
      actor_params = cfg.observations["actor"].terms["policy"].params
      report["actor_measurement_configuration"] = actor_params.copy()
      require(
        tuple(actor_params["imu_latency_distribution"]) == (0.5, 0.5)
        and actor_params.get("add_noise") is True,
        "native noise/inherited 0-or-20 ms IMU latency changed",
      )
      require(
        abs(raw.step_dt - DT) < 1e-12
        and abs(raw.physics_dt - PHYSICS_DT) < 1e-12
        and cfg.decimation == 5,
        "native timing must remain 50 Hz / 4 ms",
      )
      action_term: Any
      action_term, robot = raw.action_manager.get_term("joint_pos"), raw.scene["robot"]
      require(
        type(action_term) is core.BoardAwareMountAction,
        "native BoardAwareMountAction required",
      )
      require(
        tuple(robot.joint_names) == tuple(joint_names)
        and tuple(action_term.target_names) == tuple(robot.joint_names),
        "joint order mismatch",
      )
      require(
        all(isinstance(a, BuiltinPositionActuator) for a in robot.actuators),
        "unexpected actuator type",
      )
      np.testing.assert_allclose(
        arr(robot.data.default_joint_pos)[0], home, rtol=0, atol=1e-7
      )
      np.testing.assert_allclose(
        arr(robot.data.joint_pos_limits)[0, :, 0], lower, rtol=0, atol=1e-6
      )
      np.testing.assert_allclose(
        arr(robot.data.joint_pos_limits)[0, :, 1], upper, rtol=0, atol=1e-6
      )
      require(
        raw.observation_manager.group_obs_dim["actor"] == (268,),
        "native actor history changed",
      )
      raw.sim.expand_model_fields(("actuator_gainprm", "actuator_biasprm"))
      ctrl = robot.indexing.ctrl_ids
      gains, bias = raw.sim.model.actuator_gainprm, raw.sim.model.actuator_biasprm
      saved_gain, saved_bias = gains[:, ctrl, :].clone(), bias[:, ctrl, :].clone()
      np.testing.assert_allclose(arr(gains[0, ctrl, 0]), 5.5, rtol=0, atol=1e-7)
      np.testing.assert_allclose(arr(-bias[0, ctrl, 2]), 0.25, rtol=0, atol=1e-7)
      report["status"] = "running"
      report["before_settle"] = physical_state()
      # Walking model construction precedes live input ownership. A setup pause
      # must not become a stale heartbeat or be hidden by refreshing old input.
      live_session = (
        None if walking_entry else _start_live(config, raw, budget, report, mount)
      )
      if live_session is not None:
        stack.callback(live_session.close)
        buttons = live_session
      replay_recorder = _start_replay(config, loaded, report, raw, budget)
      if replay_recorder is not None:
        stack.callback(replay_recorder.seal)
      if walking_entry:
        from skateboard.tools.teleop_mount.coordinator import OperatorInput
        from skateboard.tools.teleop_mount.native_entry import NativeWalkingEntry

        startup_options = walking_startup_options(config)
        walking = stack.enter_context(
          NativeWalkingEntry(
            config=config,
            loaded=loaded,
            raw=raw,
            bridge=bridge,
            json_forward=json_forward,
            validator=validator.validate_mount_pair,
            **startup_options,
          )
        )
        transport = stack.enter_context(
          ExactTargetTransport(action_term, home, lower, upper)
        )
        first = capture.require_latest()
        walking.activate(first, tick=0)
        report["walking_activation"] = walking.physical_state()
        report["native_setup_measurement_calls"] = capture.calls
        report["walking_profile"] = {
          "name": "nominal_walk_mount_development_v1",
          "handoff_start_mode": "committed_home_v1",
          "hold_target_source": "same_coordinator_native_write_acknowledgment",
          "command_caps": [0.10, 0.05, 0.25],
          "deadzone": 0.05,
          "input_max_age_s": 0.25,
          "scope": "experimental simulation entry; no directional or learned-mount qualification",
        }
        if config.prepared_walking_entry:
          report["walking_profile"].update(
            name=config.startup_profile,
            handoff_start_mode="measured_q",
            hold_target_source="actual_measured_q_after_75_acknowledged_HOME_controls",
            home_settle_controls=75,
            automatic_capture_control=625 if config.button_mode == "auto" else None,
            automatic_prefix_controls=725 if config.button_mode == "auto" else None,
            policy_entry_reference=startup_options["policy_entry_envelope"].version,
          )
        if entry_mode == "walking":
          # Bound live preparation observation by the explicit total step budget.
          # At first mount inference only the scoring clock restarts at 15 s.
          raw.cfg.episode_length_s = max(DEADLINE_S, config.max_control_steps * DT + DT)
          report["preparation_plant_observation_horizon_s"] = raw.cfg.episode_length_s
        physics_fields = (
          "body_mass",
          "body_inertia",
          "body_pos",
          "geom_friction",
          "geom_solref",
          "geom_solimp",
          "geom_pos",
          "geom_size",
          "jnt_range",
          "dof_damping",
          "dof_frictionloss",
          "dof_armature",
          "actuator_forcerange",
        )
        digest = hashlib.sha256()
        for name in physics_fields:
          values = np.asarray(getattr(raw.sim.mj_model, name))
          digest.update(name.encode())
          digest.update(str(values.shape).encode())
          digest.update(values.tobytes())
        report["compiled_unchanged_physics_sha256"] = digest.hexdigest()
        live_session = _start_live(config, raw, budget, report, mount)
        if live_session is not None:
          stack.callback(live_session.close)
          buttons = live_session

        def walking_operator(button_state, *, confirm=None):
          if live_session is not None:
            from dataclasses import replace

            value = live_session.operator_input(button_state)
            return value if confirm is None else replace(value, confirm=bool(confirm))
          wall_now = time.monotonic()
          return OperatorInput(
            time_s=wall_now,
            mount=bool(button_state["square"]),
            confirm=bool(button_state["l1"] if confirm is None else confirm),
            stop=bool(button_state["estop"]),
          )

        def walking_buttons():
          if live_session is not None:
            return buttons.advance(
              budget.control_steps, mount_ready=walking.walking_startup_complete
            )
          return buttons.advance(budget.control_steps)

        held_standing = []
        preparation_safety = {}
        while walking.snapshot()["cpp_committed_controls"] < 100:
          budget.check()
          global_tick = budget.control_steps
          button_state = walking_buttons()
          for event in button_state["changes"]:
            button_log.append(
              {**event, "source": config.button_mode, "phase": "walking_preparation"}
            )
          measured = capture.require_latest()
          operator = walking_operator(button_state)
          current_record = {
            "phase": "walking_prepare",
            "control_step": global_tick + 1,
            "global_time_s": global_tick * DT,
            "software_buttons": button_state,
            "sampled_actor_frame": measured.frame,
          }
          before = walking.snapshot()
          proposed = walking.prepare(
            global_tick, measured, operator, wall_now=time.monotonic()
          )
          after = walking.snapshot()
          if before["mount_requests"] != after["mount_requests"]:
            report["mount_request_boundary"] = {
              "control_step": global_tick,
              "time_s": global_tick * DT,
              "physical": walking.physical_state(),
              "measurement_sequence": measured.sequence,
            }
          if (
            before["cpp_activation_sim_time_s"] is None
            and after["cpp_activation_sim_time_s"] is not None
          ):
            report["square_activation"] = physical_state()
            report["hold_activation_boundary"] = {
              "control_step": global_tick,
              "time_s": global_tick * DT,
              "physical": walking.physical_state(),
              "measurement_sequence": measured.sequence,
              "held_target": proposed.target,
            }
            report["held_target"] = proposed.target
          kp, kd = proposed.kp, proposed.kd
          gains[0, ctrl, 0], bias[0, ctrl, 1], bias[0, ctrl, 2] = kp, -kp, -kd
          target = np.asarray(proposed.target, np.float32)
          transport.arm(target, commit=walking.commit_applied, fail=walking.fail)
          sampled_before = capture.calls
          _, _, done, _ = step(((target - home) / np.float32(0.75))[None])
          require(
            capture.calls == sampled_before + 1,
            "one native measurement per control required",
          )
          require(
            walking.snapshot()["committed_controls"] == global_tick + 1,
            "native target did not acknowledge the coordinator",
          )
          state = walking.physical_state()
          label = {"aligning_to_home": "home_alignment", "hold": "measured_hold"}.get(
            proposed.phase, proposed.phase
          )
          current_record = {
            "control_step": global_tick + 1,
            "command_time_s": global_tick * DT,
            "measurement_time_s": (global_tick + 1) * DT,
            "measurement_sequence_before": measured.sequence,
            "measurement_sequence_after": capture.require_latest().sequence,
            "phase": label,
            "kp": kp,
            "kd": kd,
            "issued_target": target,
            "issued_home_075_action": arr(action_term.total_action)[0],
            "walking_previous_raw_action": walking.walking_previous_raw_action,
            "done": bool(done[0]),
            **state,
          }
          emit(current_record)
          current_record = None
          safety = preparation_safety.setdefault(
            label, {"samples": 0, "saturated_samples": 0}
          )
          safety["samples"] += 1
          safety["saturated_samples"] += int(state["torque_fraction"] >= 0.95)
          if proposed.phase == "hold":
            held_standing.append(bool(state["standing"]))
            count_startup("measured_hold", physical_state())
          require(
            not bool(done[0])
            and not state["joint_limit"]
            and state["finite"]
            and not state["hard_termination"],
            "walking preparation physical failure",
          )
          if live_session is not None:
            live_session.set_phase(
              {
                "home_alignment": "Preparing to mount",
                "home_settle": "Settling before mount",
                "measured_hold": "Holding the starting pose",
              }.get(label, "Walking: hold enable to move; Mount prepares entry")
            )
        report["walking_entry_before_gate"] = walking.snapshot()
        report["preparation_safety"] = preparation_safety
        report["preparation_final_75_standing"] = bool(
          len(held_standing) == 100 and all(held_standing[-75:])
        )
        preparation_saturation_pass = preparation_effort_pass(
          preparation_safety,
          home_settle_controls=75 if config.prepared_walking_entry else 0,
        )
        report["preparation_saturation_pass"] = preparation_saturation_pass
        if entry_mode == "walking-preparation":
          # Reuse the captured final outcome; full walking owns its real next prepare.
          button_state = walking_buttons()
          measured = capture.require_latest()
          finish_walking_preparation(
            walking,
            budget,
            measured,
            walking_operator(button_state),
            wall_now=time.monotonic(),
            report=report,
          )
          return
        require(
          report["preparation_final_75_standing"] and preparation_saturation_pass,
          "walking preparation physical dwell or effort condition failed",
        )
        actor = walking
        square_tick = round(walking.snapshot()["cpp_activation_sim_time_s"] / DT)
        previous_l1 = bool(button_state["l1"])
        tick = 100
      else:
        for settle_tick in range(round(HOME_SETTLE_S / DT)):
          button_state = buttons.advance(settle_tick)
          for event in button_state["changes"]:
            button_log.append(
              {**event, "source": config.button_mode, "phase": "home_settle"}
            )
          require(not button_state["estop"], "software E-stop during HOME settle")
          _, _, done, _ = step(np.zeros((1, 12), np.float32))
          state = physical_state()
          count_startup("home_settle", state)
          emit(
            {
              "phase": "home_settle",
              "control_step": budget.control_steps,
              "post_settle_time_s": (settle_tick + 1) * DT,
              "software_buttons": button_state,
              **state,
            }
          )
          require(
            not bool(done[0])
            and not state["joint_limit"]
            and np.isfinite(state["q"]).all()
            and math.isfinite(state["torque_fraction"]),
            "HOME settle failed",
          )
        require(
          startup_phase_passed("home_settle"),
          "HOME settle torque-saturation fraction exceeds .05",
        )
        square_tick = round(HOME_SETTLE_S / DT)
        button_state = (
          live_session.wait_square(square_tick)
          if live_session is not None
          else buttons.advance(square_tick)
        )
        for event in button_state["changes"]:
          button_log.append(
            {**event, "source": config.button_mode, "phase": "square_activation"}
          )
        require(
          button_state["square"] and "square" in button_state["rises"],
          "Square must rise exactly after the one-second HOME settle",
        )
        require(not button_state["estop"], "software E-stop at Square activation")
        report["square_activation"] = physical_state()
        report["square_buttons"] = button_state
        previous_l1 = bool(button_state["l1"])
        held = arr(robot.data.joint_pos)[0].astype(np.float32)
        require(
          np.all(held >= lower) and np.all(held <= upper),
          "measured Square target exceeds limits",
        )
        report["held_target"] = held
        if live_session is not None:
          live_session.set_phase("Holding the starting pose")
        gains[0, ctrl, 0], bias[0, ctrl, 1], bias[0, ctrl, 2] = 7.5, -7.5, -0.25
        actor = stack.enter_context(
          BoardAwareHandoffActor(
            mount,
            rider,
            json_forward,
            fade_s=config.mount_fade_s,
            board_relative_yaw_hold=config.board_relative_yaw_hold,
            bridge=bridge,
            validator=validator.validate_mount_pair,
          )
        )

        def save_controller_state():
          report["final_controller_snapshot"] = actor.control.snapshot()
          report["last_controller_transition"] = actor.latest

        stack.callback(save_controller_state)
        stack.callback(_fault_live_actor, live_session, actor)
        transport = stack.enter_context(
          ExactTargetTransport(action_term, home, lower, upper)
        )
        measured = capture.require_latest()
        actor.activate(
          0.0,
          held,
          measured,
          board_stamp_s=0.0,
          contact_stamp_s=0.0,
          guard=_live_guard(guard_inputs(), live_session),
        )
      original_audit = mount_audit.FirstEpisodeAudit(1, DT, dwell)
      original_audit.entry_protocol = {
        "nominal": True,
        "home_hold_seconds": 0.0 if walking_entry else 1.0,
        "measured_hold_seconds": 2.0,
        "fade_seconds": config.mount_fade_s,
        "policy_horizon_s": 15.0,
        "scope": report["scope"],
        "video_clock_origin": "first_post_hold_inference",
      }
      if walking_entry:
        original_audit.entry_protocol.update(
          entry_mode=entry_mode,
          walking_preparation=walking.snapshot(),
          no_reset_between_policies=True,
        )
      board_start = arr(raw.scene["board"].data.root_link_pos_w[:, :2])
      previous_state = physical_state()
      previous_stage = "MOUNTING"
      if not walking_entry:
        tick = 0
      while True:
        budget.check()
        now = tick * DT
        button_state = (
          walking_buttons() if walking_entry else buttons.advance(square_tick + tick)
        )
        require(
          "square" not in button_state["rises"], "Square restart is not supported"
        )
        measured = (
          capture.require_latest()
          if walking_entry
          else capture.require_latest(after_sequence=actor._last_sequence)
        )
        physically_eligible = bool(
          full_dwell + 1e-9 >= dwell
          and previous_state["physical_metrics"]["stable"]
          and not previous_state["failure"]
        )
        guard = _live_guard(guard_inputs(), live_session)
        current_proprio = mount_audit.readiness_proxy(
          *[
            np.asarray([guard[k]])
            for k in (
              "tilt_rad",
              "angular_speed_rad_s",
              "max_joint_speed_rad_s",
              "max_pose_error_rad",
            )
          ]
        )
        supports = measured.features["support_flags"]
        current_ready = bool(
          mount_audit.board_readiness_proxy(
            current_proprio, supports[None, :2], supports[None, 2:]
          )[0]
        )
        confirmation_eligible = bool(
          previous_stage == "READY"
          and physically_eligible
          and current_ready
          and now - HOLD_S < DEADLINE_S
        )
        confirm = (
          bool(confirmed_at is None and confirmation_eligible)
          if config.button_mode == "auto"
          else button_state["l1"]
        )
        if live_session is not None:
          button_state = {**button_state, "raw_l1": button_state["l1"]}
          confirm = live_session.confirm_button(button_state, confirmation_eligible)
        l1_rising = bool(confirm and not previous_l1)
        for event in button_state["changes"]:
          button_log.append(
            {**event, "source": config.button_mode, "phase": "controller"}
          )
        if config.button_mode == "auto" and bool(confirm) != previous_l1:
          button_log.append(
            {
              "tick": square_tick + tick,
              "button": "l1",
              "pressed": bool(confirm),
              "source": "auto_physical_callback",
              "phase": "controller",
            }
          )
        button_state = {**button_state, "l1": bool(confirm), "l1_rising": l1_rising}
        previous_l1 = bool(confirm)
        # Keep the failed prepare's sampled inputs even if the C++
        # guard rejects them before it can return an action/trace.
        current_record = {
          "phase": "controller_prepare",
          "control_step": budget.control_steps + 1,
          "square_time_s": now,
          "guard_inputs": guard,
          "physical_confirmation_eligible": physically_eligible,
          "previous_stage": previous_stage,
          "confirm_button": confirm,
          "software_buttons": button_state,
          "current_support_proprio_eligible": current_ready,
          "previous_physical_dwell_s": full_dwell,
          "input_features": measured.features,
          "sampled_actor_frame": measured.frame,
        }
        if walking_entry:
          operator = walking_operator(button_state, confirm=confirm)
          proposed = walking.prepare(
            budget.control_steps, measured, operator, wall_now=time.monotonic()
          )
          target = np.asarray(proposed.target, np.float32)
          plant_action = (target - home) / np.float32(0.75)
          transition = walking.latest_transition
          gains[0, ctrl, 0], bias[0, ctrl, 1], bias[0, ctrl, 2] = (
            proposed.kp,
            -proposed.kp,
            -proposed.kd,
          )
        else:
          plant_action, target, transition = actor.prepare(
            now,
            measured,
            confirm_button=confirm,
            **(
              {"sticks_neutral": button_state["sticks_neutral"]}
              if live_session is not None
              else {}
            ),
            emergency_stop=button_state["estop"],
            board_stamp_s=now,
            contact_stamp_s=now,
            guard=guard,
          )
        current_record = {
          "phase": "measured_hold" if transition["policy"] == "HOLD" else "inference",
          "control_step": budget.control_steps + 1,
          "square_time_s": now,
          "controller": transition,
          "guard_inputs": guard,
          "software_buttons": button_state,
          "physical_confirmation_eligible": physically_eligible,
          "current_support_proprio_eligible": current_ready,
          "previous_physical_dwell_s": full_dwell,
          "input_features": measured.features,
          "sampled_actor_frame": measured.frame,
        }
        if transition["policy"] != "HOLD" and inference_start is None:
          require(
            startup_phase_passed("measured_hold"),
            "measured hold torque-saturation fraction exceeds .05",
          )
          inference_start = now
          require(abs(inference_start - HOLD_S) < 1e-10, "C++ hold duration drifted")
          gains[:, ctrl, :], bias[:, ctrl, :] = saved_gain, saved_bias
          # ONLY the scoring episode clock is restarted. Preserve
          # physical state, sampled histories, latency and delay.
          raw.episode_length_buf.zero_()
          if walking_entry:
            raw.cfg.episode_length_s = DEADLINE_S
          report["at_first_inference"] = physical_state()
          report["first_inference_square_time_s"] = now
        elapsed = None if inference_start is None else now - inference_start
        current_record["inference_time_s"] = elapsed
        selected_input = (
          walking.last_handoff_input if walking_entry else actor.last_input
        )
        if selected_input is not None:
          label = "mount" if transition["policy"] == "MOUNT" else "rider"
          histories[label].append(selected_input.copy())
          histories[label + "_control_step"].append(budget.control_steps + 1)
        if config.button_mode == "auto" and confirm:
          require(
            transition["snapshot"]["switched_this_step"],
            "fresh simulated L1 was not accepted by the C++ guard",
          )
        if transition["snapshot"]["switched_this_step"]:
          require(
            confirmed_at is None and confirm and l1_rising,
            "C++ handoff must follow one fresh software L1 edge",
          )
          require(
            elapsed is not None and elapsed < DEADLINE_S, "confirmation missed deadline"
          )
          confirmed_at = elapsed
          accepted_confirmation_eligible = confirmation_eligible
          button_log.append(
            {
              "tick": square_tick + tick,
              "button": "l1",
              "accepted": True,
              "physical_confirmation_eligible": accepted_confirmation_eligible,
              "inference_time_s": elapsed,
            }
          )
        if transition["stage"] == "RIDING" and riding_at is None:
          require(
            elapsed is not None and elapsed < DEADLINE_S,
            "completed blend missed deadline",
          )
          riding_at = elapsed
          raw.cfg.episode_length_s = rider_observation_horizon(riding_at)
          report["rider_only_plant_observation_horizon_s"] = raw.cfg.episode_length_s
        if transition["snapshot"]["commands_armed"] and armed_at is None:
          require(
            # C++ can arm commands only in RIDING, after inference has started.
            riding_at is not None and elapsed - riding_at >= NEUTRAL_S - 1e-9,  # ty: ignore[unsupported-operator] # pyright: ignore[reportOptionalOperand]
            "C++ neutral arming happened early",
          )
          armed_at = elapsed
        if live_session is not None:
          live_session.set_phase(
            {
              "MOUNTING": "Mounting",
              "READY": (
                "Ready: release, then press L1 or C to ride"
                if confirmation_eligible
                else "Waiting for a steady position"
              ),
              "BLENDING": "Starting the rider",
              "RIDING": (
                "Riding with board-relative yaw hold: keep the sticks centered"
                if config.board_relative_yaw_hold
                else "Riding: keep the sticks centered"
              ),
            }.get(transition["stage"], "Holding the starting pose")
            if transition["policy"] != "HOLD"
            else "Holding the starting pose"
          )
        transport.arm(target, commit=actor.commit_applied, fail=actor.fail)
        _, _, done, _ = step(plant_action[None])
        if walking_entry:
          transition = walking.latest_transition
          current_record["controller"] = transition
        require(
          transition["committed"],
          "native actuator write did not acknowledge the C++ target",
        )
        state = physical_state()
        current_record.update(state)
        current_record["post_square_time_s"] = now + DT
        current_record["physical_steps_attempted"] = budget.physics_steps
        stable = bool(state["physical_metrics"]["stable"] and not state["failure"])
        require(
          np.isfinite(state["q"]).all()
          and np.isfinite(state["dq"]).all()
          and math.isfinite(state["torque_fraction"]),
          "nonfinite plant state",
        )
        if elapsed is None:
          count_startup("measured_hold", state)
        else:
          total_samples += 1
          limit_samples += int(state["joint_limit"])
          saturation_samples += int(state["torque_fraction"] >= 0.95)
          peak_torque = max(peak_torque, state["torque_fraction"])
        if goal_seen:
          contact_lost |= not (
            bool(state["physical_metrics"]["deck_contacts"].all())
            and bool(state["physical_metrics"]["ground_contacts"].all())
          )
          stability_lost |= not stable
        if elapsed is not None:
          post = elapsed + DT
          last_post_inference = post
          full_dwell = full_dwell + DT if stable else 0.0
          goal_seen |= full_dwell + 1e-9 >= dwell
          if riding_at is not None:
            final_dwell = final_dwell + DT if stable else 0.0
          current_record["post_inference_time_s"] = post
          if post <= DEADLINE_S + 1e-9:
            post_guard = _live_guard(guard_inputs(), live_session)
            proxy = mount_audit.readiness_proxy(
              *[
                np.asarray([post_guard[k]])
                for k in (
                  "tilt_rad",
                  "angular_speed_rad_s",
                  "max_joint_speed_rad_s",
                  "max_pose_error_rad",
                )
              ]
            )
            proxy = mount_audit.board_readiness_proxy(
              proxy,
              state["physical_metrics"]["deck_contacts"][None],
              state["physical_metrics"]["ground_contacts"][None],
            )
            current_record["post_guard_inputs"] = post_guard
            current_record["board_readiness_proxy"] = bool(proxy[0])
            original_audit.update(
              stable=np.asarray([stable]),
              proxy=proxy,
              deck_contacts=state["physical_metrics"]["deck_contacts"][None],
              ground_contacts=state["physical_metrics"]["ground_contacts"][None],
              done=np.asarray([bool(done[0]) or post >= DEADLINE_S - 1e-9]),
              failure=np.asarray([state["failure"]]),
              joint_limit=np.asarray([state["joint_limit"]]),
              joint_speed=np.asarray([state["joint_speed"]]),
              torque_use=np.asarray([state["torque_fraction"]]),
              board_travel=np.linalg.norm(
                arr(raw.scene["board"].data.root_link_pos_w[:, :2]) - board_start,
                axis=1,
              ),
              terminations={
                k: np.asarray([v]) for k, v in state["terminations"].items()
              },
            )
            if post >= DEADLINE_S - 1e-9:
              original_result = original_audit.summary("combined")
        current_record.update(
          physical_goal_dwell_s=full_dwell,
          physical_goal_seen=goal_seen,
          retention_final_dwell_s=final_dwell,
        )
        emit(current_record)
        current_record = None
        require(
          not bool(done[0]) and not state["failure"] and not state["joint_limit"],
          "native termination or physical joint limit",
        )
        previous_state, previous_stage = state, transition["stage"]
        # post is assigned above on every inference tick; RIDING implies one.
        if elapsed is not None and post >= DEADLINE_S - 1e-9 and riding_at is None:  # pyright: ignore[reportPossiblyUnboundVariable]
          raise RuntimeError("no completed handoff within unchanged 15 s deadline")
        if riding_at is not None and post + 1e-9 >= max(  # pyright: ignore[reportPossiblyUnboundVariable]
          DEADLINE_S, riding_at + RETENTION_S
        ):
          break
        tick += 1
      report["status"] = "completed"
  finally:
    if current_record is not None:
      current_record["incomplete_step"] = True
      emit(current_record)
    trace_file.close()
    if walking is not None:
      report["walking_coordinator"] = walking.snapshot()
      report["walking_native_stats"] = walking.native_stats()
      report["native_sensor_calls"] = capture.calls
      np.savez_compressed(
        Path(config.output_dir) / "walking_inputs.npz",
        inputs=np.asarray(walking.walking_inputs, np.float32).reshape(-1, 720),
        control_steps=np.asarray(walking.walking_input_control_steps, np.int64),
      )
    np.savez_compressed(
      Path(config.output_dir) / "actor_inputs.npz",
      mount=np.asarray(histories["mount"], np.float32).reshape(-1, 4, 67),
      rider=np.asarray(histories["rider"], np.float32).reshape(-1, 20, 48),
      mount_control_step=np.asarray(histories["mount_control_step"], np.int64),
      rider_control_step=np.asarray(histories["rider_control_step"], np.int64),
    )
    replay_complete = _finish_replay(replay_recorder, config, report)
    if entry_mode == "walking-preparation" and not replay_complete:
      report["entry_preparation_criteria_met"] = False
    if original_audit is not None and original_result is None:
      original_result = original_audit.summary("combined")
    enough_retention = (
      riding_at is not None
      and last_post_inference is not None
      and last_post_inference + 1e-9 >= max(DEADLINE_S, riding_at + RETENTION_S)
    )
    for phase, safety in startup_safety.items():
      safety["saturated_fraction"] = (
        safety["saturated_samples"] / safety["samples"] if safety["samples"] else None
      )
      safety["passed"] = startup_phase_passed(phase)
    report.update(
      original_15s_result=original_result,
      riding_at_s=riding_at,
      armed_at_s=armed_at,
      confirmed_at_s=confirmed_at,
      last_post_inference_s=last_post_inference,
      accepted_confirmation_eligible=accepted_confirmation_eligible,
      enough_neutral_retention=enough_retention,
      final_physical_dwell_s=final_dwell,
      contact_lost_after_goal=contact_lost,
      stability_lost_after_goal=stability_lost,
      joint_limit_samples=limit_samples,
      safety_samples=total_samples,
      saturation_samples=saturation_samples,
      peak_torque_fraction=peak_torque,
      max_target_round_trip_error=None
      if transport is None
      else transport.max_round_trip_error,
    )
    report["passed"] = bool(
      report["status"] == "completed"
      and replay_complete
      and original_result
      and all(
        startup_phase_passed(phase)
        for phase in startup_safety
        if not walking_entry or phase != "home_settle"
      )
      and original_result["physical_verdict"]
      == original_result["guard_verdict"]
      == "PASS"
      and confirmed_at is not None
      and accepted_confirmation_eligible
      and riding_at is not None
      and riding_at < DEADLINE_S
      and armed_at is not None
      and enough_retention
      and final_dwell + 1e-9 >= GOAL_DWELL_S
      and not contact_lost
      and not stability_lost
      and not limit_samples
      and total_samples
      and saturation_samples / total_samples <= 0.05
    )
    if config.button_mode == "live":
      report["interactive_criteria_met"] = report["passed"]
      report["passed"] = False
