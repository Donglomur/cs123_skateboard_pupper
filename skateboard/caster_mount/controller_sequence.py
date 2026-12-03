"""Continuous X -> circle -> final hold -> square on the caster board.

Runs exported deploy JSONs through a source-transcribed ordinary controller.
The environment resets exactly once before the sequence. No switching step
resets physics, moves the board, or rewinds the robot. The trained motion is
clamped at its final frame; mjlab's wrapping motion command is disabled after
the initial reset because its wrap would otherwise teleport the robot.

Default cadence matches the deployment config: 52 Hz control / 520 Hz physics.
Initialization targets update at every physics tick, before action repetition;
observations, actor history and policy actions update at 52 Hz after initialization.
50 Hz / 250 Hz is an explicitly selectable training-profile diagnostic.
The 16 ms modeled actuator latency is quantized to the nearest physics step
(15.385 ms at 520 Hz); the result reports this approximation.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from skateboard.caster_mount.controller_runtime import (  # noqa: E402
  V19_SHA256,
  WALK_SHA256,
  ButtonRouter,
  ExportedPolicy,
  ScriptedReferenceMount,
  Sensors,
  sha256,
  yaw,
)


def parse_args(argv=None):
  p = argparse.ArgumentParser(description=__doc__)
  mount_source = p.add_mutually_exclusive_group(required=True)
  mount_source.add_argument("--mount-policy", type=Path)
  mount_source.add_argument(
    "--reference-mount",
    action="store_true",
    help="Scripted-reference diagnostic; never learned-goal qualification",
  )
  p.add_argument(
    "--encoder-limit-teacher",
    action="store_true",
    help="Diagnostic encoder-limit correction around --mount-policy; never a learned-policy pass",
  )
  p.add_argument(
    "--reference-motion",
    type=Path,
    default=ROOT / "src/mjlab/tasks/tracking/config/pupper/tricks/skate_mount.npz",
  )
  p.add_argument("--walk-policy", type=Path, required=True)
  p.add_argument(
    "--ride-policy",
    type=Path,
    default=ROOT / "skateboard/policies/split_caster1_steer_v19_max0.3_policy.json",
  )
  p.add_argument("--output", type=Path, required=True)
  p.add_argument("--device", default="cpu")
  p.add_argument("--seed", type=int, default=10)
  p.add_argument(
    "--profile", choices=("nominal", "prepared", "upstream"), default="nominal"
  )
  p.add_argument(
    "--prepared-alpha",
    type=float,
    help="Optional [0,1] contraction toward nominal; development worlds only",
  )
  p.add_argument("--control-hz", type=int, choices=(50, 52), default=52)
  p.add_argument("--walk-motion-seconds", type=float, default=0.0)
  p.add_argument("--walk-speed", type=float, default=0.1)
  p.add_argument("--walk-settle-seconds", type=float, default=2.0)
  p.add_argument(
    "--board-start-x-offset",
    type=float,
    default=0.0,
    help="Initial placement only; set ahead for a scripted approach",
  )
  p.add_argument("--mount-final-hold-seconds", type=float, default=3.0)
  p.add_argument("--triangle-hold-seconds", type=float, default=3.0)
  p.add_argument("--ride-seconds", type=float, default=10.0)
  p.add_argument("--ride-speed", type=float, default=0.2)
  route = p.add_mutually_exclusive_group()
  route.add_argument(
    "--include-triangle",
    action="store_true",
    help="Also test the optional 5s triangle split-hold transition",
  )
  route.add_argument(
    "--skip-triangle",
    dest="include_triangle",
    action="store_false",
    help=argparse.SUPPRESS,
  )
  p.set_defaults(include_triangle=False)
  p.add_argument(
    "--record-mount-observations",
    action="store_true",
    help="Save exact69-value inputs already consumed by mount inferences; no extra inference",
  )
  p.add_argument(
    "--record-joint-margin",
    action="store_true",
    help="Record minimum physical joint clearance over every 520 Hz substep",
  )
  p.add_argument("--max-control-steps", type=int, default=4000)
  a = p.parse_args(argv)
  if a.record_joint_margin and a.control_hz != 52:
    p.error("--record-joint-margin requires --control-hz 52 and 520 Hz physics")
  if a.prepared_alpha is not None:
    from skateboard.caster_mount.prepared_contraction import (
      validate_alpha,
      validate_development_seed,
    )

    try:
      validate_alpha(a.prepared_alpha)
      validate_development_seed(a.seed)
      if a.profile != "prepared":
        raise ValueError("--prepared-alpha requires --profile prepared")
    except ValueError as error:
      p.error(str(error))
  if a.encoder_limit_teacher and a.reference_mount:
    p.error(
      "--encoder-limit-teacher requires --mount-policy and excludes --reference-mount"
    )
  if min(a.walk_motion_seconds, a.walk_settle_seconds) < 0:
    p.error("walking durations cannot be negative")
  if (
    a.mount_final_hold_seconds < 3 or a.triangle_hold_seconds < 3 or a.ride_seconds < 10
  ):
    p.error("qualification requires >=3s holds and >=10s ride")
  if not 0 < a.ride_speed <= 0.3 or not 0 < a.walk_speed <= 0.49:
    p.error("speed is outside the deployed forward limits")
  return a


def timeline(args, motion_duration_s: float):
  mount_button = 4.0 + args.walk_motion_seconds + args.walk_settle_seconds
  final_hold = mount_button + 4.0 + motion_duration_s
  triangle_button = final_hold + args.mount_final_hold_seconds
  ride_button = (
    triangle_button
    if not args.include_triangle
    else triangle_button + 5.0 + args.triangle_hold_seconds
  )
  ride_start = ride_button + 4.0
  return {
    "x": 0.0,
    "walk_motion_start": 4.0,
    "walk_motion_end": 4.0 + args.walk_motion_seconds,
    "circle": mount_button,
    "mount_motion_start": mount_button + 4.0,
    "mount_final_hold": final_hold,
    "triangle": triangle_button if args.include_triangle else None,
    "triangle_hold": triangle_button + 5.0 if args.include_triangle else None,
    "square": ride_button,
    "ride_start": ride_start,
    "stop": ride_start + args.ride_seconds,
  }


def _array(x):
  return x.detach().cpu().numpy().copy()


def read_controller_sensors(robot, joint_ids) -> Sensors:
  """Use encoder-coordinate positions for both activation and actor observations."""
  return Sensors(
    _array(robot.data.joint_pos_biased[0, joint_ids]),
    _array(robot.data.joint_vel[0, joint_ids]),
    _array(robot.data.root_link_quat_w[0]),
    _array(robot.data.root_link_ang_vel_b[0]),
  )


def capture_mount_observation(router, result, *, enabled: bool) -> dict:
  """Copy the input already consumed by this inference, before history mutates.

  Disabled recording returns no keys, preserving the default trace schema.
  Invalid rows carry zeros plus an explicit mask, never fabricated observations.
  """
  if not enabled:
    return {}
  valid = router.mode == "mount" and result.inference
  observation = np.zeros(69, dtype=np.float32)
  if valid:
    current = router.current
    if current is None or current.history.shape != (1, 69):
      raise ValueError("Mount observation capture requires stock history shape(1,69)")
    observation = current.history[0].copy()
    if observation.dtype != np.float32 or not np.isfinite(observation).all():
      raise ValueError("Mount observation capture requires finite float32 inputs")
  return {"mount_observation": observation, "mount_observation_valid": bool(valid)}


def _json_safe(value):
  """Keep failed nonfinite traces writable; raw values remain in trace.npz."""
  if isinstance(value, dict):
    return {k: _json_safe(v) for k, v in value.items()}
  if isinstance(value, (list, tuple)):
    return [_json_safe(v) for v in value]
  if isinstance(value, float) and not math.isfinite(value):
    return None
  return value


def qualification_flags(
  *,
  sequence_pass,
  reference_mount,
  approach,
  approach_ok,
  control_hz,
  teacher_mount=False,
):
  """Keep neutral-prefix diagnostics distinct from the complete learned goal."""
  passed = bool(sequence_pass and approach_ok)
  return {
    "pass": passed,
    "learned_goal_pass": bool(
      passed
      and approach
      and not reference_mount
      and not teacher_mount
      and control_hz == 52
    ),
  }


class PhysicalSafetyStop(RuntimeError):
  """The controller returned its safety-stop output from measured state."""

  def __init__(self, time_s: float):
    self.time_s = float(time_s)
    super().__init__(f"Controller tilt/nonfinite stop at t={time_s:.6f}s")

  def as_record(self):
    return {
      "reason": "controller_safety_stop",
      "time_s": self.time_s,
      "message": str(self),
      "exception": type(self).__name__,
    }


def require_active_controller(result, time_s: float) -> None:
  if result.stage == "stop":
    raise PhysicalSafetyStop(time_s)


def result_exit_code(*, passed: bool, failure: str | None, physical_stop=None) -> int:
  """Runtime errors must stop a pipeline, distinct from a measured failure."""
  if failure is not None:
    return 2
  if physical_stop is not None:
    return 1
  return 0 if passed else 1


class SubstepTargetDriver:
  """Drive stock's initialization ramp before the normal actuator/delay path.

  Only the action term is reprocessed inside initialization. The action manager
  still processes policy-step history once per env.step, and scene.write_data_to_sim
  still advances the original actuator queue exactly once per physics step.
  """

  def __init__(self, env, router, term, robot, joint_ids, physics_hz, decimation):
    import torch

    self.torch = torch
    self.env, self.router, self.term, self.robot = env, router, term, robot
    self.joint_ids, self.physics_hz, self.decimation = joint_ids, physics_hz, decimation
    self.original_apply = env.action_manager.apply_action
    self.substep = None
    self.initialization_updates = 0
    env.action_manager.apply_action = self.apply

  def begin(self, time_s: float, result) -> None:
    if self.substep is not None and self.substep != self.decimation:
      raise RuntimeError("Previous controller interval did not finish every substep")
    self.time_s, self.result, self.substep = float(time_s), result, 0
    self.target = self.torch.as_tensor(
      result.target[None], dtype=self.torch.float32, device=self.env.device
    )
    self.commanded = self.torch.empty(
      (self.decimation, 12), dtype=self.torch.float32, device=self.env.device
    )
    self.physical = self.torch.empty_like(self.commanded)
    self.encoder_error = self.torch.zeros((), device=self.env.device)
    self.physical_error = self.torch.zeros((), device=self.env.device)

  def apply(self) -> None:
    if self.substep is None or self.substep >= self.decimation:
      raise RuntimeError("Physics target driver called outside a controller interval")
    if self.result.stage == "init":
      initialization = self.router.current.initialization_output(
        self.time_s + self.substep / self.physics_hz
      )
      if initialization is None:
        raise RuntimeError(
          "Initialization boundary is not aligned to a policy interval"
        )
      self.target = self.torch.as_tensor(
        initialization.target[None], dtype=self.torch.float32, device=self.env.device
      )
      # Calling the term preserves its affine transform and clipping checks,
      # without shifting the action manager's policy-step history ten times.
      self.term.process_actions((self.target - self.term.offset) / self.term.scale)
      self.initialization_updates += 1
    self.original_apply()
    actual_encoder = self.term._processed_actions
    actual_physical = self.robot.data.joint_pos_target[:, self.joint_ids]
    expected_physical = self.target - self.robot.data.encoder_bias[:, self.joint_ids]
    self.encoder_error = self.torch.maximum(
      self.encoder_error, (actual_encoder - self.target).abs().max()
    )
    self.physical_error = self.torch.maximum(
      self.physical_error, (actual_physical - expected_physical).abs().max()
    )
    self.commanded[self.substep] = self.target[0]
    self.physical[self.substep] = actual_physical[0]
    self.substep += 1

  def finish(self) -> dict:
    if self.substep != self.decimation:
      raise RuntimeError("Controller interval did not execute every physics substep")
    encoder_error = float(self.encoder_error.item())
    physical_error = float(self.physical_error.item())
    if not math.isfinite(encoder_error) or encoder_error > 2e-6:
      raise RuntimeError("Environment changed controller's issued encoder target")
    if not math.isfinite(physical_error) or physical_error > 2e-6:
      raise RuntimeError("Environment changed encoder target minus signed encoder bias")
    return {
      "commanded": _array(self.commanded),
      "physical": _array(self.physical),
      "encoder_error": encoder_error,
      "physical_error": physical_error,
    }


def main(argv=None):
  args = parse_args(argv)
  output = args.output.expanduser().resolve()
  output.mkdir(parents=True, exist_ok=True)
  if (output / "report.json").exists() or (output / "trace.npz").exists():
    raise FileExistsError("Use a fresh output directory to preserve earlier evidence")
  harness_source_sha = sha256(Path(__file__))
  runtime_source_sha = sha256(Path(__file__).with_name("controller_runtime.py"))
  started = time.monotonic()
  cpu_started = time.process_time()
  import torch
  from skateboard.caster_mount.evaluate import build_eval_env_cfg
  from skateboard.caster_mount.metrics import (
    SequenceAccumulator,
    install_physics_monitor,
    joint_margin_report,
    snapshot_env,
  )

  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.envs.mdp import dr
  from mjlab.envs.mdp.actions.actions import JointPositionAction
  from mjlab.managers.event_manager import EventTermCfg
  from mjlab.managers.scene_entity_config import SceneEntityCfg

  walk = ExportedPolicy(args.walk_policy, WALK_SHA256)
  mount = (
    ScriptedReferenceMount(args.reference_motion, walk)
    if args.reference_mount
    else ExportedPolicy(args.mount_policy)
  )
  teacher = None
  if args.encoder_limit_teacher:
    from skateboard.caster_mount.limit_teacher import EncoderLimitTeacher

    teacher = EncoderLimitTeacher(mount)
    mount = teacher
  ride = ExportedPolicy(args.ride_policy, V19_SHA256)
  if (mount.width, mount.history) != (69, 1) or not mount.motion:
    raise ValueError("Mount must be the exported 69-input single-motion tracker")
  motion_duration = (len(mount.motion["joint_pos"]) - 1) / cast(
    dict[str, Any], mount.data
  )["trick"]["fps"]
  times = timeline(args, motion_duration)
  hz = args.control_hz
  physics_hz = 520 if hz == 52 else 250
  decimation = physics_hz // hz
  delay_steps = round(0.016 * physics_hz)
  total_steps = math.ceil(times["stop"] * hz - 1e-8)
  if total_steps > args.max_control_steps:
    raise ValueError(f"Sequence requires {total_steps} controls, exceeds explicit cap")
  cfg = build_eval_env_cfg(
    num_envs=1,
    seed=args.seed,
    profile=args.profile,
    control_hz=hz,
    physics_hz=physics_hz,
    prepared_alpha=getattr(args, "prepared_alpha", None),
  )
  robot_cfg = cfg.scene.entities["robot"]
  articulation = robot_cfg.articulation
  if articulation is None:
    raise ValueError("Robot has no actuators")
  robot_cfg.articulation = replace(
    articulation,
    actuators=tuple(
      replace(a, delay_min_lag=delay_steps, delay_max_lag=delay_steps)
      for a in articulation.actuators
    ),
  )
  # Ensure gain fields are expanded before changing controller gains in place.
  if "pd_gains" not in cfg.events:
    cfg.events["controller_gain_fields"] = EventTermCfg(
      func=dr.pd_gains,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "kp_range": (1.0, 1.0),
        "kd_range": (1.0, 1.0),
        "operation": "scale",
      },
    )
  offset = tuple(cfg.events["reset_board"].params["board_offset"])
  cfg.events["reset_board"].params["board_offset"] = (
    offset[0] + args.board_start_x_offset,
    *offset[1:],
  )
  cfg.terminations = {}
  cfg.rewards = {}
  cfg.auto_reset = False
  env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  contraction = None
  if getattr(args, "prepared_alpha", None) is not None:
    from skateboard.caster_mount.prepared_contraction import apply_prepared_contraction

    contraction = apply_prepared_contraction(env)
  env.reset()
  # ONLY initialization may invoke a MotionCommand resample/write_root_state.
  # Every subsequent tick is driven by the exported controller's wall clock.
  cast(Any, env.command_manager).compute = lambda dt: None
  install_physics_monitor(env, record_joint_margin=args.record_joint_margin)
  robot = env.scene["robot"]
  from mjlab.actuator import BuiltinPositionActuator

  if not all(isinstance(a, BuiltinPositionActuator) for a in robot.actuators):
    raise ValueError(
      "Controller gain driver requires Pupper builtin position actuators"
    )
  control_ids = torch.cat([a.global_ctrl_ids for a in robot.actuators])
  base_gain = env.sim.model.actuator_gainprm[:, control_ids, 0].clone()
  base_bias1 = env.sim.model.actuator_biasprm[:, control_ids, 1].clone()
  base_bias2 = env.sim.model.actuator_biasprm[:, control_ids, 2].clone()
  term = cast(JointPositionAction, env.action_manager.get_term("joint_pos"))
  if term.cfg.clip is not None:
    raise ValueError("Stock initialization must not acquire an extra action-term clip")
  action_joint_ids = term._target_ids
  if tuple(robot.joint_names[i] for i in action_joint_ids) != (
    "leg_front_r_1",
    "leg_front_r_2",
    "leg_front_r_3",
    "leg_front_l_1",
    "leg_front_l_2",
    "leg_front_l_3",
    "leg_back_r_1",
    "leg_back_r_2",
    "leg_back_r_3",
    "leg_back_l_1",
    "leg_back_l_2",
    "leg_back_l_3",
  ):
    raise ValueError("Simulator actuator order differs from controller joint order")

  def sensors():
    return read_controller_sensors(robot, action_joint_ids)

  router = ButtonRouter(walk, cast(ExportedPolicy, mount), ride)
  target_driver = SubstepTargetDriver(
    env, router, term, robot, action_joint_ids, physics_hz, decimation
  )
  score = SequenceAccumulator(1, 1 / hz, require_ride=True)
  terminal_score = SequenceAccumulator(1, 1 / hz)
  triangle_score = SequenceAccumulator(1, 1 / hz)
  records: dict[str, list] = {}
  initial_qpos = _array(env.sim.data.qpos[0])
  initial_qvel = _array(env.sim.data.qvel[0])
  # Replay restores the exact randomized fields onto this standalone template.
  import mujoco

  mujoco.mj_saveModel(env.sim.mj_model, str(output / "template_model.mjb"))
  np.savez_compressed(
    output / "model_fields.npz",
    **{
      name: _array(getattr(env.sim.model, name))[0]
      for name in sorted(env.sim.expanded_fields)
    },
  )
  last_gains = None
  worst_target_transport = 0.0
  worst_physical_target_transport = 0.0
  steps, inference_count, reference_evaluations = 0, 0, 0
  failure = None
  physical_stop = None
  button_ticks = {
    round(times[b] * hz): b
    for b in ("x", "circle", "triangle", "square")
    if times[b] is not None
  }
  walk_start_pos = None
  walk_end_pos = None
  mount_entry: dict[str, Any] | None = None
  try:
    for step in range(total_steps):
      t = step / hz
      measured = sensors()
      if step == round(times["walk_motion_start"] * hz):
        walk_start_pos = _array(robot.data.root_link_pos_w[0])
      if step == round(times["walk_motion_end"] * hz):
        walk_end_pos = _array(robot.data.root_link_pos_w[0])
      buttons = {button_ticks[step]} if step in button_ticks else set()
      if "circle" in buttons:
        from mjlab.tasks.tracking.config.pupper.tricks.skate_mount import BOARD_START

        heading = yaw(measured.quat_wxyz)
        c, s = math.cos(heading), math.sin(heading)
        r = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        board_delta = r.T @ _array(
          env.scene["board"].data.root_link_pos_w[0] - robot.data.root_link_pos_w[0]
        )
        # XY parking check is telemetry, never a state correction.
        mount_entry = {
          "board_offset_body_m": board_delta.tolist(),
          "expected_offset_xy_m": list(BOARD_START[:2]),
          "xy_error_m": (board_delta[:2] - np.asarray(BOARD_START[:2])).tolist(),
          "relative_yaw_rad": (
            yaw(_array(env.scene["board"].data.root_link_quat_w[0])) - heading + math.pi
          )
          % (2 * math.pi)
          - math.pi,
        }
      router.update(t, measured, buttons)
      command = np.zeros(3, dtype=np.float32)
      if times["walk_motion_start"] <= t < times["walk_motion_end"]:
        command[0] = args.walk_speed
      if t >= times["ride_start"] - 1e-9:
        command[0] = args.ride_speed
      result = router.step(t, measured, command)
      require_active_controller(result, t)
      captured_observation = capture_mount_observation(
        router, result, enabled=args.record_mount_observations
      )
      if t >= times["ride_start"] - 1e-9:
        phase = "ride"
      elif router.mode == "hold" and result.stage != "init":
        phase = "hold"
      elif router.mode == "mount" and t >= times["mount_final_hold"] - 1e-9:
        phase = "terminal_hold"
      else:
        phase = f"{router.mode}_{result.stage}"
      gains = (result.kp, result.kd)
      if gains != last_gains:
        # Keep the initial hardware gain draw while changing commanded gains.
        env.sim.model.actuator_gainprm[:, control_ids, 0] = base_gain * (gains[0] / 5.5)
        env.sim.model.actuator_biasprm[:, control_ids, 1] = base_bias1 * (
          gains[0] / 5.5
        )
        env.sim.model.actuator_biasprm[:, control_ids, 2] = base_bias2 * (
          gains[1] / 0.25
        )
        last_gains = gains
      target = torch.as_tensor(
        result.target[None], dtype=torch.float32, device=env.device
      )
      action = (target - term.offset) / term.scale
      target_driver.begin(t, result)
      _, _, terminated, truncated, _ = env.step(action)
      steps += 1
      inference_count += int(result.inference)
      reference_evaluations += int(
        args.reference_mount
        and router.mode == "mount"
        and result.stage in {"active", "fade"}
      )
      transport = target_driver.finish()
      worst_target_transport = max(worst_target_transport, transport["encoder_error"])
      worst_physical_target_transport = max(
        worst_physical_target_transport, transport["physical_error"]
      )
      metrics = snapshot_env(env)
      reset = _array(terminated | truncated)
      score.add((step + 1) / hz, phase, metrics, result.command[0], reset)
      if phase == "terminal_hold":
        terminal_score.add((step + 1) / hz, phase, metrics, reset=reset)
      elif phase == "hold":
        triangle_score.add((step + 1) / hz, phase, metrics, reset=reset)
      fields = {
        **{k: np.asarray(v)[0] for k, v in metrics.items()},
        "time_s": (step + 1) / hz,
        "teacher_sample_index": teacher.sample_count - 1
        if teacher is not None and router.mode == "mount" and result.inference
        else -1,
        "phase": phase,
        "controller_mode": router.mode,
        "controller_stage": result.stage,
        "joint_target": transport["commanded"][-1].copy(),
        "joint_target_first_substep": result.target.copy(),
        "joint_target_substeps": transport["commanded"],
        "unlagged_physical_joint_target_substeps": transport["physical"],
        "target_substep_time_s": t + np.arange(decimation) / physics_hz,
        "measured_joint_position_before_control": measured.q.copy(),
        "encoder_bias": _array(robot.data.encoder_bias[0, action_joint_ids]),
        "raw_action": result.raw_action.copy(),
        "faded_action": result.applied_action.copy(),
        "command": result.command.copy(),
        "kp": result.kp,
        "kd": result.kd,
        "fade": result.fade,
        "motion_frame": result.motion_frame,
        **captured_observation,
      }
      for key, value in fields.items():
        records.setdefault(key, []).append(value)
      if reset.any():
        raise RuntimeError("Unexpected environment termination; no reset performed")
    # Verify the stop command at the same measured terminal state; post-stop
    # falling physics is deliberately not part of riding-retention scoring.
    router.update(total_steps / hz, sensors(), {"stop"})
    stopped = router.step(total_steps / hz, sensors(), np.zeros(3))
    if stopped.kp != 0 or stopped.kd != 0.1 or np.any(stopped.target):
      raise RuntimeError("Stop did not issue zero stiffness/targets and light damping")
  except PhysicalSafetyStop as exc:
    physical_stop = exc.as_record()
  except Exception as exc:
    failure = f"{type(exc).__name__}: {exc}"
  finally:
    report: dict[str, Any] = {
      "mount_kind": "scripted_reference_not_learned"
      if args.reference_mount
      else "encoder_limit_teacher_not_learned"
      if args.encoder_limit_teacher
      else "learned_exported_policy",
      **score.summarize(),
    }
    terminal_report = terminal_score.summarize()
    triangle_report = triangle_score.summarize() if args.include_triangle else None
    report["pass"] = bool(
      report["pass"]
      and terminal_report["pass"]
      and (triangle_report is None or triangle_report["pass"])
      and failure is None
      and physical_stop is None
    )
    if physical_stop is not None:
      for reasons in report["failure_reasons"]:
        reasons.append(physical_stop["reason"])
      report["passed"] = 0
      report["pass_per_trial"] = [False] * report["trials"]
    displacement = (
      None
      if walk_start_pos is None or walk_end_pos is None
      else walk_end_pos - walk_start_pos
    )
    approach = args.walk_motion_seconds > 0
    approach_ok = not approach or (
      args.walk_motion_seconds >= 1
      and displacement is not None
      and displacement[0] >= 0.02
      and mount_entry is not None
      and np.max(np.abs(mount_entry["xy_error_m"])) <= 0.02
      and abs(mount_entry["relative_yaw_rad"]) <= 0.1
    )
    report.update(
      qualification_flags(
        sequence_pass=report["pass"],
        reference_mount=args.reference_mount,
        approach=approach,
        approach_ok=approach_ok,
        control_hz=hz,
        teacher_mount=args.encoder_limit_teacher,
      )
    )
    report.update(
      {
        "contract": "caster_controller_sequence_v2",
        "failure": failure,
        "physical_stop": physical_stop,
        "seed": args.seed,
        "profile": args.profile,
        "timeline_s": times,
        "control_hz": hz,
        "physics_hz": physics_hz,
        "decimation": decimation,
        "initialization_target_hz": physics_hz,
        "initialization_target_updates": target_driver.initialization_updates,
        "policy_inference_hz": hz,
        "joint_measurement": "joint_pos_biased",
        "target_coordinates": "encoder_command_then_single_bias_subtraction_before_actuator_delay",
        "actuator_delay_steps": delay_steps,
        "actuator_delay_s": delay_steps / physics_hz,
        "controller_execution": "Python transcription of ordinary ROS controller source",
        "harness_source_sha256": harness_source_sha,
        "runtime_source_sha256": runtime_source_sha,
        "buttons": router.events,
        "terminal_hold": terminal_report,
        "triangle_hold": triangle_report,
        "mount_entry": mount_entry,
        "approach_required": approach,
        "approach_pass": bool(approach_ok),
        "walking_displacement_m": None
        if displacement is None
        else displacement.tolist(),
        "walk_command_mps": args.walk_speed if approach else 0.0,
        "walk_command_duration_s": args.walk_motion_seconds,
        "no_reset_after_initialization": True,
        "physics_steps": steps * decimation,
        "policy_inferences": inference_count,
        "scripted_reference_evaluations": reference_evaluations,
        "max_target_transport_error_rad": worst_target_transport,
        "max_physical_target_transport_error_rad": worst_physical_target_transport,
        "policies": {
          name: {"path": str(p.path), "sha256": p.sha256}
          for name, p in (("walk", walk), ("mount", mount), ("ride", ride))
        },
        "scope": "Software button edges; no connected gamepad, camera, or physical robot qualification",
        "imu_model": "Current simulator quaternion and gyro; no extra IMU noise or delay",
        "stop_scope": "Zero-target/stiffness and kd=.1 command checked; external joy_utils switch unverified",
        "failed_path_stop_timing": "Simulator stops immediately on measured controller tilt; stock latches damping until the next inference tick",
        "wall_seconds": time.monotonic() - started,
        "cpu_seconds": time.process_time() - cpu_started,
      }
    )
    if args.record_joint_margin:
      report["joint_margin_physics"] = joint_margin_report(env)
    if args.record_mount_observations:
      report["mount_observation_capture"] = {
        "contract": "stock_mount_preinference_input_v1",
        "width": 69,
        "history": 1,
        "count": int(np.count_nonzero(records.get("mount_observation_valid", []))),
        "source": "copy of router.current.history[0] after successful mount NN inference",
        "invalid_rows": "zero vector with mount_observation_valid=False",
        "extra_policy_inferences": 0,
      }
    if contraction is not None:
      report["prepared_contraction"] = contraction
      report["base_profile"] = args.profile
      if contraction["alpha"] < 1:
        report["profile"] = "prepared_contracted"
    np.savez_compressed(
      output / "trace.npz",
      initial_qpos=initial_qpos,
      initial_qvel=initial_qvel,
      **cast(dict[str, Any], {k: np.asarray(v) for k, v in records.items()}),
    )
    report["artifacts"] = {
      name: {"path": str(output / name), "sha256": sha256(output / name)}
      for name in ("trace.npz", "template_model.mjb", "model_fields.npz")
    }
    if teacher is not None:
      report["encoder_limit_teacher"] = teacher.report()
      report["artifacts"]["teacher_data.npz"] = teacher.save_dataset(
        output / "teacher_data.npz"
      )
    (output / "report.json").write_text(
      json.dumps(_json_safe(report), indent=2, allow_nan=False) + "\n"
    )
    env.close()
  print(
    json.dumps(
      {
        "pass": report["pass"],
        "failure": failure,
        "physical_stop": physical_stop,
        "report": str(output / "report.json"),
        "controls": steps,
      }
    )
  )
  return result_exit_code(
    passed=report["pass"],
    failure=report["failure"],
    physical_stop=report["physical_stop"],
  )


if __name__ == "__main__":
  raise SystemExit(main())
