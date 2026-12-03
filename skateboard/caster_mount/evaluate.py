"""Evaluate a caster mount's complete first episode and held terminal frame.

This measures the raw tracking actor at its 50 Hz training cadence. The separate
controller_sequence entrypoint qualifies real button initialization, fading,
walking and riding. Neither script silently resets a failed trial.

  python -m skateboard.caster_mount.evaluate --policy model_1000.pt \
      --profile nominal --seed 43 --num-envs 1 --output eval/nominal
  python -m skateboard.caster_mount.evaluate --reference \
      --profile nominal --seed 43 --num-envs 1 --output eval/reference
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import subprocess
import time
import traceback
from pathlib import Path
from typing import Any, cast

import numpy as np
from skateboard.caster_mount.metrics import (
  CRITERIA,
  SequenceAccumulator,
  install_physics_monitor,
  snapshot_env,
)

TASK = "Mjlab-Tracking-SkateMount-Caster1-Pupper-v3"


def build_eval_env_cfg(
  *,
  num_envs: int = 1,
  seed: int = 43,
  profile: str = "nominal",
  motion_file: str | None = None,
  board_x: float | None = None,
  board_y: float | None = None,
  board_yaw: float | None = None,
  caster_angle: float | None = None,
  wheel_drag_scale: float | None = None,
  control_hz: float = 50.0,
  physics_hz: float = 250.0,
  prepared_alpha: float | None = None,
) -> Any:
  """Shared physical scene for raw actor and controller sequence evaluation.

  ``nominal`` has exact placement, straight caster and unrandomized hardware.
  ``prepared`` retains upstream play-mode hardware spread, but uses a declared
  parking envelope (XY +-1 cm, yaw +-.05 rad, caster +-15 degrees). ``upstream``
  retains the entire upstream board-placement and caster-angle distribution and
  is a stress test, not a promised arbitrary-caster deployment envelope.

  All episodes have no autoreset, terminal reset or scripted teleport. The
  reference clock must also be clamped using ``install_clamped_motion_clock``
  after the one initial reset, or disabled by a controller with its own clock.
  """
  from mjlab.tasks.tracking.config.pupper.skate_mount_env_cfg import (
    SKATE_MOUNT_MOTION,
    pupper_skate_mount_tracking_env_cfg,
  )
  from mjlab.tasks.tracking.mdp.commands import MotionCommandCfg

  if profile not in {"nominal", "prepared", "upstream"}:
    raise ValueError(f"unknown evaluation profile {profile!r}")
  if control_hz <= 0 or physics_hz <= 0:
    raise ValueError("positive control and physics frequencies required")
  decimation = round(physics_hz / control_hz)
  if abs(physics_hz / control_hz - decimation) > 1e-8:
    raise ValueError("physics_hz must be an integer multiple of control_hz")
  cfg = pupper_skate_mount_tracking_env_cfg(
    motion_file=motion_file or SKATE_MOUNT_MOTION,
    play=True,
  )
  cfg.scene.num_envs, cfg.seed = num_envs, seed
  cfg.auto_reset = False
  cfg.episode_length_s = 1e9
  cfg.terminations = {}
  cfg.rewards = {}
  cfg.metrics = {}
  cfg.observations["actor"].enable_corruption = False
  cfg.sim.mujoco.timestep = 1 / physics_hz
  cfg.decimation = decimation
  robot = cfg.scene.entities["robot"]
  if robot.articulation is None:
    raise ValueError("robot articulation missing")
  # Keep the trained 16 ms physical motor delay as closely as the selected
  # physics grid allows. 52/520 Hz realizes 8/520 = 15.385 ms, disclosed.
  delay_steps = round(0.016 * physics_hz)
  robot.articulation = dataclasses.replace(
    robot.articulation,
    actuators=tuple(
      dataclasses.replace(a, delay_min_lag=delay_steps, delay_max_lag=delay_steps)
      for a in robot.articulation.actuators
    ),
  )
  motion = cast(MotionCommandCfg, cfg.commands["motion"])
  motion.pose_range, motion.velocity_range = {}, {}
  motion.joint_position_range = (0.0, 0.0)
  motion.sampling_mode = "start"
  motion.resampling_time_range = (1e9, 1e9)
  cfg.events.pop("push_robot", None)
  if profile == "nominal":
    cfg.events = {
      n: cfg.events[n] for n in ("reset_board", "reset_caster_swivel", "pd_gains")
    }
    # Expands gain fields for the controller's later init/fade gain changes,
    # while leaving nominal gains unchanged at startup.
    cfg.events["pd_gains"].params.update(kp_range=(1.0, 1.0), kd_range=(1.0, 1.0))
    for key in ("x_range", "y_range", "yaw_range"):
      cfg.events["reset_board"].params[key] = (0.0, 0.0)
    cfg.events["reset_caster_swivel"].params["position_range"] = (0.0, 0.0)
  elif profile == "prepared":
    cfg.events["reset_board"].params.update(
      x_range=(-0.01, 0.01),
      y_range=(-0.01, 0.01),
      yaw_range=(-0.05, 0.05),
    )
    cfg.events["reset_caster_swivel"].params["position_range"] = (
      -np.pi / 12,
      np.pi / 12,
    )
  for key, value in (
    ("x_range", board_x),
    ("y_range", board_y),
    ("yaw_range", board_yaw),
  ):
    if value is not None:
      cfg.events["reset_board"].params[key] = (value, value)
  if caster_angle is not None:
    cfg.events["reset_caster_swivel"].params["position_range"] = (
      caster_angle,
      caster_angle,
    )
  if wheel_drag_scale is not None:
    from mjlab.tasks.pupper_skate.pupper_skate_split_env_cfg import (
      pupper_skate_split_caster_env_cfg,
    )

    event = pupper_skate_split_caster_env_cfg(play=True, layout="single").events[
      "wheel_drag"
    ]
    event.params = {**event.params, "scale_range": (wheel_drag_scale, wheel_drag_scale)}
    cfg.events["wheel_drag"] = event
  if prepared_alpha is not None:
    from skateboard.caster_mount.prepared_contraction import (
      configure_prepared_contraction,
    )

    if any(
      x is not None
      for x in (board_x, board_y, board_yaw, caster_angle, wheel_drag_scale)
    ):
      raise ValueError(
        "prepared contraction cannot be combined with placement/drag overrides"
      )
    configure_prepared_contraction(cfg, prepared_alpha, profile)
  return cfg


def install_clamped_motion_clock(env: Any) -> Any:
  """Advance reference frames and hold the last, without any state resampling.

  Only valid at the reference's own 50 Hz cadence. Controller simulation at a
  different cadence must sample the reference by elapsed time itself.
  """
  cmd = env.command_manager.get_term("motion")
  cmd.time_left.fill_(1e9)

  def update() -> None:
    cmd.time_steps.add_(1).clamp_(max=cmd.motion.time_step_total - 1)
    cmd.update_relative_body_poses()

  cmd._update_command = update
  return cmd


def _hash(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_export_contract(policy: dict[str, Any], env: Any) -> None:
  """Reject an export whose deployment semantics differ from this evaluation."""
  from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import (
    PUPPER_ACTION_SCALE,
    PUPPER_KD,
    PUPPER_KP,
  )
  from mjlab.tasks.tracking.config.pupper.export_trick import TRICK_OBS_COMPONENTS

  expected_spec = {
    "frame_order": "newest_first",
    "history": 1,
    "components": [{"name": name, "size": size} for name, size in TRICK_OBS_COMPONENTS],
  }
  if (
    policy.get("single_observation_size") != 69
    or policy.get("observation_history") != 1
    or policy.get("obs_spec") != expected_spec
  ):
    raise ValueError("exported actor observation contract differs from tracking task")
  for key, expected in (
    ("kp", PUPPER_KP),
    ("kd", PUPPER_KD),
    ("action_scale", PUPPER_ACTION_SCALE),
  ):
    if not np.isclose(policy.get(key, float("nan")), expected, rtol=0, atol=1e-6):
      raise ValueError(f"exported {key} differs from tracking task")
  robot = env.scene["robot"]
  for key, expected in (
    ("default_joint_pos", robot.data.default_joint_pos[0]),
    ("joint_lower_limits", robot.data.joint_pos_limits[0, :, 0]),
    ("joint_upper_limits", robot.data.joint_pos_limits[0, :, 1]),
  ):
    actual = np.asarray(policy.get(key, []), dtype=float)
    expected_array = expected.detach().cpu().numpy()
    if actual.shape != expected_array.shape or not np.allclose(
      actual, expected_array, rtol=0, atol=1e-6
    ):
      raise ValueError(f"exported {key} differs from tracking task")
  cmd = env.command_manager.get_term("motion")
  motion = cmd.motion
  trick = policy.get("trick", {})
  frames, fps = int(motion.time_step_total), round(1 / env.step_dt)
  if (
    trick.get("name") != "skate_mount"
    or trick.get("frames") != frames
    or trick.get("fps") != fps
    or not np.isclose(
      trick.get("duration_s", float("nan")), frames / fps, rtol=0, atol=1e-6
    )
  ):
    raise ValueError(
      "exported motion identity or timing differs from corrected reference"
    )
  for key, expected in (
    ("joint_pos", motion.joint_pos),
    ("joint_vel", motion.joint_vel),
    ("anchor_quat_wxyz", motion.body_quat_w[:, cmd.motion_anchor_body_index]),
  ):
    actual = np.asarray(policy.get("motion", {}).get(key, []), dtype=float)
    expected_array = expected.detach().cpu().numpy()
    if actual.shape != expected_array.shape or not np.allclose(
      actual, expected_array, rtol=0, atol=6e-7
    ):
      raise ValueError(f"exported motion {key} differs from corrected reference")


def _source() -> dict[str, Any]:
  root = Path(__file__).resolve().parents[2]
  provenance = root / "SOURCE_PROVENANCE.json"
  if provenance.exists():
    return {
      "archive_provenance": json.loads(provenance.read_text()),
      "provenance_sha256": _hash(provenance),
    }

  def git(*args: str) -> str:
    return subprocess.check_output(
      ["git", *args], cwd=root, text=True, stderr=subprocess.DEVNULL
    ).strip()

  try:
    return {"head": git("rev-parse", "HEAD"), "dirty_status": git("status", "--short")}
  except (OSError, subprocess.CalledProcessError):
    return {
      "head": None,
      "provenance_missing": True,
      "evaluate_source_sha256": _hash(Path(__file__).resolve()),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
  import torch

  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.envs.mdp.actions.actions import JointPositionAction
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.pupper.export import json_forward
  from mjlab.tasks.tracking.config.pupper.native_actor import configure_native_actor
  from mjlab.tasks.tracking.config.pupper.rl_cfg import pupper_tracking_ppo_runner_cfg
  from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner

  wall, cpu = time.monotonic(), time.process_time()
  cfg = build_eval_env_cfg(
    num_envs=args.num_envs,
    seed=args.seed,
    profile=args.profile,
    board_x=args.board_x,
    board_y=args.board_y,
    board_yaw=args.board_yaw,
    caster_angle=args.caster_angle,
    wheel_drag_scale=args.wheel_drag_scale,
    prepared_alpha=getattr(args, "prepared_alpha", None),
  )
  device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  output = Path(args.output)
  output.mkdir(parents=True, exist_ok=False)
  env = None
  acc = None
  trace: dict[str, list[Any]] = {}
  contraction = None
  try:
    policy_path = Path(args.policy) if args.policy else None
    rl_cfg = pupper_tracking_ppo_runner_cfg()
    native_hidden_dims = None
    if policy_path is not None and policy_path.suffix != ".json":
      native_hidden_dims = configure_native_actor(rl_cfg, policy_path)
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    if getattr(args, "prepared_alpha", None) is not None:
      from skateboard.caster_mount.prepared_contraction import (
        apply_prepared_contraction,
      )

      contraction = apply_prepared_contraction(env)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=rl_cfg.clip_actions)
    cmd = install_clamped_motion_clock(env)
    install_physics_monitor(env)
    if args.reference:
      action_term = cast(JointPositionAction, env.action_manager.get_term("joint_pos"))

      def reference_inference(_obs):
        return (cmd.joint_pos - action_term.offset) / action_term.scale

      inference = reference_inference
      policy_kind = "scripted_reference_not_learned"
    elif policy_path is not None and policy_path.suffix == ".json":
      policy = json.loads(policy_path.read_text())
      validate_export_contract(policy, env)

      def json_inference(obs):
        return torch.as_tensor(
          json_forward(policy, obs["actor"].detach().cpu().numpy()),
          device=device,
          dtype=torch.float32,
        )

      inference = json_inference
      policy_kind = "exported_json"
    elif policy_path is not None:
      runner = MotionTrackingOnPolicyRunner(
        wrapped, dataclasses.asdict(rl_cfg), device=device
      )
      runner.load(
        str(policy_path), load_cfg={"actor": True}, strict=True, map_location=device
      )
      inference = runner.get_inference_policy(device=device)
      policy_kind = "native_checkpoint"
    else:
      raise ValueError("one of --reference or --policy is required")
    acc = SequenceAccumulator(env.num_envs, env.step_dt)
    obs = wrapped.get_observations()
    mount_steps = cmd.motion.time_step_total - 1
    hold_steps = round(args.hold_s / env.step_dt)
    initial = snapshot_env(env)
    for name in ("qpos", "qvel", "board_position", "robot_position"):
      trace[name] = [initial[name]]
    trace["time_s"], trace["phase"] = [0.0], ["initial"]
    with torch.inference_mode():
      for step in range(mount_steps + hold_steps):
        action = inference(obs)
        obs, _reward, done, _extra = wrapped.step(action)
        m = snapshot_env(env)
        phase = "mount" if step < mount_steps else "hold"
        time_s = (step + 1) * env.step_dt
        acc.add(time_s, phase, m, reset=done.detach().cpu().numpy().astype(bool))
        trace["time_s"].append(time_s)
        trace["phase"].append(phase)
        for name in ("qpos", "qvel", "board_position", "robot_position"):
          trace[name].append(m[name])
        for name in (
          "deck_contacts",
          "ground_contacts",
          "offset_error",
          "yaw_error",
          "joint_rms",
          "body_tilt",
          "body_collision",
          "torque_use",
          "robot_speed",
          "board_speed",
          "robot_angular_speed",
          "board_angular_speed",
          "joint_pos",
          "joint_vel",
          "joint_limits",
          "board_tilt",
          "robot_tilt",
          "physics_joint_limit_ever",
          "physics_nonfinite_ever",
        ):
          trace.setdefault(name, []).append(m[name])
        trace.setdefault("action", []).append(action.detach().cpu().numpy())
        if acc.nonfinite_ever.any():
          break
    report = acc.summarize()
    report.update(
      task=TASK,
      policy_kind=policy_kind,
      profile=args.profile,
      seed=args.seed,
      native_actor_hidden_dims=native_hidden_dims,
      policy=str(policy_path) if policy_path else None,
      policy_sha256=_hash(policy_path) if policy_path else None,
      motion_sha256=_hash(Path(cfg.commands["motion"].motion_file)),
      source=_source(),
      device=device,
      evaluator_sha256=_hash(Path(__file__).resolve()),
      metrics_sha256=_hash(Path(__file__).with_name("metrics.py")),
      control_hz=1 / env.step_dt,
      physics_hz=1 / env.physics_dt,
      reference_frames=cmd.motion.time_step_total,
      final_motion_frame=cmd.time_steps.detach().cpu().tolist(),
      evaluation_scope="raw_actor_full_floor_start_and_terminal_hold; excludes button sequence",
      requested_overrides={
        k: getattr(args, k)
        for k in ("board_x", "board_y", "board_yaw", "caster_angle", "wheel_drag_scale")
      },
      costs={
        "wall_seconds": time.monotonic() - wall,
        "process_cpu_seconds": time.process_time() - cpu,
        "control_samples": acc.steps * env.num_envs,
        "physics_steps": int(acc.physics_samples.sum()),
        "nn_samples": 0 if args.reference else acc.steps * env.num_envs,
      },
    )
    if contraction is not None:
      report["prepared_contraction"] = contraction
      report["base_profile"] = args.profile
      if contraction["alpha"] < 1:
        report["profile"] = "prepared_contracted"
    np.savez_compressed(
      output / "trace.npz",
      **cast(dict[str, Any], {k: np.asarray(v) for k, v in trace.items()}),
    )
    (output / "report.json").write_text(
      json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(
      json.dumps(
        {
          "pass": report["pass"],
          "passed": report["passed"],
          "trials": report["trials"],
          "report": str(output / "report.json"),
          "failure_reasons": report["failure_reasons"],
        }
      )
    )
    return report
  except Exception as error:
    receipt: dict[str, Any] = {
      "runtime_error": type(error).__name__,
      "message": str(error),
      "scientific_result": False,
      "seed": args.seed,
      "profile": args.profile,
      "costs": {
        "wall_seconds": time.monotonic() - wall,
        "process_cpu_seconds": time.process_time() - cpu,
        "completed_control_samples": 0 if acc is None else acc.steps * args.num_envs,
        "completed_physics_steps": 0
        if env is None
        else (
          getattr(env, "_caster_physics_monitor", {}).get("samples", 0) * args.num_envs
        ),
      },
    }
    if getattr(args, "prepared_alpha", None) is not None:
      receipt["prepared_alpha"] = args.prepared_alpha
      receipt["prepared_contraction"] = contraction
    if trace:
      try:
        np.savez_compressed(
          output / "partial_trace.npz",
          **cast(dict[str, Any], {k: np.asarray(v) for k, v in trace.items()}),
        )
        receipt["partial_trace"] = "partial_trace.npz"
      except Exception as trace_error:
        receipt["partial_trace_error"] = repr(trace_error)
    (output / "runtime_error.json").write_text(json.dumps(receipt, indent=2) + "\n")
    raise
  finally:
    if env is not None:
      env.close()


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  source = parser.add_mutually_exclusive_group(required=True)
  source.add_argument("--policy")
  source.add_argument("--reference", action="store_true")
  parser.add_argument(
    "--profile", choices=("nominal", "prepared", "upstream"), default="nominal"
  )
  parser.add_argument("--seed", type=int, default=43)
  parser.add_argument("--num-envs", type=int, default=1)
  parser.add_argument("--hold-s", type=float, default=3.0)
  parser.add_argument("--board-x", type=float)
  parser.add_argument("--board-y", type=float)
  parser.add_argument("--board-yaw", type=float)
  parser.add_argument("--caster-angle", type=float)
  parser.add_argument("--wheel-drag-scale", type=float)
  parser.add_argument(
    "--prepared-alpha",
    type=float,
    help="Optional [0,1] contraction toward nominal; development worlds only",
  )
  parser.add_argument("--device")
  parser.add_argument("--output", required=True)
  args = parser.parse_args()
  if args.prepared_alpha is not None:
    from skateboard.caster_mount.prepared_contraction import validate_development_seed

    try:
      validate_development_seed(args.seed)
    except ValueError as error:
      parser.error(str(error))
  if args.num_envs < 1 or args.hold_s < CRITERIA.minimum_hold_s:
    parser.error("num-envs must be positive and hold-s must be at least 3")
  try:
    report = run(args)
  except Exception as error:
    # Distinguish a real physical failure (exit 1, valid report) from a broken
    # evaluation/runtime (exit 2). The batch may continue past the former only.
    traceback.print_exc()
    print(json.dumps({"runtime_error": type(error).__name__, "message": str(error)}))
    raise SystemExit(2) from error
  raise SystemExit(0 if report["pass"] else 1)


if __name__ == "__main__":
  main()
