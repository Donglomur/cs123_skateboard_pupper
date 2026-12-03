"""Nominal PPO starts reconstructed from a measured controller prefix.

This is training-only state initialization, never a robot actor input or a
physical qualification shortcut. A single saved BC-controller boundary is
used without added pose noise. The motor target queue is reconstructible;
solver warm-start and noisy IMU history are absent, explicitly recorded.

Extracting a bank reads existing artifacts only; it runs no inference/physics:
  python -m skateboard.caster_mount.prepared_entry \
    --controller-dir /results/bc_controller_cpu_s43 --output /results/entry.npz
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from skateboard.caster_mount.controller_runtime import yaw

from mjlab.envs.mdp.actions.actions import JointPositionAction
from mjlab.tasks.tracking.mdp.commands import MotionCommand, MotionCommandCfg
from mjlab.utils.lab_api.math import quat_apply, quat_mul

CONTRACT = "caster_prepared_entry_v1"
JOINT_NAMES = tuple(
  f"leg_{leg}_{joint}"
  for leg in ("front_r", "front_l", "back_r", "back_l")
  for joint in (1, 2, 3)
)
ARRAY_SHAPES = {
  "qpos": (1, 32),
  "qvel": (1, 30),
  "joint_target": (1, 12),
  "action_history": (1, 3, 12),
  "yaw_offset": (1,),
}


def file_sha256(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def model_layout(model) -> dict:
  """Structural validation; no forward kinematics or simulation."""
  return {
    "nq": int(model.nq),
    "nv": int(model.nv),
    "joints": [
      {
        "name": model.joint(i).name,
        "type": int(model.jnt_type[i]),
        "qposadr": int(model.jnt_qposadr[i]),
        "dofadr": int(model.jnt_dofadr[i]),
      }
      for i in range(model.njnt)
    ],
  }


def read_bank(path: Path) -> tuple[dict, dict[str, np.ndarray]]:
  with np.load(path, allow_pickle=False) as data:
    meta = json.loads(str(data["metadata_json"].item()))
    arrays = {
      key: np.asarray(data[key], dtype=np.float32).copy() for key in ARRAY_SHAPES
    }
  if meta.get("contract") != CONTRACT or meta.get("profile") != "nominal":
    raise ValueError("Expected a nominal caster prepared-entry bank")
  for key, shape in ARRAY_SHAPES.items():
    if arrays[key].shape != shape or not np.isfinite(arrays[key]).all():
      raise ValueError(f"Invalid prepared-entry {key}: expected finite {shape}")
  if tuple(meta["joint_names"]) != JOINT_NAMES or meta["reference_frame"] != 0:
    raise ValueError("Prepared entry must have canonical joints at reference frame0")
  if meta["source_control_hz"] != 52 or meta["source_physics_hz"] != 520:
    raise ValueError("Prepared bank must come from the deployed controller profile")
  if meta["kp"] != 5.5 or meta["kd"] != 0.25 or meta["action_scale"] != 0.75:
    raise ValueError("Prepared bank changed the frozen gain/action contract")
  if meta["source_actuator_lag"] + 1 > meta["source_decimation"]:
    raise ValueError("Source motor queue cannot be reconstructed from one held target")
  return meta, arrays


def extract_controller_entry(controller_dir: Path, output: Path) -> dict:
  """Save the actual candidate's post-fade state and auditable missing-state list."""
  import mujoco

  controller_dir, output = Path(controller_dir), Path(output)
  if output.exists():
    raise FileExistsError(f"Refusing to replace prepared entry: {output}")
  report_path = controller_dir / "report.json"
  report = json.loads(report_path.read_text())
  if (
    report["profile"] != "nominal" or report["mount_kind"] != "learned_exported_policy"
  ):
    raise ValueError("Only an actual learned nominal controller prefix is supported")
  if report["failure"] is not None or not report["no_reset_after_initialization"]:
    raise ValueError("Cannot extract from an incomplete/reset controller run")
  if report["control_hz"] != 52 or report["physics_hz"] != 520:
    raise ValueError("Expected the actual52Hz controller profile")
  for name in ("trace.npz", "template_model.mjb", "model_fields.npz"):
    if file_sha256(controller_dir / name) != report["artifacts"][name]["sha256"]:
      raise ValueError(f"Changed controller artifact: {name}")
  policy_path = Path(report["policies"]["mount"]["path"])
  if file_sha256(policy_path) != report["policies"]["mount"]["sha256"]:
    raise ValueError("Source mount policy has changed")
  policy = json.loads(policy_path.read_text())
  layout = model_layout(
    mujoco.MjModel.from_binary_path(str(controller_dir / "template_model.mjb"))
  )
  if layout["nq"] != 32 or layout["nv"] != 30:
    raise ValueError("Unexpected caster scene state dimensions")
  free_joints = [j for j in layout["joints"] if j["type"] == 0]
  if [j["qposadr"] for j in free_joints] != [0, 19]:
    raise ValueError("Expected robot and caster-board free joints in saved scene")
  with np.load(controller_dir / "trace.npz", allow_pickle=False) as trace:
    times = trace["time_s"]

    def boundary(seconds):
      indices = np.flatnonzero(np.isclose(times, seconds, atol=1e-9, rtol=0))
      if len(indices) != 1:
        raise ValueError(f"Missing exact controller boundary at {seconds}s")
      return int(indices[0])

    index = boundary(report["timeline_s"]["mount_motion_start"])
    latch_index = boundary(report["timeline_s"]["circle"] + 2.0)
    if (
      index < 2
      or trace["controller_stage"][index] != "fade"
      or trace["motion_frame"][index] != 0
    ):
      raise ValueError(
        "Expected the last fade control, immediately before active frame0"
      )
    if trace["physics_joint_limit_ever"][index] or np.any(
      trace["body_collision"][: index + 1]
    ):
      raise ValueError("The captured prefix already violates physical criteria")
    if not np.all(np.isfinite(trace["qpos"][: index + 1])):
      raise ValueError("The captured prefix contains nonfinite state")
    if not np.allclose(trace["initial_qpos"][:2], 0.0, atol=1e-7):
      raise ValueError(
        "Extractor currently requires the source environment origin at XY0"
      )
    yaw_offset = yaw(trace["qpos"][latch_index, 3:7]) - yaw(
      np.asarray(policy["motion"]["anchor_quat_wxyz"][0])
    )
    arrays = {
      "qpos": trace["qpos"][index : index + 1].copy(),
      "qvel": trace["qvel"][index : index + 1].copy(),
      "joint_target": trace["joint_target"][index : index + 1].copy(),
      "action_history": trace["faded_action"][[index, index - 1, index - 2]][
        None
      ].copy(),
      "yaw_offset": np.asarray([yaw_offset], dtype=np.float32),
    }
  meta = {
    "contract": CONTRACT,
    "profile": "nominal",
    "entries": 1,
    "scope": "candidate-consistent loaded starting-state distribution; not bitwise continuation",
    "source_report_sha256": file_sha256(report_path),
    "source_trace_sha256": report["artifacts"]["trace.npz"]["sha256"],
    "source_policy_sha256": report["policies"]["mount"]["sha256"],
    "source_model_sha256": report["artifacts"]["template_model.mjb"]["sha256"],
    "source_model_fields_sha256": report["artifacts"]["model_fields.npz"]["sha256"],
    "source_control_hz": report["control_hz"],
    "source_physics_hz": report["physics_hz"],
    "source_decimation": report["decimation"],
    "source_actuator_lag": report["actuator_delay_steps"],
    "source_boundary_s": report["timeline_s"]["mount_motion_start"],
    "yaw_capture_s": report["timeline_s"]["circle"] + 2.0,
    "source_environment_origin": [0.0, 0.0, 0.0],
    "reference_frame": 0,
    "joint_names": list(JOINT_NAMES),
    "layout": layout,
    "default_joint_pos": policy["default_joint_pos"],
    "joint_lower_limits": policy["joint_lower_limits"],
    "joint_upper_limits": policy["joint_upper_limits"],
    "kp": policy["kp"],
    "kd": policy["kd"],
    "action_scale": policy["action_scale"],
    "motion_joint_pos_sha256": hashlib.sha256(
      np.asarray(policy["motion"]["joint_pos"], dtype=np.float32).tobytes()
    ).hexdigest(),
    "motor_history": "all lag+1 slots equal the previous held target",
    "missing_state": ["qacc_warmstart", "noisy_IMU_delay_history", "RNG_state"],
    "missing_state_handling": "normal solver reset; sensor histories backfill first newly computed observation",
    "training_cadence": "transfer52Hz physical boundary into50Hz training; not cadence parity",
  }
  output.parent.mkdir(parents=True, exist_ok=True)
  with output.open("xb") as stream:
    np.savez_compressed(
      stream,
      **cast(dict[str, Any], arrays),
      metadata_json=np.asarray(json.dumps(meta, sort_keys=True)),
    )
  read_bank(output)
  return {"bank_sha256": file_sha256(output), **meta}


@torch.inference_mode()
def restore_constant_motor_history(
  delay, env_ids: torch.Tensor, target: torch.Tensor
) -> None:
  """Restore selected rows without appending or moving the shared ring pointer."""
  if delay.min_lag != delay.max_lag:
    raise ValueError("Prepared entry requires fixed motor delay")
  ring = delay._buffer
  target = target.to(device=delay.device)
  if target.ndim != 2 or target.shape[0] != len(env_ids):
    raise ValueError("Motor target must contain exactly the selected environment rows")
  if ring._buffer is None:
    # Allocate only; append() would advance all live environments' history.
    # It must remain mutable by ordinary env.reset() calls outside inference mode.
    with torch.inference_mode(False):
      ring._buffer = torch.zeros(
        (ring.max_length, ring.batch_size, target.shape[1]),
        device=delay.device,
        dtype=target.dtype,
      )
  if ring._buffer.shape[2:] != target.shape[1:]:
    raise ValueError("Motor delay target width mismatch")
  ring._buffer[:, env_ids] = target.unsqueeze(0)
  ring._num_pushes[env_ids] = ring.max_length
  delay._current_lags[env_ids] = delay.max_lag
  delay._step_count[env_ids] = 0


@torch.inference_mode()
def advance_reference_frames(time_steps, fresh, max_frame: int) -> None:
  """The post-reset compute exposes frame0; subsequent calls advance normally."""
  time_steps[~fresh] = (time_steps[~fresh] + 1).clamp(max=max_frame)
  fresh.zero_()


@dataclass(kw_only=True)
class PreparedEntryMotionCommandCfg(MotionCommandCfg):
  bank_path: str

  def build(self, env):
    return PreparedEntryMotionCommand(self, env)


class PreparedEntryMotionCommand(MotionCommand):
  """Same motion/69 inputs with nominal, measured episode-boundary starts."""

  def __init__(self, cfg: PreparedEntryMotionCommandCfg, env):
    super().__init__(cfg, env)
    self.entry_metadata, arrays = read_bank(Path(cfg.bank_path))
    if model_layout(env.sim.mj_model) != self.entry_metadata["layout"]:
      raise ValueError("Prepared entry model joint layout differs from training scene")
    actual_motion = self.motion.joint_pos.detach().cpu().numpy().astype(np.float32)
    if (
      hashlib.sha256(actual_motion.tobytes()).hexdigest()
      != self.entry_metadata["motion_joint_pos_sha256"]
    ):
      raise ValueError("Prepared entry belongs to a different motion reference")
    self.entry = {k: torch.as_tensor(v, device=self.device) for k, v in arrays.items()}
    self._entry_fresh = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
    self._entry_yaw = torch.zeros(self.num_envs, 4, device=self.device)
    self._entry_yaw[:, 0] = torch.cos(self.entry["yaw_offset"][0] / 2)
    self._entry_yaw[:, 3] = torch.sin(self.entry["yaw_offset"][0] / 2)
    self._free_position_addresses = [
      j["qposadr"] for j in self.entry_metadata["layout"]["joints"] if j["type"] == 0
    ]

  @property
  def anchor_quat_w(self):
    q = super().anchor_quat_w
    return quat_mul(self._entry_yaw, q) if hasattr(self, "_entry_yaw") else q

  @property
  def body_quat_w(self):
    q = super().body_quat_w
    if not hasattr(self, "_entry_yaw"):
      return q
    return quat_mul(self._entry_yaw[:, None, :].expand_as(q), q)

  @property
  def body_pos_w(self):
    p = self.motion.body_pos_w[self.time_steps]
    if hasattr(self, "_entry_yaw"):
      p = quat_apply(self._entry_yaw[:, None, :].expand(-1, p.shape[1], -1), p)
    return p + self._env.scene.env_origins[:, None, :]

  @property
  def anchor_pos_w(self):
    return self.body_pos_w[:, self.motion_anchor_body_index]

  @property
  def body_lin_vel_w(self):
    v = super().body_lin_vel_w
    return quat_apply(self._entry_yaw[:, None, :].expand(-1, v.shape[1], -1), v)

  @property
  def body_ang_vel_w(self):
    v = super().body_ang_vel_w
    return quat_apply(self._entry_yaw[:, None, :].expand(-1, v.shape[1], -1), v)

  @property
  def anchor_lin_vel_w(self):
    return self.body_lin_vel_w[:, self.motion_anchor_body_index]

  @property
  def anchor_ang_vel_w(self):
    return self.body_ang_vel_w[:, self.motion_anchor_body_index]

  @torch.inference_mode()
  def _resample_command(self, env_ids):
    # Called by command.reset after normal scene/action/observation resets.
    # Do not call super: it writes the reference pose and clears the motor queue.
    term = cast(JointPositionAction, self._env.action_manager.get_term("joint_pos"))
    names = tuple(self.robot.joint_names[i] for i in term._target_ids)
    if names != JOINT_NAMES or torch.any(self.robot.data.encoder_bias[env_ids] != 0):
      raise ValueError(
        "Prepared nominal reset requires canonical joints and zero encoder bias"
      )
    expected_default = torch.as_tensor(
      self.entry_metadata["default_joint_pos"], device=self.device
    )
    if not torch.allclose(
      cast(torch.Tensor, term.offset)[env_ids],
      expected_default.expand(len(env_ids), -1),
      atol=1e-6,
    ):
      raise ValueError("Prepared entry default pose differs from action offset")
    if float(term.scale) != self.entry_metadata["action_scale"]:
      raise ValueError("Prepared entry action scale changed")
    qpos = self.entry["qpos"].expand(len(env_ids), -1).clone()
    origins = self._env.scene.env_origins[env_ids]
    for address in self._free_position_addresses:
      qpos[:, address : address + 3] += origins
    self._env.sim.data.qpos[env_ids] = qpos
    self._env.sim.data.qvel[env_ids] = self.entry["qvel"]
    history = self.entry["action_history"][0]
    manager = self._env.action_manager
    manager._action[env_ids] = history[0]
    manager._prev_action[env_ids] = history[1]
    manager._prev_prev_action[env_ids] = history[2]
    term._raw_actions[env_ids] = history[0]
    term._processed_actions[env_ids] = self.entry["joint_target"]
    target = self.entry["joint_target"].expand(len(env_ids), -1)
    self.robot.data.joint_pos_target[env_ids[:, None], term._target_ids] = target
    builtin = self.robot._builtin_group
    if builtin is None or not builtin._delayed_groups:
      raise ValueError("Prepared entry requires delayed builtin position actuators")
    for group in builtin._delayed_groups:
      if (
        group.target_attr != "joint_pos_target"
        or group.max_lag + 1 > self._env.cfg.decimation
      ):
        raise ValueError("Unsupported prepared-entry motor group or lag")
      restore_constant_motor_history(
        group.delay_buffer,
        env_ids,
        self.robot.data.joint_pos_target[env_ids[:, None], group.target_ids],
      )
    self.time_steps[env_ids] = 0
    self._entry_fresh[env_ids] = True
    # The standard env reset then writes held targets, forward(), sense(), obs.

  def _update_command(self):
    advance_reference_frames(
      self.time_steps, self._entry_fresh, self.motion.time_step_total - 1
    )
    self.update_relative_body_poses()


def configure_prepared_entry(cfg, bank_path: Path) -> dict:
  """Require an explicitly nominal config; change only reset command/clock/duration."""
  bank_path = Path(bank_path).expanduser().resolve()
  meta, _ = read_bank(bank_path)
  allowed = {"reset_board", "reset_caster_swivel", "pd_gains"}
  if set(cfg.events) != allowed:
    raise ValueError(
      "Prepared entry requires explicit nominal events; hardware DR/pushes are not supported"
    )
  board = cfg.events["reset_board"].params
  if any(
    tuple(board.get(k, (0, 0))) != (0, 0) for k in ("x_range", "y_range", "yaw_range")
  ):
    raise ValueError(
      "Prepared entry cannot silently overwrite board-placement randomization"
    )
  if tuple(cfg.events["reset_caster_swivel"].params["position_range"]) != (0, 0):
    raise ValueError("Prepared entry cannot silently overwrite caster randomization")
  gains = cfg.events["pd_gains"].params
  if any(tuple(gains[k]) != (1, 1) for k in ("kp_range", "kd_range")):
    raise ValueError("Prepared entry requires nominal gains")
  motion = cfg.commands["motion"]
  if (
    motion.pose_range
    or motion.velocity_range
    or tuple(motion.joint_position_range) != (0, 0)
  ):
    raise ValueError(
      "Prepared entry cannot silently overwrite motion reset perturbations"
    )
  if abs(cfg.sim.mujoco.timestep - 0.004) > 1e-10 or cfg.decimation != 5:
    raise ValueError("Prepared-entry training is explicitly50Hz/250Hz")
  actor_terms = tuple(cfg.observations["actor"].terms)
  if actor_terms != (
    "command",
    "motion_anchor_ori_b",
    "base_ang_vel",
    "joint_pos",
    "joint_vel",
    "actions",
  ):
    raise ValueError("Prepared entry requires unchanged69-input actor observations")
  kwargs = {f.name: getattr(motion, f.name) for f in fields(MotionCommandCfg)}
  kwargs.update(resampling_time_range=(1e9, 1e9), sampling_mode="start")
  cfg.commands["motion"] = PreparedEntryMotionCommandCfg(
    **kwargs, bank_path=str(bank_path)
  )
  # 15 seconds of motion then3 seconds holding the final frame, never wrapping.
  cfg.episode_length_s = 18.0
  return {
    "contract": CONTRACT,
    "bank_sha256": file_sha256(bank_path),
    "source_policy_sha256": meta["source_policy_sha256"],
    "source_trace_sha256": meta["source_trace_sha256"],
    "source_control_hz": 52,
    "control_hz": 50,
    "physics_hz": 250,
    "episode_length_s": 18.0,
    "reference_initial_frame": 0,
    "reference_terminal_frame_clamped": True,
    "pose_randomization": False,
    "missing_state": meta["missing_state"],
    "scope": meta["scope"],
    "actor_sensor_corruption": bool(cfg.observations["actor"].enable_corruption),
    "sensor_history_initialization": meta["missing_state_handling"],
  }


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--controller-dir", type=Path, required=True)
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args(argv)
  print(
    json.dumps(extract_controller_entry(args.controller_dir, args.output), indent=2)
  )


if __name__ == "__main__":
  main()
