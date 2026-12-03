"""Independent physical checks for continuous caster-board mount and ride.

No training reward or termination is used as evidence of success. The strict
stationary mount bounds are retained from the original physical audit; riding
instead uses the existing ride audit's contact and speed criteria. Call
``install_physics_monitor`` before stepping to check hard limits and torque at
every physics substep, and ``snapshot_env`` after a control step.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Criteria:
  version: str = "caster_mount_physical_v1"
  joint_limit_tolerance_rad: float = 1e-4
  torque_saturation_threshold: float = 0.95
  maximum_saturated_fraction: float = 0.05
  minimum_hold_s: float = 3.0
  terminal_ready_dwell_s: float = 1.5
  maximum_mount_yaw_rad: float = 0.08
  maximum_mount_x_m: float = 0.04
  maximum_mount_y_m: float = 0.025
  maximum_mount_joint_rms_rad: float = 0.3
  maximum_mount_tilt_rad: float = 0.15
  maximum_robot_speed_mps: float = 0.10
  maximum_board_speed_mps: float = 0.08
  maximum_angular_speed_radps: float = 0.3
  maximum_board_tilt_rad: float = 0.35
  maximum_robot_tilt_rad: float = 0.6
  minimum_ride_s: float = 10.0
  minimum_deck_contact_fraction: float = 0.9
  minimum_speed_ratio: float = 0.7
  maximum_speed_ratio: float = 1.3


CRITERIA = Criteria()


def _numpy(value: Any) -> np.ndarray:
  if hasattr(value, "detach"):
    value = value.detach().cpu().numpy()
  return np.asarray(value).copy()


def _finite_list(value: np.ndarray) -> list[float | None]:
  return [float(v) if np.isfinite(v) else None for v in value]


def install_physics_monitor(env: Any, *, record_joint_margin: bool = False) -> None:
  """Collect q-limit, finite-state and saturation evidence every substep.

  Only the original physics step mutates the simulation. Counters live on the
  simulation device and are copied to the CPU with the normal snapshots.
  """
  import torch

  from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import (
    JOINT_NAMES,
    PUPPER_EFFORT_LIMIT,
  )

  if hasattr(env, "_caster_physics_monitor"):
    if (
      record_joint_margin and "minimum_joint_margin" not in env._caster_physics_monitor
    ):
      raise ValueError("Cannot add joint-margin recording after monitor installation")
    return
  robot = env.scene["robot"]
  state: dict[str, Any] = {
    "samples": 0,
    "saturated": torch.zeros(env.num_envs, device=env.device, dtype=torch.long),
    "joint_limit": torch.zeros(env.num_envs, device=env.device, dtype=torch.bool),
    "nonfinite": torch.zeros(env.num_envs, device=env.device, dtype=torch.bool),
    "peak_torque": torch.zeros(env.num_envs, device=env.device),
  }
  if record_joint_margin:
    names = tuple(robot.joint_names)
    if len(names) != 12 or set(names) != set(JOINT_NAMES):
      raise ValueError("Joint-margin recording requires the twelve known Pupper joints")
    if not np.isfinite(env.physics_dt) or abs(env.physics_dt - 1 / 520) > 1e-12:
      raise ValueError("Joint-margin recording requires actual 520 Hz physics")
    if robot.data.joint_pos.shape != (env.num_envs, 12) or (
      robot.data.joint_pos_limits.shape not in ((12, 2), (env.num_envs, 12, 2))
    ):
      raise ValueError("Joint-margin recording requires matching physical joint bounds")
    state["joint_margin_names"] = names
    state["minimum_joint_margin"] = torch.full(
      (env.num_envs, 12), float("inf"), device=env.device
    )
    state["joint_margin_finite"] = torch.ones(
      env.num_envs, dtype=torch.bool, device=env.device
    )
  original = env.sim.step

  def monitored_step() -> None:
    original()
    q, dq = robot.data.joint_pos, robot.data.joint_vel
    force = robot.data.actuator_force
    limits = robot.data.joint_pos_limits
    finite = (
      torch.isfinite(env.sim.data.qpos).all(dim=1)
      & torch.isfinite(env.sim.data.qvel).all(dim=1)
      & torch.isfinite(force).all(dim=1)
      & torch.isfinite(dq).all(dim=1)
    )
    state["nonfinite"] |= ~finite
    state["joint_limit"] |= (
      (q < limits[..., 0] - CRITERIA.joint_limit_tolerance_rad)
      | (q > limits[..., 1] + CRITERIA.joint_limit_tolerance_rad)
    ).any(dim=1)
    use = force.abs().amax(dim=1) / PUPPER_EFFORT_LIMIT
    state["saturated"] += use >= CRITERIA.torque_saturation_threshold
    state["peak_torque"] = torch.maximum(
      state["peak_torque"], torch.nan_to_num(use, nan=float("inf"))
    )
    if record_joint_margin:
      margin = torch.minimum(q - limits[..., 0], limits[..., 1] - q)
      valid_bounds = torch.isfinite(limits).all(dim=-1) & (
        limits[..., 0] < limits[..., 1]
      )
      state["joint_margin_finite"] &= (
        finite
        & torch.isfinite(q).all(dim=1)
        & torch.isfinite(margin).all(dim=1)
        & valid_bounds.all(dim=-1)
      )
      state["minimum_joint_margin"] = torch.minimum(
        state["minimum_joint_margin"], margin
      )
    state["samples"] += 1

  env.sim.step = monitored_step
  env._caster_physics_monitor = state


def joint_margin_report(env: Any) -> dict[str, Any]:
  """Cumulative physical clearance, including excursions between control samples.

  Invalid or absent samples produce null margins and a false finite flag. This
  optional diagnostic does not change the independent physical pass criteria.
  """
  state = getattr(env, "_caster_physics_monitor", {})
  if "minimum_joint_margin" not in state:
    raise ValueError("Joint-margin recording was not enabled before physics")
  margins = _numpy(state["minimum_joint_margin"])
  valid = _numpy(state["joint_margin_finite"]).astype(bool)
  samples = state["samples"]
  valid &= (samples > 0) & np.isfinite(margins).all(axis=1)
  return {
    "contract": "caster_joint_margin_520hz_v1",
    "physics_hz": 520,
    "scope": "all_phases",
    "sampling": "post_integration_each_physics_step",
    "joint_names": list(state["joint_margin_names"]),
    "samples_per_trial": [samples] * env.num_envs,
    "per_joint_minimum_margin_rad": [
      row.tolist() if passed else [None] * len(row)
      for row, passed in zip(margins, valid, strict=True)
    ],
    "minimum_margin_rad": [
      float(row.min()) if passed else None
      for row, passed in zip(margins, valid, strict=True)
    ],
    "finite_per_trial": valid.tolist(),
  }


def snapshot_env(env: Any) -> dict[str, np.ndarray]:
  """Measured per-environment arrays, not privileged actor observations.

  ``deck_contacts`` includes >=1 N normal force, traced-deck inset, and top-face
  height checks. ``ground_contacts`` likewise requires load and floor height.
  All q arrays use the robot entity's joint order; qpos/qvel include the full
  scene and are suitable for state replay. Physics counters are cumulative.
  """
  from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import PUPPER_EFFORT_LIMIT
  from mjlab.tasks.pupper_skate.mdp.mount import mount_metrics
  from mjlab.utils.lab_api.math import euler_xyz_from_quat, quat_apply_inverse

  m = {key: _numpy(value) for key, value in mount_metrics(env).items()}
  robot, board = env.scene["robot"], env.scene["board"]
  deck_ids, _ = board.find_bodies("deck")
  board_rpy = euler_xyz_from_quat(board.data.body_link_quat_w[:, deck_ids[0]])
  chassis_rpy = euler_xyz_from_quat(board.data.root_link_quat_w)
  robot_rpy = euler_xyz_from_quat(robot.data.root_link_quat_w)
  m.update(
    joint_pos=_numpy(robot.data.joint_pos),
    joint_vel=_numpy(robot.data.joint_vel),
    joint_limits=_numpy(robot.data.joint_pos_limits),
    torque_use=_numpy(
      robot.data.actuator_force.abs().amax(dim=1) / PUPPER_EFFORT_LIMIT
    ),
    board_tilt=np.stack(
      [_numpy(x) for x in (*board_rpy[:2], *chassis_rpy[:2])], axis=-1
    ),
    robot_tilt=np.stack([_numpy(x) for x in robot_rpy[:2]], axis=-1),
    board_forward_speed=_numpy(
      quat_apply_inverse(board.data.root_link_quat_w, board.data.root_link_lin_vel_w)[
        :, 0
      ]
    ),
    board_position=_numpy(board.data.root_link_pos_w),
    robot_position=_numpy(robot.data.root_link_pos_w),
    qpos=_numpy(env.sim.data.qpos),
    qvel=_numpy(env.sim.data.qvel),
  )
  monitor = getattr(env, "_caster_physics_monitor", None)
  if monitor is not None:
    m.update(
      physics_samples=np.full(env.num_envs, monitor["samples"], dtype=np.int64),
      saturated_physics_samples=_numpy(monitor["saturated"]),
      physics_joint_limit_ever=_numpy(monitor["joint_limit"]),
      physics_nonfinite_ever=_numpy(monitor["nonfinite"]),
      physics_peak_torque_use=_numpy(monitor["peak_torque"]),
    )
  return m


def mount_ready(m: dict[str, np.ndarray], c: Criteria = CRITERIA) -> np.ndarray:
  """Strict stationary readiness, independently recomputed from measurements."""
  return (
    np.all(m["deck_contacts"], axis=1)
    & np.all(m["ground_contacts"], axis=1)
    & (np.abs(m["yaw_error"]) < c.maximum_mount_yaw_rad)
    & (np.abs(m["offset_error"][:, 0]) < c.maximum_mount_x_m)
    & (np.abs(m["offset_error"][:, 1]) < c.maximum_mount_y_m)
    & (m["joint_rms"] < c.maximum_mount_joint_rms_rad)
    & (np.max(np.abs(m["body_tilt"]), axis=1) < c.maximum_mount_tilt_rad)
    & (m["robot_speed"] < c.maximum_robot_speed_mps)
    & (m["board_speed"] < c.maximum_board_speed_mps)
    & (m["robot_angular_speed"] < c.maximum_angular_speed_radps)
    & (m["board_angular_speed"] < c.maximum_angular_speed_radps)
    & ~m["body_collision"].astype(bool)
  )


class SequenceAccumulator:
  """Accumulate a continuous first episode without hiding failed early samples.

  Recognized scored phases are ``hold``/``terminal_hold`` and ``ride``/``riding``.
  Other phase names still contribute to finite-state, collision and joint checks.
  Call once per control sample *after* its physics. A hold must last at least
  three seconds and end with 1.5 seconds of continuous strict readiness; a later
  ride cannot repair a failed hold. Any reset invalidates the episode.
  """

  def __init__(self, num_envs: int, dt: float, require_ride: bool = False):
    if num_envs <= 0 or dt <= 0:
      raise ValueError("positive num_envs and dt are required")
    self.n, self.dt, self.require_ride = num_envs, dt, require_ride
    self.steps = 0
    self.phase_counts: dict[str, int] = {}
    self.last_phase = ""
    self.hold_steps = 0
    self.hold_segment_steps = 0
    self.last_hold_duration_s = 0.0
    self.hold_trailing_ready = np.zeros(num_envs)
    self.hold_ready_at_exit = np.zeros(num_envs)
    self.ride_steps = np.zeros(num_envs, dtype=np.int64)
    self.ride_contact = np.zeros((num_envs, 2))
    self.ride_ground_contact = np.zeros((num_envs, 2))
    self.ride_distance = np.zeros(num_envs)
    self.ride_requested_distance = np.zeros(num_envs)
    self.reset_ever = np.zeros(num_envs, dtype=bool)
    self.shell_ever = np.zeros(num_envs, dtype=bool)
    self.joint_limit_ever = np.zeros(num_envs, dtype=bool)
    self.nonfinite_ever = np.zeros(num_envs, dtype=bool)
    self.tipped_ever = np.zeros(num_envs, dtype=bool)
    self.saturation_samples = np.zeros(num_envs)
    self.physics_samples = np.zeros(num_envs)
    self.peak_torque = np.zeros(num_envs)
    self.peak_yaw = np.zeros(num_envs)
    self.last: dict[str, np.ndarray] | None = None
    self.physics_monitor_present = True

  def add(
    self,
    time_s: float,
    phase: str,
    metrics: dict[str, np.ndarray],
    command_forward_mps: float | np.ndarray = 0.0,
    reset: bool | np.ndarray = False,
  ) -> None:
    del time_s  # durations use actual counted physics/control samples
    m = metrics
    self.steps += 1
    self.phase_counts[phase] = self.phase_counts.get(phase, 0) + 1
    self.reset_ever |= np.broadcast_to(reset, (self.n,))
    finite = np.ones(self.n, dtype=bool)
    for _key, value in m.items():
      a = np.asarray(value)
      if a.dtype.kind in "fc" and a.shape and a.shape[0] == self.n:
        finite &= np.isfinite(a).reshape(self.n, -1).all(axis=1)
    self.nonfinite_ever |= ~finite
    self.shell_ever |= m["body_collision"].astype(bool)
    q, limits = m["joint_pos"], m["joint_limits"]
    self.joint_limit_ever |= (
      (q < limits[..., 0] - CRITERIA.joint_limit_tolerance_rad)
      | (q > limits[..., 1] + CRITERIA.joint_limit_tolerance_rad)
    ).any(axis=1)
    self.tipped_ever |= (
      np.abs(m["board_tilt"]).max(axis=1) > CRITERIA.maximum_board_tilt_rad
    ) | (np.abs(m["robot_tilt"]).max(axis=1) > CRITERIA.maximum_robot_tilt_rad)
    self.peak_torque = np.maximum(self.peak_torque, m["torque_use"])
    self.peak_yaw = np.maximum(self.peak_yaw, np.abs(m["yaw_error"]))
    if "physics_samples" in m:
      self.physics_samples = m["physics_samples"].copy()
      self.saturation_samples = m["saturated_physics_samples"].copy()
      self.joint_limit_ever |= m["physics_joint_limit_ever"]
      self.nonfinite_ever |= m["physics_nonfinite_ever"]
      self.peak_torque = np.maximum(self.peak_torque, m["physics_peak_torque_use"])
    else:
      self.physics_monitor_present = False
      self.physics_samples += 1
      self.saturation_samples += m["torque_use"] >= CRITERIA.torque_saturation_threshold
    hold = phase in {"hold", "terminal_hold"}
    if hold:
      self.hold_steps += 1
      self.hold_segment_steps += 1
      self.last_hold_duration_s = self.hold_segment_steps * self.dt
      self.hold_trailing_ready = np.where(
        mount_ready(m) & finite, self.hold_trailing_ready + self.dt, 0.0
      )
      self.hold_ready_at_exit = self.hold_trailing_ready.copy()
    elif self.last_phase in {"hold", "terminal_hold"}:
      self.hold_ready_at_exit = self.hold_trailing_ready.copy()
      self.hold_trailing_ready[:] = 0
      self.hold_segment_steps = 0
    if phase in {"ride", "riding"}:
      command = np.broadcast_to(command_forward_mps, (self.n,))
      active = command > 1e-3
      self.ride_steps += active
      self.ride_contact += m["deck_contacts"] * active[:, None]
      self.ride_ground_contact += m["ground_contacts"] * active[:, None]
      self.ride_distance += m["board_forward_speed"] * self.dt * active
      self.ride_requested_distance += command * self.dt * active
    self.last_phase, self.last = phase, m

  def summarize(self) -> dict[str, Any]:
    sat = np.divide(
      self.saturation_samples,
      self.physics_samples,
      out=np.ones(self.n),
      where=self.physics_samples > 0,
    )
    contact = self.ride_contact / np.maximum(self.ride_steps[:, None], 1)
    ground = self.ride_ground_contact / np.maximum(self.ride_steps[:, None], 1)
    ratio = np.divide(
      self.ride_distance,
      self.ride_requested_distance,
      out=np.zeros(self.n),
      where=self.ride_requested_distance > 0,
    )
    hold_ok = (self.last_hold_duration_s >= CRITERIA.minimum_hold_s - 1e-8) & (
      self.hold_ready_at_exit >= CRITERIA.terminal_ready_dwell_s - 1e-8
    )
    physical = (
      ~self.reset_ever
      & ~self.shell_ever
      & ~self.joint_limit_ever
      & ~self.nonfinite_ever
      & ~self.tipped_ever
      & (sat <= CRITERIA.maximum_saturated_fraction)
      & self.physics_monitor_present
    )
    ride_ok = (
      (self.ride_steps * self.dt >= CRITERIA.minimum_ride_s - 1e-8)
      & (contact.min(axis=1) >= CRITERIA.minimum_deck_contact_fraction)
      & (ratio >= CRITERIA.minimum_speed_ratio)
      & (ratio <= CRITERIA.maximum_speed_ratio)
    )
    passed = physical & hold_ok & (ride_ok if self.require_ride else True)
    reasons: list[list[str]] = []
    for i in range(self.n):
      reasons.append(
        [
          name
          for name, fail in (
            ("reset", self.reset_ever[i]),
            ("shell_collision", self.shell_ever[i]),
            ("joint_limit", self.joint_limit_ever[i]),
            ("nonfinite", self.nonfinite_ever[i]),
            ("tipped", self.tipped_ever[i]),
            ("missing_physics_substep_monitor", not self.physics_monitor_present),
            ("torque_saturation", sat[i] > CRITERIA.maximum_saturated_fraction),
            ("hold_duration_or_terminal_readiness", not hold_ok[i]),
            ("ride_duration_contact_or_speed", self.require_ride and not ride_ok[i]),
          )
          if fail
        ]
      )
    return {
      "criteria": asdict(CRITERIA),
      "require_ride": self.require_ride,
      "pass": bool(passed.all()),
      "passed": int(passed.sum()),
      "trials": self.n,
      "pass_per_trial": passed.tolist(),
      "failure_reasons": reasons,
      "control_steps": self.steps,
      "duration_s": self.steps * self.dt,
      "phase_control_steps": self.phase_counts,
      "hold_duration_s": self.hold_steps * self.dt,
      "last_continuous_hold_duration_s": self.last_hold_duration_s,
      "hold_terminal_ready_s": self.hold_ready_at_exit.tolist(),
      "ride_duration_s": (self.ride_steps * self.dt).tolist(),
      "ride_deck_contact_fraction": contact.tolist(),
      "ride_ground_contact_fraction": ground.tolist(),
      "ride_speed_ratio": _finite_list(ratio),
      "ride_travel_m": _finite_list(self.ride_distance),
      "physics_samples_per_trial": self.physics_samples.astype(int).tolist(),
      "physics_substep_monitor_present": self.physics_monitor_present,
      "torque_saturated_fraction": sat.tolist(),
      "peak_torque_fraction": _finite_list(self.peak_torque),
      "peak_relative_yaw_rad": _finite_list(self.peak_yaw),
      "joint_limit_ever": self.joint_limit_ever.tolist(),
      "shell_collision_ever": self.shell_ever.tolist(),
      "tipped_ever": self.tipped_ever.tolist(),
      "reset_ever": self.reset_ever.tolist(),
      "nonfinite_ever": self.nonfinite_ever.tolist(),
    }
