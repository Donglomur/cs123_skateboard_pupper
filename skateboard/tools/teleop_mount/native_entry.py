"""Concrete native-plant ports for the single-request walking coordinator.

This module reads the caller's live simulator and already captured actor frame.
It never constructs/resets/steps a plant, samples observations, polls input, or
builds a library. Physical target writes remain the runtime's transaction.
"""

from __future__ import annotations

import copy

import numpy as np
from skateboard.tools.board_handoff.actor import (
  BoardAwareHandoffActor,
  _json_snapshot,
  control_sample,
)
from skateboard.tools.board_handoff.bridge import Policy
from skateboard.tools.legacy_walk.actor import LegacyWalkActor
from skateboard.tools.legacy_walk.contract import HOME, LOWER, UPPER
from skateboard.tools.legacy_walk.control import WalkPhase
from skateboard.tools.legacy_walk.native_walk import NativeWalkEvaluator

from .coordinator import EntryMeasurement, MountCoordinator

DT = 0.02
FEET_BODIES = ("leg_front_r_3", "leg_front_l_3", "leg_back_r_3", "leg_back_l_3")
FEET_SITES = tuple(f"{name}_foot_site" for name in FEET_BODIES)


def _array(value):
  return value.detach().cpu().numpy().copy()


class CppHoldPort:
  """Actual C++ HOLD, capped before any mount or rider actor request.

  No mount-policy document is constructed. The caller has already validated
  the rider mapping and pinned the bridge. The lifecycle matches the real
  BoardAwareHandoffActor port consumed by MountCoordinator.
  """

  def __init__(self, bridge, rider):
    self.home = np.asarray(HOME, np.float32)
    self.control = bridge.create_control(
      HOME,
      LOWER,
      UPPER,
      rider["default_joint_pos"],
      np.broadcast_to(rider["action_scale"], (12,)),
      hold_s=2.0,
      fade_s=2.0,
      auto_handoff=False,
    )
    self.steps = 0
    self.latest = self.last_input = None
    self._last_sequence = None
    self._pending = self._activated = self._closed = False
    self._fault = None
    self._held = None
    self._held_source = "captured actual joints"

  def activate(self, now, measured_target, measured, **sensor_arguments):
    if self._activated or self._closed or float(now) != 0.0:
      raise RuntimeError("HOLD-only port requires one activation at local zero")
    target = np.asarray(measured_target, np.float32)
    if target.shape != (12,) or not np.isfinite(target).all():
      raise ValueError("HOLD-only activation requires twelve finite measured joints")
    self.control.activate(now, target, control_sample(measured, **sensor_arguments))
    self._held = target.copy()
    self._activated = True

  def activate_prepared(
    self, now, actual_measured_q, previous_issued_target, measured, **sensor_arguments
  ):
    """Retain an acknowledged command while keeping real measurement guards."""
    try:
      if (
        self._activated
        or self._closed
        or self._fault
        or self._pending
        or self.steps != 0
        or float(now) != 0.0
      ):
        raise RuntimeError(
          "prepared HOLD requires one healthy activation at local zero"
        )
      q = np.asarray(actual_measured_q, np.float32)
      target = np.asarray(previous_issued_target, np.float32)
      if (
        q.shape != (12,)
        or target.shape != (12,)
        or not np.isfinite(q).all()
        or not np.isfinite(target).all()
      ):
        raise ValueError("prepared HOLD requires distinct finite q and command arrays")
      self.control.activate_prepared(
        now, q, target, control_sample(measured, **sensor_arguments)
      )
      self._held = target.copy()
      self._held_source = "acknowledged prepared command"
      self._activated = True
    except Exception as error:
      self.fail(str(error))
      raise

  def prepare(
    self,
    now,
    measured,
    *,
    confirm_button=False,
    sticks_neutral=True,
    emergency_stop=False,
    **sensor_arguments,
  ):
    try:
      if (
        not self._activated
        or self._closed
        or self._fault
        or self._pending
        or self.steps >= 100
      ):
        raise RuntimeError("HOLD-only port is inactive, pending, faulted, or exhausted")
      if abs(float(now) - self.steps * DT) > 1e-6:
        raise RuntimeError("HOLD-only local committed-control clock changed")
      if self._last_sequence is not None and measured.sequence <= self._last_sequence:
        raise RuntimeError("HOLD-only port reused a sensor frame")
      if confirm_button:
        raise RuntimeError("HOLD-only diagnostic cannot confirm a rider")
      sample = control_sample(measured, **sensor_arguments)
      previous = self.control.snapshot()
      selected = self.control.prepare(
        now,
        sample,
        confirm_button=False,
        sticks_neutral=sticks_neutral,
        emergency_stop=emergency_stop,
      )
      if selected != Policy.HOLD:
        raise RuntimeError("HOLD-only port attempted an actor request")
      target = self.control.complete(np.zeros(12, np.float32))
      if not np.array_equal(target, self._held):
        raise RuntimeError(f"C++ HOLD target differs from {self._held_source}")
      snapshot = self.control.snapshot()
      action = (target - self.home) / np.float32(0.75)
      self.latest = {
        "time_s": float(now),
        "measurement_sequence": measured.sequence,
        "policy": selected.name,
        "stage": snapshot["stage"].name,
        "previous_stage": previous["stage"].name,
        "confirm_button": False,
        "requested_commands": [0.0, 0.0, 0.0],
        "network_output": [0.0] * 12,
        "issued_target": target.tolist(),
        "plant_action": action.tolist(),
        "committed": False,
        "board_stamp_s": float(sample.board_stamp_s),
        "contact_stamp_s": float(sample.contact_stamp_s),
        "board_age_s": float(now - sample.board_stamp_s),
        "contact_age_s": float(now - sample.contact_stamp_s),
        "board_valid": bool(sample.board_valid),
        "contact_valid": bool(sample.contact_valid),
        "source": "canonical_simulator_actor_measurement",
        "snapshot": _json_snapshot(snapshot),
      }
      self._last_sequence = measured.sequence
      self._pending = True
      return action, target, self.latest
    except Exception as error:
      self.fail(str(error))
      raise

  def commit_applied(self):
    if not self._pending or self._fault or self._closed:
      raise RuntimeError("HOLD-only port has no healthy pending target")
    self.control.commit_applied()
    self._pending = False
    self.steps += 1
    self.latest["committed"] = True

  def fail(self, reason):
    self._fault = str(reason)
    self._pending = False
    if not self._closed:
      self.control.fail(reason)

  def close(self):
    if not self._closed:
      self.control.close()
      self._closed = True


class NativeEntryMeasurements:
  """Read-only native support/pose provider; equations match the 650-step reference."""

  def __init__(self, raw, rider_default, *, plant_epoch):
    # Import native tensor helpers only when the runtime already owns a plant.
    import torch

    from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import (
      PUPPER_EFFORT_LIMIT,
    )
    from mjlab.tasks.pupper_skate.mdp.mount import (
      _support_contacts,
      mount_body_collision,
      mount_joint_limit_violation,
      mount_metrics,
    )
    from mjlab.utils.lab_api.math import euler_xyz_from_quat

    if raw.num_envs != 1 or not isinstance(plant_epoch, str) or not plant_epoch:
      raise ValueError("walking entry requires one explicitly identified live plant")
    if PUPPER_EFFORT_LIMIT != 3.0:
      raise ValueError("walking entry effort contract changed")
    self.raw, self.robot, self.board = raw, raw.scene["robot"], raw.scene["board"]
    self.home = np.asarray(HOME, np.float32)
    self.rider_default = np.asarray(rider_default, np.float64)
    self.plant_epoch = plant_epoch
    self.site_ids, _ = self.robot.find_sites(FEET_SITES, preserve_order=True)
    self.normal = torch.tensor([[0.0, 0.0, 1.0]], device=raw.device)
    self._torch = torch
    self._supports = _support_contacts
    self._collision = mount_body_collision
    self._limits = mount_joint_limit_violation
    self._metrics = mount_metrics
    self._euler = euler_xyz_from_quat

  def physical_state(self):
    raw, robot, board = self.raw, self.robot, self.board
    q, dq = _array(robot.data.joint_pos)[0], _array(robot.data.joint_vel)[0]
    heights = (
      robot.data.site_pos_w[:, self.site_ids, 2] - raw.scene.env_origins[:, None, 2]
    )
    supports = self._supports(
      raw.scene["feet_ground_contact"], FEET_BODIES, self.normal
    )
    supports &= (heights >= -0.01) & (heights <= 0.03495)
    roll, pitch, _ = self._euler(robot.data.root_link_quat_w)
    tilt = np.asarray([float(roll[0]), float(pitch[0])])
    speed = float(robot.data.root_link_lin_vel_w[0, :2].norm())
    angular = float(robot.data.root_link_ang_vel_w[0].norm())
    rms = float(np.sqrt(np.mean((q - self.home) ** 2)))
    collision = bool(self._collision(raw)[0])
    finite = bool(
      self._torch.isfinite(raw.sim.data.qpos).all()
      and self._torch.isfinite(raw.sim.data.qvel).all()
    )
    actual_limit = bool(self._limits(raw)[0])
    effort = _array(robot.data.actuator_force)[0]
    fraction = float(np.max(np.abs(effort)) / 3.0)
    finite &= bool(np.isfinite(effort).all())
    predicates = {
      "four_floor_supports": bool(supports[0].all()),
      "home_rms": rms < 0.3,
      "roll_pitch": bool(np.max(np.abs(tilt)) < 0.15),
      "planar_speed": speed < 0.1,
      "angular_speed": angular < 0.3,
      "no_shell_contact": not collision,
    }
    terms = {
      name: bool(raw.termination_manager.get_term(name)[0])
      for name in raw.termination_manager.active_terms
    }
    failure = bool(
      (
        raw.reset_terminated
        if hasattr(raw, "reset_terminated")
        else raw.termination_manager.terminated
      )[0]
    )
    return {
      "q": q,
      "dq": dq,
      "qpos": _array(raw.sim.data.qpos),
      "qvel": _array(raw.sim.data.qvel),
      "root": _array(robot.data.root_link_pose_w)[0],
      "board": _array(board.data.root_link_pose_w)[0],
      "feet_ground": _array(supports)[0],
      "feet_height": _array(heights)[0],
      "home_rms": rms,
      "roll_pitch": tilt,
      "planar_speed": speed,
      "angular_speed": angular,
      "board_distance": float(
        (board.data.root_link_pos_w[0, :2] - robot.data.root_link_pos_w[0, :2]).norm()
      ),
      "actuator_force": effort,
      "torque_fraction": fraction,
      "joint_limit": actual_limit,
      "finite": finite,
      "hard_termination": failure,
      "terminations": terms,
      "standing_predicates": predicates,
      "standing": all(predicates.values()),
    }

  def guard_inputs(self, *, rider_pose=False):
    robot = self.robot
    default = self.rider_default if rider_pose else self.home
    return {
      "tilt_rad": float(
        np.arccos(np.clip(-_array(robot.data.projected_gravity_b)[0, 2], -1, 1))
      ),
      "angular_speed_rad_s": float(robot.data.root_link_ang_vel_b[0].norm()),
      "max_joint_speed_rad_s": float(np.max(np.abs(_array(robot.data.joint_vel)[0]))),
      "max_pose_error_rad": float(
        np.max(np.abs(_array(robot.data.joint_pos)[0] - default))
      ),
      "imu_age_s": 0.0,
      "joy_age_s": 0.0,
    }

  def physical_entry_state(self, frame, tick, *, rider_pose=False):
    if type(tick) is not int or tick < 0:
      raise ValueError("entry measurement requires a nonnegative control tick")
    state = self.physical_state()
    strict = bool(self._metrics(self.raw)["stable"][0])
    measured = EntryMeasurement(
      time_s=tick * DT,
      board_frame=frame,
      actual_joint_position=tuple(state["q"]),
      robot_root_world=tuple(state["root"]),
      board_root_world=tuple(state["board"]),
      floor_supports=tuple(state["feet_ground"]),
      roll_pitch=tuple(state["roll_pitch"]),
      planar_speed=state["planar_speed"],
      angular_speed=state["angular_speed"],
      shell_contact=not state["standing_predicates"]["no_shell_contact"],
      native_hard_failure=bool(state["hard_termination"] or not state["finite"]),
      actuator_force=tuple(state["actuator_force"]),
      guard=self.guard_inputs(rider_pose=rider_pose),
      plant_epoch=self.plant_epoch,
      strict_mount_qualified=bool(
        strict
        and state["finite"]
        and not state["hard_termination"]
        and not state["joint_limit"]
      ),
    )
    return measured, state


class NativeWalkingEntry:
  """Real evaluator/coordinator/plant-reader composition; caller owns all writes."""

  def __init__(
    self,
    *,
    config,
    loaded,
    raw,
    bridge,
    json_forward,
    validator,
    plant_epoch="single-native-plant",
    handoff_start_mode="measured_q",
    home_settle_controls=0,
    policy_entry_envelope=None,
  ):
    if config.entry_mode not in ("walking", "walking-preparation"):
      raise ValueError("native walking entry requires an explicit walking mode")
    self.config = config
    self._closed = False
    self._final_snapshot = None
    self._active_tick = None
    self._max_walk_calls = (
      350 if config.entry_mode == "walking-preparation" else config.max_control_steps
    )
    self.walking_inputs = []
    self.walking_input_control_steps = []
    self.last_measurement = self.last_physical_state = None
    self.native = self.coordinator = None
    self._handoff_port = None
    self._handoff_claimed = False
    self.measurements = NativeEntryMeasurements(
      raw, loaded["rider"]["default_joint_pos"], plant_epoch=plant_epoch
    )
    walking = loaded["walking"]
    try:
      self.native = NativeWalkEvaluator(
        config.walk_policy_path,
        config.walk_library_path,
        expected_library_sha256=walking["library_sha256"],
        binding_manifest_path=config.walk_manifest_path,
        expected_binding_manifest_sha256=walking["binding_manifest_sha256"],
      )
      self.walking = LegacyWalkActor(self.native.policy, self._walking_forward)
      validate_pair = getattr(validator, "validate_mount_pair", validator)
      # Validate weights and allocate C++ state before the runtime starts
      # live input. This port is UNACTIVATED: no measured-q capture,
      # histories, inference or controller time advances here. The frozen
      # coordinator still owns activation at the real HOLD boundary.
      if config.entry_mode == "walking-preparation":
        self._handoff_port = CppHoldPort(bridge, loaded["rider"])
      else:
        if loaded.get("mount") is None:
          raise ValueError(
            "full walking handoff requires a real validated mount policy"
          )
        self._handoff_port = BoardAwareHandoffActor(
          loaded["mount"],
          loaded["rider"],
          json_forward,
          bridge=bridge,
          validator=validate_pair,
          fade_s=config.mount_fade_s,
          board_relative_yaw_hold=config.board_relative_yaw_hold,
        )

      def factory():
        if self._handoff_claimed:
          raise RuntimeError("the prevalidated handoff port has already been claimed")
        self._handoff_claimed = True
        return self._handoff_port

      self.coordinator = MountCoordinator(
        self.walking,
        factory,
        handoff_start_mode=handoff_start_mode,
        home_settle_controls=home_settle_controls,
        policy_entry_envelope=policy_entry_envelope,
      )
    except BaseException:
      try:
        if self._handoff_port is not None:
          self._handoff_port.close()
      finally:
        if self.native is not None:
          self.native.close()
      raise

  def _walking_forward(self, document, batch):
    if self._active_tick is None:
      raise RuntimeError("walking inference has no current control tick")
    if self.native.stats()["calls_started"] >= self._max_walk_calls:
      raise RuntimeError("registered native walking inference budget exhausted")
    self.walking_inputs.append(batch.reshape(20, 36).copy())
    self.walking_input_control_steps.append(self._active_tick + 1)
    return self.native.forward(document, batch)

  def activate(self, frame, tick=0):
    if tick != 0:
      raise ValueError("walking entry starts with the existing plant's first control")
    measured, state = self.physical_entry_state(frame, tick)
    self.last_measurement, self.last_physical_state = measured, state
    self.coordinator.activate(0.0, measured)

  def physical_state(self):
    return self.measurements.physical_state()

  def guard_inputs(self):
    rider_pose = self.snapshot()["cpp_committed_controls"] >= 100
    return self.measurements.guard_inputs(rider_pose=rider_pose)

  def physical_entry_state(self, frame, tick):
    rider_pose = (
      self.coordinator is not None
      and self.coordinator.snapshot()["cpp_committed_controls"] >= 100
    )
    return self.measurements.physical_entry_state(frame, tick, rider_pose=rider_pose)

  def prepare(self, tick, frame, operator, *, wall_now):
    if self._closed:
      raise RuntimeError("walking entry is closed")
    measured, state = self.physical_entry_state(frame, tick)
    self.last_measurement, self.last_physical_state = measured, state
    self._active_tick = tick
    try:
      return self.coordinator.prepare(tick * DT, measured, operator, wall_now=wall_now)
    finally:
      self._active_tick = None

  def preview_policy_entry(self, tick, frame, operator, *, wall_now):
    """Inspect the already captured final HOLD outcome without issuing a command.

    A valid verdict leaves the coordinator and its ports untouched. Invalid
    operational input revokes this attempt through the usual fail-closed path.
    The later full-mode prepare still checks its own current measurement.
    """
    try:
      if self._closed:
        raise RuntimeError("walking entry is closed")
      measured, _ = self.physical_entry_state(frame, tick)
      return self.coordinator.preview_policy_entry(
        tick * DT, measured, operator, wall_now=wall_now
      )
    except Exception as error:
      self.coordinator.fail(str(error), getattr(error, "code", "CONTRACT"))
      raise

  def commit_applied(self):
    self.coordinator.commit_applied()

  def fail(self, reason):
    self.coordinator.fail(reason)

  def snapshot(self):
    if self._final_snapshot is not None:
      return copy.deepcopy(self._final_snapshot)
    return self.coordinator.snapshot()

  @property
  def latest_transition(self):
    return self.snapshot()["handoff_transition"]

  @property
  def last_handoff_input(self):
    return self.coordinator.last_handoff_input

  @property
  def walking_previous_raw_action(self):
    return self.walking.control.previous_raw_action.copy()

  @property
  def walking_startup_complete(self):
    return self.walking.control.phase == WalkPhase.WALKING

  @property
  def entry_capture(self):
    return copy.deepcopy(self.coordinator.entry_capture)

  def native_stats(self):
    return self.native.stats()

  def close(self):
    if self._closed:
      return
    self._final_snapshot = self.coordinator.snapshot()
    try:
      self.coordinator.close()
    finally:
      try:
        if not self._handoff_claimed and self._handoff_port is not None:
          self._handoff_port.close()
      finally:
        self.native.close()
        self._closed = True

  def __enter__(self):
    return self

  def __exit__(self, *_):
    self.close()
