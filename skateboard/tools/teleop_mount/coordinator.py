"""Pure transactional walking→alignment→C++ mount/rider coordinator.

No plant reset, sensor sampling, inference implementation, camera, or motor I/O
lives here. The caller supplies the frozen legacy actor, real C++ actor factory,
one already sampled board frame, physical gate measurements and an atomic write.
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Callable

import numpy as np
from skateboard.tools.legacy_walk.contract import HOME, LOWER, UPPER
from skateboard.tools.legacy_walk.control import WalkMeasurement, WalkPhase

from .entry import FloorResetEnvelope, GeometryResult


class Phase(str, Enum):
  INACTIVE = "inactive"
  WALKING = "walking"
  SETTLING = "settling_for_mount"
  ALIGNING = "aligning_to_home"
  HOME_SETTLING = "home_settle"
  HANDOFF = "cpp_hold_mount_rider"
  FAULT = "latched_stop"


@dataclass(frozen=True)
class DevelopmentProfile:
  """New chosen simulation caps; no claim these are legacy training bounds."""

  version: str = "nominal_walk_mount_development_v1"
  command_caps: tuple[float, float, float] = (0.10, 0.05, 0.25)
  stick_deadzone: float = 0.05
  input_max_age_s: float = 0.25
  standing_dwell_s: float = 1.5
  settle_timeout_s: float = 5.0
  preparation_board_distance_m: float = 0.45
  qualification: str = (
    "pure development profile; directional and mount behavior unqualified"
  )

  def __post_init__(self):
    if (
      self.version != "nominal_walk_mount_development_v1"
      or self.command_caps != (0.10, 0.05, 0.25)
      or self.stick_deadzone != 0.05
      or self.input_max_age_s != 0.25
      or self.standing_dwell_s != 1.5
      or self.settle_timeout_s != 5.0
      or self.preparation_board_distance_m != 0.45
    ):
      raise ValueError("profile changes require a new explicit version and review")


@dataclass(frozen=True)
class OperatorInput:
  # Monotonic WALL clock, distinct from simulation time.
  time_s: float
  sticks: tuple[float, float, float] = (0.0, 0.0, 0.0)
  walk_enable: bool = False
  mount: bool = False
  confirm: bool = False
  stop: bool = False
  connected: bool = True
  focused: bool = True


@dataclass(frozen=True)
class EntryMeasurement:
  time_s: float
  board_frame: object
  actual_joint_position: tuple[float, ...]
  robot_root_world: tuple[float, ...]
  board_root_world: tuple[float, ...]
  floor_supports: tuple[bool, bool, bool, bool]
  roll_pitch: tuple[float, float]
  planar_speed: float
  angular_speed: float
  shell_contact: bool
  native_hard_failure: bool
  actuator_force: tuple[float, ...]
  guard: dict
  plant_epoch: str
  strict_mount_qualified: bool = False
  strict_mount_source: str = "native_first_episode_strict_mount_metrics"
  effort_source: str = "native_robot_actuator_force_3Nm"
  geometry_source: str = "sim_ground_truth_root_poses"
  support_source: str = "native_floor_contacts_ge1N_and_height_gate"
  joint_source: str = "nominal_sim_actual_q"

  @property
  def sequence(self):
    return self.board_frame.sequence

  def walking_reading(self, *, activation=False):
    f = self.board_frame.features
    q = (
      self.actual_joint_position
      if activation
      else (
        np.asarray(f["joint_position_relative_home"], np.float64) + np.asarray(HOME)
      )
    )
    return WalkMeasurement(
      self.sequence,
      self.time_s,
      f["angular_velocity_body"],
      f["projected_gravity_body"],
      q,
      f["joint_velocity"],
    )


@dataclass(frozen=True)
class PreparedTarget:
  target: tuple[float, ...]
  kp: float
  kd: float
  phase: str
  commands: tuple[float, float, float]
  measurement_sequence: int


@dataclass(frozen=True)
class PolicyEntryVerdict:
  """The entry predicate only; never permission to skip the real prepare gate."""

  allowed: bool
  code: str | None
  reason: str
  geometry: GeometryResult
  saturation_counts: dict[str, tuple[int, int]]
  measurement_sequence: int
  time_s: float
  projected_final_sample: bool


class CoordinatorError(RuntimeError):
  def __init__(self, message, code="CONTRACT"):
    super().__init__(message)
    self.code = code


_DEFAULT_PROFILE = DevelopmentProfile()
_DEFAULT_ENVELOPE = FloorResetEnvelope()


class MountCoordinator:
  """One lifecycle; failure requires a new object, never automatic resumption.

  handoff_factory() must return the existing BoardAwareHandoffActor configured
  with a separately pinned/validated mount+rider pair. It is created lazily;
  only that C++ controller owns mounting/rider observations and target blends.
  """

  def __init__(
    self,
    walking_actor,
    handoff_factory: Callable,
    *,
    profile=_DEFAULT_PROFILE,
    envelope=_DEFAULT_ENVELOPE,
    handoff_start_mode="measured_q",
    home_settle_controls=0,
    policy_entry_envelope=None,
  ):
    if handoff_start_mode not in ("measured_q", "committed_home_v1"):
      raise ValueError("unknown handoff activation mode")
    if type(home_settle_controls) is not int or home_settle_controls not in (0, 75):
      raise ValueError("HOME settling must use the selected 0 or 75 controls")
    if home_settle_controls and handoff_start_mode != "measured_q":
      raise ValueError("75-control HOME settling requires measured-q activation")
    self.walking = walking_actor
    self.handoff_factory = handoff_factory
    self.profile, self.envelope = profile, envelope
    self.policy_entry_envelope = (
      envelope if policy_entry_envelope is None else policy_entry_envelope
    )
    self.phase = Phase.INACTIVE
    self.fault = None
    self.fault_code = None
    self.handoff = None
    self.pending = None
    self._commit = self._fail = None
    self._start = self._last_time = self._last_sequence = None
    self._plant_epoch = None
    self._last_target = None
    self._last_gains = self._last_commit_plant_epoch = None
    self._prepared_plant_epoch = None
    self._handoff_start_mode = handoff_start_mode
    self._home_settle_controls = home_settle_controls
    self.home_settle_steps = 0
    self._home_settle_started = None
    self.measured_target_capture = None
    self.prepared_target_capture = None
    self._last_wall_time = None
    self._mount_armed = False
    self._mount_previous = self._confirm_previous = False
    self._stable_samples = self._hold_stable_samples = 0
    self._mount_stable_samples = 0
    self.saturation_counts = {}
    self._last_label = None
    self._requested_at = self._hold_started = None
    self._handoff_controls = 0
    self._align_start = None
    self.alignment_steps = self.mount_requests = self.controls = 0
    self.walking_released = False
    self.entry_capture = None
    self.pre_geometry = self.post_geometry = None

  def fail(self, reason, code="EXTERNAL_STOP"):
    if self.fault is None:
      self.fault = str(reason)
      self.fault_code = code
    self.phase = Phase.FAULT
    self.pending = self._commit = self._fail = None
    # Revoke both command authorities. This does not issue an invented motor
    # stop target; the caller owns its explicit stop/damping mechanism.
    self.walking.control.fail(self.fault)
    if self.handoff is not None:
      self.handoff.fail(self.fault)

  def _measurement(self, now, measured):
    if (
      not isinstance(measured, EntryMeasurement)
      or not math.isfinite(measured.time_s)
      or abs(measured.time_s - now) > 1e-6
    ):
      raise CoordinatorError("measurement must belong to this 50 Hz control tick")
    if (
      not isinstance(measured.plant_epoch, str)
      or not measured.plant_epoch
      or self._plant_epoch is not None
      and measured.plant_epoch != self._plant_epoch
    ):
      raise CoordinatorError("live plant epoch changed or is missing")
    if (
      measured.joint_source != "nominal_sim_actual_q"
      or measured.support_source != "native_floor_contacts_ge1N_and_height_gate"
    ):
      raise CoordinatorError("unqualified joint/support provider")
    if (
      measured.effort_source != "native_robot_actuator_force_3Nm"
      or measured.strict_mount_source != "native_first_episode_strict_mount_metrics"
      or type(measured.strict_mount_qualified) not in (bool, np.bool_)
    ):
      raise CoordinatorError("unqualified effort or strict mount provider")
    q = np.asarray(measured.actual_joint_position, np.float64)
    values = [
      *q,
      *measured.robot_root_world,
      *measured.board_root_world,
      *measured.roll_pitch,
      measured.planar_speed,
      measured.angular_speed,
      *measured.actuator_force,
    ]
    if q.shape != (12,) or not all(math.isfinite(float(v)) for v in values):
      raise CoordinatorError("nonfinite physical entry measurement")
    if (
      measured.native_hard_failure
      or np.any(q < np.asarray(LOWER) - 1e-4)
      or np.any(q > np.asarray(UPPER) + 1e-4)
    ):
      raise CoordinatorError(
        "native hard failure or actual joint limit", "NATIVE_HARD_FAILURE"
      )
    if len(measured.floor_supports) != 4 or len(measured.roll_pitch) != 2:
      raise CoordinatorError("physical gate layout mismatch")
    if (
      len(measured.robot_root_world) != 7
      or len(measured.board_root_world) != 7
      or any(type(v) not in (bool, np.bool_) for v in measured.floor_supports)
      or len(measured.actuator_force) != 12
      or min(measured.planar_speed, measured.angular_speed) < 0
    ):
      raise CoordinatorError("invalid physical gate values")
    if self._last_sequence is not None and measured.sequence != self._last_sequence + 1:
      raise CoordinatorError("exactly one newly sampled sensor frame is required")
    return q

  def activate(self, now, measured):
    try:
      if self.phase != Phase.INACTIVE or not math.isfinite(float(now)):
        raise CoordinatorError("activation requires a new lifecycle")
      self._measurement(now, measured)
      self._start = float(now)
      self._plant_epoch = measured.plant_epoch
      self.walking.control.activate(now, measured.walking_reading(activation=True))
      self.phase = Phase.WALKING
    except Exception as error:
      self.fail(str(error), getattr(error, "code", "CONTRACT"))
      raise

  def _operator_values(self, wall_now, operator):
    if not isinstance(operator, OperatorInput):
      raise CoordinatorError("explicit operator input required")
    if (
      not math.isfinite(float(wall_now))
      or self._last_wall_time is not None
      and wall_now < self._last_wall_time
    ):
      raise CoordinatorError("invalid monotonic wall clock")
    age = wall_now - operator.time_s
    if (
      not math.isfinite(age)
      or age < 0
      or age > self.profile.input_max_age_s
      or operator.stop
      or not operator.connected
      or not operator.focused
    ):
      raise CoordinatorError(
        "stale, disconnected, unfocused or stopped input", "INPUT_STOP"
      )
    sticks = np.asarray(operator.sticks, np.float64)
    if sticks.shape != (3,) or not np.isfinite(sticks).all():
      raise CoordinatorError("invalid joystick axes")
    neutral = bool(np.all(np.abs(sticks) <= self.profile.stick_deadzone))
    sticks = np.where(
      np.abs(sticks) <= self.profile.stick_deadzone, 0.0, np.clip(sticks, -1.0, 1.0)
    )
    commands = (
      tuple((sticks * np.asarray(self.profile.command_caps)).tolist())
      if operator.walk_enable
      else (0.0, 0.0, 0.0)
    )
    return commands, neutral, age

  def _operator(self, wall_now, operator):
    commands, neutral, age = self._operator_values(wall_now, operator)
    if not operator.mount:
      self._mount_armed = True
    mount_edge = self._mount_armed and operator.mount and not self._mount_previous
    confirm_edge = operator.confirm and not self._confirm_previous
    self._mount_previous, self._confirm_previous = operator.mount, operator.confirm
    self._last_wall_time = wall_now
    return commands, neutral, mount_edge, confirm_edge, age

  @staticmethod
  def _standing(measured, q, *, require_home):
    physical = (
      all(measured.floor_supports)
      and not measured.shell_contact
      and max(map(abs, measured.roll_pitch)) < 0.15
      and 0 <= measured.planar_speed < 0.1
      and 0 <= measured.angular_speed < 0.3
    )
    return physical and (
      not require_home or float(np.sqrt(np.mean((q - np.asarray(HOME)) ** 2))) < 0.3
    )

  @staticmethod
  def _count_physical_sample(saturation_counts, label, measured):
    if label is not None:
      row = saturation_counts.setdefault(label, [0, 0])
      row[0] += 1
      row[1] += int(max(map(abs, measured.actuator_force)) >= 0.95 * 3.0)

  def _record_physical_sample(self, measured):
    # Frame zero is before any issued control, as in the selected native
    # component. Every later measurement belongs to the preceding command.
    self._count_physical_sample(self.saturation_counts, self._last_label, measured)
    eligible = (
      self._last_label in ("mount", "rider") and measured.strict_mount_qualified
    )
    self._mount_stable_samples = self._mount_stable_samples + 1 if eligible else 0

  def _entry_effort_gate(self, saturation_counts):
    samples = sum(x[0] for x in saturation_counts.values())
    saturated = sum(x[1] for x in saturation_counts.values())
    expected = [(Phase.ALIGNING.value, 100), ("hold", 100)]
    if self._home_settle_controls:
      expected.append((Phase.HOME_SETTLING.value, self._home_settle_controls))
    phases = [(saturation_counts.get(k, [0, 0]), count) for k, count in expected]
    if (
      any(x[0] != count for x, count in phases)
      or saturated / max(1, samples) > 0.05
      or any(x[1] / x[0] > 0.05 for x, _ in phases)
    ):
      raise CoordinatorError(
        "entry torque saturation exceeds the overall/alignment/hold budget"
        + (" including HOME settling" if self._home_settle_controls else ""),
        "ENTRY_EFFORT",
      )

  def _policy_entry_verdict(
    self, measured, q, saturation_counts, *, projected_final_sample
  ):
    geometry = self.policy_entry_envelope.check(
      measured.robot_root_world,
      measured.board_root_world,
      source=measured.geometry_source,
    )
    code, reason = None, geometry.reason
    if not geometry.allowed:
      code = "POLICY_ENTRY_GEOMETRY"
    elif (
      not self._standing(measured, q, require_home=True)
      or self._hold_stable_samples < 74
    ):
      code = "ENTRY_PHYSICAL_DWELL"
      reason = "prepared stance lacks the final 1.5 s physical dwell"
    else:
      try:
        self._entry_effort_gate(saturation_counts)
      except CoordinatorError as error:
        code, reason = error.code, str(error)
    return PolicyEntryVerdict(
      code is None,
      code,
      reason,
      geometry,
      {key: (value[0], value[1]) for key, value in saturation_counts.items()},
      measured.sequence,
      measured.time_s,
      projected_final_sample,
    )

  def preview_policy_entry(self, now, measured, operator, *, wall_now):
    """Inspect the final HOLD outcome without consuming it or requesting a target.

    Invalid input raises without changing this lifecycle. The caller must use
    its normal fail/stop path on such an error. A valid negative verdict is a
    diagnostic result; the actual next prepare always rechecks its own sample.
    """
    if (
      self.phase != Phase.HANDOFF
      or self.fault is not None
      or self.pending is not None
      or self.handoff is None
      or self._handoff_controls != 100
      or self._last_label != "hold"
      or self.post_geometry is not None
    ):
      raise CoordinatorError("entry preview requires the unconsumed 100-HOLD boundary")
    expected = self._start if self._last_time is None else self._last_time + 0.02
    if not math.isfinite(float(now)) or abs(now - expected) > 1e-6:
      raise CoordinatorError("continuous 50 Hz control is required")
    q = self._measurement(now, measured)
    self._operator_values(wall_now, operator)
    counts = {key: list(value) for key, value in self.saturation_counts.items()}
    self._count_physical_sample(counts, self._last_label, measured)
    return self._policy_entry_verdict(measured, q, counts, projected_final_sample=True)

  def _preparation_eligibility(self, measured):
    # This is an experimental preparation boundary, not the policy-entry
    # envelope. Preserve the source box as a diagnostic; enforcing it here
    # and after a 20.75 mm preparation shift would create conflicting gates.
    self.pre_geometry = self.envelope.check(
      measured.robot_root_world,
      measured.board_root_world,
      source=measured.geometry_source,
    )
    distance = math.hypot(
      *(measured.board_root_world[i] - measured.robot_root_world[i] for i in range(2))
    )
    if distance > self.profile.preparation_board_distance_m:
      raise CoordinatorError(
        "board exceeds the native 0.45 m preparation reach boundary",
        "PREPARATION_REACH",
      )

  @property
  def handoff_start_mode(self):
    return self._handoff_start_mode

  @property
  def home_settle_controls(self):
    return self._home_settle_controls

  def _settled_measured_capture(self, now, measured, q):
    """Record actual q only after every selected HOME write was acknowledged."""
    if (
      self.phase != Phase.HOME_SETTLING
      or self.alignment_steps != 100
      or self.home_settle_steps != 75
      or self._last_label != Phase.HOME_SETTLING.value
      or self._last_gains != (7.5, 0.25)
      or self._last_target is None
      or np.asarray(self._last_target, np.float32).tobytes()
      != np.asarray(HOME, np.float32).tobytes()
      or self.pending is not None
      or self.handoff is not None
      or self._last_commit_plant_epoch != measured.plant_epoch
    ):
      raise CoordinatorError(
        "measured-q capture requires 75 acknowledged HOME controls"
      )
    self.measured_target_capture = {
      "mode": "measured_q",
      "activation_time_s": float(now),
      "measurement_sequence": measured.sequence,
      "actual_q": tuple(map(float, q.astype(np.float32))),
      "previous_issued_target": self._last_target,
      "previous_command_time_s": self._last_time,
      "previous_measurement_sequence": self._last_sequence,
      "previous_gains": self._last_gains,
      "home_settle_committed_controls": self.home_settle_steps,
      "plant_epoch": measured.plant_epoch,
      "source": "actual_measured_q_after_acknowledged_HOME_settling",
    }

  def _committed_home_target(self, now, measured):
    """Admit an acknowledged command, never a substitute measured position."""
    if (
      self.phase != Phase.ALIGNING
      or self.alignment_steps != 100
      or not self.walking_released
      or self.mount_requests != 1
      or self.pending is not None
      or self.fault is not None
      or self.handoff is not None
      or self._handoff_controls != 0
      or self._last_label != Phase.ALIGNING.value
      or self._last_gains != (7.5, 0.25)
      or self._last_time is None
      or not math.isfinite(self._last_time)
      or abs(float(now) - self._last_time - 0.02) > 1e-6
      or self._last_sequence is None
      or measured.sequence != self._last_sequence + 1
      or not self._plant_epoch
      or measured.plant_epoch != self._plant_epoch
      or self._last_commit_plant_epoch != self._plant_epoch
      or self._last_target is None
    ):
      raise CoordinatorError(
        "prepared HOME requires the immediately preceding acknowledged alignment command",
        "PREPARED_TARGET_PROVENANCE",
      )
    target = np.asarray(self._last_target, np.float32)
    home = np.asarray(HOME, np.float32)
    if target.shape != (12,) or target.tobytes() != home.tobytes():
      raise CoordinatorError(
        "prepared target must be the exact acknowledged float32 HOME command",
        "PREPARED_TARGET_PROVENANCE",
      )
    return target.copy()

  def prepare(self, now, measured, operator, *, wall_now):
    try:
      if self.phase in (Phase.INACTIVE, Phase.FAULT) or self.pending is not None:
        raise CoordinatorError(
          self.fault or "inactive or previous target not committed"
        )
      expected = self._start if self._last_time is None else self._last_time + 0.02
      if not math.isfinite(float(now)) or abs(now - expected) > 1e-6:
        raise CoordinatorError("continuous 50 Hz control is required")
      q = self._measurement(now, measured)
      self._record_physical_sample(measured)
      commands, neutral, mount_edge, confirm_edge, input_age = self._operator(
        wall_now, operator
      )
      guard = {**measured.guard, "joy_age_s": input_age}
      stable = self._standing(measured, q, require_home=False)
      if mount_edge and self.phase == Phase.WALKING:
        if self.walking.control.phase != WalkPhase.WALKING:
          raise CoordinatorError("walking startup must finish before Mount")
        self._preparation_eligibility(measured)
        self.mount_requests += 1
        self._requested_at = now
        self.phase = Phase.SETTLING
      if self.phase != Phase.WALKING:
        commands = (0.0, 0.0, 0.0)
      self._stable_samples = (
        self._stable_samples + 1 if stable and commands == (0.0, 0.0, 0.0) else 0
      )
      if self.phase == Phase.SETTLING:
        if now - self._requested_at >= self.profile.settle_timeout_s:
          raise CoordinatorError(
            "Mount request timed out waiting for physical stability", "SETTLE_TIMEOUT"
          )
        if self._stable_samples >= 75:
          self._preparation_eligibility(measured)
          self.entry_capture = {
            "time_s": now,
            "measurement_sequence": measured.sequence,
            "actual_q": tuple(q),
            "walking_history": self.walking.control.history.copy(),
            "previous_raw_action": self.walking.control.previous_raw_action.copy(),
            "last_issued_walk_target": self._last_target,
            "plant_epoch": self._plant_epoch,
            "resumable_checkpoint": False,
          }
          self.walking_released = True
          self._align_start = q.copy()
          self.phase = Phase.ALIGNING
      if self.phase in (Phase.WALKING, Phase.SETTLING):
        if self.walking_released:
          raise CoordinatorError("walking authority was released")
        result = self.walking.prepare(now, measured.walking_reading(), commands)
        target, kp, kd = result.target, result.request.kp, result.request.kd
        self._commit, self._fail = (
          self.walking.control.commit_applied,
          self.walking.control.fail,
        )
        label = (
          result.request.phase.value
          if self.phase == Phase.WALKING
          else self.phase.value
        )
      elif self.phase == Phase.ALIGNING and self.alignment_steps < 100:
        alpha = self.alignment_steps / 99
        target = ((1 - alpha) * self._align_start + alpha * np.asarray(HOME)).astype(
          np.float32
        )
        kp, kd, label = 7.5, 0.25, Phase.ALIGNING.value
        self._commit = self._commit_alignment
        self._fail = lambda reason: None
      elif (
        self.phase in (Phase.ALIGNING, Phase.HOME_SETTLING)
        and self.home_settle_steps < self._home_settle_controls
      ):
        if self.alignment_steps != 100:
          raise CoordinatorError(
            "HOME settling requires 100 acknowledged alignment controls"
          )
        if self.phase == Phase.ALIGNING:
          self._home_settle_started = now
          self.phase = Phase.HOME_SETTLING
        target = np.asarray(HOME, np.float32).copy()
        kp, kd, label = 7.5, 0.25, Phase.HOME_SETTLING.value
        self._commit = self._commit_home_settle
        self._fail = lambda reason: None
      else:
        if self.phase in (Phase.ALIGNING, Phase.HOME_SETTLING):
          if self._home_settle_controls:
            self._settled_measured_capture(now, measured, q)
          prepared_target = (
            self._committed_home_target(now, measured)
            if self.handoff_start_mode == "committed_home_v1"
            else None
          )
          self.handoff = self.handoff_factory()
          if prepared_target is None:
            self.handoff.activate(
              0.0,
              q.astype(np.float32),
              measured.board_frame,
              board_stamp_s=0.0,
              contact_stamp_s=0.0,
              guard=guard,
            )
          else:
            self.handoff.activate_prepared(
              0.0,
              q.astype(np.float32),
              prepared_target,
              measured.board_frame,
              board_stamp_s=0.0,
              contact_stamp_s=0.0,
              guard=guard,
            )
            self.prepared_target_capture = {
              "mode": self.handoff_start_mode,
              "activation_time_s": float(now),
              "measurement_sequence": measured.sequence,
              "actual_q": tuple(q),
              "previous_issued_target": tuple(map(float, prepared_target)),
              "previous_command_time_s": self._last_time,
              "previous_measurement_sequence": self._last_sequence,
              "previous_gains": self._last_gains,
              "plant_epoch": self._last_commit_plant_epoch,
              "source": "same_coordinator_native_write_acknowledgment",
            }
          self._hold_started = now
          self.phase = Phase.HANDOFF
        # Existing C++ uses elapsed < 2.0 exactly. Derive its phase
        # clock from committed control ticks, not cancellation-prone
        # absolute floating-point subtraction (e.g. 5.52 - 3.52).
        elapsed = self._handoff_controls * 0.02
        if self._handoff_controls < 100:
          qualified = self._standing(measured, q, require_home=True)
          self._hold_stable_samples = self._hold_stable_samples + 1 if qualified else 0
        elif self.post_geometry is None:
          # This boundary precedes prepare(), so a rejected geometry
          # cannot invoke even the first mount network evaluation.
          verdict = self._policy_entry_verdict(
            measured, q, self.saturation_counts, projected_final_sample=False
          )
          self.post_geometry = verdict.geometry
          if not verdict.allowed:
            assert verdict.code is not None
            raise CoordinatorError(verdict.reason, verdict.code)
        latest = self.handoff.latest or {}
        confirm = bool(
          confirm_edge
          and neutral
          and latest.get("stage") == "READY"
          and measured.strict_mount_qualified
          and self._mount_stable_samples >= 75
        )
        _, target, transition = self.handoff.prepare(
          elapsed,
          measured.board_frame,
          board_stamp_s=elapsed,
          contact_stamp_s=elapsed,
          guard=guard,
          confirm_button=confirm,
          sticks_neutral=neutral,
          emergency_stop=False,
        )
        if (transition["policy"] == "HOLD") != (self._handoff_controls < 100):
          raise CoordinatorError(
            "handoff factory violated its exact 100-control C++ HOLD contract"
          )
        label = transition["policy"].lower()
        kp, kd = (7.5, 0.25) if transition["policy"] == "HOLD" else (5.5, 0.25)
        self._commit, self._fail = self._commit_handoff, self.handoff.fail
      target = np.asarray(target, np.float32)
      if (
        target.shape != (12,)
        or not np.isfinite(target).all()
        or np.any(target < np.asarray(LOWER, np.float32))
        or np.any(target > np.asarray(UPPER, np.float32))
      ):
        raise CoordinatorError("prepared physical target exceeds joint limits")
      self.pending = PreparedTarget(
        tuple(map(float, target)), kp, kd, label, commands, measured.sequence
      )
      self._prepared_time = float(now)
      self._prepared_plant_epoch = measured.plant_epoch
      return self.pending
    except Exception as error:
      self.fail(str(error), getattr(error, "code", "CONTRACT"))
      raise

  def _commit_alignment(self):
    self.alignment_steps += 1

  def _commit_home_settle(self):
    self.home_settle_steps += 1

  def _commit_handoff(self):
    self.handoff.commit_applied()
    self._handoff_controls += 1

  def commit_applied(self):
    try:
      if self.pending is None or self.phase == Phase.FAULT:
        raise CoordinatorError("no healthy target awaits acknowledgment")
      self._commit()
      self._last_time, self._last_sequence = (
        self._prepared_time,
        self.pending.measurement_sequence,
      )
      self._last_target = self.pending.target
      self._last_gains = (self.pending.kp, self.pending.kd)
      self._last_commit_plant_epoch = self._prepared_plant_epoch
      self._last_label = self.pending.phase
      self.controls += 1
      self.pending = self._commit = self._fail = None
    except Exception as error:
      self.fail(str(error), getattr(error, "code", "CONTRACT"))
      raise

  def snapshot(self):
    """Copied public clocks/state for a runtime adapter and its audit log."""
    result = {
      "phase": self.phase.value,
      "fault_code": self.fault_code,
      "fault": self.fault,
      "committed_controls": self.controls,
      "mount_requests": self.mount_requests,
      "request_sim_time_s": self._requested_at,
      "alignment_start_sim_time_s": self.entry_capture["time_s"]
      if self.entry_capture
      else None,
      "cpp_activation_sim_time_s": self._hold_started,
      "cpp_committed_controls": self._handoff_controls,
      "cpp_next_local_time_s": self._handoff_controls * 0.02 if self.handoff else None,
      "walking_authority_released": self.walking_released,
      "pre_placement_diagnostic": asdict(self.pre_geometry)
      if self.pre_geometry
      else None,
      "post_policy_entry_gate": asdict(self.post_geometry)
      if self.post_geometry
      else None,
      "strict_mount_dwell_samples": self._mount_stable_samples,
      "saturation_counts": copy.deepcopy(self.saturation_counts),
      "handoff_transition": copy.deepcopy(self.handoff.latest)
      if self.handoff
      else None,
      "plant_epoch": self._plant_epoch,
    }
    if self.handoff_start_mode != "measured_q":
      result["handoff_start_mode"] = self.handoff_start_mode
      result["prepared_target_capture"] = copy.deepcopy(self.prepared_target_capture)
    if self._home_settle_controls:
      result.update(
        handoff_start_mode=self.handoff_start_mode,
        home_settle_controls=self._home_settle_controls,
        home_settle_committed_controls=self.home_settle_steps,
        home_settle_start_sim_time_s=self._home_settle_started,
        measured_target_capture=copy.deepcopy(self.measured_target_capture),
      )
    return result

  @property
  def last_handoff_input(self):
    """Copy of the actual actor's last selected history, or None in HOLD."""
    value = getattr(self.handoff, "last_input", None)
    return None if value is None else value.copy()

  def close(self):
    if self.phase != Phase.FAULT:
      self.fail("coordinator closed")
    if self.handoff is not None:
      self.handoff.close()

  def __enter__(self):
    return self

  def __exit__(self, *_):
    self.close()
