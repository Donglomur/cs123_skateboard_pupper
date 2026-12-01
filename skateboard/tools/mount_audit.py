"""Measure mounting from the first episode, before any reset can hide a failure.

Usage (repo root):
  uv run python skateboard/tools/mount_audit.py --stage mount \\
    --policy path/to/model_1000.pt --output mount_audit.json --device cuda:0

The task's success termination is disabled for this audit: reaching the actual
stable goal for the task's configured dwell is recorded, then the policy must
retain it until the 15 s deadline. All other terminations remain. Terminal measurements are copied before
manual reset, and later episodes never enter the statistics. This evaluates the
selected curriculum stage; a settle-stage pass is not evidence of floor-to-deck
mounting.

The legacy deploy readiness proxy uses only body tilt, angular velocity, joint velocity
and distance from the frozen rider's default pose. It has a 1 s dwell and cannot
prove deck contact. False readiness is measured against the simulator's actual
stable goal. Fresh IMU and joystick data are additional hardware requirements,
not validated by this simulation. --rider-policy selects the JSON used for this
pose comparison only: transfer to the rider is NOT executed or certified here.
Physical retention and readiness-guard results are reported separately.
--criterion physical selects the unchanged physical retention checks for the
exit status; the default combined additionally requires the guard to detect all
retained mounts without false readiness. A guard that never fires cannot pass.
The existing retained_successes count measures goal dwell and stance retention
only; it does not exclude joint-limit or torque-saturation violations. The
strict_physical_accepted_trials count additionally requires no joint-limit
crossing and a torque-saturated sample fraction <= 5% in each first episode.
Per-trial flags expose the overlap between retention and these safety checks.
Contract 4 additionally gates readiness on both deck and both floor supports;
these are simulator measurements, not a qualified hardware support estimator.

--nominal removes startup physical randomization and placement noise while
preserving actor noise and IMU latency. --home-hold-seconds 1 holds HOME before
policy activation, then repeats a newly measured frame into the actor history.
These are development entry diagnostics, not randomized qualification or the
controller's startup/fade sequence. Policy time still runs from zero to 15 s.

--stage mount-reference selects the versioned frozen reference plus residual
action task. Its reference clock starts at policy activation and remains paused
during a HOME hold. A zero residual replays the scripted teacher; an audit pass
alone does not establish that the residual actor has learned a mounting skill.

The board-* stages use the separately versioned board-aware feedback policy.
Only board-floor-free evaluates a complete mount with a freely moving board.
Fixed-board and partial-start results are curriculum diagnostics. Each board
audit uses one declared starting stage, with no easier-start training mixture.

--ground-landing-telemetry optionally records the first original physical and
native-readiness eligible event, right-foot XY errors and their joint dwell.
It also records later compatibility separately, without replacing the first
event, changing audit acceptance, or installing training-only terminations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

TASKS = {
  "settle": "Mjlab-SkateSplit-MountSettle-Pupper-v3",
  "one-foot": "Mjlab-SkateSplit-MountOneFoot-Pupper-v3",
  "mount": "Mjlab-SkateSplit-Mount-Pupper-v3",
  "mount-reference": "Mjlab-SkateSplit-MountReference-Pupper-v3",
  "board-settle-fixed": "Mjlab-SkateSplit-MountBoardSettle-Pupper-v3",
  "board-one-foot-fixed": "Mjlab-SkateSplit-MountBoardOneFoot-Pupper-v3",
  "board-floor-fixed": "Mjlab-SkateSplit-MountBoardFixed-Pupper-v3",
  "board-floor-free": "Mjlab-SkateSplit-MountBoard-Pupper-v3",
}
BOARD_AUDIT_STAGES = {
  TASKS["board-settle-fixed"]: "settle_fixed",
  TASKS["board-one-foot-fixed"]: "one_foot_fixed",
  TASKS["board-floor-fixed"]: "floor_fixed",
  TASKS["board-floor-free"]: "floor_free",
}
DEFAULT_RIDER = (
  Path(__file__).resolve().parents[1] / "policies" / "split_steer_v6_max0.3_policy.json"
)
TIMEOUT_S = 15.0
GUARD_DWELL_S = 1.0
LEGACY_GUARD_PROFILE = "proprioceptive_v1"
BOARD_GUARD_PROFILE = "board_aware_support_v1"
GUARD_LIMITS = {
  "body_tilt": 0.35,
  "angular_speed": 0.5,
  "joint_speed": 1.0,
  "rider_pose_error": 0.25,
}


def readiness_proxy(
  body_tilt: np.ndarray,
  angular_speed: np.ndarray,
  joint_speed: np.ndarray,
  rider_pose_error: np.ndarray,
) -> np.ndarray:
  """Instantaneous proprioceptive conditions, deliberately without contacts."""
  values = (body_tilt, angular_speed, joint_speed, rider_pose_error)
  return np.logical_and.reduce(
    [
      np.isfinite(value) & (np.abs(value) <= limit)
      for value, limit in zip(values, GUARD_LIMITS.values(), strict=True)
    ]
  )


def board_readiness_proxy(
  proprioceptive_ready: np.ndarray,
  deck_contacts: np.ndarray,
  ground_contacts: np.ndarray,
) -> np.ndarray:
  """Contract 4 additionally requires all four intended support measurements.

  This still does not imply the complete physical goal (including alignment,
  board speed and retention), which is independently measured by the audit.
  """
  n = len(proprioceptive_ready)
  if deck_contacts.shape != (n, 2) or ground_contacts.shape != (n, 2):
    raise ValueError("Board readiness requires front/back deck and floor support")
  return (
    np.asarray(proprioceptive_ready, dtype=bool)
    & np.all(np.asarray(deck_contacts) == 1, axis=1)
    & np.all(np.asarray(ground_contacts) == 1, axis=1)
  )


def _nullable(values: np.ndarray) -> list[float | None]:
  return [float(x) if np.isfinite(x) else None for x in values]


class GroundLandingDiagnostics:
  """Read-only first-episode landing diagnostics from existing true buffers.

  These timers reproduce the training objective's original eligibility and
  new foot intersection, independently of the audit's retention verdict and
  selected rider-pose proxy. Later compatible samples never repair the first
  event. No state here can terminate, reset, or control a simulated world.
  """

  def __init__(self, num_envs: int, step_dt: float, reset_stage: int):
    from mjlab.tasks.pupper_skate.board_aware_objective import (
      GUARD_DWELL_S as NATIVE_GUARD_DWELL_S,
    )
    from mjlab.tasks.pupper_skate.board_aware_objective import (
      PHYSICAL_DWELL_S,
    )
    from mjlab.tasks.pupper_skate.board_ground_landing import (
      FOOT_DWELL_S,
      FOOT_MAX_NORM_M,
      ground_landing_objective,
    )

    if num_envs < 1 or step_dt != 0.02 or reset_stage not in (0, 1, 2):
      raise ValueError("Landing diagnostics require board-stage labels and 20 ms steps")
    self.num_envs, self.step_dt = num_envs, step_dt
    self.reset_stage = reset_stage
    self.objective = ground_landing_objective()
    self.physical_dwell_s, self.guard_dwell_s = PHYSICAL_DWELL_S, NATIVE_GUARD_DWELL_S
    self.foot_dwell_s, self.foot_max_norm_m = FOOT_DWELL_S, FOOT_MAX_NORM_M
    # Match the native float32 accumulators and their 1e-6 boundary tolerance.
    self.stable_time = np.zeros(num_envs, dtype=np.float32)
    self.guard_time = np.zeros(num_envs, dtype=np.float32)
    self.foot_time = np.zeros(num_envs, dtype=np.float32)
    self.max_foot_time = np.zeros(num_envs, dtype=np.float32)
    self.samples = np.zeros(num_envs, dtype=int)
    self.failure_veto_samples = np.zeros(num_envs, dtype=int)
    self.nonfinite_foot_samples = np.zeros(num_envs, dtype=int)
    self.later_eligible_samples = np.zeros(num_envs, dtype=int)
    self.first_event: list[dict[str, Any] | None] = [None] * num_envs
    self.later_compatible: list[dict[str, Any] | None] = [None] * num_envs
    self.last_control_step = 0

  def update(
    self,
    *,
    control_step: int,
    active: np.ndarray,
    physical_stable: np.ndarray,
    native_ready: np.ndarray,
    current_failure: np.ndarray,
    foot_xy_deck: np.ndarray,
    errors_xy: np.ndarray,
  ) -> None:
    if type(control_step) is not int or control_step <= self.last_control_step:
      raise ValueError(
        "Landing telemetry requires one update per increasing control step"
      )
    active = np.asarray(active, dtype=bool)
    stable = np.asarray(physical_stable, dtype=bool)
    ready = np.asarray(native_ready, dtype=bool)
    failure = np.asarray(current_failure, dtype=bool)
    feet = np.asarray(foot_xy_deck)
    errors = np.asarray(errors_xy)
    if any(x.shape != (self.num_envs,) for x in (active, stable, ready, failure)) or (
      feet.shape != (self.num_envs, 2, 2) or errors.shape != feet.shape
    ):
      raise ValueError("Landing telemetry requires FR/BR XY arrays for every world")
    self.last_control_step = control_step
    norms = np.linalg.norm(errors, axis=2)
    finite = np.isfinite(feet).all(axis=(1, 2)) & np.isfinite(norms).all(axis=1)
    safe = ~failure
    foot_pass = (
      stable & ready & safe & finite & (norms.max(axis=1) <= self.foot_max_norm_m)
    )
    for timer, passed in (
      (self.stable_time, stable & safe),
      (self.guard_time, ready & safe),
      (self.foot_time, foot_pass),
    ):
      timer[active] = np.where(passed[active], timer[active] + self.step_dt, 0.0)
    self.max_foot_time[active] = np.maximum(
      self.max_foot_time[active], self.foot_time[active]
    )
    self.samples += active
    self.failure_veto_samples += active & failure
    self.nonfinite_foot_samples += active & ~finite
    eligible = active & safe & (self.stable_time >= self.physical_dwell_s - 1e-6)
    eligible &= self.guard_time >= self.guard_dwell_s - 1e-6
    compatible = eligible & (self.foot_time >= self.foot_dwell_s - 1e-6)

    def event(i: int) -> dict[str, Any]:
      return {
        "control_step": control_step,
        "policy_time_s": control_step * self.step_dt,
        "reset_stage": self.reset_stage,
        "physical_dwell_s": float(self.stable_time[i]),
        "native_readiness_dwell_s": float(self.guard_time[i]),
        "foot_dwell_s": float(self.foot_time[i]),
        "foot_xy_deck_m": [_nullable(row) for row in feet[i]],
        "foot_xy_error_m": [_nullable(row) for row in errors[i]],
        "foot_norm_error_m": _nullable(norms[i]),
        "current_physical_stable": bool(stable[i]),
        "current_native_readiness": bool(ready[i]),
        "current_failure": bool(failure[i]),
        "prior_native_failure_samples": int(self.failure_veto_samples[i]),
        "native_episode_failure_free": bool(self.failure_veto_samples[i] == 0),
        "compatible": bool(compatible[i]),
      }

    for i in np.flatnonzero(eligible):
      if self.first_event[i] is None:
        self.first_event[i] = event(i)
      else:
        self.later_eligible_samples[i] += 1
        if compatible[i] and self.later_compatible[i] is None:
          self.later_compatible[i] = event(i)

  def summary(self, original_audit: dict[str, Any]) -> dict[str, Any]:
    first = [event for event in self.first_event if event is not None]
    compatible = sum(bool(event["compatible"]) for event in first)
    trials = []
    for i in range(self.num_envs):
      trials.append(
        {
          "trial": i,
          "reset_stage": self.reset_stage,
          "samples": int(self.samples[i]),
          "first_original_eligible_event": self.first_event[i],
          "first_later_compatible_sample": self.later_compatible[i],
          "later_original_eligible_samples": int(self.later_eligible_samples[i]),
          "longest_foot_dwell_s": float(self.max_foot_time[i]),
          "current_failure_veto_samples": int(self.failure_veto_samples[i]),
          "nonfinite_foot_samples": int(self.nonfinite_foot_samples[i]),
          "original_audit_retained_success": original_audit[
            "retained_success_per_trial"
          ][i],
          "original_audit_strict_physical_accepted": original_audit[
            "strict_physical_accepted_per_trial"
          ][i],
        }
      )
    return {
      "schema_version": 1,
      "scope": "first physical episode diagnostics; no rider handoff qualification",
      "evaluation_criteria_changed": False,
      "training_termination_installed": False,
      "objective_reference": self.objective,
      "frame": "articulated_deck_body",
      "foot_order": ["FR", "BR"],
      "target_runtime_cast": "native foot-buffer dtype (float32)",
      "measurement_source": "existing true simulator buffers; no new observations or RNG",
      "event_basis": "current-state native-equivalent physical 1.5 s and readiness 1 s, with current failure veto including measured joint limits, on the unchanged audit trajectory",
      "prior_failure_caveat": "audit can continue after a joint-limit crossing that native training would terminate; each event records that history and is not native-episode qualification",
      "audit_proxy_basis": "unchanged; may use a separately selected rider default pose",
      "later_sample_basis": "first compatible eligible sample strictly after the first original event; does not revise that event",
      "num_trials": self.num_envs,
      "first_original_eligible_trials": len(first),
      "compatible_first_event_trials": compatible,
      "incompatible_first_event_trials": len(first) - compatible,
      "no_original_eligible_event_trials": self.num_envs - len(first),
      "later_compatible_trials": sum(
        event is not None for event in self.later_compatible
      ),
      "per_trial": trials,
    }


class ReadinessDiagnostics:
  """Read-only attribution of the existing first-episode readiness proxy.

  Inputs are already-computed true simulator measurements, not actor features.
  This collector never decides acceptance, samples sensors, or resets a world.
  ``physical_stable`` is the audit's failure/finite-qualified stable predicate.
  """

  def __init__(
    self,
    num_envs: int,
    step_dt: float,
    require_support: bool,
    joint_names: tuple[str, ...] | None = None,
  ):
    self.num_envs, self.step_dt = num_envs, step_dt
    self.require_support = require_support
    self.joint_names = list(joint_names) if joint_names is not None else None
    self.scalar_names = (
      "body_tilt",
      "angular_speed",
      "joint_speed",
      "rider_pose_error",
    )
    self.names = (*self.scalar_names, "all_supports", "guard_intersection")
    shape = (num_envs, len(self.names))
    self.samples = np.zeros(num_envs, dtype=int)
    self.stable_samples = np.zeros(num_envs, dtype=int)
    self.passes = np.zeros(shape, dtype=int)
    self.stable_passes = np.zeros(shape, dtype=int)
    self.nonfinite = np.zeros(shape, dtype=int)
    self.dwell = np.zeros(shape)
    self.max_dwell = np.zeros(shape)
    self.stable_dwell = np.zeros(shape)
    self.max_stable_dwell = np.zeros(shape)
    self.minimum_margin = np.full(shape, np.inf)
    self.maximum_margin = np.full(shape, -np.inf)
    self.stable_minimum_margin = np.full(shape, np.inf)
    self.stable_maximum_margin = np.full(shape, -np.inf)
    self.pose_joint_failures = np.zeros((num_envs, 12), dtype=int)
    self.speed_joint_failures = np.zeros((num_envs, 12), dtype=int)
    self.stable_pose_joint_failures = np.zeros((num_envs, 12), dtype=int)
    self.stable_speed_joint_failures = np.zeros((num_envs, 12), dtype=int)
    self.support_failures = np.zeros((num_envs, 4), dtype=int)
    self.reconstruction_mismatches = np.zeros(num_envs, dtype=int)

  def update(
    self,
    *,
    active: np.ndarray,
    physical_stable: np.ndarray,
    audit_finite: np.ndarray,
    body_tilt: np.ndarray,
    angular_speed: np.ndarray,
    joint_velocity: np.ndarray,
    joint_position: np.ndarray,
    rider_default: np.ndarray,
    deck_contacts: np.ndarray,
    ground_contacts: np.ndarray,
    proxy: np.ndarray,
  ) -> None:
    active = np.asarray(active, dtype=bool)
    stable = np.asarray(physical_stable, dtype=bool)
    pose_error = np.abs(joint_position - rider_default)
    speed = np.abs(joint_velocity)
    scalars = np.column_stack(
      (
        body_tilt,
        angular_speed,
        np.max(speed, axis=1),
        np.max(pose_error, axis=1),
      )
    )
    limits = np.asarray([GUARD_LIMITS[name] for name in self.scalar_names])
    finite = np.isfinite(scalars)
    scalar_pass = finite & (np.abs(scalars) <= limits)
    supports = np.column_stack((deck_contacts, ground_contacts))
    support_pass = np.all(supports == 1, axis=1)
    support_finite = np.isfinite(supports).all(axis=1)
    reconstructed = scalar_pass.all(axis=1)
    if self.require_support:
      reconstructed &= support_pass
    # The actual preexisting proxy remains authoritative, including legacy
    # audits whose readiness does not require board support.
    self.reconstruction_mismatches += active & (reconstructed != proxy)
    passed = np.column_stack((scalar_pass, support_pass, proxy & audit_finite))
    finite = np.column_stack(
      (
        finite,
        support_finite,
        finite.all(axis=1)
        & (support_finite if self.require_support else True)
        & audit_finite,
      )
    )
    # Scalar margins are limit - abs(value); support margin counts missing
    # supports negatively. A heterogeneous conjunction has no scalar margin.
    margins = np.column_stack(
      (
        limits - np.abs(scalars),
        (supports == 1).sum(axis=1) - 4,
        np.full(self.num_envs, np.nan),
      )
    )
    ids = np.flatnonzero(active)
    self.samples[ids] += 1
    self.stable_samples[ids] += stable[ids]
    self.passes[ids] += passed[ids]
    stable_pass = passed & stable[:, None]
    self.stable_passes[ids] += stable_pass[ids]
    self.nonfinite[ids] += ~finite[ids]
    self.dwell[ids] = np.where(passed[ids], self.dwell[ids] + self.step_dt, 0)
    self.max_dwell[ids] = np.maximum(self.max_dwell[ids], self.dwell[ids])
    self.stable_dwell[ids] = np.where(
      stable_pass[ids], self.stable_dwell[ids] + self.step_dt, 0
    )
    self.max_stable_dwell[ids] = np.maximum(
      self.max_stable_dwell[ids], self.stable_dwell[ids]
    )
    valid_margin = finite & np.isfinite(margins)
    self.minimum_margin[ids] = np.minimum(
      self.minimum_margin[ids], np.where(valid_margin[ids], margins[ids], np.inf)
    )
    self.maximum_margin[ids] = np.maximum(
      self.maximum_margin[ids], np.where(valid_margin[ids], margins[ids], -np.inf)
    )
    stable_margin = valid_margin & stable[:, None]
    self.stable_minimum_margin[ids] = np.minimum(
      self.stable_minimum_margin[ids],
      np.where(stable_margin[ids], margins[ids], np.inf),
    )
    self.stable_maximum_margin[ids] = np.maximum(
      self.stable_maximum_margin[ids],
      np.where(stable_margin[ids], margins[ids], -np.inf),
    )
    pose_fail = ~np.isfinite(pose_error) | (
      pose_error > GUARD_LIMITS["rider_pose_error"]
    )
    speed_fail = ~np.isfinite(speed) | (speed > GUARD_LIMITS["joint_speed"])
    self.pose_joint_failures[ids] += pose_fail[ids]
    self.speed_joint_failures[ids] += speed_fail[ids]
    self.stable_pose_joint_failures[ids] += (pose_fail & stable[:, None])[ids]
    self.stable_speed_joint_failures[ids] += (speed_fail & stable[:, None])[ids]
    self.support_failures[ids] += supports[ids] != 1

  def summary(self) -> dict[str, Any]:
    def number(value):
      return float(value) if np.isfinite(value) else None

    trials = []
    for i in range(self.num_envs):
      predicates = {}
      for j, name in enumerate(self.names):
        predicates[name] = {
          "pass_samples": int(self.passes[i, j]),
          "fail_samples": int(self.samples[i] - self.passes[i, j]),
          "nonfinite_samples": int(self.nonfinite[i, j]),
          "longest_pass_dwell_s": float(self.max_dwell[i, j]),
          "pass_samples_while_physically_stable": int(self.stable_passes[i, j]),
          "fail_samples_while_physically_stable": int(
            self.stable_samples[i] - self.stable_passes[i, j]
          ),
          "longest_physically_stable_pass_dwell_s": float(self.max_stable_dwell[i, j]),
          "minimum_margin": number(self.minimum_margin[i, j]),
          "maximum_margin": number(self.maximum_margin[i, j]),
          "minimum_margin_while_physically_stable": number(
            self.stable_minimum_margin[i, j]
          ),
          "maximum_margin_while_physically_stable": number(
            self.stable_maximum_margin[i, j]
          ),
        }
      trials.append(
        {
          "samples": int(self.samples[i]),
          "physically_stable_samples": int(self.stable_samples[i]),
          "predicates": predicates,
          "pose_failure_samples_by_joint": self.pose_joint_failures[i].tolist(),
          "speed_failure_samples_by_joint": self.speed_joint_failures[i].tolist(),
          "physically_stable_pose_failure_samples_by_joint": self.stable_pose_joint_failures[
            i
          ].tolist(),
          "physically_stable_speed_failure_samples_by_joint": self.stable_speed_joint_failures[
            i
          ].tolist(),
          "support_failure_samples": self.support_failures[i].tolist(),
          "proxy_reconstruction_mismatch_samples": int(
            self.reconstruction_mismatches[i]
          ),
        }
      )
    return {
      "schema_version": 1,
      "measurement_source": "true simulator state; independent of noisy actor features",
      "scope": "first-episode post-step proxy diagnostics only; no controller transfer or freshness test",
      "physical_stable_basis": "existing audit stable predicate after failure and finite checks",
      "guard_intersection_basis": "existing readiness proxy AND finite joint-speed, torque-use and board-travel telemetry; same eligibility as audit guard_dwell",
      "step_dt_s": self.step_dt,
      "thresholds_inclusive": GUARD_LIMITS.copy(),
      "threshold_units": {
        "body_tilt": "rad",
        "angular_speed": "rad/s",
        "joint_speed": "rad/s",
        "rider_pose_error": "rad",
      },
      "supports_required_for_proxy": self.require_support,
      "support_order": ["FL_deck", "BL_deck", "FR_floor", "BR_floor"],
      "joint_order": "same canonical order as audit robot joint positions and rider default",
      "joint_names": self.joint_names,
      "margin_convention": "limit - abs(value), positive is inside; support margin is qualified count minus four; conjunction has no scalar margin",
      "per_trial": trials,
    }


@dataclass
class FirstEpisodeAudit:
  """Accumulate terminal-state samples; each env contributes exactly one trial."""

  num_envs: int
  step_dt: float
  goal_dwell_s: float = 0.5
  elapsed: np.ndarray = field(init=False)
  finished: np.ndarray = field(init=False)
  failed: np.ndarray = field(init=False)
  completion_time: np.ndarray = field(init=False)
  stable_dwell: np.ndarray = field(init=False)
  max_stable_dwell: np.ndarray = field(init=False)
  guard_dwell: np.ndarray = field(init=False)
  ready_ever: np.ndarray = field(init=False)
  first_ready_time: np.ndarray = field(init=False)
  first_ready_stable: np.ndarray = field(init=False)
  first_ready_deck: np.ndarray = field(init=False)
  false_ready_ever: np.ndarray = field(init=False)
  contact_loss_after_goal: np.ndarray = field(init=False)
  stability_loss_after_goal: np.ndarray = field(init=False)
  joint_limit_ever: np.ndarray = field(init=False)
  last_stable: np.ndarray = field(init=False)
  last_deck: np.ndarray = field(init=False)
  last_ground: np.ndarray = field(init=False)
  samples: np.ndarray = field(init=False)
  saturated_samples: np.ndarray = field(init=False)
  ready_samples: np.ndarray = field(init=False)
  false_ready_samples: np.ndarray = field(init=False)
  peak_joint_speed: np.ndarray = field(init=False)
  peak_torque_use: np.ndarray = field(init=False)
  board_travel: np.ndarray = field(init=False)
  termination_counts: dict[str, int] = field(default_factory=dict)
  entry_protocol: dict[str, Any] = field(default_factory=dict)

  def __post_init__(self) -> None:
    if self.num_envs < 1 or not math.isfinite(self.step_dt) or self.step_dt <= 0:
      raise ValueError("num_envs and step_dt must be positive")
    if not math.isfinite(self.goal_dwell_s) or self.goal_dwell_s <= 0:
      raise ValueError("goal_dwell_s must be finite and positive")
    for name in (
      "elapsed",
      "stable_dwell",
      "max_stable_dwell",
      "guard_dwell",
      "peak_joint_speed",
      "peak_torque_use",
      "board_travel",
    ):
      setattr(self, name, np.zeros(self.num_envs))
    for name in (
      "finished",
      "failed",
      "ready_ever",
      "false_ready_ever",
      "contact_loss_after_goal",
      "stability_loss_after_goal",
      "first_ready_stable",
      "joint_limit_ever",
      "last_stable",
    ):
      setattr(self, name, np.zeros(self.num_envs, dtype=bool))
    for name in (
      "samples",
      "saturated_samples",
      "ready_samples",
      "false_ready_samples",
    ):
      setattr(self, name, np.zeros(self.num_envs, dtype=int))
    self.completion_time = np.full(self.num_envs, np.nan)
    self.first_ready_time = np.full(self.num_envs, np.nan)
    self.first_ready_deck = np.zeros((self.num_envs, 2), dtype=bool)
    self.last_deck = np.zeros((self.num_envs, 2), dtype=bool)
    self.last_ground = np.zeros((self.num_envs, 2), dtype=bool)

  def update(
    self,
    *,
    stable: np.ndarray,
    proxy: np.ndarray,
    deck_contacts: np.ndarray,
    ground_contacts: np.ndarray,
    done: np.ndarray,
    failure: np.ndarray,
    joint_limit: np.ndarray,
    joint_speed: np.ndarray,
    torque_use: np.ndarray,
    board_travel: np.ndarray,
    terminations: dict[str, np.ndarray] | None = None,
  ) -> None:
    """Record one pre-reset state. Simultaneous goal and failure is a failure."""
    active = ~self.finished
    if not active.any():
      return
    self.elapsed[active] += self.step_dt
    self.samples[active] += 1
    finite = np.isfinite(joint_speed) & np.isfinite(torque_use)
    finite &= np.isfinite(board_travel)
    failed_now = np.asarray(failure, dtype=bool) | ~finite
    valid_stable = np.asarray(stable, dtype=bool) & ~failed_now
    was_complete = np.isfinite(self.completion_time)
    self.stable_dwell[active] = np.where(
      valid_stable[active], self.stable_dwell[active] + self.step_dt, 0.0
    )
    self.max_stable_dwell = np.maximum(self.max_stable_dwell, self.stable_dwell)
    completed = active & ~was_complete & (self.stable_dwell + 1e-9 >= self.goal_dwell_s)
    self.completion_time[completed] = self.elapsed[completed]
    self.guard_dwell[active] = np.where(
      np.asarray(proxy, dtype=bool)[active] & finite[active],
      self.guard_dwell[active] + self.step_dt,
      0.0,
    )
    ready = active & (self.elapsed + 1e-9 >= GUARD_DWELL_S)
    ready &= self.guard_dwell + 1e-9 >= GUARD_DWELL_S
    false_ready = ready & ~valid_stable
    first_ready = ready & ~self.ready_ever
    self.first_ready_time[first_ready] = self.elapsed[first_ready]
    self.first_ready_stable[first_ready] = valid_stable[first_ready]
    self.first_ready_deck[first_ready] = deck_contacts[first_ready]
    self.ready_ever |= ready
    self.false_ready_ever |= false_ready
    self.ready_samples += ready
    self.false_ready_samples += false_ready
    self.contact_loss_after_goal |= (
      active & was_complete & ~np.all(deck_contacts, axis=1)
    )
    self.stability_loss_after_goal |= active & was_complete & ~valid_stable
    self.joint_limit_ever |= active & np.asarray(joint_limit, dtype=bool)
    self.saturated_samples += active & (torque_use >= 0.95)
    self.peak_joint_speed[active] = np.maximum(
      self.peak_joint_speed[active], np.where(finite[active], joint_speed[active], 0)
    )
    self.peak_torque_use[active] = np.maximum(
      self.peak_torque_use[active], np.where(finite[active], torque_use[active], 0)
    )
    self.board_travel[active] = board_travel[active]
    self.last_stable[active] = valid_stable[active]
    self.last_deck[active] = deck_contacts[active]
    self.last_ground[active] = ground_contacts[active]
    self.failed |= active & failed_now
    ending = active & (np.asarray(done, dtype=bool) | failed_now)
    for name, mask in (terminations or {}).items():
      count = int(np.count_nonzero(ending & mask))
      if count:
        self.termination_counts[name] = self.termination_counts.get(name, 0) + count
    nonfinite_count = int(np.count_nonzero(active & ~finite))
    if nonfinite_count:
      self.termination_counts["audit_nonfinite"] = (
        self.termination_counts.get("audit_nonfinite", 0) + nonfinite_count
      )
    self.finished |= ending

  def summary(self, criterion: str = "combined") -> dict[str, Any]:
    if criterion not in ("physical", "combined"):
      raise ValueError("criterion must be physical or combined")
    completed = np.isfinite(self.completion_time)
    retained = (
      self.finished
      & completed
      & self.last_stable
      & ~self.failed
      & ~self.stability_loss_after_goal
    )
    saturation = np.divide(
      self.saturated_samples,
      self.samples,
      out=np.zeros(self.num_envs),
      where=self.samples > 0,
    )
    strict_physical_accepted = retained & ~self.joint_limit_ever & (saturation <= 0.05)
    # Keep physical acceptance independent of the proprioceptive proxy. These
    # checks are unchanged: every first trial must retain its mount until the
    # observation deadline, with no joint limits or sustained torque saturation.
    physical_passed = bool(
      retained.all() and not self.joint_limit_ever.any() and saturation.max() <= 0.05
    )
    coverage_denominator = int(retained.sum())
    coverage_numerator = int((retained & self.ready_ever).sum())
    guard_passed = bool(
      coverage_denominator > 0
      and self.ready_ever.any()
      and coverage_numerator == coverage_denominator
      and not self.false_ready_ever.any()
    )
    combined_passed = physical_passed and guard_passed
    passed = physical_passed if criterion == "physical" else combined_passed
    total_ready = int(self.ready_samples.sum())
    return {
      "verdict": "PASS" if passed else "FAIL",
      "criterion": criterion,
      "physical_verdict": "PASS" if physical_passed else "FAIL",
      "guard_verdict": "PASS" if guard_passed else "FAIL",
      "combined_verdict": "PASS" if combined_passed else "FAIL",
      "goal_dwell_s": self.goal_dwell_s,
      "num_trials": self.num_envs,
      "completed_trials": int(completed.sum()),
      "completion_rate": float(completed.mean()),
      "retained_successes": int(retained.sum()),
      "retained_success_rate": float(retained.mean()),
      "retained_success_per_trial": retained.tolist(),
      "retained_success_basis": (
        "first-episode goal dwell and stance retention only; "
        "excludes joint-limit and torque-saturation checks"
      ),
      "strict_physical_accepted_per_trial": strict_physical_accepted.tolist(),
      "strict_physical_accepted_trials": int(strict_physical_accepted.sum()),
      "strict_physical_acceptance_rate": float(strict_physical_accepted.mean()),
      "strict_physical_acceptance_basis": (
        "retained first-episode mount, no joint-limit crossing, and "
        "torque-saturated sample fraction <= 0.05; independent of readiness guard"
      ),
      "failed_trials": int(self.failed.sum()),
      "unfinished_trials": int((~self.finished).sum()),
      "finished_without_goal": int((self.finished & ~completed).sum()),
      "completion_time_s": _nullable(self.completion_time),
      "completion_time_mean_s": (
        float(self.completion_time[completed].mean()) if completed.any() else None
      ),
      "remaining_on_deck": int(np.all(self.last_deck, axis=1).sum()),
      "stable_at_end": int(self.last_stable.sum()),
      "deck_contact_at_end": self.last_deck.tolist(),
      "ground_contact_at_end": self.last_ground.tolist(),
      "contact_loss_after_goal_trials": int(self.contact_loss_after_goal.sum()),
      "stability_loss_after_goal_trials": int(self.stability_loss_after_goal.sum()),
      "proxy_ready_trials": int(self.ready_ever.sum()),
      "guard_coverage_basis": "retained first-episode mounts",
      "guard_coverage_eligible_trials": coverage_denominator,
      "guard_covered_trials": coverage_numerator,
      "guard_coverage_rate": (
        coverage_numerator / coverage_denominator if coverage_denominator else None
      ),
      "first_proxy_ready_time_s": _nullable(self.first_ready_time),
      "first_proxy_ready_stable": [
        bool(stable) if ready else None
        for ready, stable in zip(self.ready_ever, self.first_ready_stable, strict=True)
      ],
      "first_proxy_ready_deck_contacts": [
        contacts.tolist() if ready else None
        for ready, contacts in zip(self.ready_ever, self.first_ready_deck, strict=True)
      ],
      "first_proxy_ready_false_trials": int(
        (self.ready_ever & ~self.first_ready_stable).sum()
      ),
      "false_ready_trials": int(self.false_ready_ever.sum()),
      "false_ready_rate_all_trials": float(self.false_ready_ever.mean()),
      "proxy_ready_samples": total_ready,
      "false_ready_samples": int(self.false_ready_samples.sum()),
      "false_ready_fraction_when_ready": (
        float(self.false_ready_samples.sum() / total_ready) if total_ready else None
      ),
      "joint_limit_trials": int(self.joint_limit_ever.sum()),
      "joint_limit_ever_per_trial": self.joint_limit_ever.tolist(),
      "torque_saturated_fraction_per_trial": saturation.tolist(),
      "peak_joint_speed_rad_s": self.peak_joint_speed.tolist(),
      "peak_torque_fraction": self.peak_torque_use.tolist(),
      "board_displacement_m": _nullable(self.board_travel),
      "observed_seconds": self.elapsed.tolist(),
      "max_stable_dwell_s": self.max_stable_dwell.tolist(),
      "terminations": self.termination_counts.copy(),
    }


def configure_audit(cfg: Any) -> float:
  """Keep actual terminal state and observe persistence after goal completion."""
  if "incompatible_first_handoff" in cfg.terminations:
    raise ValueError("Original audit cannot activate training-only landing termination")
  dwell = float(cfg.terminations["mount_success"].params["dwell_s"])
  if not math.isfinite(dwell) or dwell <= 0:
    raise ValueError("mount success dwell must be finite and positive")
  cfg.auto_reset = False
  cfg.episode_length_s = TIMEOUT_S
  cfg.terminations.pop("mount_success")
  # This reward reads the success termination by name. It is irrelevant to
  # deterministic inference and cannot remain after removing that termination.
  cfg.rewards.pop("mount_completion", None)
  return dwell


def configure_entry(cfg: Any, *, nominal: bool = False) -> None:
  """Select a diagnostic reset without changing observation noise or latency.

  Nominal means the registered pose with no startup physical randomization or
  placement noise. It does not mean noise-free observations. Default False is
  an exact no-op on the registered audit configuration.
  """
  if nominal:
    cfg.events = {
      name: term for name, term in cfg.events.items() if term.mode != "startup"
    }
    reset_name = (
      "reset_board_mount" if "reset_board_mount" in cfg.events else "reset_mount"
    )
    cfg.events[reset_name].params.update(
      xy_noise=0.0, yaw_noise=0.0, relative_yaw_noise=0.0
    )


def board_audit_context(
  task: str, cfg: Any, board: Any | None = None
) -> dict[str, Any] | None:
  """Validate the evaluated stage independently of a checkpoint's training stage.

  A trained checkpoint may genuinely generalize to a later starting stage. Its
  provenance must not silently choose the evaluator's reset distribution or
  board constraint. Every audit uses the named stage without training mixtures.
  """
  if task not in BOARD_AUDIT_STAGES:
    return None
  from mjlab.tasks.pupper_skate.mdp.mount_curriculum import (
    get_board_mount_stage,
    reset_board_mount_layout,
  )

  stage = get_board_mount_stage(BOARD_AUDIT_STAGES[task])
  reset = cfg.events["reset_mount"]
  params = reset.params
  if (
    reset.func is not reset_board_mount_layout
    or params.get("curriculum_stage") != stage.name
  ):
    raise ValueError("Board audit task and actual reset stage disagree")
  fraction = params.get("easier_start_fraction", 0.0)
  if type(fraction) not in (int, float) or not math.isfinite(fraction) or fraction != 0:
    raise ValueError("Board audit cannot include an easier-start training mixture")
  if board is not None:
    if board.is_fixed_base != stage.fixed_board:
      raise ValueError("Board audit stage and actual root constraint disagree")
    if stage.fixed_board and not board.is_mocap:
      raise ValueError("Fixed-board audit requires its declared resettable mocap root")
  full_mount = stage.full_floor_start and not stage.fixed_board
  actor = cfg.observations["actor"].terms["policy"]
  return {
    "evaluated_stage": stage.name,
    "reset_pose_stage": stage.reset_stage,
    "board_root_fixed": stage.fixed_board,
    "root_constraint_verified_in_runtime": board is not None,
    "full_floor_start": stage.full_floor_start,
    "full_floor_free_board": full_mount,
    "easier_start_fraction": 0.0,
    "actor_observation_noise_enabled": actor.params.get("add_noise", True),
    "readiness_guard_profile": BOARD_GUARD_PROFILE,
    "measurement_source": "simulated deck-body pose, kinematics and geometry-qualified support",
    "scope": (
      "full-floor mount with free board; controller handoff not evaluated"
      if full_mount
      else "curriculum-stage diagnostic; not free-board full-floor qualification"
    ),
  }


def entry_protocol(nominal: bool, home_hold_seconds: float) -> dict[str, Any]:
  """Describe the entry separately from the unchanged policy-time audit."""
  if not math.isfinite(home_hold_seconds) or home_hold_seconds < 0:
    raise ValueError("home_hold_seconds must be finite and nonnegative")
  diagnostic = nominal or home_hold_seconds > 0
  return {
    "nominal": nominal,
    "home_hold_seconds": home_hold_seconds,
    "scope": (
      "development entry diagnostic; not randomized qualification or controller startup"
      if diagnostic
      else "registered randomized-reset audit; no controller startup or rider handoff"
    ),
    "policy_horizon_s": TIMEOUT_S,
    "video_clock_origin": "policy_activation",
    "home_hold": {
      "requested_seconds": home_hold_seconds,
      "actual_seconds": 0.0,
      "completed": home_hold_seconds == 0,
      "status": "not_requested" if home_hold_seconds == 0 else "pending",
      "failed_trials": 0,
      "unattempted_trials": 0,
    },
  }


def _mount_reference_action(raw: Any) -> Any | None:
  """Return the concrete reference action, leaving legacy actions untouched."""
  manager = getattr(raw, "action_manager", None)
  get_term = getattr(manager, "get_term", None)
  if get_term is None:
    return None
  from mjlab.tasks.pupper_skate.mdp.mount_reference import MountReferenceAction

  action = get_term("joint_pos")
  return action if isinstance(action, MountReferenceAction) else None


def _board_aware_action(raw: Any) -> Any | None:
  """Identify the new action without treating a metadata label as proof."""
  manager = getattr(raw, "action_manager", None)
  get_term = getattr(manager, "get_term", None)
  if get_term is None:
    return None
  from mjlab.tasks.pupper_skate.mdp.mount_board_aware import BoardAwareMountAction

  action = get_term("joint_pos")
  return action if isinstance(action, BoardAwareMountAction) else None


def reference_clock_state(raw: Any) -> dict[str, Any] | None:
  """Copy the live reference clock without advancing it or reading observations."""
  action = _mount_reference_action(raw)
  if action is None:
    return None
  from mjlab.tasks.pupper_skate.mdp.mount_reference import mount_reference_metadata

  metadata = mount_reference_metadata(raw)
  ticks = action.reference_tick.detach().cpu().numpy().copy()
  return {
    "clock": metadata["clock"],
    "sample_period_s": metadata["sample_period_s"],
    "activation_tick": metadata["activation_tick"],
    "end_behavior": metadata["end_behavior"],
    "reference_tick": ticks.tolist(),
    "reference_index": np.minimum(ticks, len(metadata["joint_targets"]) - 1).tolist(),
    "source_trajectory_sha256": metadata["source_trajectory_sha256"],
    "target_table_sha256": metadata["target_table_sha256"],
  }


def hold_home_before_policy(
  raw: Any, env: Any, seconds: float
) -> tuple[dict[str, Any], np.ndarray]:
  """Hold HOME in continuous physics, then seed history from a measured frame.

  No entity, actuator, action, command, termination or IMU latency reset occurs.
  A failed first attempt aborts the whole batch before any policy call; surviving
  worlds are explicitly unattempted. Only a successful hold clears the episode
  clock and observation-manager history. Reference actions are paused for HOME
  and activated at reference tick zero only after a successful hold. This is not
  the controller's fade-in.
  """
  import torch

  from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import PUPPER_EFFORT_LIMIT

  info = entry_protocol(False, seconds)["home_hold"]
  failed = np.zeros(raw.num_envs, dtype=bool)
  if seconds == 0:
    return info, failed
  if raw.cfg.auto_reset:
    raise ValueError("HOME hold requires an audit with auto_reset=False")
  reference_action = _mount_reference_action(raw)
  if reference_action is not None:
    # Zero residual means replay the reference, not hold HOME. Pause the
    # reference explicitly so entry physics and its clock match the contract.
    reference_action.pause_reference()
  steps = max(1, math.ceil(seconds / raw.step_dt - 1e-9))
  zeros = torch.zeros(
    (raw.num_envs, raw.action_manager.total_action_dim), device=raw.device
  )
  joint_limit_ever = np.zeros(raw.num_envs, dtype=bool)
  saturated = np.zeros(raw.num_envs, dtype=int)
  peak_torque = np.zeros(raw.num_envs)
  reasons: dict[str, int] = {}
  completed_steps = 0
  original_horizon = raw.cfg.episode_length_s
  # Prehold time does not consume the policy's 15 s horizon. Physical failure
  # terms still run on every warmup step, even for holds longer than 15 s.
  raw.cfg.episode_length_s = max(original_horizon, (steps + 1) * raw.step_dt)
  robot = raw.scene["robot"]

  def array(tensor):
    return tensor.detach().cpu().numpy().copy()

  try:
    with torch.no_grad():
      for step in range(steps):
        _, _, done, _ = env.step(zeros)
        completed_steps = step + 1
        q, dq = array(robot.data.joint_pos), array(robot.data.joint_vel)
        bounds = array(robot.data.joint_pos_limits)
        torque = (
          np.max(np.abs(array(robot.data.actuator_force)), axis=1) / PUPPER_EFFORT_LIMIT
        )
        finite = (
          np.isfinite(q).all(axis=1) & np.isfinite(dq).all(axis=1) & np.isfinite(torque)
        )
        limits = np.any(
          (q < bounds[..., 0] - 1e-4) | (q > bounds[..., 1] + 1e-4), axis=1
        )
        joint_limit_ever |= limits
        saturated += finite & (torque >= 0.95)
        peak_torque = np.maximum(peak_torque, np.where(finite, torque, 0.0))
        failed = array(done).astype(bool) | ~finite | limits
        info["actual_seconds"] = (step + 1) * raw.step_dt
        for name in raw.termination_manager.active_terms:
          count = int(np.count_nonzero(array(raw.termination_manager.get_term(name))))
          if count:
            reasons[name] = reasons.get(name, 0) + count
        if not finite.all():
          reasons["home_hold_nonfinite"] = int((~finite).sum())
        if limits.any():
          reasons["home_hold_joint_limit"] = int(limits.sum())
        if failed.any():
          break
  finally:
    raw.cfg.episode_length_s = original_horizon
  info.update(
    joint_limit_trials=int(joint_limit_ever.sum()),
    joint_limit_per_trial=joint_limit_ever.tolist(),
    torque_saturated_fraction_per_trial=(saturated / completed_steps).tolist(),
    peak_torque_fraction=peak_torque.tolist(),
    terminations=reasons,
  )
  if failed.any():
    info.update(
      status="aborted",
      completed=False,
      failed_trials=int(failed.sum()),
      unattempted_trials=int((~failed).sum()),
    )
    return info, failed

  # Preserve physical/action prehistory and the monotonic simulation counter.
  # compute() without update_history=True can return unseeded history after a
  # reset; explicitly repeat this actual measured frame across the history.
  raw.episode_length_buf.zero_()
  if reference_action is not None:
    # Reset only the reference's activation clock. Its first reference enters
    # the seeded frame while the effective previous HOME command is retained.
    reference_action.activate_reference()
  raw.observation_manager.reset()
  observed = raw.observation_manager.compute(update_history=True)
  actor = observed["actor"]
  board_aware = _board_aware_action(raw) is not None
  if board_aware:
    from mjlab.tasks.pupper_skate.mdp.mount_board_aware import (
      BOARD_AWARE_FRAME_DIM,
      BOARD_AWARE_HISTORY,
    )

    frame, history = BOARD_AWARE_FRAME_DIM, BOARD_AWARE_HISTORY
  else:
    frame, history = 48, 20
  if not isinstance(actor, torch.Tensor) or actor.shape != (
    raw.num_envs,
    frame * history,
  ):
    raise RuntimeError(
      f"HOME activation needs the measured {frame} x {history} actor history"
    )
  frames = array(actor).reshape(raw.num_envs, history, frame)
  repeated = np.array_equal(frames, np.repeat(frames[:, -1:, :], history, axis=1))
  nonzero = np.any(frames != 0, axis=(1, 2))
  if not np.isfinite(frames).all() or not nonzero.all() or not repeated:
    raise RuntimeError(
      "HOME activation history must repeat a finite, nonzero measured frame"
    )
  history_seed = {
    "protocol": "observation_manager.reset then compute(update_history=True), without a physics or actuator reset",
    "observation_sampling": "one additional noisy measurement advances the existing IMU observation buffer at unchanged physics time, matching the corrected-entry diagnostic",
    "all20frames_repeat": repeated,
    "all_zero": False,
    "measured_frame": frames[:, -1].tolist(),
    "actor_history_sha256": hashlib.sha256(frames.tobytes()).hexdigest(),
    "common_step_counter": int(raw.common_step_counter),
  }
  if board_aware:
    history_seed.pop("all20frames_repeat")
    history_seed.update(
      all_frames_repeat=repeated,
      history_length=history,
      frame_size=frame,
      frame_order="oldest_first",
      observation_sampling=(
        "one additional board-aware measurement at unchanged physics time; "
        "existing sensor and actuator prehistory retained"
      ),
    )
  info.update(
    status="completed",
    completed=True,
    history_seed=history_seed,
  )
  return info, failed


def reset_finished_envs(raw: Any, env_ids: Any) -> None:
  """Reset ended worlds without advancing live trials' observation or motor history.

  ManagerBasedRlEnv.reset computes observations for the entire batch, even for
  a partial reset. That inserts a duplicate frame and IMU latency sample into
  still-running trials. Mirror its reset operations here but leave observations
  alone: the caller retains the live trials' current observations, and the next
  normal physics step computes the next frame. Also omit the public reset's
  all-world actuator write: it appends to every motor-delay queue even without a
  physics step. Reset events already write selected states into simulation; the
  next ordinary step writes fresh controls before integrating. Ended worlds are
  never scored again. This deliberately relies on mjlab's internal reset API.
  """
  raw.extras["log"] = {}
  raw._reset_idx(env_ids)
  raw.sim.forward()
  raw.command_manager.compute(dt=0.0)
  raw.sim.sense()
  raw.recorder_manager.record_post_reset(env_ids)


def validate_mount_export(policy: dict[str, Any], raw: Any) -> None:
  """Require the JSON's deploy coordinates to match the simulated mount task.

  ``json_forward`` evaluates only network layers. Without this check, changing
  action_scale, gains or observation metadata would leave an audit unchanged
  while changing what the controller actually executes. Gains are compared with
  the nominal compiled model; the audit retains its intended domain variation.
  This checks the policy interface, not controller startup or rider transfer.
  """
  from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import JOINT_NAMES
  from mjlab.tasks.pupper.export import BASE_OBS_COMPONENTS, CONTRACT_VERSION
  from mjlab.tasks.pupper_gait.export import (
    GAIT_OBS_COMPONENTS,
    GAIT_SINGLE_OBS_DIM,
    gait_frame_kind,
  )

  def require(condition: bool, name: str) -> None:
    if not condition:
      raise ValueError(f"policy {name} differs from the mounting audit contract")

  def match(value: Any, expected: Any, name: str, *, scalar: bool = False) -> None:
    require(np.asarray(value).dtype.kind in "iuf", name)
    # NumPy otherwise silently promotes a mixed [0.0, False] JSON array to
    # floats, although the controller rejects boolean numeric metadata.
    require(
      not any(
        isinstance(x, (bool, np.bool_)) for x in np.asarray(value, dtype=object).flat
      ),
      name,
    )
    got = np.asarray(value, dtype=float)
    wanted = np.asarray(expected, dtype=float)
    if scalar and got.shape == ():
      got = np.full(wanted.shape, got)
    require(
      got.shape == wanted.shape
      and bool(np.isfinite(got).all())
      and bool(np.allclose(got, wanted, rtol=1e-6, atol=1e-6)),
      name,
    )

  def snapshot(value):
    return (
      value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
    )

  def canonical_match(value: Any, expected: Any) -> bool:
    # Exact frozen-table metadata is stronger than network parity. Reject
    # boolean-as-number substitutions, unknown keys and altered table values.
    if isinstance(expected, dict):
      return (
        isinstance(value, dict)
        and set(value) == set(expected)
        and all(canonical_match(value[key], item) for key, item in expected.items())
      )
    if isinstance(expected, list):
      return (
        isinstance(value, list)
        and len(value) == len(expected)
        and all(canonical_match(a, b) for a, b in zip(value, expected, strict=True))
      )
    if isinstance(expected, bool):
      return type(value) is bool and value == expected
    if isinstance(expected, int):
      return type(value) is int and value == expected
    if isinstance(expected, float):
      return type(value) in (int, float) and math.isfinite(value) and value == expected
    return type(value) is type(expected) and value == expected

  robot = raw.scene["robot"]
  action = raw.action_manager.get_term("joint_pos")
  require(
    tuple(action.target_names) == tuple(robot.joint_names) == JOINT_NAMES, "joint order"
  )
  reference_action = _mount_reference_action(raw)
  reference_contract = reference_action is not None
  board_aware_contract = _board_aware_action(raw) is not None
  expected_components = GAIT_OBS_COMPONENTS
  frame = GAIT_SINGLE_OBS_DIM
  frame_order = "newest_first"
  contract_version = 3 if reference_contract else CONTRACT_VERSION
  if board_aware_contract:
    from mjlab.tasks.pupper_skate.board_aware_export import board_aware_export_metadata
    from mjlab.tasks.pupper_skate.mdp.mount_board_aware import (
      BOARD_AWARE_FRAME_DIM,
      BOARD_AWARE_HISTORY,
      BOARD_AWARE_OBS_COMPONENTS,
      mount_board_aware_actor_obs,
      validate_board_aware_mount_metadata,
    )

    term = raw.observation_manager.get_term_cfg("actor", "policy")
    require(
      term.func is mount_board_aware_actor_obs
      and term.params.get("board_aware_mount", True) is True,
      "board-aware actor",
    )
    require(term.history_length == BOARD_AWARE_HISTORY, "board-aware history")
    require(
      "gait_reference" not in policy and "mount_reference" not in policy,
      "reference family",
    )
    try:
      live_metadata = board_aware_export_metadata(raw)
      validate_board_aware_mount_metadata(policy.get("board_aware_mount"))
    except ValueError as error:
      raise ValueError(
        "policy board-aware live interface differs from the mounting audit contract"
      ) from error
    require(live_metadata is not None, "board-aware live interface")
    require(
      canonical_match(policy.get("board_aware_mount"), live_metadata),
      "board_aware_mount",
    )
    skill = policy.get("mount_skill")
    require(
      isinstance(skill, dict)
      and type(skill.get("schema_version")) is int
      and skill["schema_version"] == 3
      and skill.get("stage") in BOARD_AUDIT_STAGES.values(),
      "mount_skill",
    )
    from mjlab.tasks.pupper_skate.mdp.mount_curriculum import get_board_mount_stage

    assert isinstance(skill, dict)
    source_stage = get_board_mount_stage(skill["stage"])
    require(
      skill.get("full_floor_start") is source_stage.full_floor_start
      and skill.get("fixed_board") is source_stage.fixed_board
      and skill.get("hardware_qualified") is False
      and skill.get("entry")
      == (
        "manually_aligned_floor_stand"
        if source_stage.full_floor_start
        else "curriculum_partial_start"
      ),
      "mount_skill source-stage metadata",
    )
    expected_components = BOARD_AWARE_OBS_COMPONENTS
    frame, frame_order, contract_version = BOARD_AWARE_FRAME_DIM, "oldest_first", 4
  elif reference_contract:
    from mjlab.tasks.pupper_skate.mdp.mount_reference import (
      mount_reference_actor_obs,
      mount_reference_metadata,
    )

    term = raw.observation_manager.get_term_cfg("actor", "policy")
    require(
      term.func is mount_reference_actor_obs
      and term.params.get("mount_reference") is True
      and "zero_reference" not in term.params,
      "mount-reference actor",
    )
    expected_components = BASE_OBS_COMPONENTS + (("mount_reference", len(JOINT_NAMES)),)
    require("gait_reference" not in policy, "reference family")
    require("board_aware_mount" not in policy, "reference family")
    reference_metadata = mount_reference_metadata(raw)
    require(
      canonical_match(policy.get("mount_reference"), reference_metadata),
      "mount_reference",
    )
    require(
      math.isfinite(raw.step_dt)
      and abs(raw.step_dt - reference_metadata["sample_period_s"]) <= 1e-12,
      "reference sample period",
    )
    skill = policy.get("mount_skill")
    require(
      isinstance(skill, dict)
      and type(skill.get("schema_version")) is int
      and skill["schema_version"] == 2
      and skill.get("stage") == "mount",
      "mount_skill",
    )
  else:
    require(gait_frame_kind(raw) == "zeroref", "zero-reference actor")
    require("mount_reference" not in policy, "reference family")
    require("board_aware_mount" not in policy, "reference family")
    if "mount_skill" in policy:
      skill = policy["mount_skill"]
      require(
        isinstance(skill, dict)
        and type(skill.get("schema_version")) is int
        and skill["schema_version"] == 1,
        "mount_skill",
      )
  history = raw.observation_manager.get_term_cfg("actor", "policy").history_length
  require(
    raw.observation_manager.group_obs_dim["actor"] == (history * frame,), "actor shape"
  )
  require(
    type(policy.get("contract_version")) is int
    and policy["contract_version"] == contract_version,
    "contract_version",
  )
  require(policy.get("use_imu") is True, "use_imu")
  require(
    policy.get("control_orientation") is (not board_aware_contract),
    "control_orientation",
  )
  require(
    type(policy.get("observation_history")) is int
    and policy["observation_history"] == history,
    "observation_history",
  )
  require(
    type(policy.get("single_observation_size")) is int
    and policy["single_observation_size"] == frame,
    "single_observation_size",
  )
  require(
    canonical_match(policy.get("in_shape"), [None, history * frame])
    if board_aware_contract
    else policy.get("in_shape") == [None, history * frame],
    "in_shape",
  )
  expected_spec = {
    "frame_order": frame_order,
    "history": history,
    "components": [{"name": n, "size": s} for n, s in expected_components],
  }
  require(
    canonical_match(policy.get("obs_spec"), expected_spec)
    if board_aware_contract
    else policy.get("obs_spec") == expected_spec,
    "obs_spec",
  )
  require(
    not any(k in policy for k in ("motion", "trick", "jump_slot", "jump_reference")),
    "reference family",
  )

  default = snapshot(robot.data.default_joint_pos[0])
  match(policy.get("default_joint_pos"), default, "default_joint_pos")
  scale = np.broadcast_to(snapshot(action.scale), (raw.num_envs, len(JOINT_NAMES)))
  match(policy.get("action_scale"), scale[0], "action_scale", scalar=True)
  if reference_contract or board_aware_contract:
    require(bool(np.all(np.asarray(policy["action_scale"]) == 0.75)), "action_scale")
  require(bool(np.allclose(scale, scale[0], rtol=0, atol=0)), "per-world action_scale")
  match(
    snapshot(action.offset), snapshot(robot.data.default_joint_pos), "action offset"
  )
  limits = snapshot(robot.data.joint_pos_limits[0])
  for key, expected in (
    ("joint_lower_limits", limits[:, 0]),
    ("joint_upper_limits", limits[:, 1]),
  ):
    match(policy.get(key), expected, key)
  ids = snapshot(robot.indexing.ctrl_ids)
  model = raw.sim.mj_model
  for key, nominal in (
    ("kp", model.actuator_gainprm[ids, 0]),
    ("kd", -model.actuator_biasprm[ids, 2]),
  ):
    require(np.asarray(policy.get(key)).shape == (), key)
    match(policy.get(key), nominal, key, scalar=True)

  if board_aware_contract:
    # This actor has no command or desired-orientation slots. The exact board
    # metadata above binds all input features and direct joint-target semantics.
    return

  clips = policy.get("command_clip", {})
  require(isinstance(clips, dict) and set(clips) == {"vx", "vy", "wz"}, "command_clip")
  for axis in ("vx", "vy", "wz"):
    match(clips[axis], np.zeros(2), f"command_clip.{axis}")
    require(bool(np.all(np.asarray(clips[axis]) == 0)), f"command_clip.{axis}")
  hold = policy.get("heading_hold", {})
  require(
    isinstance(hold, dict)
    and type(hold.get("kp")) in (int, float)
    and hold["kp"] == 0.0,
    "heading_hold.kp",
  )
  for key in ("clip", "yaw_threshold", "walk_threshold"):
    if key in hold:
      require(
        type(hold[key]) in (int, float) and math.isfinite(hold[key]) and hold[key] >= 0,
        f"heading_hold.{key}",
      )
  if reference_contract or board_aware_contract:
    return
  gait = policy.get("gait_reference", {})
  require(isinstance(gait, dict), "gait_reference")
  require(gait.get("joint_names") == list(JOINT_NAMES), "gait_reference.joint_names")
  require(
    gait.get("reference_index") == frame - len(JOINT_NAMES),
    "gait_reference.reference_index",
  )
  for key, expected in (("clamp_lower", limits[:, 0]), ("clamp_upper", limits[:, 1])):
    match(gait.get(key), expected, f"gait_reference.{key}")
  samples = gait.get("n_samples")
  require(type(samples) is int and samples > 0, "gait_reference.n_samples")
  for key in (
    "frequency",
    "blend_speed",
    "gallop_speed",
    "gallop_freq_mult",
    "dir_threshold",
  ):
    value = gait.get(key)
    require(
      type(value) in (int, float) and math.isfinite(value) and value > 0,
      f"gait_reference.{key}",
    )
  for key in ("trot_table", "gallop_table", "lift_table", "gallop_back_table"):
    if key in gait or key in ("trot_table", "gallop_table"):
      match(
        gait.get(key),
        np.broadcast_to(default, (samples, len(JOINT_NAMES))),
        f"gait_reference.{key}",
      )


def exported_actor_input(exported: dict[str, Any], actor: Any) -> np.ndarray:
  """Apply the validated family's history convention before JSON inference."""
  from mjlab.tasks.pupper.export import to_robot_order

  if exported["contract_version"] == 4:
    return (
      actor.detach().cpu().numpy() if hasattr(actor, "detach") else np.asarray(actor)
    )
  return to_robot_order(
    actor, exported["observation_history"], exported["single_observation_size"]
  )


def _load_policy(
  task: str, path: Path, num_envs: int, seed: int, device: str, *, nominal: bool = False
):
  """Load without the riding tools' hard-floor or command overrides."""
  from dataclasses import asdict

  import torch

  import mjlab.tasks  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
  from mjlab.tasks.pupper.export import json_forward
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

  cfg = load_env_cfg(task, play=True)
  cfg.scene.num_envs, cfg.seed = num_envs, seed
  board_audit_context(task, cfg)
  goal_dwell = configure_audit(cfg)
  configure_entry(cfg, nominal=nominal)
  agent_cfg = load_rl_cfg(task)
  raw = ManagerBasedRlEnv(cfg=cfg, device=device)
  env = RslRlVecEnvWrapper(raw, clip_actions=agent_cfg.clip_actions)
  try:
    board_audit_context(task, cfg, raw.scene["board"])
    if path.suffix == ".json":
      exported = json.loads(path.read_text())
      validate_mount_export(exported, raw)
      if task in BOARD_AUDIT_STAGES:
        raw.extras["mount_audit_policy_source_stage"] = exported["mount_skill"]["stage"]

      def policy(obs):
        x = exported_actor_input(exported, obs["actor"])
        return torch.as_tensor(
          json_forward(exported, x), device=device, dtype=torch.float32
        )

    else:
      runner_cls = load_runner_cls(task) or MjlabOnPolicyRunner
      runner = runner_cls(env, asdict(agent_cfg), device=device)
      runner.load(str(path), load_cfg={"actor": True}, strict=True, map_location=device)
      policy = runner.get_inference_policy(device=device)
      if task in BOARD_AUDIT_STAGES:
        from mjlab.tasks.pupper_skate.board_aware_rl import (
          BoardAwareMountOnPolicyRunner,
        )

        if not isinstance(runner, BoardAwareMountOnPolicyRunner):
          raise ValueError(
            "Board-aware audit requires its registered checkpoint runner"
          )
        raw.extras["mount_audit_policy_source_stage"] = runner._board_policy_stage
    return raw, env, policy, goal_dwell
  except BaseException:
    env.close()
    raise


def run_audit(
  stage: str,
  policy_path: Path,
  num_envs: int,
  seed: int,
  device: str,
  rider_policy: Path = DEFAULT_RIDER,
  *,
  criterion: str = "combined",
  on_frame: Callable[[Any, FirstEpisodeAudit, int], bool] | None = None,
  nominal: bool = False,
  home_hold_seconds: float = 0.0,
  ground_landing_telemetry: bool = False,
) -> dict[str, Any]:
  """Evaluate one batch; optional frame callback can stop a selected-trial video.

  The callback observes the reset state at index 0, then every control step's
  recorded state before any partial reset. Returning False stops the rollout;
  unfinished trials remain unfinished, so a short video cannot manufacture PASS.
  """
  if criterion not in ("physical", "combined"):
    raise ValueError("criterion must be physical or combined")
  if ground_landing_telemetry and TASKS[stage] not in BOARD_AUDIT_STAGES:
    raise ValueError("Ground landing telemetry requires a board-aware audit stage")
  protocol = entry_protocol(nominal, home_hold_seconds)
  if home_hold_seconds and stage in ("board-settle-fixed", "board-one-foot-fixed"):
    raise ValueError("Board-aware HOME entry diagnostic requires a floor-start stage")
  import torch

  from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import (
    JOINT_NAMES,
    PUPPER_EFFORT_LIMIT,
  )
  from mjlab.tasks.pupper_skate.mdp.mount import mount_metrics

  rider = json.loads(rider_policy.read_text())
  rider_default = np.asarray(rider["default_joint_pos"], dtype=float)
  if rider_default.shape != (12,) or not np.isfinite(rider_default).all():
    raise ValueError("rider policy must declare 12 finite default joint positions")
  load_options = {"nominal": True} if nominal else {}
  raw, env, policy, goal_dwell = _load_policy(
    TASKS[stage], policy_path, num_envs, seed, device, **load_options
  )

  def snapshot(tensor):
    # .cpu().numpy() alone aliases mutable sim buffers on CPU.
    return tensor.detach().cpu().numpy().copy()

  try:
    robot, board = raw.scene["robot"], raw.scene["board"]
    board_context = board_audit_context(TASKS[stage], raw.cfg, board)
    if board_context is not None:
      board_context["policy_source_stage"] = getattr(raw, "extras", {}).get(
        "mount_audit_policy_source_stage"
      )
      protocol["board_aware_mount"] = board_context
    if tuple(robot.joint_names) != JOINT_NAMES:
      raise ValueError("rider readiness comparison requires the Pupper joint order")
    warm_failed = np.zeros(num_envs, dtype=bool)
    if home_hold_seconds > 0:
      protocol["home_hold"], warm_failed = hold_home_before_policy(
        raw, env, home_hold_seconds
      )
      if warm_failed.any():
        protocol["video_clock_origin"] = "pre_activation_failure"
    reference = reference_clock_state(raw)
    if reference is not None:
      reference["policy_activated"] = not bool(warm_failed.any())
      if not warm_failed.any() and any(reference["reference_tick"]):
        raise RuntimeError(
          "Mount reference must start at tick zero at policy activation"
        )
      protocol["mount_reference"] = reference
    start_board = snapshot(board.data.root_link_pos_w[:, :2])
    stats = FirstEpisodeAudit(num_envs, raw.step_dt, goal_dwell)
    readiness_diagnostics = ReadinessDiagnostics(
      num_envs,
      raw.step_dt,
      require_support=board_context is not None,
      joint_names=tuple(robot.joint_names),
    )
    landing_diagnostics = None
    if ground_landing_telemetry:
      from mjlab.tasks.pupper_skate.mdp.mount_ground_landing import ground_foot_errors
      from mjlab.tasks.pupper_skate.mdp.mount_readiness import guard_ready

      assert board_context is not None
      landing_diagnostics = GroundLandingDiagnostics(
        num_envs, raw.step_dt, board_context["reset_pose_stage"]
      )
    stats.entry_protocol = protocol
    stats.failed |= warm_failed
    stats.finished |= warm_failed
    if warm_failed.any():
      stats.joint_limit_ever |= np.asarray(
        protocol["home_hold"]["joint_limit_per_trial"], dtype=bool
      )
      stats.termination_counts.update(protocol["home_hold"]["terminations"])
    obs = env.get_observations()
    max_steps = math.ceil(TIMEOUT_S / raw.step_dt)
    keep_running = on_frame(raw, stats, 0) if on_frame is not None else True
    keep_running = keep_running and not warm_failed.any()
    with torch.no_grad():
      for step in range(max_steps):
        if not keep_running:
          break
        action = policy(obs)
        action[torch.as_tensor(stats.finished, device=raw.device)] = 0.0
        obs, _, done, _ = env.step(action)
        metrics = mount_metrics(raw)
        q, dq = snapshot(robot.data.joint_pos), snapshot(robot.data.joint_vel)
        stable = snapshot(metrics["stable"]).astype(bool)
        deck_contacts = snapshot(metrics["deck_contacts"]).astype(bool)
        ground_contacts = snapshot(metrics["ground_contacts"]).astype(bool)
        limits = snapshot(robot.data.joint_pos_limits)
        joint_limit = np.any(
          (q < limits[..., 0] - 1e-4) | (q > limits[..., 1] + 1e-4), axis=1
        )
        joint_speed = np.max(np.abs(dq), axis=1)
        torque_use = np.max(np.abs(snapshot(robot.data.actuator_force)), axis=1)
        torque_use /= PUPPER_EFFORT_LIMIT
        angular_speed = np.linalg.norm(snapshot(robot.data.root_link_ang_vel_b), axis=1)
        # The task metric is roll/pitch *error from the split pose*. Hardware's
        # guard instead compares absolute tilt from upright, as gravity does.
        tilt = np.arccos(
          np.clip(-snapshot(robot.data.projected_gravity_b)[:, 2], -1, 1)
        )
        proxy = readiness_proxy(
          tilt,
          angular_speed,
          joint_speed,
          np.max(np.abs(q - rider_default), axis=1),
        )
        if board_context is not None:
          proxy = board_readiness_proxy(
            proxy,
            deck_contacts,
            ground_contacts,
          )
        done_np = snapshot(done).astype(bool)
        # Preserve failures even if a timeout occurs on the same step.
        failure = snapshot(raw.reset_terminated).astype(bool)
        terms = {
          name: snapshot(raw.termination_manager.get_term(name)).astype(bool)
          for name in raw.termination_manager.active_terms
        }
        if step == max_steps - 1:
          done_np[:] = True
        board_travel = np.linalg.norm(
          snapshot(board.data.root_link_pos_w[:, :2]) - start_board, axis=1
        )
        audit_finite = (
          np.isfinite(joint_speed) & np.isfinite(torque_use) & np.isfinite(board_travel)
        )
        readiness_diagnostics.update(
          active=~stats.finished,
          physical_stable=stable & ~failure & audit_finite,
          audit_finite=audit_finite,
          body_tilt=tilt,
          angular_speed=angular_speed,
          joint_velocity=dq,
          joint_position=q,
          rider_default=rider_default,
          deck_contacts=deck_contacts,
          ground_contacts=ground_contacts,
          proxy=proxy,
        )
        if landing_diagnostics is not None:
          feet = ground_foot_errors(raw)
          landing_diagnostics.update(
            control_step=step + 1,
            active=~stats.finished,
            physical_stable=stable,
            native_ready=snapshot(guard_ready(raw, metrics)).astype(bool),
            current_failure=failure | joint_limit,
            foot_xy_deck=snapshot(feet["foot_xy_deck"]),
            errors_xy=snapshot(feet["errors_xy"]),
          )
        stats.update(
          stable=stable,
          proxy=proxy,
          deck_contacts=deck_contacts,
          ground_contacts=ground_contacts,
          done=done_np,
          failure=failure,
          joint_limit=joint_limit,
          joint_speed=joint_speed,
          torque_use=torque_use,
          board_travel=board_travel,
          terminations=terms,
        )
        if on_frame is not None:
          keep_running = on_frame(raw, stats, step + 1)
        if not keep_running:
          break
        if stats.finished.all():
          break
        reset_ids = done.nonzero(as_tuple=False).flatten()
        if len(reset_ids):
          # The accumulator has latched these first-episode outcomes already.
          reset_finished_envs(raw, reset_ids)
    result = stats.summary(criterion)
    result["readiness_diagnostics"] = readiness_diagnostics.summary()
    if landing_diagnostics is not None:
      result["ground_landing_telemetry"] = landing_diagnostics.summary(result)
    result["entry_protocol"] = protocol
    result["readiness_guard_profile"] = (
      BOARD_GUARD_PROFILE if board_context is not None else LEGACY_GUARD_PROFILE
    )
    result["partial_reset_protocol"] = {
      "version": 2,
      "surviving_observation_history_advanced": False,
      "surviving_actuator_delay_history_advanced": False,
      "note": "Reset completed worlds without an extra all-world actuator write",
    }
    reset_params = raw.cfg.events["reset_mount"].params
    if board_context is None:
      result["aligned_start_distribution"] = {
        name: reset_params[name]
        for name in (
          "robot_pos",
          "board_offset",
          "xy_noise",
          "yaw_noise",
          "relative_yaw_noise",
        )
      }
    else:
      from mjlab.tasks.pupper_skate.mdp.mount_curriculum import (
        board_mount_start_distribution,
      )

      result["aligned_start_distribution"] = board_mount_start_distribution(
        **reset_params
      )
      result["board_aware_evaluation"] = board_context
    return result
  finally:
    env.close()


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
  parser.add_argument("--stage", choices=TASKS, default="mount")
  parser.add_argument("--policy", required=True, type=Path)
  parser.add_argument("--output", required=True, type=Path)
  parser.add_argument("--num-envs", default=16, type=int)
  parser.add_argument("--seed", default=0, type=int)
  parser.add_argument("--device", default="auto", help="auto, cpu, or cuda:N")
  parser.add_argument(
    "--ground-landing-telemetry",
    action="store_true",
    help="board-only first-event foot diagnostics; audit verdicts remain unchanged",
  )
  parser.add_argument(
    "--nominal",
    action="store_true",
    help="diagnostic: remove startup physical and placement randomization; keep actor noise/latency",
  )
  parser.add_argument(
    "--home-hold-seconds",
    type=float,
    default=0.0,
    help="diagnostic: hold HOME before activation; policy still receives a fresh 15 s horizon",
  )
  parser.add_argument(
    "--criterion",
    choices=("physical", "combined"),
    default="combined",
    help="exit-status criterion; physical retains all existing 15 s mount checks",
  )
  parser.add_argument(
    "--rider-policy",
    type=Path,
    default=DEFAULT_RIDER,
    help="JSON default pose for readiness proxy; actual handoff is not evaluated",
  )
  args = parser.parse_args(argv)
  if args.num_envs < 1:
    parser.error("--num-envs must be positive")
  if args.ground_landing_telemetry and TASKS[args.stage] not in BOARD_AUDIT_STAGES:
    parser.error("--ground-landing-telemetry requires a board-aware audit stage")
  if not math.isfinite(args.home_hold_seconds) or args.home_hold_seconds < 0:
    parser.error("--home-hold-seconds must be finite and nonnegative")
  for path in (args.policy, args.rider_policy):
    if not path.is_file():
      parser.error(f"file does not exist: {path}")
  if args.rider_policy.suffix != ".json":
    parser.error("--rider-policy must be an exported JSON")
  import torch

  device = args.device
  if device == "auto":
    device = (
      "cuda:0" if torch.cuda.is_available() and os.getenv("FORCE_CPU") != "1" else "cpu"
    )
  if device != "cpu" and not device.startswith("cuda"):
    parser.error("--device must be auto, cpu, or cuda:N")
  result = run_audit(
    args.stage,
    args.policy,
    args.num_envs,
    args.seed,
    device,
    args.rider_policy,
    criterion=args.criterion,
    nominal=args.nominal,
    home_hold_seconds=args.home_hold_seconds,
    ground_landing_telemetry=args.ground_landing_telemetry,
  )
  report: dict[str, Any] = {
    "task": TASKS[args.stage],
    "stage": args.stage,
    "policy": str(args.policy),
    "rider_policy": str(args.rider_policy),
    "seed": args.seed,
    "device": device,
    "timeout_s": TIMEOUT_S,
    "goal_dwell_s": result["goal_dwell_s"],
    "criterion": args.criterion,
    "entry_protocol": result["entry_protocol"],
    "proxy_dwell_s": GUARD_DWELL_S,
    "proxy_limits": GUARD_LIMITS,
    "acceptance": {
      "required_retained_success_rate": 1.0,
      "required_guard_coverage_of_retained_mounts": 1.0,
      "guard_requires_nonempty_ready_and_retained_trials": True,
      "allowed_false_ready_trials": 0,
      "allowed_joint_limit_trials": 0,
      "maximum_torque_saturation_fraction_per_trial": 0.05,
      "torque_saturation_threshold_fraction": 0.95,
      "scope": "simulation of selected stage; no hardware clearance or rider handoff",
    },
    "handoff": "not_evaluated",
    "hardware_readiness": "not_evaluated; fresh IMU and joystick required",
    "metrics": result,
  }
  if "board_aware_evaluation" in result:
    report["board_aware_evaluation"] = result["board_aware_evaluation"]
    report["acceptance"]["scope"] = result["board_aware_evaluation"]["scope"]
    report["proxy_support_requirement"] = (
      "both left deck feet and both right floor feet"
    )
  report["readiness_guard_profile"] = result.get(
    "readiness_guard_profile", LEGACY_GUARD_PROFILE
  )
  args.output.parent.mkdir(parents=True, exist_ok=True)
  args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
  print(json.dumps(report, indent=2, allow_nan=False))
  print(
    f"MOUNT AUDIT ({args.criterion}): {result['verdict']}; "
    f"physical {result['physical_verdict']}; guard {result['guard_verdict']}; "
    f"{result['entry_protocol']['scope']}; {report['acceptance']['scope']}; "
    "rider handoff NOT EVALUATED"
  )
  return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
  raise SystemExit(main())
