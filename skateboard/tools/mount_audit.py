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

The deploy readiness proxy uses only body tilt, angular velocity, joint velocity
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

--nominal removes startup physical randomization and placement noise while
preserving actor noise and IMU latency. --home-hold-seconds 1 holds HOME before
policy activation, then repeats a newly measured frame into the actor history.
These are development entry diagnostics, not randomized qualification or the
controller's startup/fade sequence. Policy time still runs from zero to 15 s.

--stage mount-reference selects the versioned frozen reference plus residual
action task. Its reference clock starts at policy activation and remains paused
during a HOME hold. A zero residual replays the scripted teacher; an audit pass
alone does not establish that the residual actor has learned a mounting skill.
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
}
DEFAULT_RIDER = (
  Path(__file__).resolve().parents[1] / "policies" / "split_steer_v6_max0.3_policy.json"
)
TIMEOUT_S = 15.0
GUARD_DWELL_S = 1.0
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


def _nullable(values: np.ndarray) -> list[float | None]:
  return [float(x) if np.isfinite(x) else None for x in values]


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
    cfg.events["reset_mount"].params.update(
      xy_noise=0.0, yaw_noise=0.0, relative_yaw_noise=0.0
    )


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
  if not isinstance(actor, torch.Tensor) or actor.shape != (raw.num_envs, 48 * 20):
    raise RuntimeError("HOME activation needs the measured 48 x 20 actor history")
  frames = array(actor).reshape(raw.num_envs, 20, 48)
  repeated = np.array_equal(frames, np.repeat(frames[:, -1:, :], 20, axis=1))
  nonzero = np.any(frames != 0, axis=(1, 2))
  if not np.isfinite(frames).all() or not nonzero.all() or not repeated:
    raise RuntimeError(
      "HOME activation history must repeat a finite, nonzero measured frame"
    )
  info.update(
    status="completed",
    completed=True,
    history_seed={
      "protocol": "observation_manager.reset then compute(update_history=True), without a physics or actuator reset",
      "observation_sampling": "one additional noisy measurement advances the existing IMU observation buffer at unchanged physics time, matching the corrected-entry diagnostic",
      "all20frames_repeat": repeated,
      "all_zero": False,
      "measured_frame": frames[:, -1].tolist(),
      "actor_history_sha256": hashlib.sha256(frames.tobytes()).hexdigest(),
      "common_step_counter": int(raw.common_step_counter),
    },
  )
  return info, failed


def reset_finished_envs(raw: Any, env_ids: Any) -> None:
  """Reset ended worlds without advancing live trials' observation histories.

  ManagerBasedRlEnv.reset computes observations for the entire batch, even for
  a partial reset. That inserts a duplicate frame and IMU latency sample into
  still-running trials. Mirror its reset operations here but leave observations
  alone: the caller retains the live trials' current observations, and the next
  normal physics step computes the next frame. Ended worlds are never scored
  again. This deliberately relies on mjlab's internal reset API.
  """
  raw.extras["log"] = {}
  raw._reset_idx(env_ids)
  raw.scene.write_data_to_sim()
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
  expected_components = GAIT_OBS_COMPONENTS
  if reference_contract:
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
    if "mount_skill" in policy:
      skill = policy["mount_skill"]
      require(
        isinstance(skill, dict)
        and type(skill.get("schema_version")) is int
        and skill["schema_version"] == 1,
        "mount_skill",
      )
  frame = GAIT_SINGLE_OBS_DIM
  history = raw.observation_manager.get_term_cfg("actor", "policy").history_length
  require(
    raw.observation_manager.group_obs_dim["actor"] == (history * frame,), "actor shape"
  )
  require(
    type(policy.get("contract_version")) is int
    and policy["contract_version"] == (3 if reference_contract else CONTRACT_VERSION),
    "contract_version",
  )
  require(policy.get("use_imu") is True, "use_imu")
  require(policy.get("control_orientation") is True, "control_orientation")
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
  require(policy.get("in_shape") == [None, history * frame], "in_shape")
  require(
    policy.get("obs_spec")
    == {
      "frame_order": "newest_first",
      "history": history,
      "components": [{"name": n, "size": s} for n, s in expected_components],
    },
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
  if reference_contract:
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
  if reference_contract:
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


def _load_policy(
  task: str, path: Path, num_envs: int, seed: int, device: str, *, nominal: bool = False
):
  """Load without the riding tools' hard-floor or command overrides."""
  from dataclasses import asdict

  import torch

  import mjlab.tasks  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
  from mjlab.tasks.pupper.export import json_forward, to_robot_order
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

  cfg = load_env_cfg(task, play=True)
  cfg.scene.num_envs, cfg.seed = num_envs, seed
  goal_dwell = configure_audit(cfg)
  configure_entry(cfg, nominal=nominal)
  agent_cfg = load_rl_cfg(task)
  raw = ManagerBasedRlEnv(cfg=cfg, device=device)
  env = RslRlVecEnvWrapper(raw, clip_actions=agent_cfg.clip_actions)
  try:
    if path.suffix == ".json":
      exported = json.loads(path.read_text())
      validate_mount_export(exported, raw)
      history = exported["observation_history"]
      frame = exported["single_observation_size"]

      def policy(obs):
        x = to_robot_order(obs["actor"], history, frame)
        return torch.as_tensor(
          json_forward(exported, x), device=device, dtype=torch.float32
        )

    else:
      runner_cls = load_runner_cls(task) or MjlabOnPolicyRunner
      runner = runner_cls(env, asdict(agent_cfg), device=device)
      runner.load(str(path), load_cfg={"actor": True}, strict=True, map_location=device)
      policy = runner.get_inference_policy(device=device)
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
) -> dict[str, Any]:
  """Evaluate one batch; optional frame callback can stop a selected-trial video.

  The callback observes the reset state at index 0, then every control step's
  recorded state before any partial reset. Returning False stops the rollout;
  unfinished trials remain unfinished, so a short video cannot manufacture PASS.
  """
  if criterion not in ("physical", "combined"):
    raise ValueError("criterion must be physical or combined")
  protocol = entry_protocol(nominal, home_hold_seconds)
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
        done_np = snapshot(done).astype(bool)
        # Preserve failures even if a timeout occurs on the same step.
        failure = snapshot(raw.reset_terminated).astype(bool)
        terms = {
          name: snapshot(raw.termination_manager.get_term(name)).astype(bool)
          for name in raw.termination_manager.active_terms
        }
        if step == max_steps - 1:
          done_np[:] = True
        stats.update(
          stable=snapshot(metrics["stable"]).astype(bool),
          proxy=proxy,
          deck_contacts=snapshot(metrics["deck_contacts"]).astype(bool),
          ground_contacts=snapshot(metrics["ground_contacts"]).astype(bool),
          done=done_np,
          failure=failure,
          joint_limit=joint_limit,
          joint_speed=joint_speed,
          torque_use=torque_use,
          board_travel=np.linalg.norm(
            snapshot(board.data.root_link_pos_w[:, :2]) - start_board, axis=1
          ),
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
    result["entry_protocol"] = protocol
    reset_params = raw.cfg.events["reset_mount"].params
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
  )
  report = {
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
  args.output.parent.mkdir(parents=True, exist_ok=True)
  args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
  print(json.dumps(report, indent=2, allow_nan=False))
  print(
    f"MOUNT AUDIT ({args.criterion}): {result['verdict']}; "
    f"physical {result['physical_verdict']}; guard {result['guard_verdict']}; "
    f"{result['entry_protocol']['scope']}; rider handoff NOT EVALUATED"
  )
  return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
  raise SystemExit(main())
