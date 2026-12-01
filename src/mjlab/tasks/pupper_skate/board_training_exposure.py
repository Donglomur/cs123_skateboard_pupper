"""Bounded telemetry for the explicitly selected near-goal training profile.

The observer reads the v2 term's existing tensors after termination computation
and before automatic resets. It never queries observations, samples randomness,
evaluates a policy, recomputes a predicate or advances the simulator. Device-side
aggregates are copied to JSON only at update boundaries/checkpoint saves.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import torch

from mjlab.tasks.pupper_skate.board_ground_landing import (
  FOOT_MAX_NORM_M,
  FOOT_REWARD_WEIGHT,
)

WINDOW_UPDATES = 100
ROLLOUT_CONTROLS = 32
COUNT_NAMES = (
  "control_rows",
  "physical_stable_rows",
  "guard_ready_rows",
  "safe_rows",
  "stable_ready_rows",
  "stable_ready_safe_rows",
  "both_feet_within_tolerance_rows",
  "qualified_foot_rows",
  "original_first_events",
  "compatible_first_events",
  "incompatible_first_events",
  "physical_failure_rows",
  "timeout_rows",
  "terminal_rows",
)


def _integer(value: object, name: str) -> int:
  if type(value) is not int or value < 0:
    raise ValueError(f"{name} must be a nonnegative integer")
  return value


class TrainingExposureObserver:
  """Observe one training process; never invent prior-process exposure.

  Install after the native load and before collecting the first rollout. Call
  completed_update only after the real PPO update returns. Save/flush may happen
  more often and never change counters. A partial rollout remains recorded even
  when its PPO update did not finish. Windows end at actual-PPO multiples of100;
  a resumed process reports its explicitly truncated first interval.
  """

  def __init__(self, raw, start_actual_ppo: int, output_path: Path | str):
    from mjlab.tasks.pupper_skate.board_reset_profile import validate_reset_profile

    self.raw = raw
    self.start_actual_ppo = _integer(start_actual_ppo, "start actual PPO")
    self.last_actual_ppo = self.start_actual_ppo
    self.start_common_counter = _integer(raw.common_step_counter, "common counter")
    self.start_sim_counter = _integer(raw._sim_step_counter, "simulation counter")
    if self.start_common_counter != ROLLOUT_CONTROLS * self.start_actual_ppo:
      raise ValueError("Exposure must attach at the loaded native rollout boundary")
    self.step_dt = raw.step_dt
    if self.step_dt != 0.02 or raw.cfg.decimation != 5:
      raise ValueError("Exposure requires selected 20 ms / five-substep timing")
    params = raw.cfg.events["reset_mount"].params
    self.profile = validate_reset_profile(params.get("reset_profile"))
    if (
      self.profile is None
      or params.get("curriculum_stage") != "floor_free"
      or params.get("easier_start_fraction", 0.0) != 0.0
      or raw.scene["board"].is_fixed_base
    ):
      raise ValueError("Exposure requires the explicit near-goal free-board profile")
    self.output_path = Path(output_path)
    self._initial_resets = self._reset_counts().clone()
    self._window_start_resets = self._initial_resets.clone()
    self._last_seen_resets = self._initial_resets.clone()
    self._total_counts = torch.zeros(
      len(COUNT_NAMES), 3, dtype=torch.int64, device=raw.device
    )
    self._window_counts = torch.zeros_like(self._total_counts)
    self._total_shaping = torch.zeros(3, dtype=torch.float64, device=raw.device)
    self._window_shaping = torch.zeros_like(self._total_shaping)
    self._window_start_ppo = self.start_actual_ppo
    self._window_start_common = self.start_common_counter
    self._last_observed_common = self.start_common_counter
    self._windows: list[dict] = []
    self._original_compute = None
    self._wrapped_compute = None
    self._check_labels()

  def _reset_counts(self):
    value = getattr(self.raw, "_board_mount_reset_counts", None)
    if (
      not isinstance(value, torch.Tensor)
      or value.shape != (3,)
      or value.dtype != torch.int64
      or bool((value < 0).any())
    ):
      raise ValueError("Exposure requires nonnegative reset counts for stages0/1/2")
    return value

  def _check_labels(self):
    labels = getattr(self.raw, "_board_mount_reset_stage", None)
    if (
      not isinstance(labels, torch.Tensor)
      or labels.shape != (self.raw.num_envs,)
      or labels.dtype != torch.int64
      or bool(((labels < 0) | (labels > 2)).any())
    ):
      raise ValueError("Every observed world must have an actual reset-stage label")
    return labels

  def install(self):
    if self._original_compute is not None:
      raise RuntimeError("Exposure observer is already installed")
    manager = self.raw.termination_manager
    self._original_compute = manager.compute

    def observe_after_compute():
      done = self._original_compute()
      self._capture(done)
      return done

    self._wrapped_compute = observe_after_compute
    manager.compute = observe_after_compute
    return self

  def _capture(self, done) -> None:
    raw = self.raw
    common = _integer(raw.common_step_counter, "common counter")
    if common == self._last_observed_common:
      return
    if common != self._last_observed_common + 1:
      raise RuntimeError("Exposure missed or reordered a collected control")
    term = raw.termination_manager.get_term_cfg("mount_success").func
    if term._last_step != common:
      raise RuntimeError("Exposure requires the already-computed v2 state")
    labels = self._check_labels()
    names = (
      "physical_stable",
      "guard_ready",
      "current_safe",
      "first_event",
      "compatible_first_event",
      "incompatible_first_event",
    )
    masks = [getattr(term, name) for name in names]
    masks += [raw.termination_manager.time_outs, done]
    if any(
      not isinstance(value, torch.Tensor)
      or value.shape != (raw.num_envs,)
      or value.dtype != torch.bool
      for value in masks
    ):
      raise ValueError("Exposure received malformed cached predicate tensors")
    norms, shaping = term.norm_errors, term.shaping
    if (
      norms.shape != (raw.num_envs, 2)
      or shaping.shape != (raw.num_envs,)
      or not bool(torch.isfinite(norms).all() & torch.isfinite(shaping).all())
      or bool((norms < 0).any() | (shaping < 0).any() | (shaping > 1).any())
    ):
      raise ValueError("Exposure received invalid cached foot geometry or shaping")
    stable, ready, safe, first, compatible, incompatible, timeout, done = masks
    within = (norms <= FOOT_MAX_NORM_M).all(dim=1)
    joint = stable & ready & safe
    rows = torch.stack(
      (
        torch.ones_like(stable),
        stable,
        ready,
        safe,
        stable & ready,
        joint,
        within,
        within & joint,
        first,
        first & compatible,
        first & incompatible,
        ~safe,
        timeout,
        done,
      )
    ).to(torch.int64)
    indices = labels[None, :].expand(len(COUNT_NAMES), -1)
    self._total_counts.scatter_add_(1, indices, rows)
    self._window_counts.scatter_add_(1, indices, rows)
    values = shaping.to(torch.float64)
    self._total_shaping.scatter_add_(0, labels, values)
    self._window_shaping.scatter_add_(0, labels, values)
    self._last_observed_common = common

  def _current_resets(self):
    current = self._reset_counts()
    if bool((current < self._last_seen_resets).any()):
      raise RuntimeError("Per-process reset counters moved backwards")
    self._last_seen_resets = current.clone()
    return current

  def _statistics(self, counts, shaping, resets) -> dict:
    integer_rows = counts.detach().cpu().tolist()
    sums = shaping.detach().cpu().tolist()
    reset_rows = resets.detach().cpu().tolist()
    return {
      str(stage): {
        **{name: integer_rows[i][stage] for i, name in enumerate(COUNT_NAMES)},
        "reset_count": reset_rows[stage],
        "stable_gated_foot_shaping_sum": sums[stage],
        "integrated_foot_reward": sums[stage] * FOOT_REWARD_WEIGHT * self.step_dt,
      }
      for stage in range(3)
    }

  def _window(self, resets, *, closed: bool) -> dict:
    updates = self.last_actual_ppo - self._window_start_ppo
    controls = self._last_observed_common - self._window_start_common
    return {
      "start_actual_ppo_exclusive": self._window_start_ppo,
      "end_actual_ppo_inclusive": self.last_actual_ppo,
      "completed_updates": updates,
      "start_common_control_counter": self._window_start_common,
      "end_common_control_counter": self._last_observed_common,
      "global_controls": controls,
      "collected_controls_without_completed_update": controls
      - ROLLOUT_CONTROLS * updates,
      "closed_at_100_update_boundary": closed,
      "observed_partial_global_window": self._window_start_ppo % WINDOW_UPDATES != 0,
      "stage_statistics": self._statistics(
        self._window_counts, self._window_shaping, resets - self._window_start_resets
      ),
    }

  def completed_update(self, total_update: int) -> None:
    total_update = _integer(total_update, "completed actual PPO")
    if total_update != self.last_actual_ppo + 1:
      raise RuntimeError(
        "Exposure update must follow one actually completed PPO update"
      )
    if (
      self._last_observed_common - self.start_common_counter
      != (total_update - self.start_actual_ppo) * ROLLOUT_CONTROLS
    ):
      raise RuntimeError("Completed PPO update does not match its collected rollout")
    self.last_actual_ppo = total_update
    current = self._current_resets()
    if total_update % WINDOW_UPDATES == 0:
      self._windows.append(self._window(current, closed=True))
      self._window_counts.zero_()
      self._window_shaping.zero_()
      self._window_start_ppo = total_update
      self._window_start_common = self._last_observed_common
      self._window_start_resets = current.clone()
      self.flush()

  def snapshot(self) -> dict:
    from mjlab.tasks.pupper_skate.board_reset_profile import REHEARSAL_PROFILE_NAMES

    current = self._current_resets()
    controls = self._last_observed_common - self.start_common_counter
    raw_controls = (
      _integer(self.raw.common_step_counter, "raw common counter")
      - self.start_common_counter
    )
    if raw_controls < controls:
      raise RuntimeError("Environment common counter moved behind captured exposure")
    sim_counter = _integer(self.raw._sim_step_counter, "simulation counter")
    sim_substeps = sim_counter - self.start_sim_counter
    if sim_substeps < raw_controls * self.raw.cfg.decimation:
      raise RuntimeError("Simulation counter moved behind completed controls")
    updates = self.last_actual_ppo - self.start_actual_ppo
    return {
      "schema_version": 1,
      "protocol": (
        "floor_rehearsal_training_exposure_v1"
        if self.profile["name"] in REHEARSAL_PROFILE_NAMES
        else "near_goal_training_exposure_v1"
      ),
      "scope": "this_training_process_only_no_inferred_prior_process_exposure",
      "reset_profile": copy.deepcopy(self.profile),
      "num_envs": self.raw.num_envs,
      "step_dt": self.step_dt,
      "rollout_controls_per_update": ROLLOUT_CONTROLS,
      "window_updates": WINDOW_UPDATES,
      "start_actual_ppo": self.start_actual_ppo,
      "end_actual_ppo": self.last_actual_ppo,
      "completed_updates": updates,
      "common_counter_before": self.start_common_counter,
      "common_counter_after_observation": self._last_observed_common,
      "common_counter_after_environment": self.raw.common_step_counter,
      "global_controls": raw_controls,
      "observed_global_controls": controls,
      "control_rows": raw_controls * self.raw.num_envs,
      "observed_control_rows": controls * self.raw.num_envs,
      "unmeasured_control_rows": (raw_controls - controls) * self.raw.num_envs,
      "simulation_counter_before": self.start_sim_counter,
      "simulation_counter_after": sim_counter,
      "physics_substeps": sim_substeps * self.raw.num_envs,
      "physics_substeps_without_observed_control": (
        sim_substeps - controls * self.raw.cfg.decimation
      )
      * self.raw.num_envs,
      "collected_controls_without_completed_update": raw_controls
      - updates * ROLLOUT_CONTROLS,
      "observed_controls_without_completed_update": controls
      - updates * ROLLOUT_CONTROLS,
      "initial_reset_counts": self._initial_resets.detach().cpu().tolist(),
      "reset_count_basis": "totals include resets before attachment; windows include only resets during their observed interval",
      "reward_basis": "float64 sum of cached v2 stable-gated shaping; integrated contribution is weight2 times20ms times that sum",
      "stage_totals": self._statistics(
        self._total_counts, self._total_shaping, current
      ),
      "completed_windows": copy.deepcopy(self._windows),
      "current_window": self._window(current, closed=False),
    }

  def flush(self) -> dict:
    report = self.snapshot()
    self.output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = self.output_path.with_suffix(self.output_path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(self.output_path)
    return report

  def close(self) -> dict:
    if self._original_compute is not None:
      if self.raw.termination_manager.compute is not self._wrapped_compute:
        raise RuntimeError("Another caller replaced the installed exposure observer")
      self.raw.termination_manager.compute = self._original_compute
      self._original_compute = None
      self._wrapped_compute = None
    return self.flush()
