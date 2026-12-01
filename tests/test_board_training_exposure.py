"""Tensor/fake-buffer telemetry checks; no models, checkpoint loads or physics."""

import json
from types import SimpleNamespace

import pytest
import torch

from mjlab.tasks.pupper_skate.board_reset_profile import reset_profile
from mjlab.tasks.pupper_skate.board_training_exposure import TrainingExposureObserver


def _raw(start=2000, labels=(0, 1, 2, 0)):
  n = len(labels)
  term = SimpleNamespace(
    _last_step=None,
    physical_stable=torch.ones(n, dtype=torch.bool),
    guard_ready=torch.ones(n, dtype=torch.bool),
    current_safe=torch.ones(n, dtype=torch.bool),
    first_event=torch.zeros(n, dtype=torch.bool),
    compatible_first_event=torch.zeros(n, dtype=torch.bool),
    incompatible_first_event=torch.zeros(n, dtype=torch.bool),
    norm_errors=torch.zeros(n, 2),
    shaping=torch.ones(n),
  )
  done = torch.zeros(n, dtype=torch.bool)
  manager = SimpleNamespace(
    time_outs=torch.zeros(n, dtype=torch.bool),
    get_term_cfg=lambda name: SimpleNamespace(func=term),
    calls=0,
  )
  raw = SimpleNamespace(
    num_envs=n,
    device="cpu",
    common_step_counter=start * 32,
    _sim_step_counter=0,
    step_dt=0.02,
    cfg=SimpleNamespace(
      decimation=5,
      events={
        "reset_mount": SimpleNamespace(
          params={
            "curriculum_stage": "floor_free",
            "easier_start_fraction": 0.0,
            "reset_profile": reset_profile(),
          }
        )
      },
    ),
    scene={"board": SimpleNamespace(is_fixed_base=False)},
    termination_manager=manager,
    _board_mount_reset_stage=torch.tensor(labels),
    _board_mount_reset_counts=torch.bincount(torch.tensor(labels), minlength=3),
  )

  def compute():
    manager.calls += 1
    term._last_step = raw.common_step_counter
    return done

  manager.compute = compute
  return raw, term, done


def _controls(raw, count):
  for _ in range(count):
    raw._sim_step_counter += 5
    raw.common_step_counter += 1
    raw.termination_manager.compute()


def test_terminal_rows_are_attributed_before_reset_without_extra_calls(tmp_path):
  raw, state, done = _raw()
  original = raw.termination_manager.compute
  state.physical_stable[1] = False
  state.guard_ready[2] = False
  state.current_safe[3] = False
  state.norm_errors[:] = torch.tensor(
    [[0.005, 0.006], [0.02, 0.001], [0.003, 0.003], [0.004, 0.004]]
  )
  state.shaping[:] = torch.tensor([0.5, 0, 0.25, 0.75])
  state.first_event[0] = state.compatible_first_event[0] = True
  done[0] = done[3] = True
  unchanged = {
    key: value.clone()
    for key, value in vars(state).items()
    if isinstance(value, torch.Tensor)
  }
  observer = TrainingExposureObserver(raw, 2000, tmp_path / "exposure.json").install()
  raw.common_step_counter += 1
  raw._sim_step_counter += 5
  assert raw.termination_manager.compute() is done
  # The normal reset now changes stage labels; the captured terminal rows keep
  # their original labels. No reset or observation is invoked by the observer.
  raw._board_mount_reset_stage[[0, 3]] = 2
  raw._board_mount_reset_counts[2] += 2
  report = observer.snapshot()
  stages = report["stage_totals"]
  assert [stages[str(i)]["control_rows"] for i in range(3)] == [2, 1, 1]
  assert stages["0"]["compatible_first_events"] == 1
  assert stages["0"]["physical_failure_rows"] == 1
  assert stages["0"]["qualified_foot_rows"] == 1
  assert stages["0"]["stable_gated_foot_shaping_sum"] == 1.25
  assert stages["0"]["integrated_foot_reward"] == pytest.approx(0.05)
  assert stages["2"]["reset_count"] == 3
  assert raw.termination_manager.calls == 1
  for name, tensor in unchanged.items():
    torch.testing.assert_close(getattr(state, name), tensor)
  assert observer.close() == report
  assert raw.termination_manager.compute is original
  assert json.loads((tmp_path / "exposure.json").read_text()) == report


def test_update_window_reports_real_stage_exposure_and_flush_never_counts_again(
  tmp_path,
):
  raw, _, _ = _raw(labels=(0, 1, 2))
  observer = TrainingExposureObserver(raw, 2000, tmp_path / "exposure.json").install()
  for total in range(2001, 2101):
    _controls(raw, 32)
    observer.completed_update(total)
  first = observer.flush()
  assert observer.flush() == first
  assert len(first["completed_windows"]) == 1
  window = first["completed_windows"][0]
  assert window["completed_updates"] == 100 and window["global_controls"] == 3200
  assert [window["stage_statistics"][str(i)]["control_rows"] for i in range(3)] == [
    3200
  ] * 3
  assert first["control_rows"] == first["observed_control_rows"] == 9600
  assert first["current_window"]["global_controls"] == 0
  assert first["unmeasured_control_rows"] == 0
  assert raw.termination_manager.calls == 3200
  observer.close()


def test_preemption_interval_and_incomplete_rollout_do_not_invent_optimizer_work(
  tmp_path,
):
  raw, _, _ = _raw(start=2099, labels=(0, 0))
  observer = TrainingExposureObserver(raw, 2099, tmp_path / "exposure.json").install()
  _controls(raw, 32)
  observer.completed_update(2100)
  _controls(raw, 7)
  report = observer.close()
  assert report["start_actual_ppo"] == 2099 and report["end_actual_ppo"] == 2100
  assert report["completed_updates"] == 1
  assert report["global_controls"] == 39
  assert report["collected_controls_without_completed_update"] == 7
  window = report["completed_windows"][0]
  assert window["completed_updates"] == 1
  assert window["observed_partial_global_window"] is True
  assert report["current_window"]["completed_updates"] == 0
  assert report["current_window"]["global_controls"] == 7


def test_cached_same_tick_capture_is_idempotent_and_skip_is_rejected(tmp_path):
  raw, _, done = _raw()
  observer = TrainingExposureObserver(raw, 2000, tmp_path / "out.json").install()
  _controls(raw, 1)
  before = observer.snapshot()
  observer._capture(done)
  assert observer.snapshot() == before
  raw.common_step_counter += 2
  raw._sim_step_counter += 10
  with pytest.raises(RuntimeError, match="missed or reordered"):
    raw.termination_manager.compute()
  after = observer.close()
  assert after["observed_global_controls"] == 1
  assert after["global_controls"] == 3
  assert after["unmeasured_control_rows"] == 8


@pytest.mark.parametrize(
  "fault",
  ["profile", "fixed", "missing_stage", "negative_stage", "counter", "bool_update"],
)
def test_bad_profile_or_initial_counter_fails_before_install(tmp_path, fault):
  raw, _, _ = _raw()
  update = 2000
  if fault == "profile":
    raw.cfg.events["reset_mount"].params["reset_profile"] = None
  if fault == "fixed":
    raw.scene["board"].is_fixed_base = True
  if fault == "missing_stage":
    del raw._board_mount_reset_stage
  if fault == "negative_stage":
    raw._board_mount_reset_stage[0] = -1
  if fault == "counter":
    raw.common_step_counter += 1
  if fault == "bool_update":
    update = True
  with pytest.raises(ValueError):
    TrainingExposureObserver(raw, update, tmp_path / "none.json")
  assert not (tmp_path / "none.json").exists()


def test_numerical_failure_reports_advanced_unmeasured_work(tmp_path):
  raw, term, _ = _raw()
  observer = TrainingExposureObserver(raw, 2000, tmp_path / "out.json").install()
  term.norm_errors[0, 0] = float("nan")
  with pytest.raises(ValueError, match="invalid cached foot"):
    _controls(raw, 1)
  report = observer.close()
  assert report["control_rows"] == report["unmeasured_control_rows"] == 4
  assert report["observed_control_rows"] == report["completed_updates"] == 0
  assert report["physics_substeps"] == 20
  assert report["collected_controls_without_completed_update"] == 1
  assert report["observed_controls_without_completed_update"] == 0


def test_partial_physics_control_is_counted_without_inventing_a_collected_row(tmp_path):
  raw, _, _ = _raw()
  observer = TrainingExposureObserver(raw, 2000, tmp_path / "out.json").install()
  raw._sim_step_counter += 2
  report = observer.close()
  assert report["global_controls"] == report["control_rows"] == 0
  assert report["physics_substeps"] == 8
  assert report["physics_substeps_without_observed_control"] == 8


def test_early_update_reset_counter_reversal_and_double_install_fail_closed(tmp_path):
  raw, _, _ = _raw()
  observer = TrainingExposureObserver(raw, 2000, tmp_path / "out.json").install()
  with pytest.raises(RuntimeError, match="already installed"):
    observer.install()
  with pytest.raises(RuntimeError, match="rollout"):
    observer.completed_update(2001)
  assert observer.last_actual_ppo == 2000
  _controls(raw, 32)
  observer.completed_update(2001)
  with pytest.raises(RuntimeError, match="one actually completed"):
    observer.completed_update(2001)
  raw._board_mount_reset_counts[0] -= 1
  with pytest.raises(RuntimeError, match="moved backwards"):
    observer.snapshot()


def test_cached_diagnostic_reset_does_not_mutate_supplied_predicate_buffers(
  monkeypatch,
):
  from mjlab.tasks.pupper_skate.mdp import mount_ground_landing as ground

  raw, _, _ = _raw()
  n = raw.num_envs
  stable = torch.ones(n, dtype=torch.bool)
  ready = torch.ones(n, dtype=torch.bool)
  safe = torch.ones(n, dtype=torch.bool)
  monkeypatch.setattr(ground.mount_readiness, "guard_ready", lambda *_: ready)
  monkeypatch.setattr(ground, "current_physical_failure", lambda _: ~safe)
  monkeypatch.setattr(
    ground,
    "ground_foot_errors",
    lambda _: {
      "finite": torch.ones(n, dtype=torch.bool),
      "norm_errors": torch.zeros(n, 2),
      "errors_xy": torch.zeros(n, 2, 2),
      "foot_xy_deck": torch.zeros(n, 2, 2),
    },
  )
  state = ground.GroundLandingState(raw)
  state.update(raw, {"stable": stable})
  state.reset(torch.tensor([0]))
  assert stable.all() and ready.all() and safe.all()
  assert (
    not state.physical_stable[0]
    and not state.guard_ready[0]
    and not state.current_safe[0]
  )
  assert state.physical_stable[1:].all()
