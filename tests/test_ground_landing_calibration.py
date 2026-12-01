"""Pure calibration protocol checks: no model construction or physics."""

from __future__ import annotations

import importlib.util
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mjlab.tasks.pupper_skate.mdp import mount_ground_landing as landing

_path = Path(__file__).parents[1] / "skateboard/tools/calibrate_board_landing.py"
_spec = importlib.util.spec_from_file_location("landing_calibration_test_tool", _path)
assert _spec is not None and _spec.loader is not None
calibration = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(calibration)


def _measurements(n=3):
  return dict(
    stable=np.ones(n, dtype=bool),
    guard=np.ones(n, dtype=bool),
    current_failure=np.zeros(n, dtype=bool),
    original_eligible=np.zeros(n, dtype=bool),
    done=np.zeros(n, dtype=bool),
    timeout=np.zeros(n, dtype=bool),
    errors_xy=np.zeros((n, 2, 2)),
    norm_errors=np.zeros((n, 2)),
    foot_dwell=np.zeros(n),
    compatible_first_event=np.zeros(n, dtype=bool),
    ground_original_eligible=np.zeros(n, dtype=bool),
    physical_dwell=np.zeros(n),
    guard_dwell=np.zeros(n),
    failure_terms={"joint_limit": np.zeros(n, dtype=bool)},
  )


def _shared_clock(monkeypatch, n):
  """Use the real tensor clock with supplied measurements, without a simulator."""
  env = SimpleNamespace(num_envs=n, device="cpu", step_dt=0.02, common_step_counter=0)
  state = landing.GroundLandingState(env)
  current = {}
  monkeypatch.setattr(
    landing,
    "current_physical_failure",
    lambda env: torch.tensor(current["current_failure"]),
  )
  monkeypatch.setattr(
    landing.mount_readiness,
    "guard_ready",
    lambda env, metrics: torch.tensor(current["guard"]),
  )

  def feet(env):
    error = torch.tensor(current["errors_xy"], dtype=torch.float32)
    return {
      "errors_xy": error,
      "norm_errors": error.norm(dim=-1),
      "foot_xy_deck": error,
      "finite": torch.isfinite(error).all(dim=(-2, -1)),
    }

  monkeypatch.setattr(landing, "ground_foot_errors", feet)

  def advance(sample):
    current.update(sample)
    env.common_step_counter += 1
    state.update(env, {"stable": torch.tensor(sample["stable"])})
    for key, field in (
      ("norm_errors", "norm_errors"),
      ("foot_dwell", "foot_time"),
      ("compatible_first_event", "compatible_first_event"),
      ("ground_original_eligible", "original_eligible"),
    ):
      sample[key] = getattr(state, field).numpy().copy()
    return sample

  return advance


def test_first_event_uses_preexisting_foot_dwell_and_never_scores_postreset(
  monkeypatch,
):
  collector = calibration.FirstEpisodeCollector(np.array([0, 1, 2]))
  clock = _shared_clock(monkeypatch, 3)
  for tick in range(1, 76):
    sample = _measurements()
    sample["physical_dwell"][:] = tick * 0.02
    sample["guard_dwell"][:] = tick * 0.02
    # Exactly 50 compatible samples for stage0, only49 for stage1.
    sample["errors_xy"][0 if tick <= 25 else 2, 0, 0] = 0.02
    if tick <= 26:
      sample["errors_xy"][1, 0, 0] = 0.02
    if tick == 75:
      sample["original_eligible"][:2] = True
      sample["current_failure"][2] = True
      sample["failure_terms"]["joint_limit"][2] = True
      sample["done"][:] = True
    collector.update(**clock(sample))
  first = deepcopy(collector.summary())
  assert first["by_stage"]["0"]["compatible_first_events"] == 1
  assert first["by_stage"]["1"]["first_events"] == 1
  assert first["by_stage"]["1"]["compatible_first_events"] == 0
  assert first["trials"][2]["first_event"] is None
  assert first["by_stage"]["2"]["physical_failures"] == 1
  # A later ideal episode is unscored, even if reported as eligible.
  later = _measurements()
  later["physical_dwell"][:] = 2
  later["guard_dwell"][:] = 2
  later["original_eligible"][:] = True
  later["done"][:] = True
  collector.update(**later)
  assert collector.summary() == first
  assert collector.scored_rows == 225
  assert collector.unscored_rows == 3


@pytest.mark.parametrize(
  "break_condition", ["stable", "guard", "current_failure", "norm"]
)
def test_every_current_condition_breaks_contiguous_foot_dwell(
  monkeypatch, break_condition
):
  collector = calibration.FirstEpisodeCollector(np.array([0]))
  clock = _shared_clock(monkeypatch, 1)
  for _ in range(49):
    collector.update(**clock(_measurements(1)))
  sample = _measurements(1)
  if break_condition in ("stable", "guard"):
    sample[break_condition][0] = False
  elif break_condition == "current_failure":
    sample[break_condition][0] = True
  else:
    # Both coordinate errors are <1cm, but the Euclidean norm exceeds1cm.
    sample["errors_xy"][0, 0] = [0.008, 0.008]
  collector.update(**clock(sample))
  assert collector.foot_dwell[0] == 0
  assert collector.trials[0]["maximum_foot_dwell_s"] == pytest.approx(0.98)


def test_native_event_inconsistency_and_nonfinite_measurements_fail_closed():
  collector = calibration.FirstEpisodeCollector(np.array([0]))
  sample = _measurements(1)
  sample["original_eligible"][0] = True
  with pytest.raises(calibration.CalibrationProtocolError, match="reconstruction"):
    collector.update(**sample)
  sample = _measurements(1)
  sample["errors_xy"][0, 0, 0] = np.nan
  with pytest.raises(calibration.CalibrationNumericalError):
    collector.update(**sample)


def test_finite_check_catches_masked_guard_and_last_poststep_observation():
  for values, phase in (
    ({"joint_speed": torch.tensor([float("nan")])}, "pre-reset guard"),
    ({"actor": torch.tensor([[float("nan")]])}, "returned observations"),
  ):
    with pytest.raises(calibration.CalibrationNumericalError, match="Nonfinite"):
      calibration.require_finite_tensors(values, phase)
  calibration.require_finite_tensors({"supports": torch.tensor([True])}, "finite")


def test_numerical_failure_keeps_all_active_and_postreset_inference_exposure():
  work = dict(
    actor_forward_calls=0,
    actor_forward_rows=0,
    scored_first_episode_rows=0,
    unscored_postreset_rows=0,
  )
  calibration.count_actor_batch(work, np.array([True, False, True]))
  with pytest.raises(calibration.CalibrationNumericalError):
    calibration.require_finite_tensors(
      {"guard": torch.tensor(float("nan"))}, "pre-reset"
    )
  assert work == dict(
    actor_forward_calls=1,
    actor_forward_rows=3,
    scored_first_episode_rows=2,
    unscored_postreset_rows=1,
  )


def test_gate_requires_stage0_first_event_nonempty_stages_and_frozen_errorfree_state():
  summary = calibration.FirstEpisodeCollector(np.array([0, 1, 2])).summary()
  errors = {"protocol": [], "configuration": [], "numerical": []}
  assert not calibration.calibration_gate(summary, errors, True)["passed"]
  summary["by_stage"]["1"]["compatible_first_events"] = 3
  assert not calibration.calibration_gate(summary, errors, True)["passed"]
  summary["by_stage"]["0"]["compatible_first_events"] = 1
  assert calibration.calibration_gate(summary, errors, True)["passed"]
  assert not calibration.calibration_gate(summary, errors, False)["passed"]
  for kind in errors:
    changed = deepcopy(errors)
    changed[kind] = ["measured error"]
    assert not calibration.calibration_gate(summary, changed, True)["passed"]
  summary["by_stage"]["2"]["worlds"] = 0
  assert not calibration.calibration_gate(summary, errors, True)["passed"]


def test_reset_labels_observe_original_calls_and_keep_first_stage():
  calls = []
  module = SimpleNamespace(_reset_seed=lambda *args: calls.append(args))
  original = module._reset_seed
  ids = torch.tensor([0, 2])
  with calibration.observe_reset_stages(module, 3) as (labels, resets):
    module._reset_seed("env", ids, 0, 0.003, 0.02, 0.02)
    module._reset_seed("env", torch.tensor([1]), 2, 0.01, 0.02, 0.05)
    module._reset_seed("env", ids, 1, 0.003, 0.02, 0.02)
    np.testing.assert_array_equal(labels, [0, 2, 0])
    np.testing.assert_array_equal(resets, [2, 1, 2])
  assert module._reset_seed is original
  assert len(calls) == 3
  assert calls[0][1] is ids


def test_stochastic_sampling_invokes_only_actor_with_native_distribution_flag():
  calls = []
  observations, actions = object(), object()

  def actor(obs, **kwargs):
    calls.append((obs, kwargs))
    return actions

  # No critic, optimizer, process_env_step, or normalizer methods exist.
  runner = SimpleNamespace(alg=SimpleNamespace(actor=actor))
  assert calibration.sample_frozen_actions(runner, observations) is actions
  assert calls == [(observations, {"stochastic_output": True})]


@pytest.mark.parametrize(
  "component", ["actor_state_dict", "critic_state_dict", "optimizer_state_dict"]
)
def test_frozen_proof_detects_normalizer_distribution_optimizer_mutation(component):
  states = {
    "actor_state_dict": {
      "distribution.std": torch.tensor([0.1]),
      "obs_normalizer.count": torch.tensor(4),
    },
    "critic_state_dict": {"obs_normalizer.count": torch.tensor(40000)},
    "optimizer_state_dict": {"state": {1: {"step": torch.tensor(40000.0)}}},
  }
  runner = SimpleNamespace(
    alg=SimpleNamespace(save=lambda: states, learning_rate=2.25e-5),
    current_learning_iteration=1993,
    board_aware_training_infos=lambda: {"PPO": 2000, "BC": 2000},
  )
  before = calibration.frozen_components(runner)
  states[component]["unexpected_update"] = torch.tensor(1)
  after = calibration.frozen_components(runner)
  assert before[component] != after[component]
  assert before["training_provenance"] == after["training_provenance"]
  runner.current_learning_iteration += 1
  assert (
    calibration.frozen_components(runner)["training_provenance"]
    != before["training_provenance"]
  )


def test_exact_typed_digest_supports_scalar_and_bfloat16_and_rejects_nonfinite():
  assert calibration.state_digest(torch.tensor(1)) != calibration.state_digest(
    torch.tensor(1.0)
  )
  assert calibration.state_digest({"a": 1, "b": 2}) == calibration.state_digest(
    {"b": 2, "a": 1}
  )
  assert len(calibration.state_digest(torch.tensor([1], dtype=torch.bfloat16))) == 64
  with pytest.raises(calibration.CalibrationNumericalError):
    calibration.state_digest(torch.tensor([float("nan")]))


def test_work_counts_all_full_batch_rows_and_rejects_hidden_work():
  work = dict(
    global_controls=100,
    actor_forward_calls=100,
    actor_forward_rows=204800,
    critic_forward_calls=0,
    scored_first_episode_rows=150000,
    unscored_postreset_rows=54800,
    physics_substeps=1024000,
    common_step_counter_before=64000,
    common_step_counter_after=64100,
  )
  calibration.validate_work(work)
  for key in work:
    changed = {**work, key: work[key] + 1}
    with pytest.raises(calibration.CalibrationProtocolError):
      calibration.validate_work(changed)


def test_cli_requires_pinned_sha_and_exposes_no_curriculum_override():
  args = calibration.parse_args(
    [
      "--checkpoint",
      "native.pt",
      "--checkpoint-sha256",
      "a" * 64,
      "--output-dir",
      "calibration",
    ]
  )
  assert args.device == "cuda:0"
  with pytest.raises(SystemExit):
    calibration.parse_args(
      [
        "--checkpoint",
        "native.pt",
        "--checkpoint-sha256",
        "unknown",
        "--output-dir",
        "calibration",
      ]
    )
  with pytest.raises(SystemExit):
    calibration.parse_args(
      [
        "--checkpoint",
        "native.pt",
        "--checkpoint-sha256",
        "a" * 64,
        "--output-dir",
        "calibration",
        "--num-envs",
        "2",
      ]
    )
