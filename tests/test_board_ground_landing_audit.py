"""Pure read-only audit telemetry checks; no policy or simulator is constructed."""

import copy
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

PATH = Path(__file__).parents[1] / "skateboard/tools/mount_audit.py"
SPEC = importlib.util.spec_from_file_location("landing_audit", PATH)
assert SPEC is not None and SPEC.loader is not None
ma = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = ma
SPEC.loader.exec_module(ma)


def sample(collector, **changes):
  n = collector.num_envs
  data = {
    "control_step": collector.last_control_step + 1,
    "active": np.ones(n, dtype=bool),
    "physical_stable": np.ones(n, dtype=bool),
    "native_ready": np.ones(n, dtype=bool),
    "current_failure": np.zeros(n, dtype=bool),
    "foot_xy_deck": np.zeros((n, 2, 2), dtype=np.float32),
    "errors_xy": np.zeros((n, 2, 2), dtype=np.float32),
  }
  data.update(changes)
  before = copy.deepcopy(data)
  collector.update(**data)
  for name, value in before.items():
    np.testing.assert_array_equal(data[name], value)


def report(collector):
  return collector.summary(
    {
      "retained_success_per_trial": [False] * collector.num_envs,
      "strict_physical_accepted_per_trial": [False] * collector.num_envs,
    }
  )


def test_first_event_latched_even_when_feet_become_compatible_next_tick():
  collector = ma.GroundLandingDiagnostics(1, 0.02, 2)
  bad = np.array([[[0.011, 0.0], [0.0, 0.0]]], dtype=np.float32)
  for tick in range(75):
    sample(collector, errors_xy=bad if tick < 26 else np.zeros_like(bad))
  first = copy.deepcopy(
    report(collector)["per_trial"][0]["first_original_eligible_event"]
  )
  assert first["control_step"] == 75
  assert first["policy_time_s"] == 1.5
  assert not first["compatible"]
  assert first["foot_dwell_s"] == pytest.approx(0.98)
  sample(collector)
  summary = report(collector)
  trial = summary["per_trial"][0]
  assert trial["first_original_eligible_event"] == first
  assert trial["first_later_compatible_sample"]["control_step"] == 76
  assert summary["incompatible_first_event_trials"] == 1
  assert summary["compatible_first_event_trials"] == 0
  assert summary["later_compatible_trials"] == 1


def test_foot_error_is_per_foot_euclidean_norm_and_inclusive():
  collector = ma.GroundLandingDiagnostics(2, 0.02, 0)
  errors = np.array(
    [[[0.01, 0.0], [0.0, 0.01]], [[0.008, 0.008], [0.0, 0.0]]], dtype=np.float32
  )
  for _ in range(75):
    sample(collector, errors_xy=errors)
  summary = report(collector)
  assert summary["compatible_first_event_trials"] == 1
  assert summary["incompatible_first_event_trials"] == 1
  assert summary["per_trial"][0]["first_original_eligible_event"]["compatible"]
  assert not summary["per_trial"][1]["first_original_eligible_event"]["compatible"]


@pytest.mark.parametrize(
  "field", ["physical_stable", "native_ready", "current_failure"]
)
def test_current_predicate_loss_resets_foot_dwell_and_vetoes_boundary(field):
  collector = ma.GroundLandingDiagnostics(1, 0.02, 1)
  for _ in range(74):
    sample(collector)
  sample(collector, **{field: np.array([field == "current_failure"])})
  assert report(collector)["first_original_eligible_trials"] == 0
  assert collector.foot_time[0] == 0
  if field == "current_failure":
    assert collector.stable_time[0] == collector.guard_time[0] == 0
    assert report(collector)["per_trial"][0]["current_failure_veto_samples"] == 1


def test_nonfinite_feet_cannot_make_compatibility_and_report_valid_json():
  collector = ma.GroundLandingDiagnostics(1, 0.02, 2)
  for _ in range(74):
    sample(collector)
  errors = np.zeros((1, 2, 2), dtype=np.float32)
  errors[0, 0, 0] = np.nan
  sample(collector, errors_xy=errors)
  summary = report(collector)
  assert summary["incompatible_first_event_trials"] == 1
  event = summary["per_trial"][0]["first_original_eligible_event"]
  assert event["foot_xy_error_m"][0][0] is None
  assert event["foot_norm_error_m"][0] is None
  assert summary["per_trial"][0]["nonfinite_foot_samples"] == 1
  json.dumps(summary, allow_nan=False)


def test_finished_world_never_scores_replacement_episodes_or_consumes_rng():
  import torch

  collector = ma.GroundLandingDiagnostics(2, 0.02, 2)
  sample(collector, current_failure=np.array([True, False]))
  frozen = copy.deepcopy(report(collector)["per_trial"][0])
  numpy_state, torch_state = np.random.get_state(), torch.random.get_rng_state().clone()
  for _ in range(75):
    sample(collector, active=np.array([False, True]))
  summary = report(collector)
  assert summary["per_trial"][0] == frozen
  assert summary["first_original_eligible_trials"] == 1
  for before, after in zip(numpy_state, np.random.get_state(), strict=True):
    np.testing.assert_array_equal(before, after)
  assert torch.equal(torch_state, torch.random.get_rng_state())


def test_duplicate_callback_cannot_advance_dwell():
  collector = ma.GroundLandingDiagnostics(1, 0.02, 2)
  sample(collector)
  with pytest.raises(ValueError, match="one update"):
    sample(collector, control_step=1)
  assert collector.foot_time[0] == np.float32(0.02)


def test_event_after_prior_native_failure_is_explicitly_qualified():
  collector = ma.GroundLandingDiagnostics(1, 0.02, 2)
  sample(collector, current_failure=np.array([True]))
  # The unchanged audit may continue after a joint-limit crossing; native
  # training would have ended that episode, so a later event must expose it.
  for _ in range(75):
    sample(collector)
  event = report(collector)["per_trial"][0]["first_original_eligible_event"]
  assert event["compatible"]
  assert event["prior_native_failure_samples"] == 1
  assert not event["native_episode_failure_free"]


def test_unsupported_stage_rejected_before_loading_policy(monkeypatch):
  monkeypatch.setattr(ma, "_load_policy", lambda *args: pytest.fail("loaded policy"))
  with pytest.raises(ValueError, match="board-aware"):
    ma.run_audit(
      "mount", Path("unused.json"), 1, 10, "cpu", ground_landing_telemetry=True
    )


def test_audit_rejects_training_landing_termination_before_mutation():
  cfg = SimpleNamespace(terminations={"incompatible_first_handoff": object()})
  with pytest.raises(ValueError, match="training-only landing termination"):
    ma.configure_audit(cfg)
  assert vars(cfg) == {"terminations": cfg.terminations}
  assert list(cfg.terminations) == ["incompatible_first_handoff"]


def test_live_audit_wiring_preserves_verdict_steps_observations_and_rng(
  monkeypatch, tmp_path
):
  import torch

  from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import JOINT_NAMES
  from mjlab.tasks.pupper_skate.mdp import mount, mount_ground_landing, mount_readiness

  counts = []
  rider_path = tmp_path / "rider.json"
  rider_path.write_text(json.dumps({"default_joint_pos": [0.0] * 12}))

  def load(*args, **kwargs):
    calls = {"steps": 0, "observations": 0, "policy": 0, "closed": 0}
    counts.append(calls)
    robot = SimpleNamespace(
      joint_names=JOINT_NAMES,
      data=SimpleNamespace(
        joint_pos=torch.zeros((1, 12)),
        joint_vel=torch.zeros((1, 12)),
        actuator_force=torch.zeros((1, 12)),
        joint_pos_limits=torch.tensor([[[-2.0, 2.0]] * 12]),
        root_link_ang_vel_b=torch.zeros((1, 3)),
        projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]),
      ),
    )
    board = SimpleNamespace(data=SimpleNamespace(root_link_pos_w=torch.zeros((1, 3))))
    raw = SimpleNamespace(
      scene={"robot": robot, "board": board},
      step_dt=0.02,
      device="cpu",
      reset_terminated=torch.zeros(1, dtype=torch.bool),
      cfg=SimpleNamespace(
        events={
          "reset_mount": SimpleNamespace(
            params={
              "curriculum_stage": "floor_free",
              "easier_start_fraction": 0.0,
            }
          )
        }
      ),
      termination_manager=SimpleNamespace(active_terms=[]),
    )

    def observations():
      calls["observations"] += 1
      return {}

    def policy(obs):
      calls["policy"] += 1
      return torch.zeros((1, 12))  # Fixture output, no model or NN evaluation.

    def step(action):
      calls["steps"] += 1
      return {}, None, torch.tensor([calls["steps"] == 80]), {}

    def close():
      calls["closed"] += 1

    return (
      raw,
      SimpleNamespace(get_observations=observations, step=step, close=close),
      policy,
      1.5,
    )

  monkeypatch.setattr(ma, "_load_policy", load)
  monkeypatch.setattr(ma, "board_audit_context", lambda *args: {"reset_pose_stage": 2})
  monkeypatch.setattr(ma, "reference_clock_state", lambda raw: None)
  monkeypatch.setattr(
    mount,
    "mount_metrics",
    lambda raw: {
      "stable": torch.ones(1, dtype=torch.bool),
      "deck_contacts": torch.ones((1, 2), dtype=torch.bool),
      "ground_contacts": torch.ones((1, 2), dtype=torch.bool),
    },
  )
  monkeypatch.setattr(
    mount_readiness, "guard_ready", lambda raw, metrics: torch.ones(1, dtype=torch.bool)
  )
  monkeypatch.setattr(
    mount_ground_landing,
    "ground_foot_errors",
    lambda raw: {
      "foot_xy_deck": torch.zeros((1, 2, 2)),
      "errors_xy": torch.zeros((1, 2, 2)),
    },
  )
  numpy_state, torch_state = np.random.get_state(), torch.random.get_rng_state().clone()
  original = ma.run_audit(
    "board-floor-free", Path("unused.json"), 1, 10, "cpu", rider_path
  )
  annotated = ma.run_audit(
    "board-floor-free",
    Path("unused.json"),
    1,
    10,
    "cpu",
    rider_path,
    ground_landing_telemetry=True,
  )
  telemetry = annotated.pop("ground_landing_telemetry")
  assert annotated == original
  assert original["physical_verdict"] == original["guard_verdict"] == "PASS"
  assert telemetry["compatible_first_event_trials"] == 1
  assert telemetry["per_trial"][0]["original_audit_strict_physical_accepted"]
  assert counts == [{"steps": 80, "observations": 1, "policy": 80, "closed": 1}] * 2
  for before, after in zip(numpy_state, np.random.get_state(), strict=True):
    np.testing.assert_array_equal(before, after)
  assert torch.equal(torch_state, torch.random.get_rng_state())
