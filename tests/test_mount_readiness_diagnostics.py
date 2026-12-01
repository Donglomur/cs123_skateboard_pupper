"""Readiness attribution uses cached arrays without changing audit decisions."""

import copy
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

PATH = Path(__file__).parents[1] / "skateboard/tools/mount_audit.py"
SPEC = importlib.util.spec_from_file_location("readiness_audit", PATH)
assert SPEC is not None and SPEC.loader is not None
ma = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = ma
SPEC.loader.exec_module(ma)


def sample(collector, **changes):
  n = collector.num_envs
  data = {
    "active": np.ones(n, dtype=bool),
    "physical_stable": np.ones(n, dtype=bool),
    "audit_finite": np.ones(n, dtype=bool),
    "body_tilt": np.zeros(n),
    "angular_speed": np.zeros(n),
    "joint_velocity": np.zeros((n, 12)),
    "joint_position": np.zeros((n, 12)),
    "rider_default": np.zeros(12),
    "deck_contacts": np.ones((n, 2), dtype=bool),
    "ground_contacts": np.ones((n, 2), dtype=bool),
  }
  data.update(changes)
  proxy = ma.readiness_proxy(
    data["body_tilt"],
    data["angular_speed"],
    np.abs(data["joint_velocity"]).max(axis=1),
    np.abs(data["joint_position"] - data["rider_default"]).max(axis=1),
  )
  if collector.require_support:
    proxy = ma.board_readiness_proxy(
      proxy, data["deck_contacts"], data["ground_contacts"]
    )
  data["proxy"] = proxy
  before = {name: value.copy() for name, value in data.items()}
  collector.update(**data)
  for name, value in before.items():
    np.testing.assert_array_equal(data[name], value)
  return data


@pytest.mark.parametrize("name", list(ma.GUARD_LIMITS))
def test_inclusive_boundaries_and_one_ulp_outside(name):
  collector = ma.ReadinessDiagnostics(1, 0.02, True)
  limit = ma.GUARD_LIMITS[name]
  for value in (limit, np.nextafter(limit, np.inf)):
    if name in ("body_tilt", "angular_speed"):
      changes = {name: np.array([value])}
    else:
      array = np.zeros((1, 12))
      array[0, 3] = value
      changes = {"joint_velocity" if name == "joint_speed" else "joint_position": array}
    sample(collector, **changes)
  trial = collector.summary()["per_trial"][0]
  predicate = trial["predicates"][name]
  assert predicate["pass_samples"] == predicate["fail_samples"] == 1
  assert predicate["maximum_margin"] == 0
  assert predicate["minimum_margin"] < 0
  assert predicate["longest_physically_stable_pass_dwell_s"] == 0.02
  assert trial["proxy_reconstruction_mismatch_samples"] == 0


def test_joint_offenders_include_ties_and_nonfinite_without_poisoning_margins():
  collector = ma.ReadinessDiagnostics(1, 0.1, True)
  sample(collector)
  q, dq = np.zeros((1, 12)), np.zeros((1, 12))
  q[0, [1, 3]], dq[0, [2, 4]] = 0.3, 1.2
  sample(collector, joint_position=q, joint_velocity=dq)
  q[0, 6], dq[0, 8] = np.nan, np.inf
  sample(collector, joint_position=q, joint_velocity=dq)
  trial = collector.summary()["per_trial"][0]
  assert trial["pose_failure_samples_by_joint"] == [0, 2, 0, 2, 0, 0, 1, 0, 0, 0, 0, 0]
  assert trial["speed_failure_samples_by_joint"] == [0, 0, 2, 0, 2, 0, 0, 0, 1, 0, 0, 0]
  pose = trial["predicates"]["rider_pose_error"]
  assert pose["nonfinite_samples"] == 1
  assert pose["minimum_margin"] == pytest.approx(-0.05)
  assert pose["maximum_margin"] == 0.25
  assert trial["predicates"]["guard_intersection"]["nonfinite_samples"] == 1
  json.dumps(collector.summary(), allow_nan=False)


def test_support_loss_resets_only_support_and_intersection_dwell():
  collector = ma.ReadinessDiagnostics(1, 0.1, True)
  for _ in range(2):
    sample(collector)
  sample(collector, deck_contacts=np.array([[True, False]]))
  for _ in range(3):
    sample(collector)
  trial = collector.summary()["per_trial"][0]
  assert trial["support_failure_samples"] == [0, 1, 0, 0]
  assert trial["predicates"]["body_tilt"]["longest_pass_dwell_s"] == pytest.approx(0.6)
  assert trial["predicates"]["all_supports"]["minimum_margin"] == -1
  assert trial["predicates"]["guard_intersection"][
    "longest_pass_dwell_s"
  ] == pytest.approx(0.3)


def test_stable_intersection_is_consecutive_not_minimum_of_independent_dwells():
  collector = ma.ReadinessDiagnostics(1, 0.1, True)
  for _ in range(3):
    sample(collector, joint_velocity=np.full((1, 12), 2.0))
  for _ in range(3):
    sample(collector, physical_stable=np.array([False]))
  trial = collector.summary()["per_trial"][0]
  guard = trial["predicates"]["guard_intersection"]
  assert trial["physically_stable_samples"] == 3
  assert guard["longest_pass_dwell_s"] == pytest.approx(0.3)
  assert guard["longest_physically_stable_pass_dwell_s"] == 0
  assert guard["fail_samples_while_physically_stable"] == 3


def test_legacy_proxy_still_ignores_support_and_matches_abs_scalar_semantics():
  collector = ma.ReadinessDiagnostics(1, 0.02, False)
  sample(collector, body_tilt=np.array([-0.35]), deck_contacts=np.zeros((1, 2)))
  trial = collector.summary()["per_trial"][0]
  assert trial["predicates"]["all_supports"]["fail_samples"] == 1
  assert trial["predicates"]["guard_intersection"]["pass_samples"] == 1
  assert trial["proxy_reconstruction_mismatch_samples"] == 0


def test_finished_trial_freezes_and_existing_audit_results_are_identical():
  collector = ma.ReadinessDiagnostics(2, 0.1, True)
  baseline = ma.FirstEpisodeAudit(2, 0.1, 1.5)
  observed = ma.FirstEpisodeAudit(2, 0.1, 1.5)
  frozen = None
  for tick in range(16):
    failure = np.array([tick == 0, False])
    done = np.array([tick == 0, tick == 15])
    # Reset replacements of finished world0 must never affect its first trial.
    q = np.zeros((2, 12))
    if tick:
      q[0] = np.nan
    data = sample(
      collector, active=~observed.finished, physical_stable=~failure, joint_position=q
    )
    audit_data = {
      "stable": np.ones(2, dtype=bool),
      "proxy": data["proxy"],
      "deck_contacts": data["deck_contacts"],
      "ground_contacts": data["ground_contacts"],
      "done": done,
      "failure": failure,
      "joint_limit": np.zeros(2, dtype=bool),
      "joint_speed": np.zeros(2),
      "torque_use": np.zeros(2),
      "board_travel": np.zeros(2),
    }
    baseline.update(**copy.deepcopy(audit_data))
    observed.update(**audit_data)
    assert json.dumps(observed.summary(), sort_keys=True) == json.dumps(
      baseline.summary(), sort_keys=True
    )
    trial0 = collector.summary()["per_trial"][0]
    if tick == 0:
      frozen = copy.deepcopy(trial0)
    else:
      assert trial0 == frozen
  assert collector.summary()["per_trial"][0]["samples"] == 1
  assert collector.summary()["per_trial"][0]["physically_stable_samples"] == 0
  assert collector.summary()["per_trial"][1]["samples"] == 16
  assert observed.summary()["retained_success_per_trial"] == [False, True]


def test_collector_does_not_consume_numpy_or_torch_rng():
  import torch

  collector = ma.ReadinessDiagnostics(1, 0.02, True)
  numpy_state, torch_state = np.random.get_state(), torch.random.get_rng_state().clone()
  sample(collector)
  collector.summary()
  for before, after in zip(numpy_state, np.random.get_state(), strict=True):
    np.testing.assert_array_equal(before, after)
  assert torch.equal(torch_state, torch.random.get_rng_state())


@pytest.mark.parametrize("telemetry", ["torque_use", "board_travel"])
def test_nonfinite_audit_telemetry_resets_guard_dwell_without_changing_proxy(telemetry):
  collector = ma.ReadinessDiagnostics(1, 0.1, True)
  stats = ma.FirstEpisodeAudit(1, 0.1, 1.5)
  for tick in range(4):
    data = {
      "joint_speed": np.zeros(1),
      "torque_use": np.zeros(1),
      "board_travel": np.zeros(1),
    }
    if tick == 2:
      data[telemetry][0] = np.nan
    finite = np.logical_and.reduce([np.isfinite(value) for value in data.values()])
    captured = sample(collector, physical_stable=finite, audit_finite=finite)
    stats.update(
      stable=np.ones(1, dtype=bool),
      proxy=captured["proxy"],
      deck_contacts=captured["deck_contacts"],
      ground_contacts=captured["ground_contacts"],
      done=np.zeros(1, dtype=bool),
      failure=np.zeros(1, dtype=bool),
      joint_limit=np.zeros(1, dtype=bool),
      **data,
    )
    np.testing.assert_allclose(collector.dwell[:, -1], stats.guard_dwell)
    if tick == 2:
      break  # The existing accumulator ends the nonfinite first episode.
  trial = collector.summary()["per_trial"][0]
  assert trial["predicates"]["guard_intersection"]["pass_samples"] == 2
  assert trial["predicates"]["guard_intersection"]["nonfinite_samples"] == 1
  assert trial["predicates"]["guard_intersection"]["longest_pass_dwell_s"] == 0.2
  assert trial["physically_stable_samples"] == 2


def test_named_threshold_lookup_and_joint_labels(monkeypatch):
  reordered = dict(reversed(list(ma.GUARD_LIMITS.items())))
  monkeypatch.setattr(ma, "GUARD_LIMITS", reordered)
  names = tuple(f"joint_{i}" for i in range(12))
  collector = ma.ReadinessDiagnostics(1, 0.02, True, names)
  # Direct collector input avoids the legacy proxy helper's positional mapping.
  collector.update(
    active=np.ones(1, dtype=bool),
    physical_stable=np.ones(1, dtype=bool),
    audit_finite=np.ones(1, dtype=bool),
    body_tilt=np.array([0.3]),
    angular_speed=np.array([0.4]),
    joint_velocity=np.full((1, 12), 0.9),
    joint_position=np.full((1, 12), 0.2),
    rider_default=np.zeros(12),
    deck_contacts=np.ones((1, 2), dtype=bool),
    ground_contacts=np.ones((1, 2), dtype=bool),
    proxy=np.ones(1, dtype=bool),
  )
  summary = collector.summary()
  assert summary["joint_names"] == list(names)
  assert summary["threshold_units"]["joint_speed"] == "rad/s"
  assert all(
    value["pass_samples"] == 1
    for value in summary["per_trial"][0]["predicates"].values()
  )


def test_no_samples_produce_null_margins_and_valid_json():
  summary = ma.ReadinessDiagnostics(2, 0.02, True).summary()
  assert summary["per_trial"][0]["predicates"]["joint_speed"]["minimum_margin"] is None
  json.dumps(summary, allow_nan=False)


def test_audit_integration_reads_cached_values_once_and_freezes_reset_world(
  monkeypatch, tmp_path
):
  import torch

  from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import JOINT_NAMES
  from mjlab.tasks.pupper_skate.mdp import mount

  calls = {"observations": 0, "steps": 0, "policy": 0, "resets": 0, "close": 0}
  q = torch.zeros((2, 12), dtype=torch.float64)
  q[1, 5] = 0.26  # Physically stable fixture; max-pose proxy rejects it.
  robot = SimpleNamespace(
    joint_names=JOINT_NAMES,
    data=SimpleNamespace(
      joint_pos=q,
      joint_vel=torch.zeros((2, 12)),
      actuator_force=torch.zeros((2, 12)),
      joint_pos_limits=torch.tensor([[[-2.0, 2.0]] * 12] * 2),
      root_link_ang_vel_b=torch.zeros((2, 3)),
      projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]] * 2),
    ),
  )
  board = SimpleNamespace(data=SimpleNamespace(root_link_pos_w=torch.zeros((2, 3))))
  raw = SimpleNamespace(
    scene={"robot": robot, "board": board},
    step_dt=0.5,
    device="cpu",
    reset_terminated=torch.zeros(2, dtype=torch.bool),
    cfg=SimpleNamespace(
      events={
        "reset_mount": SimpleNamespace(
          params={
            "robot_pos": (0, 0, 0.16),
            "board_offset": (-0.01, 0.23),
            "xy_noise": 0.01,
            "yaw_noise": 0.02,
            "relative_yaw_noise": 0.05,
          }
        )
      }
    ),
    termination_manager=SimpleNamespace(active_terms=[]),
  )

  def observations():
    calls["observations"] += 1
    return {}

  def policy(_obs):
    calls["policy"] += 1
    return torch.zeros((2, 12))

  def step(_action):
    calls["steps"] += 1
    raw.reset_terminated[:] = torch.tensor([calls["steps"] == 1, False])
    done = torch.tensor([calls["steps"] == 1, calls["steps"] == 3])
    return {}, None, done, {}

  def reset(_raw, ids):
    calls["resets"] += 1
    assert ids.tolist() == [0]
    q[0] = float("nan")  # Deliberately extreme reset replacement, ignored thereafter.

  def close():
    calls["close"] += 1

  env = SimpleNamespace(get_observations=observations, step=step, close=close)
  monkeypatch.setattr(ma, "_load_policy", lambda *args: (raw, env, policy, 1.5))
  monkeypatch.setattr(ma, "reset_finished_envs", reset)
  monkeypatch.setattr(
    mount,
    "mount_metrics",
    lambda _raw: {
      "stable": torch.ones(2, dtype=torch.bool),
      "deck_contacts": torch.ones((2, 2), dtype=torch.bool),
      "ground_contacts": torch.ones((2, 2), dtype=torch.bool),
    },
  )
  rider = tmp_path / "rider.json"
  rider.write_text(json.dumps({"default_joint_pos": [0.0] * 12}))
  result = ma.run_audit("mount", Path("unused.pt"), 2, 10, "cpu", rider_policy=rider)
  assert calls == {"observations": 1, "steps": 3, "policy": 3, "resets": 1, "close": 1}
  assert result["strict_physical_accepted_per_trial"] == [False, True]
  assert result["proxy_ready_trials"] == 0
  trials = result["readiness_diagnostics"]["per_trial"]
  assert [trial["samples"] for trial in trials] == [1, 3]
  assert trials[0]["predicates"]["rider_pose_error"]["nonfinite_samples"] == 0
  assert trials[1]["physically_stable_pose_failure_samples_by_joint"][5] == 3
  assert (
    trials[1]["predicates"]["rider_pose_error"]["fail_samples_while_physically_stable"]
    == 3
  )
  assert result["readiness_diagnostics"]["joint_names"] == list(JOINT_NAMES)
