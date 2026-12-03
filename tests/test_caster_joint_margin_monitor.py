"""520 Hz margin accounting using callbacks only: no model or physics execution."""

import json
from types import SimpleNamespace

import pytest
import torch
from skateboard.caster_mount import metrics

JOINT_NAMES = tuple(
  f"leg_{leg}_{joint}"
  for leg in ("front_r", "front_l", "back_r", "back_l")
  for joint in (1, 2, 3)
)
LEGACY_MONITOR_KEYS = {
  "samples",
  "saturated",
  "joint_limit",
  "nonfinite",
  "peak_torque",
}


def fake_env(positions, *, joint_names=JOINT_NAMES):
  """Each callback copies one recorded tensor; no integrator is instantiated."""
  positions = torch.as_tensor(positions, dtype=torch.float32)
  assert positions.ndim == 3 and positions.shape[-1] == 12
  num_envs = positions.shape[1]
  data = SimpleNamespace(
    joint_pos=torch.zeros(num_envs, 12),
    joint_vel=torch.zeros(num_envs, 12),
    actuator_force=torch.zeros(num_envs, 12),
    joint_pos_limits=torch.tensor([-1.0, 1.0]).repeat(num_envs, 12, 1),
  )
  robot = SimpleNamespace(data=data, joint_names=tuple(joint_names))
  sim_data = SimpleNamespace(
    qpos=torch.zeros(num_envs, 32), qvel=torch.zeros(num_envs, 30)
  )
  calls = []

  def step():
    index = len(calls)
    data.joint_pos.copy_(positions[index])
    sim_data.qpos[:, :12].copy_(data.joint_pos)
    calls.append(index)

  env = SimpleNamespace(
    num_envs=num_envs,
    device="cpu",
    physics_dt=1 / 520,
    scene={"robot": robot},
    sim=SimpleNamespace(step=step, data=sim_data),
  )
  return env, calls


def test_intersample_crossing_survives_recovery_at_control_boundary():
  positions = torch.zeros(10, 1, 12)
  positions[2, 0, 4] = 1.125
  env, calls = fake_env(positions)
  metrics.install_physics_monitor(env, record_joint_margin=True)
  for _ in range(10):
    env.sim.step()

  assert calls == list(range(10))
  assert torch.all(env.scene["robot"].data.joint_pos == 0)
  report = metrics.joint_margin_report(env)
  assert report["contract"] == "caster_joint_margin_520hz_v1"
  assert report["physics_hz"] == 520
  assert report["scope"] == "all_phases"
  assert report["sampling"] == "post_integration_each_physics_step"
  assert report["joint_names"] == list(JOINT_NAMES)
  assert report["samples_per_trial"] == [10]
  assert report["minimum_margin_rad"] == [-0.125]
  expected = [1.0] * 12
  expected[4] = -0.125
  assert report["per_joint_minimum_margin_rad"] == [expected]
  assert report["finite_per_trial"] == [True]
  assert env._caster_physics_monitor["joint_limit"].tolist() == [True]
  json.dumps(report, allow_nan=False)


def test_multiworld_minima_preserve_actual_joint_order_and_both_bounds():
  names = tuple(reversed(JOINT_NAMES))
  positions = torch.zeros(3, 2, 12)
  positions[0, 0, 0] = -0.75
  positions[1, 0, 11] = 0.5
  positions[0, 1, 7] = 0.875
  positions[2, 1, 3] = -1.25
  env, calls = fake_env(positions, joint_names=names)
  metrics.install_physics_monitor(env, record_joint_margin=True)
  for _ in range(3):
    env.sim.step()

  report = metrics.joint_margin_report(env)
  expected = [[1.0] * 12 for _ in range(2)]
  expected[0][0], expected[0][11] = 0.25, 0.5
  expected[1][7], expected[1][3] = 0.125, -0.25
  assert report["joint_names"] == list(names)
  assert report["per_joint_minimum_margin_rad"] == expected
  assert report["minimum_margin_rad"] == [0.25, -0.25]
  assert report["samples_per_trial"] == [len(calls)] * 2 == [3, 3]
  assert report["finite_per_trial"] == [True, True]


def test_raw_negative_margin_does_not_change_existing_limit_tolerance():
  positions = torch.zeros(1, 1, 12)
  positions[0, 0, 0] = 1 + 2**-15
  env, _ = fake_env(positions)
  metrics.install_physics_monitor(env, record_joint_margin=True)
  env.sim.step()
  assert metrics.joint_margin_report(env)["minimum_margin_rad"] == [-(2**-15)]
  assert env._caster_physics_monitor["joint_limit"].tolist() == [False]


def test_disabled_default_preserves_legacy_state_and_cannot_be_upgraded():
  env, calls = fake_env(torch.zeros(1, 1, 12))
  metrics.install_physics_monitor(env)
  wrapped_step = env.sim.step
  assert set(env._caster_physics_monitor) == LEGACY_MONITOR_KEYS
  with pytest.raises((RuntimeError, ValueError)):
    metrics.joint_margin_report(env)
  with pytest.raises((RuntimeError, ValueError)):
    metrics.install_physics_monitor(env, record_joint_margin=True)
  assert env.sim.step is wrapped_step
  env.sim.step()
  assert calls == [0]
  assert set(env._caster_physics_monitor) == LEGACY_MONITOR_KEYS
  assert env._caster_physics_monitor["samples"] == 1


def test_enabled_installation_is_idempotent_and_does_not_double_count():
  env, calls = fake_env(torch.zeros(2, 1, 12))
  metrics.install_physics_monitor(env, record_joint_margin=True)
  wrapped_step = env.sim.step
  metrics.install_physics_monitor(env, record_joint_margin=True)
  assert env.sim.step is wrapped_step
  env.sim.step()
  env.sim.step()
  assert calls == [0, 1]
  assert metrics.joint_margin_report(env)["samples_per_trial"] == [2]


@pytest.mark.parametrize(
  "names",
  [
    ("unknown_joint", *JOINT_NAMES[1:]),
    (JOINT_NAMES[1], *JOINT_NAMES[1:]),
    JOINT_NAMES[:-1],
    (*JOINT_NAMES, "extra_joint"),
  ],
)
def test_unknown_or_incomplete_joint_names_fail_before_wrapping(names):
  env, calls = fake_env(torch.zeros(1, 1, 12), joint_names=names)
  original_step = env.sim.step
  with pytest.raises(ValueError):
    metrics.install_physics_monitor(env, record_joint_margin=True)
  assert env.sim.step is original_step
  assert not hasattr(env, "_caster_physics_monitor")
  assert calls == []


@pytest.mark.parametrize("physics_dt", [1 / 500, 1 / 250, float("nan")])
def test_enabled_monitor_rejects_wrong_or_nonfinite_cadence(physics_dt):
  env, calls = fake_env(torch.zeros(1, 1, 12))
  env.physics_dt = physics_dt
  original_step = env.sim.step
  with pytest.raises(ValueError):
    metrics.install_physics_monitor(env, record_joint_margin=True)
  assert env.sim.step is original_step
  assert not hasattr(env, "_caster_physics_monitor")
  assert calls == []


@pytest.mark.parametrize(
  "invalid",
  ["position_nan", "limit_inf", "zero_width", "reversed_limits", "velocity_inf"],
)
def test_invalid_trial_stays_null_after_later_finite_samples(invalid):
  positions = torch.zeros(2, 2, 12)
  if invalid == "position_nan":
    positions[0, 0, 3] = float("nan")
  env, calls = fake_env(positions)
  data = env.scene["robot"].data
  metrics.install_physics_monitor(env, record_joint_margin=True)
  if invalid == "limit_inf":
    data.joint_pos_limits[0, 3, 1] = float("inf")
  elif invalid == "zero_width":
    data.joint_pos_limits[0, 3] = torch.tensor([0.0, 0.0])
  elif invalid == "reversed_limits":
    data.joint_pos_limits[0, 3] = torch.tensor([1.0, -1.0])
  elif invalid == "velocity_inf":
    env.sim.data.qvel[0, 0] = float("inf")
  env.sim.step()
  data.joint_pos_limits[:] = torch.tensor([-1.0, 1.0])
  env.sim.data.qvel.zero_()
  env.sim.step()

  report = metrics.joint_margin_report(env)
  assert calls == [0, 1]
  assert report["samples_per_trial"] == [2, 2]
  assert report["finite_per_trial"] == [False, True]
  assert report["minimum_margin_rad"] == [None, 1.0]
  assert report["per_joint_minimum_margin_rad"] == [[None] * 12, [1.0] * 12]
  json.dumps(report, allow_nan=False)


def test_zero_sample_report_is_null_and_not_finite():
  env, calls = fake_env(torch.zeros(1, 2, 12))
  metrics.install_physics_monitor(env, record_joint_margin=True)
  report = metrics.joint_margin_report(env)
  assert calls == []
  assert report["samples_per_trial"] == [0, 0]
  assert report["minimum_margin_rad"] == [None, None]
  assert report["per_joint_minimum_margin_rad"] == [[None] * 12, [None] * 12]
  assert report["finite_per_trial"] == [False, False]
  json.dumps(report, allow_nan=False)


def test_cli_margin_recording_is_opt_in_and_requires_520hz():
  from skateboard.caster_mount.controller_sequence import parse_args

  arguments = [
    "--mount-policy",
    "unused_mount.json",
    "--walk-policy",
    "unused_walk.json",
    "--output",
    "unused_output",
  ]
  assert parse_args(arguments).record_joint_margin is False
  assert parse_args([*arguments, "--record-joint-margin"]).record_joint_margin is True
  with pytest.raises(SystemExit):
    parse_args([*arguments, "--record-joint-margin", "--control-hz", "50"])
