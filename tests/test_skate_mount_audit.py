"""First-episode accounting and false-readiness checks for the mount audit."""

import copy
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

PATH = Path(__file__).parent.parent / "skateboard" / "tools" / "mount_audit.py"
SPEC = importlib.util.spec_from_file_location("mount_audit", PATH)
assert SPEC is not None and SPEC.loader is not None
ma = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = ma
SPEC.loader.exec_module(ma)


def sample(stats, **changes):
  n = stats.num_envs
  data = {
    "stable": np.ones(n, dtype=bool),
    "proxy": np.ones(n, dtype=bool),
    "deck_contacts": np.ones((n, 2), dtype=bool),
    "ground_contacts": np.ones((n, 2), dtype=bool),
    "done": np.zeros(n, dtype=bool),
    "failure": np.zeros(n, dtype=bool),
    "joint_limit": np.zeros(n, dtype=bool),
    "joint_speed": np.full(n, 0.2),
    "torque_use": np.full(n, 0.3),
    "board_travel": np.zeros(n),
  }
  data.update(changes)
  stats.update(**data)


def test_goal_needs_continuous_half_second_and_records_actual_time():
  stats = ma.FirstEpisodeAudit(1, 0.1)
  for _ in range(4):
    sample(stats)
  assert stats.summary()["completed_trials"] == 0
  sample(stats, stable=np.array([False]))
  for _ in range(4):
    sample(stats)
  assert stats.summary()["completed_trials"] == 0
  sample(stats)
  assert stats.summary()["completion_time_s"] == pytest.approx([1.0])


def test_task_goal_dwell_is_not_replaced_by_shorter_default():
  stats = ma.FirstEpisodeAudit(1, 0.1, goal_dwell_s=1.5)
  for _ in range(14):
    sample(stats)
  assert stats.summary()["completed_trials"] == 0
  sample(stats)
  assert stats.summary()["completion_time_s"] == pytest.approx([1.5])
  assert stats.summary()["goal_dwell_s"] == 1.5


def test_reset_cannot_turn_failed_first_episode_into_a_success():
  stats = ma.FirstEpisodeAudit(2, 0.1)
  sample(
    stats,
    stable=np.array([False, False]),
    done=np.array([True, False]),
    failure=np.array([True, False]),
    terminations={"fell_over": np.array([True, False])},
  )
  # Env 0 is now a pristine post-reset spawn. It must never enter the audit.
  for _ in range(10):
    sample(stats)
  sample(stats, done=np.ones(2, dtype=bool))
  report = stats.summary()
  assert report["completed_trials"] == report["retained_successes"] == 1
  assert report["completion_rate"] == report["retained_success_rate"] == 0.5
  assert report["failed_trials"] == 1
  assert report["retained_success_per_trial"] == [False, True]
  assert report["strict_physical_accepted_per_trial"] == [False, True]
  assert report["completion_time_s"][0] is None
  assert report["observed_seconds"][0] == pytest.approx(0.1)
  assert report["terminations"] == {"fell_over": 1}
  assert report["verdict"] == "FAIL"


def test_simultaneous_failure_cannot_complete_goal():
  stats = ma.FirstEpisodeAudit(1, 0.1)
  for _ in range(4):
    sample(stats)
  sample(stats, done=np.array([True]), failure=np.array([True]))
  assert stats.summary()["completed_trials"] == 0
  assert stats.summary()["failed_trials"] == 1


def test_completed_mount_that_later_falls_is_not_retained_success():
  stats = ma.FirstEpisodeAudit(1, 0.1)
  for _ in range(5):
    sample(stats)
  sample(
    stats,
    stable=np.array([False]),
    done=np.array([True]),
    failure=np.array([True]),
    deck_contacts=np.array([[True, False]]),
  )
  report = stats.summary()
  assert report["completed_trials"] == 1
  assert report["completion_time_s"] == pytest.approx([0.5])
  assert report["retained_successes"] == 0
  assert report["remaining_on_deck"] == 0
  assert report["contact_loss_after_goal_trials"] == 1


def test_readiness_does_not_prove_contact_and_false_trigger_stays_latched():
  stats = ma.FirstEpisodeAudit(2, 0.1)
  for _ in range(10):
    sample(
      stats,
      stable=np.array([False, True]),
      deck_contacts=np.array([[False, False], [True, True]]),
    )
  assert stats.summary()["proxy_ready_trials"] == 2
  assert stats.summary()["false_ready_trials"] == 1
  # Both eventually really mount; the original unsafe trigger remains visible.
  for _ in range(10):
    sample(stats)
  sample(stats, done=np.ones(2, dtype=bool))
  report = stats.summary()
  assert report["retained_successes"] == 2
  assert report["false_ready_trials"] == 1
  assert report["false_ready_rate_all_trials"] == 0.5
  assert report["false_ready_samples"] == 1
  assert report["false_ready_fraction_when_ready"] == pytest.approx(1 / 24)
  assert report["first_proxy_ready_time_s"] == pytest.approx([1.0, 1.0])
  assert report["first_proxy_ready_stable"] == [False, True]
  assert report["first_proxy_ready_deck_contacts"] == [[False, False], [True, True]]
  assert report["first_proxy_ready_false_trials"] == 1
  assert report["verdict"] == "FAIL"
  assert report["physical_verdict"] == "PASS"
  assert report["guard_verdict"] == "FAIL"
  assert stats.summary("physical")["verdict"] == "PASS"


def test_contact_loss_then_recovery_does_not_count_as_retaining_mount():
  stats = ma.FirstEpisodeAudit(1, 0.1)
  for _ in range(5):
    sample(stats)
  sample(stats, stable=np.array([False]), deck_contacts=np.array([[False, True]]))
  for _ in range(5):
    sample(stats)
  sample(stats, done=np.array([True]))
  report = stats.summary()
  assert report["completed_trials"] == 1
  assert report["stable_at_end"] == 1
  assert report["stability_loss_after_goal_trials"] == 1
  assert report["retained_successes"] == 0
  assert report["verdict"] == "FAIL"


def test_proxy_dwell_restarts_when_one_condition_breaks():
  stats = ma.FirstEpisodeAudit(1, 0.1)
  for _ in range(9):
    sample(stats)
  sample(stats, proxy=np.array([False]))
  for _ in range(9):
    sample(stats)
  assert stats.summary()["proxy_ready_trials"] == 0
  sample(stats)
  assert stats.summary()["proxy_ready_trials"] == 1


def test_no_ready_samples_has_no_conditional_false_positive_rate():
  stats = ma.FirstEpisodeAudit(1, 0.1)
  sample(stats, stable=np.array([False]), proxy=np.array([False]))
  report = stats.summary()
  assert report["false_ready_fraction_when_ready"] is None
  assert report["completion_time_mean_s"] is None
  assert report["unfinished_trials"] == 1
  assert report["verdict"] == "FAIL"
  json.dumps(report, allow_nan=False)


def test_time_limit_without_goal_is_not_success():
  stats = ma.FirstEpisodeAudit(1, 0.1)
  for _ in range(5):
    sample(stats, stable=np.array([False]), proxy=np.array([False]))
  sample(
    stats,
    stable=np.array([False]),
    proxy=np.array([False]),
    done=np.array([True]),
    terminations={"time_out": np.array([True])},
  )
  report = stats.summary()
  assert report["finished_without_goal"] == 1
  assert report["failed_trials"] == 0  # Distinct from a physical failure.
  assert report["retained_successes"] == 0
  assert report["terminations"] == {"time_out": 1}


def test_joint_limit_and_torque_failures_are_not_hidden_by_a_stable_pose():
  stats = ma.FirstEpisodeAudit(2, 0.1)
  for _ in range(9):
    sample(stats)
  sample(
    stats,
    done=np.ones(2, dtype=bool),
    joint_limit=np.array([True, False]),
    torque_use=np.array([0.3, 0.96]),
    joint_speed=np.array([2.0, 3.0]),
  )
  report = stats.summary()
  assert report["retained_successes"] == 2
  assert report["joint_limit_trials"] == 1
  assert report["torque_saturated_fraction_per_trial"] == pytest.approx([0, 0.1])
  assert report["peak_joint_speed_rad_s"] == pytest.approx([2.0, 3.0])
  assert report["verdict"] == "FAIL"


def test_nonfinite_measurement_fails_and_json_never_contains_nan():
  stats = ma.FirstEpisodeAudit(1, 0.1)
  sample(stats, joint_speed=np.array([np.nan]), board_travel=np.array([np.nan]))
  report = stats.summary()
  assert report["failed_trials"] == 1
  assert report["terminations"] == {"audit_nonfinite": 1}
  assert report["board_displacement_m"] == [None]
  json.dumps(report, allow_nan=False)


def test_strict_physical_accounting_exposes_overlapping_and_separate_violations():
  stats = ma.FirstEpisodeAudit(6, 0.1)
  retained = np.array([True, True, True, True, False, False])
  joint_limit = np.array([False, True, False, True, True, False])
  for step in range(20):
    sample(
      stats,
      stable=retained,
      joint_limit=joint_limit if step == 19 else np.zeros(6, dtype=bool),
      torque_use=(
        np.array([0.3, 0.3, 0.95, 0.95, 0.3, 0.95]) if step < 2 else np.full(6, 0.3)
      ),
      done=np.full(6, step == 19),
    )
  report = stats.summary("physical")
  assert report["retained_successes"] == 4
  assert report["retained_success_rate"] == pytest.approx(4 / 6)
  assert report["retained_success_per_trial"] == retained.tolist()
  assert report["joint_limit_trials"] == 3
  assert report["joint_limit_ever_per_trial"] == joint_limit.tolist()
  assert report["torque_saturated_fraction_per_trial"] == pytest.approx(
    [0, 0, 0.1, 0.1, 0, 0.1]
  )
  assert report["strict_physical_accepted_per_trial"] == [
    True,
    False,
    False,
    False,
    False,
    False,
  ]
  assert report["strict_physical_accepted_trials"] == 1
  assert report["strict_physical_acceptance_rate"] == pytest.approx(1 / 6)
  assert report["physical_verdict"] == report["verdict"] == "FAIL"
  json.dumps(report, allow_nan=False)


@pytest.mark.parametrize(
  ("joint_limit", "accepted"),
  [([True, False], [False, False]), ([False, True], [True, False])],
)
def test_same_retention_and_limit_totals_can_have_different_strict_counts(
  joint_limit, accepted
):
  stats = ma.FirstEpisodeAudit(2, 0.1)
  for step in range(10):
    sample(
      stats,
      stable=np.array([True, False]),
      joint_limit=np.array(joint_limit),
      done=np.full(2, step == 9),
    )
  report = stats.summary()
  assert report["retained_successes"] == report["joint_limit_trials"] == 1
  assert report["strict_physical_accepted_per_trial"] == accepted
  assert report["strict_physical_accepted_trials"] == sum(accepted)
  assert report["strict_physical_acceptance_rate"] == sum(accepted) / 2


def test_strict_physical_acceptance_includes_exact_five_percent_saturation():
  stats = ma.FirstEpisodeAudit(3, 0.1)
  for step in range(20):
    sample(
      stats,
      torque_use=np.array(
        [0.95 - 1e-6, 0.95 if step == 0 else 0.3, 0.95 if step < 2 else 0.3]
      ),
      done=np.full(3, step == 19),
    )
  report = stats.summary()
  assert report["retained_success_per_trial"] == [True, True, True]
  assert report["torque_saturated_fraction_per_trial"] == pytest.approx([0, 0.05, 0.1])
  assert report["strict_physical_accepted_per_trial"] == [True, True, False]
  assert report["strict_physical_accepted_trials"] == 2
  assert report["strict_physical_acceptance_rate"] == pytest.approx(2 / 3)
  assert report["physical_verdict"] == "FAIL"


def test_strict_physical_acceptance_requires_dwell_finished_trial_and_retention():
  stats = ma.FirstEpisodeAudit(4, 0.1)
  for step in range(10):
    sample(
      stats,
      stable=np.array([True, step >= 6, step != 5, True]),
      done=np.array([False, step == 9, step == 9, step == 9]),
    )
  report = stats.summary()
  assert report["completed_trials"] == 3
  assert report["unfinished_trials"] == 1
  assert report["finished_without_goal"] == 1
  assert report["stability_loss_after_goal_trials"] == 1
  assert report["joint_limit_ever_per_trial"] == [False, False, False, False]
  assert report["torque_saturated_fraction_per_trial"] == [0, 0, 0, 0]
  assert report["retained_success_per_trial"] == [False, False, False, True]
  assert report["strict_physical_accepted_per_trial"] == [False, False, False, True]
  assert report["strict_physical_accepted_trials"] == 1
  assert report["strict_physical_acceptance_rate"] == 0.25


def test_strict_physical_flags_ignore_later_episodes_in_both_directions():
  stats = ma.FirstEpisodeAudit(3, 0.1)
  for step in range(5):
    sample(
      stats,
      done=np.array([step == 4, step == 4, False]),
      joint_limit=np.array([False, step == 4, False]),
      torque_use=np.array([0.3, 0.95 if step == 4 else 0.3, 0.3]),
    )
  # A later unsafe episode cannot spoil trial 0; a clean one cannot repair trial 1.
  for step in range(5):
    sample(
      stats,
      stable=np.array([False, True, True]),
      failure=np.array([True, False, False]),
      joint_limit=np.array([True, False, False]),
      torque_use=np.array([1.0, 0.3, 0.3]),
      done=np.full(3, step == 4),
    )
  report = stats.summary()
  assert report["retained_success_per_trial"] == [True, True, True]
  assert report["joint_limit_ever_per_trial"] == [False, True, False]
  assert report["torque_saturated_fraction_per_trial"] == pytest.approx([0, 0.2, 0])
  assert report["strict_physical_accepted_per_trial"] == [True, False, True]
  assert report["strict_physical_accepted_trials"] == 2
  assert report["strict_physical_acceptance_rate"] == pytest.approx(2 / 3)
  assert report["observed_seconds"] == pytest.approx([0.5, 0.5, 1.0])
  assert report["failed_trials"] == 0


def test_stable_first_episode_can_pass_after_observation_ends():
  stats = ma.FirstEpisodeAudit(2, 0.1)
  for _ in range(9):
    sample(stats)
  sample(stats, done=np.ones(2, dtype=bool))
  assert stats.summary()["verdict"] == "PASS"
  assert stats.summary()["completion_time_s"] == pytest.approx([0.5, 0.5])


def test_guard_that_never_fires_cannot_qualify_despite_physical_success():
  stats = ma.FirstEpisodeAudit(2, 0.1)
  for _ in range(10):
    sample(stats, proxy=np.zeros(2, dtype=bool))
  sample(stats, proxy=np.zeros(2, dtype=bool), done=np.ones(2, dtype=bool))
  report = stats.summary()
  assert report["physical_verdict"] == "PASS"
  assert report["guard_verdict"] == report["combined_verdict"] == "FAIL"
  assert report["verdict"] == "FAIL"
  assert report["guard_coverage_eligible_trials"] == 2
  assert report["guard_covered_trials"] == 0
  assert report["guard_coverage_rate"] == 0.0
  assert report["strict_physical_accepted_per_trial"] == [True, True]
  assert report["strict_physical_accepted_trials"] == 2
  assert report["strict_physical_acceptance_rate"] == 1.0
  assert stats.summary("physical")["verdict"] == "PASS"


def test_guard_coverage_uses_retained_trial_denominator_and_needs_every_trial():
  stats = ma.FirstEpisodeAudit(3, 0.1)
  sample(
    stats,
    stable=np.array([False, True, True]),
    proxy=np.array([False, True, False]),
    done=np.array([True, False, False]),
    failure=np.array([True, False, False]),
  )
  for _ in range(10):
    sample(stats, proxy=np.array([False, True, False]))
  sample(
    stats,
    proxy=np.array([False, True, False]),
    done=np.ones(3, dtype=bool),
  )
  report = stats.summary()
  assert report["guard_coverage_eligible_trials"] == 2
  assert report["guard_covered_trials"] == 1
  assert report["guard_coverage_rate"] == 0.5
  assert report["guard_verdict"] == "FAIL"
  assert report["false_ready_trials"] == 0


def test_readiness_without_any_retained_mount_does_not_qualify_guard():
  stats = ma.FirstEpisodeAudit(1, 0.1)
  for _ in range(10):
    sample(stats)
  sample(
    stats, done=np.array([True]), failure=np.array([True]), proxy=np.array([False])
  )
  report = stats.summary()
  assert report["proxy_ready_trials"] == 1
  assert report["guard_coverage_eligible_trials"] == 0
  assert report["guard_coverage_rate"] is None
  assert report["guard_verdict"] == "FAIL"


def test_physical_criterion_does_not_relax_retention_or_actuator_requirements():
  stats = ma.FirstEpisodeAudit(1, 0.1)
  for _ in range(10):
    sample(stats, proxy=np.array([False]))
  sample(
    stats,
    done=np.array([True]),
    joint_limit=np.array([True]),
    proxy=np.array([False]),
  )
  assert stats.summary("physical")["physical_verdict"] == "FAIL"
  assert stats.summary("physical")["verdict"] == "FAIL"


@pytest.mark.parametrize("field", range(4))
def test_readiness_proxy_enforces_each_limit_and_rejects_nan(field):
  limits = np.asarray(list(ma.GUARD_LIMITS.values()))
  inputs = [np.array([limit]) for limit in limits]
  assert ma.readiness_proxy(*inputs).tolist() == [True]
  inputs[field] = np.array([limits[field] + 1e-6])
  assert ma.readiness_proxy(*inputs).tolist() == [False]
  inputs[field] = np.array([np.nan])
  assert ma.readiness_proxy(*inputs).tolist() == [False]


def test_audit_configuration_keeps_failure_terms_and_disables_auto_reset():
  failure_term = object()
  cfg = SimpleNamespace(
    auto_reset=True,
    episode_length_s=20,
    terminations={
      "mount_success": SimpleNamespace(params={"dwell_s": 1.5}),
      "fell_over": failure_term,
    },
    rewards={"mount_completion": object(), "mount_failure": failure_term},
  )
  assert ma.configure_audit(cfg) == 1.5
  assert not cfg.auto_reset
  assert cfg.episode_length_s == 15
  assert cfg.terminations == {"fell_over": failure_term}
  assert cfg.rewards == {"mount_failure": failure_term}


def test_cli_rejects_missing_file_without_starting_a_simulator(tmp_path):
  with pytest.raises(SystemExit) as error:
    ma.main(
      ["--policy", str(tmp_path / "absent.pt"), "--output", str(tmp_path / "o.json")]
    )
  assert error.value.code == 2


def test_partial_reset_preserves_surviving_trials_observation_history():
  import torch

  import mjlab.tasks  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.registry import load_env_cfg

  cfg = load_env_cfg(ma.TASKS["settle"], play=True)
  cfg.scene.num_envs = 2
  cfg.seed = 123
  ma.configure_audit(cfg)
  env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  try:
    env.reset()
    # Give the histories different frames, so an extra duplicate is detectable.
    env.step(torch.full((2, 12), 0.1))
    history = env.observation_manager._group_obs_term_history_buffer["actor"]["policy"]
    before = history.buffer[1].clone()
    pushes = history._num_pushes[1].clone()
    # Simulate env 0 ending while env 1 remains a first-episode trial.
    env._manual_reset_pending[0] = True
    ma.reset_finished_envs(env, torch.tensor([0]))
    assert not env._manual_reset_pending[0]
    torch.testing.assert_close(history.buffer[1], before, rtol=0, atol=0)
    assert history._num_pushes[1] == pushes
    env.step(torch.zeros((2, 12)))
    assert history._num_pushes[1] == pushes + 1
  finally:
    env.close()


def test_frame_callback_receives_initial_state_and_cannot_create_success(monkeypatch):
  import torch

  from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import JOINT_NAMES

  closed = []
  raw = SimpleNamespace(
    scene={
      "robot": SimpleNamespace(joint_names=JOINT_NAMES),
      "board": SimpleNamespace(
        data=SimpleNamespace(root_link_pos_w=torch.zeros((1, 3)))
      ),
    },
    step_dt=0.02,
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
  )
  env = SimpleNamespace(get_observations=lambda: {}, close=lambda: closed.append(True))
  monkeypatch.setattr(ma, "_load_policy", lambda *args: (raw, env, None, 1.5))
  frames = []

  def on_frame(observed_raw, stats, step):
    assert observed_raw is raw
    frames.append((step, stats.elapsed.copy()))
    return False

  result = ma.run_audit("mount", Path("unused.pt"), 1, 0, "cpu", on_frame=on_frame)
  assert len(frames) == 1 and frames[0][0] == 0
  assert frames[0][1].tolist() == [0.0]
  assert result["unfinished_trials"] == 1
  assert result["completed_trials"] == 0
  assert result["physical_verdict"] == "FAIL"
  assert closed == [True]


@pytest.fixture(scope="module")
def exported_mount(tmp_path_factory):
  """Use a real task/runner export, including domain-randomized audit physics."""
  from dataclasses import asdict

  import mjlab.tasks  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.pupper_skate.rl import MountOnPolicyRunner
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

  cfg = load_env_cfg(ma.TASKS["mount"], play=True)
  cfg.scene.num_envs = 2
  cfg.seed = 10
  raw = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  env = RslRlVecEnvWrapper(raw)
  try:
    runner = MountOnPolicyRunner(env, asdict(load_rl_cfg(ma.TASKS["mount"])))
    destination = tmp_path_factory.mktemp("mount_export")
    runner._export_deploy_json(destination)
    yield raw, json.loads((destination / "policy.json").read_text())
  finally:
    env.close()


def test_real_mount_export_contract_matches_audit(exported_mount):
  raw, policy = exported_mount
  ma.validate_mount_export(policy, raw)
  vector_scale = copy.deepcopy(policy)
  vector_scale["action_scale"] = [policy["action_scale"]] * 12
  ma.validate_mount_export(vector_scale, raw)


@pytest.mark.parametrize(
  ("keys", "value"),
  [
    (("action_scale",), 0.075),
    (("action_scale",), "0.75"),
    (("kp",), 55.0),
    (("kd",), 0.025),
    (("default_joint_pos", 0), 0.0),
    (("joint_lower_limits", 0), -0.1),
    (("joint_upper_limits", 0), 0.3),
    (("contract_version",), 1),
    (("use_imu",), False),
    (("control_orientation",), False),
    (("observation_history",), 10),
    (("single_observation_size",), 36),
    (("in_shape",), [None, 720]),
    (("obs_spec", "frame_order"), "oldest_first"),
    (("obs_spec", "components", 0, "name"), "joint_vel_rel"),
    (("command_clip", "vx", 1), 0.1),
    (("command_clip", "vx", 1), False),
    (("heading_hold", "kp"), 1.0),
    (("heading_hold", "kp"), False),
    (("gait_reference", "joint_names", 0), "wrong_joint"),
    (("gait_reference", "reference_index"), 24),
    (("gait_reference", "clamp_lower", 0), -0.1),
    (("gait_reference", "n_samples"), 1),
    (("gait_reference", "frequency"), float("nan")),
    (("gait_reference", "trot_table", 0, 0), 0.0),
    (("gait_reference", "gallop_table", 0, 0), 0.0),
    (("jump_slot",), {}),
  ],
)
def test_deploy_metadata_mismatch_is_rejected_before_inference(
  exported_mount, keys, value
):
  raw, original = exported_mount
  policy = copy.deepcopy(original)
  target = policy
  for key in keys[:-1]:
    target = target[key]
  target[keys[-1]] = value
  with pytest.raises(ValueError, match="audit contract"):
    ma.validate_mount_export(policy, raw)


def test_json_loader_rejects_scale_change_that_network_parity_cannot_detect(
  exported_mount, tmp_path
):
  from mjlab.tasks.pupper.export import json_forward

  _, original = exported_mount
  policy = copy.deepcopy(original)
  policy["action_scale"] *= 0.1
  # The original bug: network-only comparison cannot detect this tenfold
  # difference in the controller's commanded joint-position offsets.
  observations = np.zeros((1, 960))
  np.testing.assert_array_equal(
    json_forward(policy, observations), json_forward(original, observations)
  )
  path = tmp_path / "wrong_scale.json"
  path.write_text(json.dumps(policy))
  with pytest.raises(ValueError, match="action_scale"):
    ma._load_policy(ma.TASKS["mount"], path, 1, 10, "cpu")


def test_nominal_configuration_changes_only_startup_physics_and_placement():
  import mjlab.tasks  # noqa: F401
  from mjlab.tasks.registry import load_env_cfg

  cfg = load_env_cfg(ma.TASKS["mount"], play=True)
  original = copy.deepcopy(cfg)
  ma.configure_entry(cfg)
  assert cfg == original
  startup = {name for name, term in cfg.events.items() if term.mode == "startup"}
  assert startup
  ma.configure_entry(cfg, nominal=True)
  assert set(cfg.events) == set(original.events) - startup
  for name, term in cfg.events.items():
    if name != "reset_mount":
      assert term == original.events[name]
  assert cfg.observations == original.observations
  assert cfg.actions == original.actions
  assert cfg.scene == original.scene
  for name in ("xy_noise", "yaw_noise", "relative_yaw_noise"):
    assert cfg.events["reset_mount"].params[name] == 0.0
  assert cfg.episode_length_s == original.episode_length_s == 15.0
  assert cfg.terminations["mount_success"].params["dwell_s"] == 1.5


@pytest.mark.parametrize("seconds", [-0.01, float("inf"), float("nan")])
def test_invalid_home_hold_is_rejected_before_loading_a_policy(seconds, monkeypatch):
  def forbidden_loader(*args, **kwargs):
    raise AssertionError("invalid duration reached policy loading")

  monkeypatch.setattr(ma, "_load_policy", forbidden_loader)
  with pytest.raises(ValueError, match="finite and nonnegative"):
    ma.run_audit("mount", Path("unused.pt"), 1, 10, "cpu", home_hold_seconds=seconds)
  with pytest.raises(SystemExit) as error:
    ma.main(
      [
        "--policy",
        "unused.json",
        "--output",
        "unused-report.json",
        "--home-hold-seconds",
        str(seconds),
      ]
    )
  assert error.value.code == 2


def test_zero_home_hold_does_not_touch_environment_or_history():
  raw = SimpleNamespace(num_envs=2)
  info, failed = ma.hold_home_before_policy(raw, object(), 0.0)
  assert info["status"] == "not_requested"
  assert info["actual_seconds"] == 0.0
  assert info["completed"]
  assert not failed.any()


@pytest.mark.parametrize("invalid_position", [1.001, float("nan")])
def test_warmup_joint_limit_or_nonfinite_state_cannot_be_erased(invalid_position):
  import torch

  def forbidden(*args, **kwargs):
    raise AssertionError("failed entry reset its history")

  data = SimpleNamespace(
    joint_pos=torch.full((1, 12), invalid_position),
    joint_vel=torch.zeros(1, 12),
    joint_pos_limits=torch.tensor([[[-1.0, 1.0]] * 12]),
    actuator_force=torch.zeros(1, 12),
  )
  raw = SimpleNamespace(
    num_envs=1,
    step_dt=0.02,
    device="cpu",
    cfg=SimpleNamespace(auto_reset=False, episode_length_s=15.0),
    action_manager=SimpleNamespace(total_action_dim=12),
    observation_manager=SimpleNamespace(reset=forbidden),
    scene={"robot": SimpleNamespace(data=data)},
    termination_manager=SimpleNamespace(active_terms=[]),
  )
  env = SimpleNamespace(step=lambda _: ({}, None, torch.zeros(1), {}))
  info, failed = ma.hold_home_before_policy(raw, env, 1.0)
  assert failed.tolist() == [True]
  assert info["status"] == "aborted" and info["actual_seconds"] == 0.02
  assert info["failed_trials"] == 1 and not info["completed"]
  reason = (
    "home_hold_nonfinite"
    if not np.isfinite(invalid_position)
    else "home_hold_joint_limit"
  )
  assert info["terminations"][reason] == 1
  assert raw.cfg.episode_length_s == 15.0


@pytest.fixture
def nominal_entry_env():
  import mjlab.tasks  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg

  cfg = load_env_cfg(ma.TASKS["mount"], play=True)
  cfg.scene.num_envs, cfg.seed = 2, 10
  ma.configure_audit(cfg)
  ma.configure_entry(cfg, nominal=True)
  raw = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  wrapped = RslRlVecEnvWrapper(raw)
  try:
    yield raw, wrapped
  finally:
    wrapped.close()


def test_home_hold_seeds_measured_history_without_resetting_physical_prehistory(
  nominal_entry_env, monkeypatch
):
  import torch

  raw, wrapped = nominal_entry_env
  before_seed = {}
  compute_calls = []
  original_reset = raw.observation_manager.reset
  original_compute = raw.observation_manager.compute

  def physical_state():
    state = {
      "qpos": raw.sim.data.qpos.clone(),
      "qvel": raw.sim.data.qvel.clone(),
      "ctrl": raw.sim.data.ctrl.clone(),
      "actions": raw.action_manager.action.clone(),
      "previous_actions": raw.action_manager.prev_action.clone(),
    }
    for index, actuator in enumerate(raw.scene["robot"].actuators):
      delay = actuator._delay_buffer
      if delay is not None:
        state[f"delay_{index}"] = delay._buffer.buffer.clone()
        state[f"delay_count_{index}"] = delay._step_count.clone()
    return state

  def observation_reset(*args, **kwargs):
    before_seed.update(physical_state())
    return original_reset(*args, **kwargs)

  def compute(update_history=False):
    if before_seed:
      compute_calls.append(update_history)
    return original_compute(update_history=update_history)

  def forbidden_reset(*args, **kwargs):
    raise AssertionError("HOME hold or history seeding reset the physical environment")

  monkeypatch.setattr(raw, "_reset_idx", forbidden_reset)
  monkeypatch.setattr(raw.observation_manager, "reset", observation_reset)
  monkeypatch.setattr(raw.observation_manager, "compute", compute)
  counter = raw.common_step_counter
  info, failed = ma.hold_home_before_policy(raw, wrapped, 1.0)
  assert not failed.any() and info["completed"]
  assert info["actual_seconds"] == 1.0
  assert raw.common_step_counter == counter + 50
  assert not raw.episode_length_buf.any()
  assert raw.cfg.episode_length_s == 15.0
  assert compute_calls == [True]
  assert any(
    name.startswith("delay_count_") and tensor.min() > 0
    for name, tensor in before_seed.items()
  )
  after_seed = physical_state()
  for name, tensor in before_seed.items():
    torch.testing.assert_close(after_seed[name], tensor, rtol=0, atol=0)
  obs = wrapped.get_observations()["actor"]
  assert compute_calls == [True, False]  # Cached; no extra measured frame is pushed.
  frames = obs.reshape(2, 20, 48)
  assert torch.isfinite(frames).all() and frames.any()
  torch.testing.assert_close(
    frames, frames[:, -1:, :].expand_as(frames), rtol=0, atol=0
  )
  np.testing.assert_array_equal(
    frames[:, -1].numpy(), info["history_seed"]["measured_frame"]
  )


def test_home_hold_refuses_zero_activation_history(nominal_entry_env, monkeypatch):
  import torch

  raw, wrapped = nominal_entry_env
  original_compute = raw.observation_manager.compute

  def compute(update_history=False):
    if raw.common_step_counter > 0 and not raw.episode_length_buf.any():
      return {"actor": torch.zeros((2, 960))}
    return original_compute(update_history=update_history)

  monkeypatch.setattr(raw.observation_manager, "compute", compute)
  with pytest.raises(RuntimeError, match="nonzero measured frame"):
    ma.hold_home_before_policy(raw, wrapped, 0.04)


def test_first_warmup_failure_aborts_without_policy_retry_or_clock_reset(
  nominal_entry_env, monkeypatch
):
  import torch

  raw, wrapped = nominal_entry_env
  actual_step = wrapped.step
  steps = []

  def failing_step(action):
    result = actual_step(action)
    steps.append(action.clone())
    raw.reset_terminated[0] = True
    return result[0], result[1], torch.tensor([1, 0]), result[3]

  def forbidden(*args, **kwargs):
    raise AssertionError("failed warmup was reset or given a policy attempt")

  monkeypatch.setattr(wrapped, "step", failing_step)
  monkeypatch.setattr(raw, "_reset_idx", forbidden)
  monkeypatch.setattr(raw.observation_manager, "reset", forbidden)
  monkeypatch.setattr(ma, "_load_policy", lambda *args: (raw, wrapped, forbidden, 1.5))
  callbacks = []
  result = ma.run_audit(
    "mount",
    Path("unused.pt"),
    2,
    10,
    "cpu",
    home_hold_seconds=1.0,
    on_frame=lambda _raw, stats, step: callbacks.append((step, stats.entry_protocol))
    or True,
  )
  assert len(steps) == 1 and not steps[0].any()
  assert raw.episode_length_buf.tolist() == [1, 1]
  assert result["failed_trials"] == 1 and result["unfinished_trials"] == 1
  assert result["completed_trials"] == 0
  assert result["observed_seconds"] == [0.0, 0.0]
  assert result["verdict"] == "FAIL"
  protocol = result["entry_protocol"]
  assert protocol["home_hold"]["status"] == "aborted"
  assert protocol["home_hold"]["unattempted_trials"] == 1
  assert protocol["video_clock_origin"] == "pre_activation_failure"
  assert callbacks == [(0, protocol)]


def test_nominal_entry_cli_is_explicitly_scoped(tmp_path, monkeypatch):
  policy = tmp_path / "policy.json"
  policy.write_text("{}")
  output = tmp_path / "audit.json"
  calls = []

  def audit(*args, **kwargs):
    calls.append(kwargs)
    result = ma.FirstEpisodeAudit(1, 0.02, 1.5).summary()
    result["entry_protocol"] = ma.entry_protocol(
      kwargs["nominal"], kwargs["home_hold_seconds"]
    )
    return result

  monkeypatch.setattr(ma, "run_audit", audit)
  assert (
    ma.main(
      [
        "--policy",
        str(policy),
        "--output",
        str(output),
        "--nominal",
        "--home-hold-seconds",
        "1",
        "--device",
        "cpu",
      ]
    )
    == 1
  )
  assert calls[0]["nominal"] and calls[0]["home_hold_seconds"] == 1.0
  report = json.loads(output.read_text())
  assert report["timeout_s"] == 15.0 and report["goal_dwell_s"] == 1.5
  assert "not randomized qualification" in report["entry_protocol"]["scope"]
