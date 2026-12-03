"""Strict training evidence and real action-coordinate code; no dynamics runs."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from skateboard.caster_mount import robust_env as robust
from skateboard.caster_mount.metrics import mount_ready
from skateboard.caster_mount.prepared_entry import JOINT_NAMES

from mjlab.envs.mdp.actions.actions import JointPositionAction
from mjlab.tasks.tracking.config.pupper.skate_mount_env_cfg import (
  pupper_skate_mount_tracking_env_cfg,
)


def ready_metrics(n=2):
  """Boundary-test tensors, never represented as simulated observations."""
  return {
    "deck_contacts": torch.ones(n, 2, dtype=torch.bool),
    "ground_contacts": torch.ones(n, 2, dtype=torch.bool),
    "yaw_error": torch.zeros(n),
    "offset_error": torch.zeros(n, 2),
    "joint_rms": torch.zeros(n),
    "body_tilt": torch.zeros(n, 2),
    "robot_speed": torch.zeros(n),
    "board_speed": torch.zeros(n),
    "robot_angular_speed": torch.zeros(n),
    "board_angular_speed": torch.zeros(n),
    "body_collision": torch.zeros(n, dtype=torch.bool),
  }


def physics_inputs(n=2):
  return {
    "q": torch.zeros(n, 12),
    "dq": torch.zeros(n, 12),
    "limits": torch.tensor([-1.0, 1.0]).expand(n, 12, 2),
    "force": torch.zeros(n, 12),
    "qpos": torch.zeros(n, 32),
    "qvel": torch.zeros(n, 30),
  }


def test_training_readiness_matches_independent_qualification_boundaries():
  m = ready_metrics(15)
  m["deck_contacts"][1, 0] = False
  m["ground_contacts"][2, 1] = False
  m["yaw_error"][3] = 0.08001
  m["offset_error"][4, 0] = 0.04001
  m["offset_error"][5, 1] = 0.02501
  m["joint_rms"][6] = 0.30001
  m["body_tilt"][7, 1] = 0.15001
  m["robot_speed"][8] = 0.10001
  m["board_speed"][9] = 0.08001
  m["robot_angular_speed"][10] = 0.30001
  m["board_angular_speed"][11] = 0.30001
  m["body_collision"][12] = True
  m["yaw_error"][13] = float("nan")
  m["offset_error"][14, 0] = -0.0399
  expected = mount_ready({key: value.numpy() for key, value in m.items()})
  np.testing.assert_array_equal(robust.strict_readiness(m).numpy(), expected)
  assert np.flatnonzero(expected).tolist() == [0, 14]


@pytest.mark.parametrize("start_tick,expected_controls", [(0, 936), (156, 780)])
def test_suffix_finishes_at_absolute18_seconds_and_holds_exactly3(
  start_tick, expected_controls
):
  evidence = robust.EpisodeEvidence(2, "cpu")
  m, p = ready_metrics(), physics_inputs()
  for tick in range(start_tick, robust.END_TICK):
    # Counting fixture: one direct evidence update per action is sufficient to
    # exercise the clock; this does not execute or claim physics simulation.
    evidence.physics(**p)
    # Qualification allows the first half of the final hold to be unready.
    m["deck_contacts"][0, 0] = tick >= robust.END_TICK - robust.READY_TICKS
    evidence.control(torch.full((2,), tick), m, torch.zeros(2, 2), torch.zeros(2, 4))
    if tick < robust.END_TICK - 1:
      assert not evidence.finished.any()
  assert evidence.controls.tolist() == [expected_controls, expected_controls]
  assert evidence.hold_ticks.tolist() == [156, 156]
  assert evidence.ready_ticks.tolist() == [78, 156]
  assert evidence.success.all() and not evidence.failed.any()


def test_terminal_readiness_is_continuous_not_accumulated():
  evidence = robust.EpisodeEvidence(2, "cpu")
  m, p = ready_metrics(), physics_inputs()
  for tick in range(robust.HOLD_START_TICK, robust.END_TICK):
    evidence.physics(**p)
    m["deck_contacts"][0, 0] = tick != robust.END_TICK - 77
    evidence.control(torch.full((2,), tick), m, torch.zeros(2, 2), torch.zeros(2, 4))
  assert evidence.ready_ticks[0] == 76
  assert evidence.failed.tolist() == [True, False]
  assert evidence.success.tolist() == [False, True]


def test_late_start_cannot_claim_three_seconds_of_hold():
  evidence = robust.EpisodeEvidence(2, "cpu")
  p = physics_inputs()
  for tick in range(robust.END_TICK - 78, robust.END_TICK):
    evidence.physics(**p)
    evidence.control(
      torch.full((2,), tick), ready_metrics(), torch.zeros(2, 2), torch.zeros(2, 4)
    )
  assert evidence.ready_ticks.tolist() == [78, 78]
  assert evidence.hold_ticks.tolist() == [78, 78]
  assert evidence.failed.all() and not evidence.success.any()


def test_substep_joint_crossing_remains_failure_after_joint_returns_inside():
  evidence = robust.EpisodeEvidence(2, "cpu")
  p = physics_inputs()
  p["q"][0, 3] = 1.0002
  evidence.physics(**p)
  p["q"][0, 3] = 0
  evidence.physics(**p)
  evidence.control(
    torch.tensor([156, 156]), ready_metrics(), torch.zeros(2, 2), torch.zeros(2, 4)
  )
  assert evidence.joint_limit.tolist() == [True, False]
  assert evidence.failed.tolist() == [True, False]


def test_finite_joint_tolerance_and_subset_reset_do_not_poison_other_rows():
  evidence = robust.EpisodeEvidence(2, "cpu")
  p = physics_inputs()
  p["q"][0, 0] = 1.00005
  p["qvel"][1, 0] = float("inf")
  evidence.physics(**p)
  evidence.control(
    torch.tensor([156, 156]), ready_metrics(), torch.zeros(2, 2), torch.zeros(2, 4)
  )
  assert evidence.failed.tolist() == [False, True]
  evidence.reset(torch.tensor([0]))
  assert evidence.physics_samples.tolist() == [0, 1]
  assert evidence.nonfinite.tolist() == [False, True]
  evidence.reset(torch.tensor([1]))
  assert not evidence.failed.any() and not evidence.nonfinite.any()


def test_shell_and_tilt_are_sticky_control_failures():
  evidence = robust.EpisodeEvidence(2, "cpu")
  m = ready_metrics()
  m["body_collision"][0] = True
  evidence.physics(**physics_inputs())
  evidence.control(
    torch.tensor([156, 156]),
    m,
    torch.tensor([[0.0, 0.0], [0.0, 0.6001]]),
    torch.zeros(2, 4),
  )
  evidence.control(
    torch.tensor([157, 157]), ready_metrics(), torch.zeros(2, 2), torch.zeros(2, 4)
  )
  assert evidence.shell.tolist() == [True, False]
  assert evidence.tilt.tolist() == [False, True]
  assert evidence.failed.all()


def test_torque_fraction_is_per_episode_and_only_fatal_at_completion():
  evidence = robust.EpisodeEvidence(2, "cpu")
  p = physics_inputs()
  p["force"][0, 0] = 3.0
  evidence.physics(**p)
  evidence.control(
    torch.tensor([0, 0]), ready_metrics(), torch.zeros(2, 2), torch.zeros(2, 4)
  )
  assert not evidence.failed.any()  # transient100% fraction is recoverable
  evidence.physics_samples[:] = 200
  evidence.saturated_samples[:] = torch.tensor([10, 11])
  evidence.hold_ticks[:] = 155
  evidence.ready_ticks[:] = 77
  evidence.control(
    torch.tensor([935, 935]), ready_metrics(), torch.zeros(2, 2), torch.zeros(2, 4)
  )
  assert evidence.success.tolist() == [True, False]
  evidence.reset(torch.tensor([1]))
  assert evidence.physics_samples.tolist() == [200, 0]
  assert evidence.saturated_samples.tolist() == [10, 0]


def test_actual_action_path_clips_encoder_command_and_subtracts_bias_once():
  cfg = pupper_skate_mount_tracking_env_cfg()
  limits = robust.configure_stock_target_clip(cfg)
  default = torch.tensor(
    [[0.26, 0.0, -0.52, -0.26, 0.0, 0.52, 0.26, 0.0, -0.52, -0.26, 0.0, 0.52]]
  )
  bias = torch.arange(12).reshape(1, 12).float() * 0.001
  writes = []
  entity = SimpleNamespace(
    data=SimpleNamespace(default_joint_pos=default, encoder_bias=bias),
    find_joints_by_actuator_names=lambda _: (list(range(12)), list(JOINT_NAMES)),
    set_joint_position_target=lambda target, joint_ids: writes.append(
      (target.clone(), joint_ids.clone())
    ),
  )
  env = SimpleNamespace(scene={"robot": entity}, num_envs=1, device="cpu")
  action = JointPositionAction(cfg.actions["joint_pos"], env)
  raw = torch.tensor([[100.0, -100.0] * 6])
  action.process_actions(raw)
  action.apply_actions()
  lo = torch.tensor([[limits[name][0] for name in JOINT_NAMES]])
  hi = torch.tensor([[limits[name][1] for name in JOINT_NAMES]])
  encoder = (default + 0.75 * raw).clamp(lo, hi)
  torch.testing.assert_close(action.raw_action, raw)
  torch.testing.assert_close(action._processed_actions, encoder)
  torch.testing.assert_close(writes[0][0], encoder - bias)


def test_target_clip_rejects_different_action_scale():
  cfg = pupper_skate_mount_tracking_env_cfg()
  cfg.actions["joint_pos"].scale = 0.5
  with pytest.raises(ValueError, match="action scale"):
    robust.configure_stock_target_clip(cfg)


def bookkeeping_env():
  """Only command/counter state: this fixture never models physical rollout."""
  metadata = {
    "entries": [
      {"source_name": source, "profile": profile, "start_elapsed_s": elapsed}
      for source, profile in (
        ("cpu_nominal", "nominal"),
        ("cpu_prepared", "prepared"),
        ("gpu_nominal", "nominal"),
        ("gpu_prepared", "prepared"),
      )
      for elapsed in (0.0, 3.0)
    ]
  }
  command = SimpleNamespace(
    bank_metadata=metadata, selected_entry_ids=torch.zeros(4, dtype=torch.long)
  )
  env = SimpleNamespace(
    num_envs=4,
    device="cpu",
    command_manager=SimpleNamespace(get_term=lambda _: command),
    _caster_robust_monitor=robust.EpisodeEvidence(4, "cpu"),
  )
  command._env = env
  command.selected_entry_ids = robust.select_robust_entries(command, torch.arange(4))
  return env, command


def test_curriculum_bridge_ignores_reset_readiness_and_partial_episodes():
  env, command = bookkeeping_env()
  m = env._caster_robust_monitor
  assert robust.consume_completed_episodes(env, slice(None)) == {
    "prepared_start_s": 3.0
  }
  assert robust.get_curriculum_state(env)["curriculum"]["completed_windows"] == 0
  # One completed source does not promote; incomplete physical episodes are
  # counted as interruptions, never successful starts from a stored bank.
  m.controls[:] = 10
  m.finished[0] = m.success[0] = True
  robust.consume_completed_episodes(env, torch.tensor([0, 1]))
  assert m.accounted.tolist() == [True, False, False, False]
  assert env._caster_robust_interrupted == 1
  assert env._caster_reverse_curriculum.prepared_start_elapsed_s == 3.0
  # Curriculum runs before command reset: preserve original entry identity.
  assert command.selected_entry_ids.tolist() == [0, 3, 4, 7]
  m.reset(torch.tensor([0, 1]))
  state = robust.get_curriculum_state(env)
  assert state["partial_episodes_at_checkpoint"] == 2
  restored, _ = bookkeeping_env()
  robust.set_curriculum_state(restored, state)
  assert restored._caster_robust_interrupted == 3
  assert restored._caster_reverse_curriculum.state_dict() == state["curriculum"]


def test_curriculum_bridge_counts_terminal_outcomes_once_before_row_reset():
  env, command = bookkeeping_env()
  m = env._caster_robust_monitor
  m.controls[:] = 936
  m.finished[:] = m.success[:] = True
  assert robust.consume_completed_episodes(env, slice(None)) == {
    "prepared_start_s": 0.0
  }
  before = robust.get_curriculum_state(env)
  robust.consume_completed_episodes(env, slice(None))
  assert robust.get_curriculum_state(env) == before
  m.reset(torch.arange(4))
  command.selected_entry_ids = robust.select_robust_entries(command, torch.arange(4))
  assert command.selected_entry_ids.tolist() == [0, 2, 4, 6]
