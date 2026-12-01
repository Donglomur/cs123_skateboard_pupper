"""Pure host checks against the pinned original controller's state semantics.

Run pytest --noconftest to avoid physics imports. Set optional LEGACY_WALK_POLICY
to the original deployment JSON for parsing and injected fake-inference checks;
these tests never evaluate the real policy weights.
"""

import os

import numpy as np
import pytest
from skateboard.tools.legacy_walk.actor import LegacyWalkActor
from skateboard.tools.legacy_walk.contract import (
  DT,
  HOME,
  LOWER,
  UPPER,
  LegacyWalkPolicy,
)
from skateboard.tools.legacy_walk.control import (
  LegacyWalkControl,
  PlantSnapshot,
  WalkControlError,
  WalkMeasurement,
  WalkPhase,
  legacy_frame,
)


def measured(tick, *, q=None, sequence=None, origin=0.0):
  return WalkMeasurement(
    tick if sequence is None else sequence,
    origin + tick * DT,
    (0.13 + tick * 0.001, -0.24, 0.37),
    (0.02, -0.03, -0.999),
    tuple(HOME) if q is None else q,
    tuple(np.arange(12) * 0.013),
  )


def started(q=None):
  control = LegacyWalkControl()
  control.activate(0.0, measured(0, q=q))
  return control


def advance(control, tick, output=None, q=None, command=(0, 0, 0)):
  request = control.prepare(tick * DT, measured(tick, q=q), command)
  target = control.complete(output if request.observation is not None else None)
  control.commit_applied()
  return request, target


def through_fade():
  control = started()
  for tick in range(200):
    advance(control, tick, np.zeros(12))
  return control


def test_frame_exact_offsets_unscaled_gyro_no_velocity_or_heading_correction():
  q = np.asarray(HOME) + np.arange(12) * 0.01
  sample = measured(0, q=q)
  previous = np.linspace(-0.8, 0.9, 12)
  command = (0.12, -0.23, 0.34)
  frame = legacy_frame(sample, command, previous)
  assert frame.shape == (36,)
  np.testing.assert_array_equal(
    frame[:3], np.asarray(sample.angular_velocity_body, np.float32)
  )
  np.testing.assert_array_equal(
    frame[3:6], np.asarray(sample.projected_gravity_body, np.float32)
  )
  np.testing.assert_array_equal(frame[6:9], np.asarray(command, np.float32))
  np.testing.assert_array_equal(frame[9:12], [0, 0, 1])
  expected_q = (q.astype(np.float32).astype(np.float64) - HOME).astype(np.float32)
  np.testing.assert_array_equal(frame[12:24], expected_q)
  np.testing.assert_array_equal(frame[24:], previous.astype(np.float32))
  changed_velocity = WalkMeasurement(
    0, 0, sample.angular_velocity_body, sample.projected_gravity_body, q, [80.0] * 12
  )
  np.testing.assert_array_equal(
    frame, legacy_frame(changed_velocity, command, previous)
  )


def test_startup_measures_initial_q_and_does_not_infer_or_fill_history():
  initial = np.asarray(HOME) + np.array([0.02, -0.01, 0.03] * 4)
  control = started(initial)
  bootstrap = np.zeros((20, 36), np.float32)
  bootstrap[:, 5] = -1
  for tick in range(100):
    request, target = advance(control, tick)
    assert request.observation is None
    assert request.phase == WalkPhase.INITIALIZING
    assert (request.kp, request.kd) == (7.5, 0.25)
    alpha = tick / 100.0
    np.testing.assert_allclose(
      target.target, initial * (1 - alpha) + np.asarray(HOME) * alpha, atol=1e-15
    )
    np.testing.assert_array_equal(control.history, bootstrap)
  assert control.inferences == 0
  request, target = advance(control, 100, np.ones(12))
  assert request.observation is not None
  history = request.observation.reshape(20, 36)
  assert request.fade == 0
  assert (request.kp, request.kd) == (5.0, 0.25)
  np.testing.assert_array_equal(target.target, HOME)
  np.testing.assert_array_equal(history[1:], bootstrap[1:])
  assert history[0, 11] == 1 and history[1, 11] == 0
  assert control.inferences == 1


def test_full_history_matches_literal_original_rotate_then_feedback_order():
  """Reference follows original C++ rotation after inference, unlike core storage."""
  control = started()
  original = np.zeros(720, np.float32)
  original[5::36] = -1
  for tick in range(225):
    q = np.asarray(HOME) + np.sin(np.arange(12) + tick) * 0.02
    command = (tick * 0.0003, -0.07, 0.13)
    request = control.prepare(tick * DT, measured(tick, q=q), command)
    if tick < 100:
      target = control.complete()
    else:
      original[0:3] = (0.13 + tick * 0.001, -0.24, 0.37)
      original[3:6] = (0.02, -0.03, -0.999)
      original[6:9] = command
      original[9:12] = (0, 0, 1)
      original[12:24] = q.astype(np.float32).astype(np.float64) - HOME
      original = np.clip(original, -100, 100)
      np.testing.assert_array_equal(request.observation, original)
      # std::rotate(rbegin, rbegin+36, rend) shifts newest input to frame one.
      original = np.concatenate((original[-36:], original[:-36]))
      action = np.sin(np.arange(12) * 0.4 + tick * 0.07).astype(np.float32)
      original[24:36] = np.float32(min((tick * DT - 2) / 2, 1)) * action
      target = control.complete(action)
      expected = np.clip(
        original[24:36] + np.asarray(HOME, np.float32),
        np.asarray(LOWER, np.float32),
        np.asarray(UPPER, np.float32),
      )
      np.testing.assert_array_equal(target.target, expected)
    control.commit_applied()
  assert control.inferences == 125


def test_feedback_is_raw_faded_action_even_when_joint_target_is_clipped():
  control = through_fade()
  action = np.zeros(12, np.float32)
  action[4] = 1.0  # FL hip upper limit is .42, with HOME=0.
  _, target = advance(control, 200, action)
  assert target.target[4] == UPPER[4]
  assert control.previous_raw_action[4] == 1.0
  request = control.prepare(201 * DT, measured(201), (0, 0, 0))
  assert request.observation is not None
  assert request.observation[24 + 4] == 1.0
  assert request.observation[24 + 4] != (target.target[4] - HOME[4]) / 0.75


def test_exact_fade_midpoint_and_full_scale():
  control = started()
  for tick in range(201):
    request, target = advance(control, tick, np.full(12, 0.1))
    if tick in (100, 150, 200):
      assert request.fade == {100: 0.0, 150: 0.5, 200: 1.0}[tick]
      expected = np.asarray(HOME, np.float32) + np.float32(request.fade) * np.float32(
        0.1
      )
      np.testing.assert_array_equal(target.target, expected)
  assert control.phase == WalkPhase.WALKING


def test_uncommitted_inference_does_not_advance_history_or_feedback():
  control = through_fade()
  before = control.history.copy()
  control.prepare(4.0, measured(200), (0.1, 0, 0))
  control.complete(np.full(12, 0.7))
  np.testing.assert_array_equal(control.history, before)
  np.testing.assert_array_equal(control.previous_raw_action, np.zeros(12))
  assert control.steps == 200
  control.fail("plant rejected target")
  assert control.phase == WalkPhase.FAULT
  np.testing.assert_array_equal(control.history, before)
  with pytest.raises(WalkControlError):
    control.commit_applied()


@pytest.mark.parametrize(
  "case", ["skip", "duplicate", "stale", "pending", "nonfinite_command"]
)
def test_bad_sequence_or_transaction_latches_fault(case):
  control = started()
  advance(control, 0)
  with pytest.raises((ValueError, WalkControlError)):
    if case == "skip":
      control.prepare(0.04, measured(2), (0, 0, 0))
    elif case == "duplicate":
      control.prepare(0.02, measured(1, sequence=0), (0, 0, 0))
    elif case == "stale":
      control.prepare(0.02, measured(0), (0, 0, 0))
    elif case == "pending":
      control.prepare(0.02, measured(1), (0, 0, 0))
      control.prepare(0.04, measured(2), (0, 0, 0))
    else:
      control.prepare(0.02, measured(1), (float("nan"), 0, 0))
  assert control.phase == WalkPhase.FAULT
  assert control.steps == 1


def test_capture_preserves_measured_state_and_revokes_authority_without_a_gate():
  control = through_fade()
  _, last = advance(control, 200, np.full(12, 0.08))
  q = np.asarray(HOME) + 0.013
  sample = measured(201, q=q)
  state = {
    "qpos": np.arange(26, dtype=np.float64),
    "qvel": np.arange(24, dtype=np.float64) * 0.02,
    "motor_delay_queue": np.arange(48, dtype=np.float32).reshape(4, 12),
    "delay_cursor": np.array([3], dtype=np.int32),
  }
  plant = PlantSnapshot(state, "test_full_plant_v1", 4.02)
  captured = control.release_for_mount(4.02, sample, plant)
  np.testing.assert_array_equal(captured.measured_hold_target, q.astype(np.float32))
  np.testing.assert_array_equal(captured.last_issued_walk_target, last.target)
  assert not np.array_equal(captured.measured_hold_target, last.target)
  assert captured.measurement.joint_velocity == tuple(sample.joint_velocity)
  assert captured.entry_gate_evaluated is False
  assert captured.mount_activated is False
  assert captured.walking_control_steps == 201
  assert captured.walking_history.shape == (20, 36)
  assert captured.plant.arrays["motor_delay_queue"].shape == (4, 12)
  state["qpos"][:] = -1
  assert captured.plant.arrays["qpos"][0] == 0
  with pytest.raises(ValueError):
    captured.walking_history.flags.writeable = True
  with pytest.raises(ValueError):
    captured.plant.arrays["qvel"][0] = 0
  assert control.phase == WalkPhase.RELEASED
  with pytest.raises(WalkControlError):
    control.prepare(4.02, sample, (0, 0, 0))


def test_capture_cannot_replace_pending_target_or_omit_full_state():
  control = started()
  control.prepare(0, measured(0), (0, 0, 0))
  plant = PlantSnapshot({"qpos": np.zeros(1), "qvel": np.zeros(1)}, "test", 0.0)
  with pytest.raises(WalkControlError):
    control.release_for_mount(0, measured(0), plant)
  with pytest.raises(ValueError, match="qpos and qvel"):
    PlantSnapshot({"joint_positions_only": np.zeros(12)}, "incomplete", 0.0)


def test_capture_rejects_a_snapshot_from_another_tick():
  control = started()
  advance(control, 0)
  plant = PlantSnapshot({"qpos": np.zeros(1), "qvel": np.zeros(1)}, "test", 0.0)
  with pytest.raises(ValueError, match="captured control tick"):
    control.release_for_mount(0.02, measured(1), plant)


@pytest.fixture(scope="module")
def real_policy():
  path = os.environ.get("LEGACY_WALK_POLICY")
  if not path:
    pytest.skip("set LEGACY_WALK_POLICY to the pinned external legacy JSON")
  assert path is not None
  return LegacyWalkPolicy.load(path)


def test_injected_actor_runs_only_after_initialization_and_requires_commit(real_policy):
  inputs = []

  def forward(document, batch):
    assert document["in_shape"] == [None, 720]
    inputs.append(batch.copy())
    return np.full((1, 12), 0.07, np.float32)

  actor = LegacyWalkActor(real_policy, forward)
  actor.control.activate(0, measured(0))
  for tick in range(102):
    target = actor.prepare(tick * DT, measured(tick), (0.1, -0.1, 0.2))
    assert target.target.shape == (12,)
    actor.control.commit_applied()
  assert len(inputs) == 2
  assert inputs[0].shape == (1, 720)
  assert actor.control.inferences == 2


@pytest.mark.parametrize("bad", [np.zeros(11), np.full(12, np.nan), np.full(12, 1.1)])
def test_bad_inference_revokes_authority(real_policy, bad):
  actor = LegacyWalkActor(real_policy, lambda _document, _input: bad)
  actor.control.activate(0, measured(0))
  for tick in range(100):
    actor.prepare(tick * DT, measured(tick), (0, 0, 0))
    actor.control.commit_applied()
  with pytest.raises(ValueError):
    actor.prepare(2.0, measured(100), (0, 0, 0))
  assert actor.control.phase == WalkPhase.FAULT
  assert actor.control.inferences == 0
