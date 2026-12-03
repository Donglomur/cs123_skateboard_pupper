"""Encoder law and teacher provenance checks; no simulation or neural execution."""

import numpy as np
import pytest
from skateboard.caster_mount.limit_teacher import (
  COMPONENTS,
  CONFIG,
  EncoderLimitTeacher,
  encoder_limit_delta,
)


def test_interior_is_unchanged_and_only_outward_velocity_is_anticipated():
  lo, hi = np.full(12, -0.42), np.full(12, 3.14)
  q, qd = np.full(12, -0.38), np.zeros(12)
  np.testing.assert_array_equal(encoder_limit_delta(q, qd, lo, hi), 0)
  qd[0], qd[1] = -0.8, 0.8
  result = encoder_limit_delta(q, qd, lo, hi)
  assert result[0] > 0 and result[1] == 0
  assert np.count_nonzero(result) == 1


def test_recorded_danger_state_is_braked_with_bounded_symmetric_correction():
  lo, hi = np.full(12, -0.42), np.full(12, 3.14)
  q, qd = np.full(12, -0.3814824), np.full(12, -0.85962)
  delta = encoder_limit_delta(q, qd, lo, hi)
  np.testing.assert_allclose(delta, 0.0461192, atol=1e-7)
  np.testing.assert_allclose(encoder_limit_delta(-q, -qd, -hi, -lo), -delta)
  np.testing.assert_allclose(encoder_limit_delta(q, qd * 100, lo, hi), 0.05)
  assert CONFIG.margin_rad == 0.01 and CONFIG.lookahead_s == 0.06


def test_invalid_measurements_are_rejected_instead_of_repaired():
  q, lo, hi = np.zeros(12), -np.ones(12), np.ones(12)
  q[1] = np.nan
  with pytest.raises(ValueError, match="nonfinite"):
    encoder_limit_delta(q, np.zeros(12), lo, hi)
  with pytest.raises(ValueError, match="positive width"):
    encoder_limit_delta(np.zeros(12), np.zeros(12), hi, lo)


def test_wrapper_corrects_learned_base_not_reference_and_saves_training_rows(tmp_path):
  class Base:
    width, history, scale = 69, 1, 0.75
    components = COMPONENTS
    default = np.zeros(12, dtype=np.float32)
    lower, upper = np.full(12, -0.42), np.full(12, 3.14)
    sha256 = "a" * 64
    kp, kd = 5.5, 0.25
    calls = 0

    def __call__(self, x):
      self.calls += 1
      return np.full(12, 0.37, dtype=np.float32)

  base = Base()
  teacher = EncoderLimitTeacher(base)
  obs = np.zeros(69, dtype=np.float32)
  obs[:12] = 100  # proves that this wrapper does not replace BC with reference replay
  obs[33:45] = -0.3814824
  obs[45:57] = -0.85962
  result = teacher(obs)
  expected_delta = encoder_limit_delta(obs[33:45], obs[45:57], base.lower, base.upper)
  np.testing.assert_allclose(result, 0.37 + expected_delta / 0.75, atol=1e-7)
  assert base.calls == 1 and teacher.kp == base.kp and teacher.kd == base.kd
  assert teacher.sample_count == 1
  assert teacher.report()["learned_goal_pass"] is False
  metadata = teacher.save_dataset(tmp_path / "data.npz")
  data = np.load(tmp_path / "data.npz")
  np.testing.assert_array_equal(data["teacher_raw_action"][0], result)
  np.testing.assert_array_equal(data["observation"][0], obs)
  assert metadata["rows"] == 1 and len(metadata["sha256"]) == 64
  with pytest.raises(FileExistsError):
    teacher.save_dataset(tmp_path / "data.npz")
