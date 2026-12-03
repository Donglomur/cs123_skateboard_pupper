"""Exact consumed-input recording without a model, environment or inference."""

from types import SimpleNamespace

import numpy as np
import pytest
from skateboard.caster_mount.controller_sequence import capture_mount_observation


def test_disabled_capture_preserves_schema_without_reading_router():
  assert capture_mount_observation(None, None, enabled=False) == {}


@pytest.mark.parametrize(
  ("mode", "inference"), [("walk", True), ("ride", True), ("mount", False)]
)
def test_invalid_rows_are_explicit_zero_vectors(mode, inference):
  r = capture_mount_observation(
    SimpleNamespace(mode=mode, current=None),
    SimpleNamespace(inference=inference),
    enabled=True,
  )
  assert r["mount_observation_valid"] is False
  np.testing.assert_array_equal(r["mount_observation"], np.zeros(69, dtype=np.float32))


def test_mount_capture_copies_the_consumed_vector_without_aliasing():
  history = np.linspace(-2, 2, 69, dtype=np.float32)[None]
  router = SimpleNamespace(mode="mount", current=SimpleNamespace(history=history))
  result = SimpleNamespace(inference=True)
  expected = history[0].copy()
  record = capture_mount_observation(router, result, enabled=True)
  assert record["mount_observation_valid"] is True
  np.testing.assert_array_equal(record["mount_observation"], expected)
  history[:] = 9
  np.testing.assert_array_equal(record["mount_observation"], expected)
  assert not np.shares_memory(record["mount_observation"], history)


@pytest.mark.parametrize(
  "history",
  [
    np.zeros((2, 69), np.float32),
    np.zeros((1, 68), np.float32),
    np.zeros((1, 69), np.float64),
    np.full((1, 69), np.nan, np.float32),
  ],
)
def test_nonstock_or_nonfinite_history_rejected(history):
  router = SimpleNamespace(mode="mount", current=SimpleNamespace(history=history))
  with pytest.raises(ValueError):
    capture_mount_observation(router, SimpleNamespace(inference=True), enabled=True)
