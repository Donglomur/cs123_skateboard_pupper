"""Pure frozen-teacher integrity and discrete-reference contract tests."""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import (
  DEFAULT_POSE,
  JOINT_NAMES,
  PUPPER_ACTION_SCALE,
)
from mjlab.tasks.pupper_skate.mdp import mount_reference as reference

DATA = Path(__file__).resolve().parents[1] / "src/mjlab/tasks/pupper_skate/data"
TEACHER = DATA / "mount_reference_v1_teacher.npz"
REFERENCE = DATA / "mount_reference_v1.json"
TEACHER_SHA256 = "dfb0b3ad2d5f08e3f3a98c2a70b508032c4f5cc02b27875734104a671904c419"
TABLE_SHA256 = "3a5f0b5bd44a14c2c2becaceac438c41a55e33318b92321a4f0a9228086788f8"
CANONICAL_METADATA = {
  "version": 1,
  "clock": "policy_inference_ticks_from_activation",
  "sample_period_s": 0.02,
  "activation_tick": 0,
  "end_behavior": "hold_last",
  "interpolation": "none",
  "target_units": "radians",
  "target_frame": "absolute_joint_position",
  "joint_names": list(JOINT_NAMES),
  "source_trajectory_sha256": TEACHER_SHA256,
  "target_table_sha256": TABLE_SHA256,
}


def _teacher_table(samples: int) -> NDArray[np.float32]:
  """Match the original teacher's per-joint interpolation and float32 cast."""
  with np.load(TEACHER, allow_pickle=False) as teacher:
    times, targets = teacher["times"], teacher["joint_targets"]
    return np.stack(
      [
        np.array(
          [np.interp(k * 0.02, times, targets[:, j]) for j in range(12)],
          dtype=np.float32,
        )
        for k in range(samples)
      ]
    )


@pytest.fixture
def document() -> dict[str, Any]:
  return json.loads(REFERENCE.read_text())


def test_packaged_teacher_bytes_and_exact_reference_schema(document):
  assert hashlib.sha256(TEACHER.read_bytes()).hexdigest() == TEACHER_SHA256
  assert set(document) == {*CANONICAL_METADATA, "joint_targets"}
  assert {key: document[key] for key in CANONICAL_METADATA} == CANONICAL_METADATA
  assert reference.REFERENCE_SAMPLES == 751
  assert reference.REFERENCE_DT == 0.02
  assert reference.validate_mount_reference(document) is None
  assert reference.load_mount_reference() == document


def test_full_table_matches_original_interpolation_and_little_endian_hash(document):
  table = np.asarray(document["joint_targets"], dtype="<f4")
  assert table.shape == (751, 12)
  assert np.isfinite(table).all()
  assert hashlib.sha256(table.tobytes(order="C")).hexdigest() == TABLE_SHA256
  np.testing.assert_array_equal(table.view("<u4"), _teacher_table(751).view("<u4"))


def test_first_750_policy_ticks_match_teacher_targets_and_raw_action_arithmetic():
  # A 15 s rollout issues ticks 0..749, at t=0..14.98. The source teacher casts
  # its interpolated float64 q to float32 before subtracting HOME and dividing.
  teacher_targets = torch.from_numpy(_teacher_table(750))
  targets = reference.reference_targets(torch.arange(750, dtype=torch.int64))
  assert targets.dtype == torch.float32
  assert torch.equal(targets, teacher_targets)
  home = torch.tensor(DEFAULT_POSE, dtype=torch.float32)
  assert PUPPER_ACTION_SCALE == 0.75
  teacher_actions = (teacher_targets - home) / 0.75
  reference_actions = (targets - home) / PUPPER_ACTION_SCALE
  assert torch.equal(reference_actions, teacher_actions)
  # Preserve the actual affine action path's floating-point order, too.
  assert torch.equal(
    reference_actions * PUPPER_ACTION_SCALE + home,
    teacher_actions * 0.75 + home,
  )


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_reference_is_nonlooping_and_holds_terminal_target(dtype):
  ticks = torch.tensor([[0, 749, 750], [751, 1500, 1_000_000]], dtype=dtype)
  targets = reference.reference_targets(ticks)
  table = torch.from_numpy(_teacher_table(751))
  expected = table[ticks.long().clamp(max=750)]
  assert targets.shape == (2, 3, 12)
  assert targets.device == ticks.device
  assert targets.dtype == torch.float32
  assert torch.equal(targets, expected)
  assert not torch.equal(table[0], table[-1])
  assert torch.equal(targets[1], table[-1].expand(3, -1))
  scalar = reference.reference_targets(torch.tensor(750, dtype=dtype))
  assert scalar.shape == (12,)
  assert torch.equal(scalar, table[-1])


@pytest.mark.parametrize(
  "ticks",
  [torch.tensor(-1), torch.tensor([0, -1]), torch.tensor([0.0]), torch.tensor([True])],
)
def test_reference_rejects_negative_or_noninteger_ticks(ticks):
  with pytest.raises(ValueError):
    reference.reference_targets(ticks)


def test_loaded_reference_is_a_deep_copy():
  original = reference.load_mount_reference()
  mutated = reference.load_mount_reference()
  mutated["joint_names"][0] = "changed"
  mutated["joint_targets"][0][0] += 1.0
  assert reference.load_mount_reference() == original
  assert torch.equal(
    reference.reference_targets(torch.tensor(0)),
    torch.tensor(original["joint_targets"][0], dtype=torch.float32),
  )


@pytest.mark.parametrize(
  ("key", "value"),
  [
    ("version", 2),
    ("version", True),
    ("clock", "physics_ticks"),
    ("sample_period_s", 0.01),
    ("activation_tick", 1),
    ("end_behavior", "loop"),
    ("interpolation", "linear"),
    ("target_units", "degrees"),
    ("target_frame", "home_relative"),
    ("joint_names", list(reversed(JOINT_NAMES))),
    ("source_trajectory_sha256", "invalid"),
    ("target_table_sha256", "0" * 64),
  ],
)
def test_validator_rejects_incompatible_metadata(document, key, value):
  document[key] = value
  with pytest.raises(ValueError):
    reference.validate_mount_reference(document)


@pytest.mark.parametrize("change", ["missing", "extra", "short", "long", "ragged"])
def test_validator_rejects_schema_and_table_shape_changes(document, change):
  if change == "missing":
    document.pop("clock")
  elif change == "extra":
    document["unsupported"] = 1
  elif change == "short":
    document["joint_targets"].pop()
  elif change == "long":
    document["joint_targets"].append(document["joint_targets"][-1])
  else:
    document["joint_targets"][0].pop()
  with pytest.raises(ValueError):
    reference.validate_mount_reference(document)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), "0"])
def test_validator_rejects_nonfinite_or_nonnumeric_targets(document, value):
  document["joint_targets"][0][0] = value
  with pytest.raises(ValueError):
    reference.validate_mount_reference(document)


def test_validator_rejects_changed_target_without_updated_digest(document):
  document["joint_targets"][0][0] += 0.001
  with pytest.raises(ValueError):
    reference.validate_mount_reference(document)


def test_loader_rejects_changed_packaged_teacher(monkeypatch, tmp_path):
  corrupted = tmp_path / TEACHER.name
  corrupted.write_bytes(TEACHER.read_bytes() + b"changed")
  reference._frozen_reference.cache_clear()
  try:
    with monkeypatch.context() as patch:
      patch.setattr(reference, "REFERENCE_SOURCE_PATH", corrupted)
      with pytest.raises(ValueError, match="source SHA-256 mismatch"):
        reference.load_mount_reference()
  finally:
    reference._frozen_reference.cache_clear()
