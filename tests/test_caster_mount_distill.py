"""Distillation data/provenance checks without running an actor or physics."""

import copy
from pathlib import Path

import numpy as np
import pytest
from skateboard.caster_mount.distill import (
  LAW_SHA,
  augment_measured_encoders,
  critical_context,
  load_teacher_trajectories,
  replace_network_layers,
  validate_teacher_law_source,
)


def test_current_teacher_passes_real_input_gate_and_changed_law_is_rejected(tmp_path):
  source = Path(__file__).parents[1] / "skateboard/caster_mount/limit_teacher.py"
  assert validate_teacher_law_source(source) == (
    "887c2c46b3cca9fab07013729f90121fb8f6462661e83574f984e90fdb52acf9"
  )
  assert LAW_SHA == "5f1be690a8444cd1ac4be8078c076a002c4a52ff1ffc52deec49b093270e8b77"
  changed = tmp_path / "changed_teacher.py"
  changed.write_text(
    source.read_text().replace(
      "correction_gain: float = 2.0", "correction_gain: float = 3.0"
    )
  )
  assert changed.read_bytes() != source.read_bytes()
  with pytest.raises(ValueError, match="teacher law source changed"):
    validate_teacher_law_source(changed)


def test_critical_samples_include_neighbors_without_changing_physical_rows():
  mask = np.zeros((10, 12), dtype=bool)
  mask[0, 1], mask[8, 10] = True, True
  active, context = critical_context(mask, radius=1)
  np.testing.assert_array_equal(active, [0, 8])
  np.testing.assert_array_equal(context, [0, 1, 7, 8, 9])
  with pytest.raises(ValueError, match="no corrective"):
    critical_context(np.zeros((10, 12), dtype=bool))


def test_augmentation_changes_only_encoder_channels_with_independent_validation_seed():
  original = np.arange(4 * 69, dtype=np.float32).reshape(4, 69)
  snapshot = original.copy()
  augmented, rows = augment_measured_encoders(original, np.array([1, 3]), 8, 4402)
  validation, _ = augment_measured_encoders(original, np.array([1, 3]), 8, 4403)
  np.testing.assert_array_equal(original, snapshot)
  np.testing.assert_array_equal(augmented[:, :33], original[rows, :33])
  np.testing.assert_array_equal(augmented[:, 57:], original[rows, 57:])
  assert np.abs(augmented[:, 33:45] - original[rows, 33:45]).max() <= 0.02001
  assert np.abs(augmented[:, 45:57] - original[rows, 45:57]).max() <= 0.20001
  assert not np.array_equal(augmented, validation)


def test_export_preserves_all_controller_metadata_and_rejects_contract_change():
  template = {
    "in_shape": [None, 69],
    "obs_spec": {"history": 1},
    "single_observation_size": 69,
    "observation_history": 1,
    "layers": ["old"],
    "motion": {"joint_pos": [[1, 2]]},
    "trick": {"fps": 50},
    "kp": 5.5,
    "kd": 0.25,
  }
  converted = copy.deepcopy(template)
  converted["layers"] = ["new"]
  output = replace_network_layers(template, converted)
  assert output["layers"] == ["new"] and template["layers"] == ["old"]
  assert {k: v for k, v in output.items() if k != "layers"} == {
    k: v for k, v in template.items() if k != "layers"
  }
  converted["in_shape"] = [None, 70]
  with pytest.raises(ValueError, match="in_shape"):
    replace_network_layers(template, converted)


def test_multiple_actual_trajectories_preserve_rows_and_bound_critical_context(
  tmp_path,
):
  paths = []
  for i in range(3):
    activation = np.zeros((12, 12), dtype=bool)
    if i < 2:
      activation[11, 1] = True
    path = tmp_path / f"teacher_{i}.npz"
    np.savez(
      path,
      observation=np.full((12, 69), i, dtype=np.float32),
      base_raw_action=np.zeros((12, 12)),
      teacher_raw_action=np.ones((12, 12)),
      activation=activation,
    )
    paths.append(path)
  data, critical, context, provenance = load_teacher_trajectories(paths)
  np.testing.assert_array_equal(critical, [11, 23])
  np.testing.assert_array_equal(context, np.r_[np.arange(7, 12), np.arange(19, 24)])
  np.testing.assert_array_equal(data["observation"][:12], 0)
  np.testing.assert_array_equal(data["observation"][12:24], 1)
  np.testing.assert_array_equal(data["observation"][24:], 2)
  assert [row["row_offset"] for row in provenance] == [0, 12, 24]
  assert provenance[-1]["critical_rows"] == 0
  assert all(len(row["sha256"]) == 64 for row in provenance)
