"""Demonstration integrity, active-sample selection, and real BC export checks."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from tensordict import TensorDict

SCRIPT = Path(__file__).parent.parent / "skateboard/tools/clone_mount_demo.py"
SPEC = importlib.util.spec_from_file_location("clone_mount_demo", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
demo = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = demo
SPEC.loader.exec_module(demo)


def write_dataset(path, **changes):
  arrays = {
    "observations": np.zeros((3, 2, 960), dtype=np.float32),
    "actions": np.ones((3, 2, 12), dtype=np.float32),
    "active_mask": np.ones((3, 2), dtype=bool),
  }
  arrays.update(changes)
  np.savez(
    path,
    observations=arrays["observations"],
    actions=arrays["actions"],
    active_mask=arrays["active_mask"],
  )


@pytest.mark.parametrize(
  ("field", "value", "message"),
  [
    ("observations", np.zeros((3, 2, 48)), "observations must"),
    ("actions", np.zeros((3, 2, 11)), "actions must"),
    ("active_mask", np.ones((3, 2), dtype=int), "active_mask must"),
    ("active_mask", np.ones((3, 1), dtype=bool), "active_mask must"),
    ("active_mask", np.zeros((3, 2), dtype=bool), "no active samples"),
    ("observations", np.full((3, 2, 960), np.nan), "must be finite"),
    ("actions", np.full((3, 2, 12), np.inf), "must be finite"),
  ],
)
def test_rejects_malformed_or_nonfinite_active_data(tmp_path, field, value, message):
  path = tmp_path / "demo.npz"
  write_dataset(path, **{field: value})
  with pytest.raises(ValueError, match=message):
    demo.load_demonstrations(path)


def test_mask_excludes_posttermination_rows_before_normalization(tmp_path):
  path = tmp_path / "demo.npz"
  observations = np.zeros((3, 2, 960), dtype=np.float32)
  actions = np.ones((3, 2, 12), dtype=np.float32)
  mask = np.array([[True, True], [False, True], [False, True]])
  observations[:, 1, :] = 7.0
  actions[:, 1, :] = 3.0
  observations[~mask] = np.nan
  actions[~mask] = np.inf
  write_dataset(path, observations=observations, actions=actions, active_mask=mask)
  loaded = demo.load_demonstrations(path)
  assert loaded.source_shape == (3, 2, 960)
  assert loaded.excluded_samples == 2
  np.testing.assert_array_equal(loaded.observations[:, 0], [0.0, 7.0, 7.0, 7.0])
  np.testing.assert_array_equal(loaded.actions[:, 0], [1.0, 3.0, 3.0, 3.0])


def test_missing_required_array_is_reported(tmp_path):
  path = tmp_path / "demo.npz"
  np.savez(path, observations=np.zeros((1, 1, 960)))
  with pytest.raises(ValueError, match="missing arrays"):
    demo.load_demonstrations(path)


def test_bundled_dataset_hash_and_recorded_sample_counts():
  loaded = demo.load_demonstrations(demo.DEFAULT_DATASET)
  provenance = json.loads(demo.DEFAULT_DATASET.with_name("provenance.json").read_text())
  assert loaded.observations.shape == (1322, 960)
  assert loaded.actions.shape == (1322, 12)
  assert loaded.excluded_samples == 0
  # The manifest is reviewed alongside the archive; changes cannot silently
  # substitute different demonstrations while retaining the old provenance.
  assert loaded.sha256 == provenance["bundled_archive"]["sha256"]
  with np.load(demo.DEFAULT_DATASET, allow_pickle=False) as archive:
    for name, description in provenance["arrays"].items():
      if description["numeric_array"]:
        value = archive[name]
        original = description["source"]
        assert value.dtype.str == original["numpy_dtype"]
        assert list(value.shape) == original["shape"]
        assert (
          hashlib.sha256(value.tobytes(order="C")).hexdigest()
          == original["sha256_c_order_bytes"]
        )


def test_existing_output_is_preserved_before_any_training(tmp_path):
  output = tmp_path / "existing"
  output.mkdir()
  marker = output / "model_bc.pt"
  marker.write_bytes(b"keep original")
  with pytest.raises(SystemExit) as error:
    demo.parse_args(["--output-dir", str(output), "--steps", "1"])
  assert error.value.code == 2
  assert marker.read_bytes() == b"keep original"


def test_short_real_fit_preserves_critic_and_native_checkpoint_export(
  tmp_path, monkeypatch
):
  captured = {}
  real_build = demo.build_runner

  def capture_initial_state(config):
    env, runner = real_build(config)
    actor = runner.alg.get_policy()
    captured["actor"] = actor
    captured["critic"] = {
      key: value.detach().clone()
      for key, value in runner.alg._raw_critic.state_dict().items()
    }
    captured["mlp"] = actor.mlp[0].weight.detach().clone()
    captured["distribution"] = {
      key: value.detach().clone()
      for key, value in actor.distribution.state_dict().items()
    }
    return env, runner

  monkeypatch.setattr(demo, "build_runner", capture_initial_state)
  output = tmp_path / "fit"
  report = demo.clone_demo(
    demo.CloneConfig(
      dataset=demo.DEFAULT_DATASET,
      output_dir=output,
      steps=4,
      batch_size=16,
      device="cpu",
      threads=2,
    )
  )
  saved = torch.load(output / "model_bc.pt", map_location="cpu", weights_only=False)
  assert report["status"] == "prototype_fitted_unaudited"
  assert report["full_checkpoint_reload"] == "passed"
  assert report["export_parity_max_abs"] < 1e-3
  assert saved["optimizer_state_dict"]["state"] == {}
  assert saved["infos"]["critic_trained"] is False
  assert saved["infos"]["ppo_updates"] == 0
  assert saved["infos"]["prototype"] is True
  for key, initial in captured["critic"].items():
    torch.testing.assert_close(saved["critic_state_dict"][key], initial, rtol=0, atol=0)
  assert not torch.equal(captured["actor"].mlp[0].weight, captured["mlp"])
  for key, initial in captured["distribution"].items():
    torch.testing.assert_close(
      captured["actor"].distribution.state_dict()[key], initial, rtol=0, atol=0
    )
  exported = json.loads((output / "policy.json").read_text())
  assert "mount_skill" not in exported
  assert exported["imitation_diagnostic"]["prototype"] is True
  loaded = demo.load_demonstrations(demo.DEFAULT_DATASET)
  x = torch.as_tensor(loaded.observations[:16])
  with torch.no_grad():
    native = captured["actor"](TensorDict({"actor": x}, batch_size=[len(x)])).numpy()
  actual = demo.json_forward(exported, demo.to_robot_order(x, 20, 48))
  np.testing.assert_allclose(actual, native, atol=1e-3, rtol=0)
