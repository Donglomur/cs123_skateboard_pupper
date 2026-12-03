"""Versioned input/selection/replay checks; no network, optimization or physics."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import pytest
import torch
from skateboard.caster_mount import robust_train
from skateboard.caster_mount.robust_ppo import replay_indices


def cli(tmp_path, *extra):
  return [
    "--base-checkpoint",
    str(tmp_path / "base.pt"),
    "--anchors",
    str(tmp_path / "anchors.npz"),
    "--entry-bank",
    str(tmp_path / "bank.npz"),
    "--run-dir",
    str(tmp_path / "run"),
    *extra,
  ]


def test_versioned_cli_keeps_v1_and_requires_explicit_v2_selection(
  tmp_path, monkeypatch
):
  legacy = robust_train.parse_args(cli(tmp_path))
  assert (legacy.recipe, legacy.total_updates, legacy.critic_warmup_updates) == (
    "paired_v1",
    200,
    40,
  )
  assert legacy.v2_configuration is None
  v2 = robust_train.parse_args(
    cli(tmp_path, "--recipe", "goal_reverse_v2", "--total-updates", "400")
  )
  assert v2.v2_configuration == {
    "max_updates": 400,
    "critic_warmup_updates": 40,
    "num_envs": 512,
    "checkpoints": [0, 40, 80, 160, 280, 400],
    "max_seconds": 1800,
  }
  monkeypatch.setattr(robust_train, "GOAL_REVERSE_V2_SELECTION", None)
  with pytest.raises(SystemExit):
    robust_train.parse_args(cli(tmp_path, "--recipe", "goal_reverse_v2"))
  assert not (tmp_path / "run").exists()


def test_entry_version_is_explicit_and_all_six_levels_required(tmp_path):
  bank = tmp_path / "entry.npz"
  np.savez(
    bank, metadata_json=np.asarray(json.dumps({"contract": "caster_robust_entry_v1"}))
  )
  robust_train.validate_entry_recipe(bank, "paired_v1")
  with pytest.raises(ValueError, match="six-level"):
    robust_train.validate_entry_recipe(bank, "goal_reverse_v2")
  np.savez(
    bank,
    metadata_json=np.asarray(
      json.dumps(
        {
          "contract": "caster_robust_entry_v2",
          "prepared_start_levels_s": [15, 12, 9, 6, 3, 0],
        }
      )
    ),
  )
  robust_train.validate_entry_recipe(bank, "goal_reverse_v2")
  with pytest.raises(ValueError, match="original paired"):
    robust_train.validate_entry_recipe(bank, "paired_v1")


def test_v2_bank_binds_reconstructed_rows_and_precontrol_physical_critical_mask(
  tmp_path, monkeypatch
):
  legacy = np.zeros((5680, 69), dtype=np.float32)
  metadata = {
    "contract": "caster_nominal_retention_replay_v1",
    "rows": 5680,
    "sources": [
      {"path": path, "key": key, "rows": rows, "sha256": digest}
      for path, key, rows, digest in robust_train.ANCHOR_SOURCES
    ],
    "prepared_failure_states_included": False,
    "observation_sha256": hashlib.sha256(legacy.tobytes()).hexdigest(),
  }
  old = tmp_path / "legacy.npz"
  np.savez(old, observations=legacy, metadata_json=np.asarray(json.dumps(metadata)))
  nominal = tmp_path / "nominal.npz"
  indices = np.arange(468, 1508)
  np.savez(
    nominal,
    observations=np.full((1040, 69), 0.125, dtype=np.float32),
    source_indices=indices,
  )
  q = np.zeros((1508, 12), dtype=np.float32)
  q[indices[50] - 1, 0] = 0.99  # Only the pre-control row, not trace[index50].
  trace = tmp_path / "trace.npz"
  limits = np.tile(np.array([-1, 1], dtype=np.float32), (1508, 12, 1))
  np.savez(trace, joint_pos=q, joint_vel=np.zeros_like(q), joint_limits=limits)
  receipt = tmp_path / "receipt.json"
  receipt.write_text("{}")
  for key, path in (
    ("sha256", nominal),
    ("source_trace_sha256", trace),
    ("source_math_receipt_sha256", receipt),
  ):
    monkeypatch.setitem(
      robust_train.NOMINAL_RECONSTRUCTION, key, robust_train.file_sha256(path)
    )
  bank = tmp_path / "anchors_v2.npz"
  result = robust_train.build_goal_reverse_anchor_bank(
    old, nominal, trace, receipt, bank
  )
  assert result["rows"] == 6720
  assert (
    result["sources"][-1]["kind"]
    == "source_backed_reconstructed_inputs_not_directly_recorded"
  )
  assert result["critical_nominal"]["count"] == 3
  assert result["replay_strata"] == {
    "nominal_uniform": 96,
    "nominal_critical": 96,
    "legacy": 64,
  }
  assert (
    robust_train.validate_anchor_bank(bank, recipe="goal_reverse_v2")["rows"] == 6720
  )
  with pytest.raises(ValueError, match="selected nominal"):
    robust_train.validate_anchor_bank(bank)
  with np.load(bank) as data:
    values = {key: data[key].copy() for key in data.files}
  assert np.flatnonzero(values["critical_nominal_mask"]).tolist() == [48, 49, 50]
  values["critical_nominal_mask"][47] = True
  np.savez(bank, **values)
  with pytest.raises(ValueError, match="critical-mask"):
    robust_train.validate_anchor_bank(bank, recipe="goal_reverse_v2")


def test_replay_strata_are_exact_and_rng_resumes_without_extra_draws():
  generator = torch.Generator().manual_seed(4401)
  state = generator.get_state().clone()
  kwargs: dict[str, Any] = dict(
    recipe="goal_reverse_v2",
    rows=6720,
    batch_size=256,
    critical_indices=torch.tensor([5683, 5684, 5685]),
  )
  sampled = replay_indices(generator, **kwargs)
  assert sampled.shape == (256,)
  assert bool(((sampled[:96] >= 5680) & (sampled[:96] < 6720)).all())
  assert set(sampled[96:192].tolist()) <= {5683, 5684, 5685}
  assert bool(((sampled[192:] >= 0) & (sampled[192:] < 5680)).all())
  generator.set_state(state)
  assert torch.equal(replay_indices(generator, **kwargs), sampled)
  old = torch.Generator().manual_seed(12)
  comparison = torch.Generator().manual_seed(12)
  assert torch.equal(
    replay_indices(old, recipe="paired_v1", rows=5680, batch_size=256),
    torch.randint(5680, (256,), generator=comparison),
  )
  assert torch.equal(old.get_state(), comparison.get_state())


def test_replay_rejects_empty_or_wrong_source_critical_stratum():
  for indices in (
    torch.tensor([], dtype=torch.long),
    torch.tensor([0]),
    torch.tensor([6720]),
  ):
    with pytest.raises(ValueError, match="nominal critical"):
      replay_indices(
        torch.Generator(),
        recipe="goal_reverse_v2",
        rows=6720,
        batch_size=256,
        critical_indices=indices,
      )
