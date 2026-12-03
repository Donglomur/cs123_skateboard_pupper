"""Partial reader/configuration integration; never construct or step a model."""

from pathlib import Path

import numpy as np
import pytest
from skateboard.caster_mount import robust_env
from skateboard.caster_mount.robust_entry import read_robust_bank
from skateboard.caster_mount.robust_margin import REWARD_NAME
from skateboard.caster_mount.robust_partial_bank import CONTRACT, write_partial_bank
from test_caster_partial_bank import fixture_bank

from mjlab.tasks.tracking.config.pupper.skate_mount_env_cfg import (
  pupper_skate_mount_tracking_env_cfg,
)


@pytest.mark.parametrize("strict", [False, True])
def test_generic_reader_dispatches_only_explicit_new_contract(tmp_path, strict):
  meta, arrays = fixture_bank()
  path = tmp_path / "synthetic.npz"
  write_partial_bank(path, meta, arrays)
  loaded, values = read_robust_bank(path, require_strict_restore=strict)
  assert loaded == meta
  assert all(np.array_equal(values[key], arrays[key]) for key in arrays)


def test_explicit_partial_configuration_preserves_69_and_strict_gates(monkeypatch):
  receipt = {
    "contract": CONTRACT,
    "restore_semantics": {"strict_recorded_restore": True},
  }
  calls = []

  def configure(*args, **kwargs):
    calls.append(kwargs)
    return receipt

  monkeypatch.setattr(
    "skateboard.caster_mount.robust_entry.configure_robust_entry", configure
  )
  cfg = pupper_skate_mount_tracking_env_cfg()
  result = robust_env.configure_robust_env(
    cfg, Path("unused"), recipe="partial_reverse_v1"
  )
  assert result["recipe"] == "partial_reverse_v1"
  assert calls[0]["require_strict_restore"] is True
  assert result["end_reference_tick"] == 936
  assert result["hold_start_reference_tick"] == 780
  assert result["hold_controls"] == 156
  assert result["terminal_ready_controls"] == 78
  assert result["actor_board_inputs"] is False
  assert tuple(cfg.observations["actor"].terms) == robust_env.ACTOR_TERMS
  assert cfg.rewards[REWARD_NAME].weight == -5
  assert list(cfg.terminations) == ["strict_mount_failure", "strict_mount_complete"]


@pytest.mark.parametrize(
  "recipe,contract,strict",
  [
    ("paired_v1", CONTRACT, True),
    ("goal_reverse_v2", CONTRACT, True),
    ("partial_reverse_v1", "caster_robust_entry_v2", True),
    ("partial_reverse_v1", CONTRACT, False),
  ],
)
def test_partial_bank_cannot_silently_use_legacy_recipe_or_restore(
  monkeypatch, recipe, contract, strict
):
  monkeypatch.setattr(
    "skateboard.caster_mount.robust_entry.configure_robust_entry",
    lambda *a, **k: {
      "contract": contract,
      "restore_semantics": {"strict_recorded_restore": strict},
    },
  )
  with pytest.raises(ValueError, match="Partial capture banks"):
    robust_env.configure_robust_env(
      pupper_skate_mount_tracking_env_cfg(), Path("unused"), recipe=recipe
    )
