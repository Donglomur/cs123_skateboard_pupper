"""Native checkpoint envelope and immutable JSON linkage, no NN or physics."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from skateboard.caster_mount import robust_env, robust_train

from mjlab.tasks.pupper import export
from mjlab.tasks.tracking.config.pupper import export_trick


def test_checkpoint_pins_native_export_costs_and_curriculum(monkeypatch, tmp_path):
  calls = []
  actor = SimpleNamespace(
    state_dict=lambda: {"parameter": torch.ones(1)},
    obs_normalizer=SimpleNamespace(until=2700),
    mlp=lambda value: torch.zeros(len(value), 12),
  )
  actor.obs_normalizer = SimpleNamespace(until=2700)

  class Normalizer:
    until = 2700

    def __call__(self, value):
      return value

  actor.obs_normalizer = Normalizer()
  alg = SimpleNamespace(
    completed_updates=40,
    anchors=torch.zeros(32, 69),
    costs={"anchor_base_samples": 5680},
    validate_invariants=lambda: calls.append("validated"),
    get_policy=lambda: actor,
    save=lambda: {"guard_and_optimizer_marker": "native-only"},
  )
  curriculum = {
    "curriculum": {
      "stage": 0,
      "attempts": {"nominal": 2, "prepared": 2},
      "successes": {"nominal": 2, "prepared": 0},
      "latest_window": [False, False],
    },
    "partial_episodes_at_checkpoint": 4,
  }
  monkeypatch.setattr(robust_env, "get_curriculum_state", lambda env: curriculum)

  def fake_export(*args):
    calls.append("exported")
    return {"trick": {"fps": 52, "frames": 750, "duration_s": 750 / 52}}

  monkeypatch.setattr(export_trick, "export_trick_policy_from_env", fake_export)
  monkeypatch.setattr(
    export, "json_forward", lambda policy, values: np.zeros((len(values), 12))
  )
  run, durable = tmp_path / "run", tmp_path / "durable"
  run.mkdir()
  runner, env = SimpleNamespace(alg=alg), SimpleNamespace(common_step_counter=960)
  robust_train.save_checkpoint(
    runner, env, run, {"sha256": "recipe"}, durable, reason="scheduled"
  )
  manifest = json.loads((run / "candidate_40.json").read_text())
  saved = torch.load(run / "model_40.pt", weights_only=False)
  policy = json.loads((run / "policy_40.json").read_text())
  assert saved["iter"] == 39
  assert policy["trick"] == {"fps": 50, "frames": 750, "duration_s": 15}
  assert saved["curriculum_state"] == manifest["curriculum_state"] == curriculum
  assert manifest["checkpoint_sha256"] == robust_train.file_sha256(run / "model_40.pt")
  assert manifest["policy_sha256"] == robust_train.file_sha256(run / "policy_40.json")
  assert manifest["cumulative_algorithm_costs"] == alg.costs
  assert alg.costs == {
    "anchor_base_samples": 5680,
    "export_native_samples": 32,
    "export_json_samples": 32,
  }
  assert manifest["qualified"] is False
  assert (run / "model_40.pt").read_bytes() == (durable / "latest.pt").read_bytes()
  assert json.loads((run / "latest.json").read_text()) == manifest
  robust_train.save_checkpoint(
    runner, env, run, {"sha256": "recipe"}, durable, reason="completed"
  )
  assert calls.count("exported") == 1  # Repeated boundary save is immutable.
  assert saved["guard_and_optimizer_marker"] == "native-only"
  (run / "policy_40.json").write_text("{}")
  with pytest.raises(ValueError, match="candidate changed"):
    robust_train.save_checkpoint(
      runner, env, run, {"sha256": "recipe"}, durable, reason="completed"
    )
