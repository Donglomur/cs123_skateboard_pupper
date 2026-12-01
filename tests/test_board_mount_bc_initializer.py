"""Pure CLI/provenance and tiny tensor serialization tests; no model forwards."""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from skateboard.tools import initialize_board_mount_bc as bc


def source_state():
  return {
    "schema_version": 1,
    "curriculum_stage": "one_foot_fixed",
    "policy_stage": "one_foot_fixed",
    "source_checkpoint_stage": "one_foot_fixed",
    "source_checkpoint_sha256": "a" * 64,
    "actor_updates_completed": 500,
    "actor_updates_since_load": 49,
    "scheduler_learning_rate": 0.00011390625,
    "status": "ppo_candidate_unaudited",
    "hardware_qualified": False,
  }


def bc_provenance():
  return {
    "schema_version": 1,
    "method": "actor_mlp_behavioral_cloning",
    "source_checkpoint_sha256": "b" * 64,
    "source_policy_stage": "one_foot_fixed",
    "source_actor_updates_completed": 500,
    "dataset_sha256": "c" * 64,
    "dataset_manifest_sha256": "d" * 64,
    "configuration_sha256": "e" * 64,
    "initializer_source_sha256": "f" * 64,
    "optimizer_policy": "preserve_all_ppo_optimizer_state",
    "optimizer_state_potentially_stale": True,
  }


def tiny_checkpoint():
  """Serialization fixture only; deliberately not a runnable actor."""
  actor = {
    key: torch.tensor([[0.25]], dtype=torch.float32)
    if key.endswith("weight")
    else torch.tensor([0.125], dtype=torch.float32)
    for key in bc.MLP_KEYS
  }
  actor["distribution.std_param"] = torch.tensor([0.1, 0.2], dtype=torch.float32)
  return {
    "actor_state_dict": actor,
    "critic_state_dict": {
      "mlp.0.weight": torch.tensor([[1.25]], dtype=torch.float32),
      "obs_normalizer._mean": torch.tensor([[0.2]], dtype=torch.float32),
      "obs_normalizer.count": torch.tensor(8000),
    },
    "optimizer_state_dict": {
      "state": {
        0: {
          "step": torch.tensor(10000.0),
          "exp_avg": torch.tensor([0.123]),
          "exp_avg_sq": torch.tensor([0.456]),
        },
        1: {
          "step": torch.tensor(10000.0),
          "exp_avg": torch.tensor([0.7]),
          "exp_avg_sq": torch.tensor([0.8]),
        },
      },
      "param_groups": [{"lr": 0.00011390625, "params": [0, 1], "betas": (0.9, 0.999)}],
    },
    "iter": 498,
    "infos": {
      "env_state": {"common_step_counter": 16000},
      "untouched_metadata": {"note": "fixture", "flag": False},
      "board_aware_mount_contract": {"contract_version": 4},
      "mount_training_contract": {"schema_version": 3, "reward": "unchanged"},
      "mount_training_contract_provenance": {
        "source_checkpoint_sha256": "a" * 64,
        "source_checkpoint_contract": {"reward": "unchanged"},
        "actor_updates_since_load": 49,
        "critic_warmup_updates_since_load": 0,
        "unmodified": "retained",
      },
      "board_aware_training_state": source_state(),
    },
  }


def new_mean(source):
  return {key: source["actor_state_dict"][key] + 0.01 for key in bc.MLP_KEYS}


def test_stamp_retains_native_state_and_distinguishes_supervised_count(tmp_path):
  source = tiny_checkpoint()
  original = bc.state_sha256(source)
  replacement = new_mean(source)
  output = bc.stamp_checkpoint(source, replacement, "b" * 64, bc_provenance(), 7)
  assert bc.state_sha256(source) == original
  assert bc.state_sha256(bc.preserved_state(output)) == bc.state_sha256(
    bc.preserved_state(source)
  )
  state = output["infos"]["board_aware_training_state"]
  assert state["actor_updates_completed"] == 500
  assert state["actor_updates_since_load"] == 0
  assert state["bc_optimizer_steps_completed"] == 7
  assert state["bc_optimizer_steps_since_load"] == 7
  assert state["policy_stage"] == state["curriculum_stage"] == "one_foot_fixed"
  assert state["status"] == "behavior_cloned_candidate_unaudited"
  assert state["source_checkpoint_sha256"] == "b" * 64
  assert output["iter"] == 498
  objective = output["infos"]["mount_training_contract_provenance"]
  assert objective["actor_updates_since_load"] == 0
  assert objective["unmodified"] == "retained"
  assert (
    objective["source_checkpoint_contract"]
    == source["infos"]["mount_training_contract"]
  )
  replacement["mlp.0.weight"].zero_()
  assert output["actor_state_dict"]["mlp.0.weight"].item() == pytest.approx(0.26)
  path = tmp_path / "tiny_serialization_only.pt"
  torch.save(output, path)
  reloaded = torch.load(path, weights_only=True, map_location="cpu")
  assert bc.state_sha256(reloaded) == bc.state_sha256(output)


@pytest.mark.parametrize("mutation", ["extra", "missing", "shape", "dtype", "nan"])
def test_stamp_rejects_non_mlp_or_invalid_tensors(mutation):
  source = tiny_checkpoint()
  replacement = new_mean(source)
  if mutation == "extra":
    replacement["distribution.std_param"] = torch.tensor([1.0])
  elif mutation == "missing":
    replacement.pop("mlp.0.bias")
  elif mutation == "shape":
    replacement["mlp.0.bias"] = torch.zeros(2)
  elif mutation == "dtype":
    replacement["mlp.0.bias"] = replacement["mlp.0.bias"].double()
  else:
    replacement["mlp.0.bias"] = torch.tensor([float("nan")])
  with pytest.raises(ValueError):
    bc.stamp_checkpoint(source, replacement, "b" * 64, bc_provenance(), 7)


@pytest.mark.parametrize(
  "section", ["optimizer", "critic", "distribution", "env_state", "metadata", "iter"]
)
def test_preservation_digest_covers_each_frozen_section(section):
  source = tiny_checkpoint()
  changed = copy.deepcopy(source)
  if section == "optimizer":
    changed["optimizer_state_dict"]["state"][0]["exp_avg"].zero_()
  elif section == "critic":
    changed["critic_state_dict"]["obs_normalizer._mean"].zero_()
  elif section == "distribution":
    changed["actor_state_dict"]["distribution.std_param"].zero_()
  elif section == "env_state":
    changed["infos"]["env_state"]["common_step_counter"] += 1
  elif section == "metadata":
    changed["infos"]["untouched_metadata"]["note"] = "changed"
  else:
    changed["iter"] += 1
  assert bc.state_sha256(bc.preserved_state(source)) != bc.state_sha256(
    bc.preserved_state(changed)
  )


def test_export_only_replaces_mean_and_training_provenance():
  source = tiny_checkpoint()
  output = bc.stamp_checkpoint(source, new_mean(source), "b" * 64, bc_provenance(), 7)
  policy = {
    "mount_skill": {"stage": "one_foot_fixed", "hardware_qualified": False},
    "contract_version": 4,
    "board_aware_mount_contract": {"contract_version": 4},
    "layers": [
      {
        "type": "dense",
        "activation": "elu" if i < 3 else "",
        "shape": [None, 1],
        "weights": [[[0.25]], [0.125]],
      }
      for i in range(4)
    ],
    "board_aware_training_state": source_state(),
  }
  original = copy.deepcopy(policy)
  exported = bc.export_copied_policy(policy, output)
  assert policy == original
  assert exported["mount_skill"] == policy["mount_skill"]
  assert exported["contract_version"] == 4
  assert exported["board_aware_mount_contract"] == policy["board_aware_mount_contract"]
  assert exported["layers"][0]["weights"][0][0][0] == pytest.approx(0.26)
  assert (
    exported["board_aware_training_state"]
    == output["infos"]["board_aware_training_state"]
  )


def test_canonical_source_export_is_explicit_postload_mapping():
  helper = bc.provenance_module()
  state = helper.validate_board_training_state(source_state())
  exported = source_state()
  exported.update(source_checkpoint_sha256="b" * 64, actor_updates_since_load=0)
  bc.validate_source_export_provenance(state, exported, "b" * 64)
  with pytest.raises(ValueError, match="canonical"):
    bc.validate_source_export_provenance(state, source_state(), "b" * 64)
  exported["curriculum_stage"] = "floor_fixed"
  with pytest.raises(ValueError, match="canonical"):
    bc.validate_source_export_provenance(state, exported, "b" * 64)


@pytest.mark.parametrize(
  "field,value",
  [
    ("steps", 0),
    ("steps", True),
    ("batch_size", -1),
    ("threads", 0),
    ("learning_rate", True),
    ("learning_rate", float("nan")),
    ("learning_rate", float("inf")),
    ("learning_rate", 0),
    ("seed", 1001),
    ("seed", 1002),
    ("seed", 1003),
    ("seed", -1),
    ("seed", 2**32),
    ("loss", "some_other_loss"),
  ],
)
def test_fit_budget_requires_explicit_valid_development_parameters(field, value):
  config = bc.FitConfig(steps=7, batch_size=4, learning_rate=1e-4, seed=20)
  with pytest.raises(ValueError):
    bc.validate_fit_config(replace(config, **{field: value}))


def test_default_cli_only_inspects_and_never_calls_fit(monkeypatch, capsys):
  data = SimpleNamespace(
    train_actions=np.zeros((3, 12)),
    validation_actions=np.zeros((2, 12)),
    manifest_sha256="c" * 64,
  )
  checkpoint = tiny_checkpoint()
  monkeypatch.setattr(
    bc, "inspect_inputs", lambda *args: (checkpoint, {}, source_state(), data)
  )
  monkeypatch.setattr(
    bc, "fit_initializer", lambda *args: pytest.fail("Default CLI invoked fitting")
  )
  bc.main(
    [
      "--checkpoint",
      "unused.pt",
      "--checkpoint-sha256",
      "b" * 64,
      "--policy",
      "unused.json",
      "--policy-sha256",
      "d" * 64,
      "--dataset-manifest",
      "dataset.json",
      "--dataset-manifest-sha256",
      "c" * 64,
    ]
  )
  result = json.loads(capsys.readouterr().out)
  assert result["status"] == "checked_read_only"
  assert result["ppo_updates"] == 500
  assert result["forwards"] == result["optimizer_steps"] == result["physics_steps"] == 0


def test_fit_without_budget_fails_before_inputs_are_loaded(monkeypatch):
  monkeypatch.setattr(
    bc, "inspect_inputs", lambda *args: pytest.fail("Budget validation too late")
  )
  with pytest.raises(SystemExit) as error:
    bc.main(
      [
        "--checkpoint",
        "unused.pt",
        "--checkpoint-sha256",
        "b" * 64,
        "--policy",
        "unused.json",
        "--policy-sha256",
        "d" * 64,
        "--dataset-manifest",
        "dataset.json",
        "--dataset-manifest-sha256",
        "c" * 64,
        "--fit",
      ]
    )
  assert error.value.code == 2
