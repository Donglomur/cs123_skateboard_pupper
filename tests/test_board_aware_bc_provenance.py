"""Pure provenance and AST-isolated runner checks: no models or simulation.

Run with --noconftest. These tests deliberately never import mjlab, Torch, MuJoCo,
or Warp, instantiate an actor, run a forward pass, or step an optimizer.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import json
import math
import os
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src/mjlab/tasks/pupper_skate"
_spec = importlib.util.spec_from_file_location(
  "isolated_board_aware_provenance", SOURCE / "board_aware_provenance.py"
)
assert _spec is not None and _spec.loader is not None
provenance = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(provenance)


def _legacy():
  return {
    "schema_version": 1,
    "curriculum_stage": "one_foot_fixed",
    "policy_stage": "one_foot_fixed",
    "source_checkpoint_stage": "one_foot_fixed",
    "source_checkpoint_sha256": "a" * 64,
    "actor_updates_completed": 500,
    "actor_updates_since_load": 0,
    "scheduler_learning_rate": 0.0003,
    "status": "ppo_candidate_unaudited",
    "hardware_qualified": False,
  }


def _bc(source_sha="a" * 64):
  return {
    "schema_version": 1,
    "method": "actor_mlp_behavioral_cloning",
    "source_checkpoint_sha256": source_sha,
    "source_policy_stage": "one_foot_fixed",
    "source_actor_updates_completed": 500,
    "dataset_sha256": "b" * 64,
    "dataset_manifest_sha256": "c" * 64,
    "configuration_sha256": "d" * 64,
    "initializer_source_sha256": "e" * 64,
    "optimizer_policy": "preserve_all_ppo_optimizer_state",
    "optimizer_state_potentially_stale": True,
  }


def _recorded():
  return provenance.record_supervised_initialization(_legacy(), _bc(), 13)


def test_legacy_migration_and_record_are_independent_and_do_not_promote_stage():
  before, bc = _legacy(), _bc()
  original = copy.deepcopy(before)
  migrated = provenance.validate_board_training_state(before)
  assert migrated["schema_version"] == 2
  assert migrated["bc_optimizer_steps_completed"] == 0
  assert migrated["supervised_initialization"] is None
  recorded = provenance.record_supervised_initialization(before, bc, 13)
  assert before == original
  assert recorded["actor_updates_completed"] == 500
  assert recorded["actor_updates_since_load"] == 0
  assert recorded["policy_stage"] == "one_foot_fixed"
  assert recorded["status"] == "behavior_cloned_candidate_unaudited"
  assert recorded["bc_optimizer_steps_completed"] == 13
  bc["dataset_sha256"] = "f" * 64
  assert (
    recorded["supervised_initialization"]["provenance"]["dataset_sha256"] == "b" * 64
  )


@pytest.mark.parametrize(
  ("key", "value"),
  [
    ("schema_version", True),
    ("schema_version", 2.0),
    ("source_actor_updates_completed", True),
    ("source_actor_updates_completed", -1),
    ("source_checkpoint_sha256", "A" * 64),
    ("dataset_sha256", "short"),
    ("dataset_manifest_sha256", None),
    ("initializer_source_sha256", 7),
    ("configuration_sha256", "g" * 64),
    ("source_policy_stage", "mount"),
    ("method", "ppo"),
    ("optimizer_policy", "reset"),
    ("optimizer_state_potentially_stale", 1),
    ("optimizer_state_potentially_stale", False),
    ("unexpected", None),
  ],
)
def test_bc_provenance_rejects_bad_types_and_semantics(key, value):
  record = _bc()
  record[key] = value
  with pytest.raises(ValueError):
    provenance.validate_supervised_provenance(record)


@pytest.mark.parametrize(
  ("key", "value"),
  [
    ("schema_version", 3),
    ("schema_version", True),
    ("actor_updates_completed", True),
    ("actor_updates_completed", 499),
    ("actor_updates_since_load", 501),
    ("actor_updates_since_load", 1),
    ("policy_stage", "floor_free"),
    ("scheduler_learning_rate", float("nan")),
    ("scheduler_learning_rate", True),
    ("hardware_qualified", True),
    ("status", "qualified"),
    ("last_update_method", "ppo"),
    ("bc_optimizer_steps_completed", 12),
    ("bc_optimizer_steps_since_load", 14),
    ("bc_optimizer_steps_since_load", 1),
    ("bc_optimizer_steps_since_load", True),
    ("supervised_initialization", None),
    ("unexpected", None),
  ],
)
def test_schema2_rejects_bad_types_counts_and_stage_promotion(key, value):
  state = _recorded()
  state[key] = value
  with pytest.raises(ValueError):
    provenance.validate_board_training_state(state)


@pytest.mark.parametrize("steps", [0, -1, True, 1.0])
def test_bc_requires_positive_integer_steps(steps):
  with pytest.raises(ValueError):
    provenance.record_supervised_initialization(_legacy(), _bc(), steps)


def test_reject_repeated_initialization_or_source_mismatch():
  with pytest.raises(ValueError, match="already"):
    provenance.record_supervised_initialization(_recorded(), _bc(), 3)
  for field, value in (
    ("source_checkpoint_sha256", "f" * 64),
    ("source_checkpoint_stage", "floor_fixed"),
    ("actor_updates_since_load", 1),
  ):
    state = _legacy()
    state[field] = value
    with pytest.raises(ValueError):
      provenance.record_supervised_initialization(state, _bc(), 3)


def test_ppo_after_bc_keeps_lineage_and_separate_counters():
  state = _recorded()
  lineage = copy.deepcopy(state["supervised_initialization"])
  state.update(
    actor_updates_completed=501,
    actor_updates_since_load=1,
    curriculum_stage="floor_fixed",
    policy_stage="floor_fixed",
    last_update_method="ppo",
    status="ppo_candidate_unaudited",
    bc_optimizer_steps_since_load=0,
  )
  loaded = provenance.validate_board_training_state(state)
  assert loaded["supervised_initialization"] == lineage
  assert loaded["bc_optimizer_steps_completed"] == 13


class _MockParent:
  """Serialization and a fake returned update; never a real optimizer."""

  def load(self, path, load_cfg=None, strict=True, map_location=None):
    del load_cfg, strict, map_location
    checkpoint = json.loads(Path(path).read_text())
    self.alg.payload = copy.deepcopy(checkpoint["payload"])
    self.current_learning_iteration = checkpoint["iter"]
    return checkpoint["infos"]

  def mount_training_contract_infos(self):
    return {"mount_training_contract_provenance": {"actor_updates_since_load": 0}}

  def learn(self, num_learning_iterations, init_at_random_ep_len=False):
    assert init_at_random_ep_len is False
    for _ in range(num_learning_iterations):
      self.alg.update()  # A stand-in counter, with no optimizer or tensor operations.


class _MockNative:
  @staticmethod
  def save(runner, path, infos):
    Path(path).write_text(
      json.dumps(
        {
          "payload": runner.alg.payload,
          "iter": runner.current_learning_iteration,
          "infos": infos,
        },
        sort_keys=True,
      )
    )


def _runner_type():
  tree = ast.parse((SOURCE / "board_aware_rl.py").read_text())
  exact = next(
    item
    for item in tree.body
    if isinstance(item, ast.FunctionDef) and item.name == "_exact"
  )
  original = next(
    item
    for item in tree.body
    if isinstance(item, ast.ClassDef) and item.name == "BoardAwareMountOnPolicyRunner"
  )
  names = {
    "board_aware_training_infos",
    "record_supervised_initialization",
    "stamp_board_aware_policy",
    "save",
    "load",
    "learn",
  }
  methods = [
    item
    for item in original.body
    if isinstance(item, ast.FunctionDef) and item.name in names
  ]
  isolated = ast.ClassDef(
    name=original.name,
    bases=[ast.Name(id="MountOnPolicyRunner", ctx=ast.Load())],
    keywords=[],
    body=methods,
    decorator_list=[],
  )
  module = ast.fix_missing_locations(
    ast.Module(body=[exact, isolated], type_ignores=[])
  )
  namespace = {
    "copy": copy,
    "hashlib": hashlib,
    "json": json,
    "math": math,
    "os": os,
    "shutil": shutil,
    "tempfile": tempfile,
    "Path": Path,
    "cast": cast,
    "MountOnPolicyRunner": _MockParent,
    "MjlabOnPolicyRunner": _MockNative,
    "torch": SimpleNamespace(load=lambda path, **_: json.loads(Path(path).read_text())),
    "board_training_status": provenance.board_training_status,
    "validate_board_training_state": provenance.validate_board_training_state,
    "record_supervised_provenance": provenance.record_supervised_initialization,
  }
  exec(compile(module, "isolated_runner_methods", "exec"), namespace)
  return namespace[original.name]


def _runner():
  runner = _runner_type()()
  runner._board_contract = {"contract_version": 4}
  runner._board_stage = "one_foot_fixed"
  runner._board_policy_stage = "one_foot_fixed"
  runner._board_actor_updates = 0
  runner._board_updates_since_load = 0
  runner._board_source_stage = None
  runner._board_source_sha = None
  runner._board_partial_load = False
  runner._board_archive_dir = None
  runner._board_last_update_method = "baseline"
  runner._board_bc_steps = runner._board_bc_steps_since_load = 0
  runner._board_supervised_initialization = None
  runner._mount_learning_rate = None
  runner._try_export = lambda: None
  runner.current_learning_iteration = 0
  runner.alg = SimpleNamespace(learning_rate=0.0003, payload={}, fake_updates=0)

  def fake_update():
    runner.alg.fake_updates += 1

  runner.alg.update = fake_update
  return runner


def test_actual_runner_methods_mock_save_reload_export_and_ppo_continuation(tmp_path):
  runner = _runner()
  original = tmp_path / "source500.json"
  payload = {
    "actor_mlp": [0.125, -0.75],
    "critic": [7.0],
    "normalizer": [2.0],
    "distribution": [0.1],
    "ppo_adam": {"step": 10000, "exp_avg": [0.25]},
  }
  original.write_text(
    json.dumps(
      {
        "payload": payload,
        "iter": 499,
        "infos": {
          "board_aware_mount_contract": runner._board_contract,
          "board_aware_training_state": _legacy(),
        },
      }
    )
  )
  runner.load(str(original))
  source_sha = hashlib.sha256(original.read_bytes()).hexdigest()
  before = json.dumps(runner.alg.payload, sort_keys=True)
  runner.record_supervised_initialization(_bc(source_sha), 13)
  assert json.dumps(runner.alg.payload, sort_keys=True) == before
  assert runner.current_learning_iteration == 499
  policy = {"contract_version": 4, "mount_skill": {"hardware_qualified": False}}
  runner.stamp_board_aware_policy(policy)
  assert policy["mount_skill"]["stage"] == "one_foot_fixed"
  assert policy["mount_skill"]["full_floor_start"] is False
  assert policy["board_aware_training_state"]["actor_updates_completed"] == 500
  saved = tmp_path / "bc.json"
  runner.save(str(saved))
  saved_data = json.loads(saved.read_text())
  assert saved_data["payload"] == payload
  assert (
    saved_data["infos"]["mount_training_contract_provenance"][
      "actor_updates_since_load"
    ]
    == 0
  )
  resumed = _runner()
  resumed._board_stage = "floor_fixed"
  resumed.load(str(saved))
  state = resumed.board_aware_training_infos()["board_aware_training_state"]
  assert state["bc_optimizer_steps_since_load"] == 0
  assert (
    state["supervised_initialization"]["provenance"]["source_checkpoint_sha256"]
    == source_sha
  )
  assert (
    state["source_checkpoint_sha256"] == hashlib.sha256(saved.read_bytes()).hexdigest()
  )
  resumed.learn(1)
  state = resumed.board_aware_training_infos()["board_aware_training_state"]
  assert state["actor_updates_completed"] == 501
  assert state["actor_updates_since_load"] == 1
  assert state["bc_optimizer_steps_completed"] == 13
  assert state["policy_stage"] == "floor_fixed"
  assert state["last_update_method"] == "ppo"
  assert resumed.alg.payload == payload


def test_runner_rejects_partial_bc():
  runner = _runner()
  runner._board_partial_load = True
  with pytest.raises(RuntimeError, match="full checkpoint"):
    runner.record_supervised_initialization(_bc(), 1)


def test_runner_rejects_invalid_state_before_parent_load(tmp_path):
  runner = _runner()
  original = copy.deepcopy(runner.alg.payload)
  state = _recorded()
  state["policy_stage"] = "floor_free"
  path = tmp_path / "invalid.json"
  path.write_text(
    json.dumps(
      {
        "payload": {"must_not_load": True},
        "iter": 500,
        "infos": {
          "board_aware_mount_contract": runner._board_contract,
          "board_aware_training_state": state,
        },
      }
    )
  )
  with pytest.raises(ValueError):
    runner.load(str(path))
  assert runner.alg.payload == original
  assert runner.current_learning_iteration == 0


def test_caption_distinguishes_bc_from_ppo_without_importing_renderer():
  tree = ast.parse(
    (ROOT / "skateboard/tools/board_handoff/replay_video.py").read_text()
  )
  node = next(
    item
    for item in tree.body
    if isinstance(item, ast.FunctionDef) and item.name == "_caption_lines"
  )
  namespace = {}
  exec(
    compile(ast.Module(body=[node], type_ignores=[]), "isolated_caption", "exec"),
    namespace,
  )
  bundle = SimpleNamespace(
    metadata={
      "input_provenance": {
        "mount_training_state": _recorded(),
        "rider": {"label": "v6"},
      }
    },
    trace=[],
    report={"passed": False},
    manifest={},
    states={"control_time_s": [0.0]},
  )
  lines = "\n".join(namespace["_caption_lines"](bundle, 0))
  assert "BC warm-start candidate" in lines
  assert "actor updates=500 (PPO)" in lines
  assert "BC optimizer steps=13" in lines
