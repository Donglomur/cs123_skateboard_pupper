"""Pure migration, preemption, export and CLI checks; no native model loads."""

import hashlib
from copy import deepcopy

import pytest
from test_mount_training_constraints import _tool

from mjlab.tasks.pupper_skate.board_aware_objective import (
  GROUND_MIGRATION_ANCESTRY,
  OBJECTIVE_VERSION,
  READINESS_KEY,
  ReadinessObjectiveProvenance,
  readiness_objective,
  validate_readiness_provenance,
)
from mjlab.tasks.pupper_skate.board_ground_landing import ground_landing_objective

cli = _tool("train_board_mount")
PIN = GROUND_MIGRATION_ANCESTRY["checkpoint_sha256"]
SOURCE = "f75c17a712a3ceb15cd038235ced3113a7ff956a74c0c1e08a5ba07eed756c22"


def state(total=2000, since=34, sha=SOURCE):
  return {
    "actor_updates_completed": total,
    "actor_updates_since_load": since,
    "source_checkpoint_sha256": sha,
    "bc_optimizer_steps_completed": 2000,
  }


def selected_input():
  v1 = readiness_objective(2.0)
  return {
    READINESS_KEY: {
      "schema_version": 1,
      "configured_objective": v1,
      "last_ppo_objective": v1,
      "source_last_ppo_objective": v1,
      "source_checkpoint_sha256": SOURCE,
      "actor_updates_since_load": 34,
    }
  }


def migration():
  return ReadinessObjectiveProvenance(
    ground_landing_objective(), allow_v1_migration=True, checkpoint_sha256=PIN
  )


def test_selected_preempted_v1_migrates_only_explicitly_and_nonretroactively():
  adapter = migration()
  loaded = adapter.prepare_load(selected_input(), state(), False, actual_sha256=PIN)
  adapter.accept_load(loaded, False)
  value = adapter.infos(state(2000, 0, PIN))[READINESS_KEY]
  assert value["configured_objective"] == ground_landing_objective()
  assert (
    value["last_ppo_objective"]
    == value["source_last_ppo_objective"]
    == readiness_objective(2)
  )
  assert value["objective_ppo_updates"] == {
    "physical_legacy": 1500,
    OBJECTIVE_VERSION: 500,
    ground_landing_objective()["version"]: 0,
  }
  assert value["objective_ancestry"] == GROUND_MIGRATION_ANCESTRY
  final = adapter.infos(state(2500, 500, PIN))[READINESS_KEY]
  assert final["last_ppo_objective"] == ground_landing_objective()
  assert final["source_last_ppo_objective"] == readiness_objective(2)
  assert final["objective_ppo_updates"][ground_landing_objective()["version"]] == 500


@pytest.mark.parametrize(
  "fault",
  [
    "no_opt",
    "wrong_sha",
    "partial",
    "missing",
    "wrong_lambda",
    "fake_uninterrupted",
    "wrong_total",
    "wrong_bc",
  ],
)
def test_migration_rejects_unselected_or_partial_state(fault):
  adapter, info, counts, actual, partial = (
    migration(),
    selected_input(),
    state(),
    PIN,
    False,
  )
  if fault == "no_opt":
    adapter = ReadinessObjectiveProvenance(
      ground_landing_objective(), checkpoint_sha256=PIN
    )
  if fault == "wrong_sha":
    actual = "a" * 64
  if fault == "partial":
    partial = True
  if fault == "missing":
    info = {}
  if fault == "wrong_lambda":
    info[READINESS_KEY]["configured_objective"] = readiness_objective(0)
  if fault == "fake_uninterrupted":
    info[READINESS_KEY]["actor_updates_since_load"] = counts[
      "actor_updates_since_load"
    ] = 500
    info[READINESS_KEY]["source_last_ppo_objective"] = None
  if fault == "wrong_total":
    counts["actor_updates_completed"] = 1999
  if fault == "wrong_bc":
    counts["bc_optimizer_steps_completed"] = 0
  with pytest.raises(ValueError):
    adapter.prepare_load(info, counts, partial, actual_sha256=actual)


def test_v2_preemption_and_standalone_export_preserve_cumulative_ancestry():
  initial = migration()
  initial.accept_load(
    initial.prepare_load(selected_input(), state(), False, actual_sha256=PIN), False
  )
  saved_state = state(2200, 200, PIN)
  saved = initial.infos(saved_state)
  resume_sha = "b" * 64
  resumed = ReadinessObjectiveProvenance(
    ground_landing_objective(), checkpoint_sha256=resume_sha
  )
  resumed.accept_load(
    resumed.prepare_load(saved, saved_state, False, actual_sha256=resume_sha), False
  )
  final_state = state(2500, 300, resume_sha)
  final = resumed.infos(final_state)
  assert (
    final[READINESS_KEY]["objective_ppo_updates"][ground_landing_objective()["version"]]
    == 500
  )
  assert final[READINESS_KEY]["source_last_ppo_objective"] == ground_landing_objective()
  export = ReadinessObjectiveProvenance()
  export.accept_load(export.prepare_load(final, final_state, True), True)
  exported = export.infos(state(2500, 0, "c" * 64))[READINESS_KEY]
  assert exported["actor_updates_since_load"] == 0
  assert (
    exported["objective_ppo_updates"] == final[READINESS_KEY]["objective_ppo_updates"]
  )
  assert (
    exported["configured_objective"]
    == exported["last_ppo_objective"]
    == exported["source_last_ppo_objective"]
    == ground_landing_objective()
  )
  with pytest.raises(ValueError):
    migration().prepare_load(final, final_state, False, actual_sha256=PIN)


@pytest.mark.parametrize(
  "fault", ["recipe", "count", "ancestry", "schema", "floatcount", "retroactive_source"]
)
def test_v2_exact_recipe_and_ancestry_cannot_be_relabelled(fault):
  adapter = migration()
  adapter.accept_load(
    adapter.prepare_load(selected_input(), state(), False, actual_sha256=PIN), False
  )
  final_state = state(2500, 500, PIN)
  value = deepcopy(adapter.infos(final_state)[READINESS_KEY])
  if fault == "recipe":
    value["configured_objective"]["ground_foot_target_xy_m"][0][0] += 1e-8
  if fault == "count":
    value["objective_ppo_updates"][OBJECTIVE_VERSION] = 499
  if fault == "ancestry":
    value["objective_ancestry"]["proof_sha256"] = "a" * 64
  if fault == "schema":
    value["schema_version"] = 1
  if fault == "floatcount":
    value["objective_ppo_updates"][OBJECTIVE_VERSION] = 500.0
  if fault == "retroactive_source":
    value["source_last_ppo_objective"] = ground_landing_objective()
  with pytest.raises(ValueError):
    validate_readiness_provenance(value, final_state)


def test_schema1_cannot_hide_v2_lineage_and_zero_v2_is_not_training():
  source = selected_input()[READINESS_KEY]
  source["last_ppo_objective"] = source["source_last_ppo_objective"] = (
    ground_landing_objective()
  )
  source["actor_updates_since_load"] = 0
  with pytest.raises(ValueError):
    validate_readiness_provenance(source, state(2000, 0))
  adapter = migration()
  adapter.accept_load(
    adapter.prepare_load(selected_input(), state(), False, actual_sha256=PIN), False
  )
  counts = state(2000, 0, PIN)
  value = adapter.infos(counts)[READINESS_KEY]
  value["last_ppo_objective"] = value["source_last_ppo_objective"] = (
    ground_landing_objective()
  )
  with pytest.raises(ValueError):
    validate_readiness_provenance(value, counts)


def test_cli_requires_pinned_native_and_retains_legacy_defaults(tmp_path):
  path = tmp_path / "sentinel.pt"
  path.write_bytes(b"plain non-native test sentinel")
  sha = hashlib.sha256(path.read_bytes()).hexdigest()
  base = [
    "--stage=floor_free",
    "--output-dir",
    str(tmp_path / "output"),
    "--checkpoint",
    str(path),
  ]
  assert not cli.parse_args(base).ground_landing_objective
  selected = base + [
    "--readiness-objective",
    "--readiness-pose-lambda=2",
    "--ground-landing-objective",
    "--checkpoint-sha256",
    sha,
  ]
  assert cli.parse_args(
    selected + ["--allow-readiness-v1-migration"]
  ).allow_readiness_v1_migration
  for extra in (
    ["--from-scratch"],
    ["--action-std=.1"],
    ["--learning-rate=.0003"],
    ["--checkpoint-sha256", "a" * 64],
  ):
    with pytest.raises(SystemExit):
      cli.parse_args(selected + extra)
  with pytest.raises(SystemExit):
    cli.parse_args(base + ["--ground-landing-objective"])


def test_runner_rejects_hash_before_any_deserialization(tmp_path, monkeypatch):
  import torch
  from test_board_mount_readiness_objective import _bare_runner

  path = tmp_path / "sentinel.pt"
  path.write_bytes(b"not a native checkpoint")
  runner = _bare_runner()
  runner._board_readiness = migration()
  monkeypatch.setattr(
    torch,
    "load",
    lambda *args, **kwargs: pytest.fail("must not deserialize mismatched input"),
  )
  with pytest.raises(ValueError, match="SHA"):
    runner.load(str(path))


@pytest.mark.parametrize("override", [None, "action_std", "learning_rate_override"])
def test_exact_ground_configuration_reaches_native_runner_without_model_construction(
  monkeypatch, override
):
  from dataclasses import asdict
  from types import SimpleNamespace

  from mjlab.rl.runner import MjlabOnPolicyRunner
  from mjlab.tasks.pupper_skate import board_aware_rl
  from mjlab.tasks.pupper_skate.mdp.mount_ground_landing import (
    configure_ground_landing_objective,
  )
  from mjlab.tasks.registry import load_env_cfg

  task = cli.STAGES["floor_free"]
  cfg, contract = cli.configure_training_constraints(load_env_cfg(task), task)
  cfg, recipe = configure_ground_landing_objective(cfg, gamma=0.99)
  agent = asdict(board_aware_rl.board_aware_mount_runner_cfg("floor_free"))
  agent.update(
    mount_training_contract=contract,
    board_mount_readiness_objective=recipe,
    readiness_checkpoint_sha256=PIN,
    allow_readiness_v1_migration=True,
  )
  if override is not None:
    agent[override] = 0.1

  class BeforeAnyModel(RuntimeError):
    pass

  def stop_before_models(*args, **kwargs):
    raise BeforeAnyModel

  monkeypatch.setattr(MjlabOnPolicyRunner, "__init__", stop_before_models)
  monkeypatch.setattr(board_aware_rl, "board_aware_checkpoint_contract", lambda raw: {})
  with pytest.raises(BeforeAnyModel if override is None else ValueError):
    board_aware_rl.BoardAwareMountOnPolicyRunner(
      SimpleNamespace(unwrapped=SimpleNamespace(cfg=cfg)), agent
    )


def test_ground_learning_cannot_start_before_full_native_load():
  from test_board_mount_readiness_objective import _bare_runner

  runner = _bare_runner()
  runner._board_readiness = migration()
  with pytest.raises(RuntimeError, match="full native load"):
    runner.learn(1)
