"""Pure reset-profile migration tests: no models, tensors, or simulation.

Run with --noconftest to avoid unrelated simulator fixtures.
"""

from __future__ import annotations

import builtins
import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "src/mjlab/tasks/pupper_skate"


@pytest.fixture
def api(monkeypatch):
  original_import = builtins.__import__

  def guarded_import(name, *args, **kwargs):
    if name.split(".")[0] in {"torch", "numpy", "mujoco", "warp", "rsl_rl"}:
      raise AssertionError(f"Pure reset-profile validation imported {name}")
    return original_import(name, *args, **kwargs)

  monkeypatch.setattr(builtins, "__import__", guarded_import)
  loaded = {}
  for short in ("board_reset_profile", "board_reset_provenance"):
    name = f"mjlab.tasks.pupper_skate.{short}"
    spec = importlib.util.spec_from_file_location(name, SOURCE / f"{short}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    loaded[short] = module
  return loaded["board_reset_provenance"], loaded["board_reset_profile"].reset_profile()


def _state(total=2000, since=34, sha="a" * 64):
  return {
    "actor_updates_completed": total,
    "actor_updates_since_load": since,
    "source_checkpoint_sha256": sha,
    "bc_optimizer_steps_completed": 2000,
  }


def _migration(api):
  module, profile = api
  pin = module.PROFILE_ANCESTRY["checkpoint_sha256"]
  adapter = module.ResetProfileProvenance(
    profile, allow_profile_migration=True, checkpoint_sha256=pin
  )
  adapter.accept_load(
    adapter.prepare_load({}, _state(), False, actual_sha256=pin), False
  )
  return adapter, pin


def _saved(api, total=2500, since=500):
  module, _ = api
  adapter, pin = _migration(api)
  state = _state(total, since, pin)
  return adapter.infos(state), state


def test_initial_migration_never_relabels_the_inherited_2000_updates(api):
  module, profile = api
  adapter, pin = _migration(api)
  initial = adapter.infos(_state(2000, 0, pin))[module.PROFILE_KEY]
  assert adapter.load_accepted and adapter.loaded is None
  assert initial["configured_profile"] == profile
  assert initial["last_ppo_profile"] is initial["source_last_ppo_profile"] is None
  assert initial["profile_ppo_updates"] == {
    "legacy_reset": 2000,
    "near_goal_80_10_10_v1": 0,
  }
  assert initial["profile_ancestry"] == module.PROFILE_ANCESTRY
  final = adapter.infos(_state(2500, 500, pin))[module.PROFILE_KEY]
  assert final["last_ppo_profile"] == profile
  assert final["source_last_ppo_profile"] is None
  assert final["profile_ppo_updates"][module.PROFILE_NAME] == 500
  assert json.loads(json.dumps(final)) == final


def test_preemption_and_config_free_export_keep_cumulative_profile_lineage(api):
  module, profile = api
  saved, original = _saved(api, total=2200, since=200)
  resume_sha = "b" * 64
  resumed = module.ResetProfileProvenance(profile, checkpoint_sha256=resume_sha)
  resumed.accept_load(
    resumed.prepare_load(saved, original, False, actual_sha256=resume_sha), False
  )
  final_state = _state(2500, 300, resume_sha)
  final = resumed.infos(final_state)
  value = final[module.PROFILE_KEY]
  assert value["profile_ppo_updates"] == {
    "legacy_reset": 2000,
    module.PROFILE_NAME: 500,
  }
  assert value["last_ppo_profile"] == value["source_last_ppo_profile"] == profile
  exported = module.ResetProfileProvenance()
  export_sha = "c" * 64
  exported.accept_load(
    exported.prepare_load(final, final_state, True, actual_sha256=export_sha), True
  )
  result = exported.infos(_state(2500, 0, export_sha))[module.PROFILE_KEY]
  assert exported.configured is None
  assert result["configured_profile"] == result["last_ppo_profile"] == profile
  assert result["source_last_ppo_profile"] == profile
  assert result["actor_updates_since_load"] == 0
  assert result["profile_ppo_updates"] == value["profile_ppo_updates"]


@pytest.mark.parametrize("candidate", [False, True])
def test_frozen_full_native_probe_retains_loaded_profile_only(api, candidate):
  module, profile = api
  info, state = _saved(api) if candidate else ({}, _state())
  pin = "d" * 64
  probe = module.ResetProfileProvenance(
    profile, checkpoint_sha256=pin, readonly_probe=True
  )
  probe.accept_load(probe.prepare_load(info, state, False, actual_sha256=pin), False)
  post = _state(state["actor_updates_completed"], 0, pin)
  result = probe.infos(post)
  if candidate:
    assert result[module.PROFILE_KEY]["configured_profile"] == profile
    assert result[module.PROFILE_KEY]["profile_ppo_updates"][module.PROFILE_NAME] == 500
  else:
    assert result == {}  # Running the new reset distribution is not training it.
  for total, since in ((post["actor_updates_completed"] + 1, 1), (2001, 0)):
    with pytest.raises(ValueError, match="cannot claim"):
      probe.infos(_state(total, since, pin))


def test_legacy_defaults_and_legacy_export_still_emit_no_profile(api):
  module, _ = api
  legacy = module.ResetProfileProvenance()
  assert legacy.infos(_state(0, 0, None)) == {}
  legacy.accept_load(legacy.prepare_load({}, _state(), False), False)
  assert legacy.infos(_state(2500, 500, "b" * 64)) == {}
  exported = module.ResetProfileProvenance()
  exported.accept_load(exported.prepare_load({}, _state(), True), True)
  assert exported.infos(_state(2000, 0)) == {}


def test_profiled_partial_export_requires_actual_source_sha(api):
  module, _ = api
  info, state = _saved(api)
  exported = module.ResetProfileProvenance()
  with pytest.raises(ValueError, match="actual checkpoint SHA"):
    exported.prepare_load(info, state, True)
  assert not exported.load_accepted


@pytest.mark.parametrize(
  "fault",
  ["no_opt", "wrong_pin", "wrong_total", "wrong_bc", "partial", "repeat"],
)
def test_unselected_or_repeated_migrations_are_rejected(api, fault):
  module, profile = api
  pin = module.PROFILE_ANCESTRY["checkpoint_sha256"]
  info, state, partial, actual = {}, _state(), False, pin
  adapter = module.ResetProfileProvenance(
    profile, checkpoint_sha256=pin, allow_profile_migration=fault != "no_opt"
  )
  if fault == "wrong_pin":
    actual = "e" * 64
  if fault == "wrong_total":
    state["actor_updates_completed"] = 1999
  if fault == "wrong_bc":
    state["bc_optimizer_steps_completed"] = True
  if fault == "partial":
    partial = True
  if fault == "repeat":
    info, state = _saved(api)
  with pytest.raises(ValueError):
    adapter.prepare_load(info, state, partial, actual_sha256=actual)
  assert not adapter.load_accepted


@pytest.mark.parametrize(
  "fault",
  ["no_pin", "bad_pin", "no_profile", "probe_migration", "bool_flag"],
)
def test_constructor_requires_explicit_typed_training_or_readonly_mode(api, fault):
  module, profile = api
  kw = {"checkpoint_sha256": "a" * 64}
  if fault == "no_pin":
    kw = {}
  if fault == "bad_pin":
    kw["checkpoint_sha256"] = "not a SHA"
  if fault == "no_profile":
    profile = None
    kw["allow_profile_migration"] = True
  if fault == "probe_migration":
    kw.update(readonly_probe=True, allow_profile_migration=True)
  if fault == "bool_flag":
    kw["readonly_probe"] = 1
  with pytest.raises(ValueError):
    module.ResetProfileProvenance(profile, **kw)


def test_frozen_probe_requires_full_native_and_export_requires_no_configuration(api):
  module, profile = api
  pin = "a" * 64
  probe = module.ResetProfileProvenance(
    profile, checkpoint_sha256=pin, readonly_probe=True
  )
  with pytest.raises(ValueError, match="complete native"):
    probe.prepare_load({}, _state(), True, actual_sha256=pin)
  info, state = _saved(api)
  configured = module.ResetProfileProvenance(profile, checkpoint_sha256=pin)
  with pytest.raises(ValueError, match="actor-only"):
    configured.prepare_load(info, state, True, actual_sha256=pin)
  with pytest.raises(ValueError, match="same explicit"):
    module.ResetProfileProvenance().prepare_load(info, state, False)


@pytest.mark.parametrize(
  "fault",
  [
    "unknown",
    "version",
    "probability",
    "bool_count",
    "count",
    "ancestry",
    "source_sha",
    "since",
    "source_profile",
    "last_profile",
    "missing_profile",
  ],
)
def test_corrupt_profile_metadata_cannot_claim_a_different_training_history(api, fault):
  module, _ = api
  info, state = _saved(api)
  value = copy.deepcopy(info[module.PROFILE_KEY])
  if fault == "unknown":
    value["new_field"] = True
  if fault == "version":
    value["schema_version"] = True
  if fault == "probability":
    value["configured_profile"]["probabilities"][0] = 0.79
  if fault == "bool_count":
    value["profile_ppo_updates"][module.PROFILE_NAME] = True
  if fault == "count":
    value["profile_ppo_updates"]["legacy_reset"] = 1999
  if fault == "ancestry":
    value["profile_ancestry"]["proof_sha256"] = "a" * 64
  if fault == "source_sha":
    value["source_checkpoint_sha256"] = "b" * 64
  if fault == "since":
    value["actor_updates_since_load"] = True
  if fault == "source_profile":
    value["source_last_ppo_profile"] = value["configured_profile"]
  if fault == "last_profile":
    value["last_ppo_profile"] = None
  if fault == "missing_profile":
    value["configured_profile"] = None
  with pytest.raises(ValueError):
    module.validate_reset_profile_provenance(value, state)


def test_zero_profile_updates_cannot_claim_profile_training_or_be_forged_before_load(
  api,
):
  module, profile = api
  pin = module.PROFILE_ANCESTRY["checkpoint_sha256"]
  uninitialized = module.ResetProfileProvenance(profile, checkpoint_sha256=pin)
  with pytest.raises(ValueError, match="native load first"):
    uninitialized.infos(_state(2000, 0, pin))
  with pytest.raises(ValueError, match="validated native"):
    uninitialized.accept_load(None, False)
  adapter, pin = _migration(api)
  state = _state(2000, 0, pin)
  value = adapter.infos(state)[module.PROFILE_KEY]
  value["last_ppo_profile"] = value["source_last_ppo_profile"] = profile
  with pytest.raises(ValueError):
    module.validate_reset_profile_provenance(value, state)
  with pytest.raises(ValueError, match="source SHA"):
    adapter.infos(_state(2500, 500, "c" * 64))


def test_loaded_profile_and_returned_metadata_are_independent_copies(api):
  module, profile = api
  info, original = _saved(api)
  pin = "d" * 64
  adapter = module.ResetProfileProvenance(profile, checkpoint_sha256=pin)
  loaded = adapter.prepare_load(info, original, False, actual_sha256=pin)
  adapter.accept_load(loaded, False)
  info[module.PROFILE_KEY]["profile_ppo_updates"][module.PROFILE_NAME] = -1
  loaded["profile_ppo_updates"][module.PROFILE_NAME] = -2
  value = adapter.infos(_state(2501, 1, pin))[module.PROFILE_KEY]
  value["profile_ppo_updates"][module.PROFILE_NAME] = -3
  assert (
    adapter.infos(_state(2501, 1, pin))[module.PROFILE_KEY]["profile_ppo_updates"][
      module.PROFILE_NAME
    ]
    == 501
  )
