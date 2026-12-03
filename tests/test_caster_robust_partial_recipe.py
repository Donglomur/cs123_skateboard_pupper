"""Pure selection-contract tests; every dose here is synthetic metadata only."""

from __future__ import annotations

import copy
import hashlib
import json

import pytest
from skateboard.caster_mount.robust_partial_recipe import (
  CONTRACT,
  EXPLORATORY_CONTRACT,
  EXPLORATORY_RECIPE,
  RECIPE,
  load_partial_selection,
  load_training_selection,
  partial_mode_configuration,
  selected_mode_configuration,
  validate_partial_selection,
  validate_training_selection,
)


def selected():
  return {
    "contract": CONTRACT,
    "recipe": RECIPE,
    "inputs": {
      "base_checkpoint_sha256": "a" * 64,
      "anchor_sha256": "b" * 64,
      "entry_bank_sha256": "c" * 64,
    },
    "seed": 42,
    "anchor_seed": 4401,
    "algorithm": {
      "steps_per_env": 24,
      "actor_hidden_dims": [384, 256, 256],
      "fixed_raw_std": 0.005,
      "actor_lr": 2e-6,
      "critic_lr": 1e-3,
      "anchor_coefficient": 100,
      "anchor_batch_size": 256,
      "replay_strata": {"nominal_uniform": 96, "nominal_critical": 96, "legacy": 64},
      "entropy_coef": 0,
      "clip_param": 0.1,
      "gamma": 0.995,
      "max_grad_norm": 0.5,
    },
    "preflight": {
      "num_envs": 4,
      "total_updates": 2,
      "critic_warmup_updates": 1,
      "max_seconds": 17,
      "checkpoints": [0, 2],
    },
    "training": None,
  }


def training_config():
  return {
    "num_envs": 8,
    "total_updates": 5,
    "critic_warmup_updates": 2,
    "max_seconds": 31.5,
    "checkpoints": [0, 2, 5],
  }


def test_preflight_only_selection_does_not_authorize_or_default_training():
  source = selected()
  before = copy.deepcopy(source)
  validated = validate_partial_selection(source)
  assert validated["training"] is None
  assert partial_mode_configuration(validated, "preflight") == source["preflight"]
  with pytest.raises(
    ValueError, match="partial_reverse_v1 training dose has not been selected"
  ):
    partial_mode_configuration(validated, "training")
  validated["preflight"]["checkpoints"].append(100)
  validated["algorithm"]["actor_hidden_dims"][0] = 1
  validated["inputs"]["anchor_sha256"] = "d" * 64
  assert source == before


def test_explicit_training_selection_has_no_old_v2_budget_or_preflight_fallback():
  source = selected()
  source["preflight"] = None
  source["training"] = training_config()
  normalized = validate_partial_selection(source)
  assert normalized["training"] == training_config()
  assert partial_mode_configuration(normalized, "training") == training_config()
  with pytest.raises(ValueError, match="preflight dose has not been selected"):
    partial_mode_configuration(normalized, "preflight")


def test_both_modes_selected_independently():
  source = selected()
  source["training"] = training_config()
  assert partial_mode_configuration(source, "preflight")["total_updates"] == 2
  assert partial_mode_configuration(source, "training")["total_updates"] == 5


def test_neither_mode_selected_is_invalid():
  source = selected()
  source["preflight"] = None
  with pytest.raises(ValueError, match="at least one mode"):
    validate_partial_selection(source)


@pytest.mark.parametrize("mode", [None, "", "train", "goal_reverse_v2", True])
def test_unknown_mode_cannot_alias_selected_work(mode):
  with pytest.raises(ValueError, match="mode must be"):
    partial_mode_configuration(selected(), mode)


@pytest.mark.parametrize(
  "key,value",
  [
    ("contract", "other"),
    ("recipe", "goal_reverse_v2"),
    ("seed", True),
    ("seed", -1),
    ("seed", 42.0),
    ("anchor_seed", False),
    ("anchor_seed", -1),
  ],
)
def test_selection_identity_and_seed_types_are_strict(key, value):
  source = selected()
  source[key] = value
  with pytest.raises(ValueError):
    validate_partial_selection(source)


@pytest.mark.parametrize(
  "location", ["top", "inputs", "algorithm", "preflight", "training", "replay_strata"]
)
@pytest.mark.parametrize("extra", [False, True])
def test_missing_or_extra_fields_are_rejected_at_each_exact_schema(location, extra):
  source = selected()
  source["training"] = training_config()
  obj = (
    source
    if location == "top"
    else source["algorithm"]["replay_strata"]
    if location == "replay_strata"
    else source[location]
  )
  if extra:
    obj["unselected"] = 1
  else:
    del obj[next(iter(obj))]
  with pytest.raises(ValueError, match="exactly"):
    validate_partial_selection(source)


@pytest.mark.parametrize("value", [None, "a" * 63, "A" * 64, "g" * 64, 12])
def test_input_hashes_are_complete_lowercase_sha256(value):
  source = selected()
  source["inputs"]["entry_bank_sha256"] = value
  with pytest.raises(ValueError, match="SHA256"):
    validate_partial_selection(source)


@pytest.mark.parametrize(
  "key,value",
  [
    ("steps_per_env", 25),
    ("steps_per_env", 24.0),
    ("actor_hidden_dims", [384, 256]),
    ("actor_hidden_dims", [384.0, 256, 256]),
    ("fixed_raw_std", 0.01),
    ("actor_lr", 1e-6),
    ("critic_lr", 2e-3),
    ("anchor_coefficient", 0),
    ("anchor_batch_size", 128),
    ("entropy_coef", False),
    ("entropy_coef", 0.1),
    ("clip_param", float("nan")),
    ("gamma", float("inf")),
    ("max_grad_norm", -0.5),
  ],
)
def test_algorithm_changes_or_boolean_numeric_aliases_are_rejected(key, value):
  source = selected()
  source["algorithm"][key] = value
  with pytest.raises(ValueError):
    validate_partial_selection(source)


def test_replay_strata_cannot_change_even_when_total_is_preserved():
  source = selected()
  source["algorithm"]["replay_strata"].update(nominal_uniform=95, nominal_critical=97)
  with pytest.raises(ValueError, match="fixes replay_strata"):
    validate_partial_selection(source)


@pytest.mark.parametrize(
  "key,value",
  [
    ("num_envs", 8),
    ("total_updates", 3),
    ("critic_warmup_updates", 0),
    ("checkpoints", [0, 1, 2]),
  ],
)
def test_preflight_shape_is_fixed_and_cannot_become_an_extra_experiment(key, value):
  source = selected()
  source["preflight"][key] = value
  with pytest.raises(ValueError):
    validate_partial_selection(source)


@pytest.mark.parametrize(
  "key,value",
  [
    ("num_envs", True),
    ("num_envs", 0),
    ("num_envs", 8.0),
    ("total_updates", False),
    ("total_updates", 0),
    ("total_updates", 5.0),
    ("critic_warmup_updates", True),
    ("critic_warmup_updates", -1),
    ("critic_warmup_updates", 5),
    ("max_seconds", True),
    ("max_seconds", 0),
    ("max_seconds", -1),
    ("max_seconds", float("nan")),
    ("max_seconds", float("inf")),
    ("max_seconds", 10**1000),
    ("checkpoints", [0, 5]),
    ("checkpoints", [0, 2, 2, 5]),
    ("checkpoints", [5, 2, 0]),
    ("checkpoints", [0, 2, 6]),
    ("checkpoints", [False, 2, 5]),
    ("checkpoints", [0, 2.0, 5]),
    ("checkpoints", []),
    ("checkpoints", (0, 2, 5)),
  ],
)
def test_training_dose_and_checkpoints_are_explicit_and_strict(key, value):
  source = selected()
  source["training"] = training_config()
  source["training"][key] = value
  with pytest.raises(ValueError):
    validate_partial_selection(source)


def test_zero_critic_warmup_is_explicitly_supported_for_training():
  source = selected()
  source["training"] = training_config()
  source["training"].update(critic_warmup_updates=0, checkpoints=[0, 5])
  assert partial_mode_configuration(source, "training")["critic_warmup_updates"] == 0


def test_load_selection_pins_original_bytes_before_normalization(tmp_path):
  path = tmp_path / "synthetic-selection.json"
  payload = json.dumps(selected(), indent=3).encode()
  path.write_bytes(payload)
  expected = hashlib.sha256(payload).hexdigest()
  normalized, actual = load_partial_selection(path, expected)
  assert normalized == selected()
  assert actual == expected
  path.write_bytes(payload + b"\n")
  with pytest.raises(ValueError, match="SHA256 mismatch"):
    load_partial_selection(path, expected)


def test_invalid_expected_hash_is_rejected_before_opening_path(tmp_path):
  with pytest.raises(ValueError, match="SHA256"):
    load_partial_selection(tmp_path / "absent.json", "not a hash")


@pytest.mark.parametrize(
  "payload",
  [
    '{"recipe": "partial_reverse_v1", "recipe": "partial_reverse_v1"}',
    '{"inputs":{"anchor_sha256":"a","anchor_sha256":"b"}}',
  ],
)
def test_duplicate_json_keys_rejected_even_when_file_hash_matches(tmp_path, payload):
  path = tmp_path / "duplicate.json"
  path.write_text(payload)
  with pytest.raises(ValueError, match="Duplicate selection JSON key"):
    load_partial_selection(path, hashlib.sha256(path.read_bytes()).hexdigest())


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity", "1e999"])
def test_nonfinite_json_numbers_rejected_even_when_file_hash_matches(tmp_path, token):
  path = tmp_path / "nonfinite.json"
  payload = json.dumps(selected()).replace(
    '"max_seconds": 17', '"max_seconds": ' + token
  )
  path.write_text(payload)
  with pytest.raises(ValueError, match="finite"):
    load_partial_selection(path, hashlib.sha256(path.read_bytes()).hexdigest())


def exploratory_selection(variant="baseline"):
  source = selected()
  source.update(
    contract=EXPLORATORY_CONTRACT, recipe=EXPLORATORY_RECIPE, reward_variant=variant
  )
  return source


@pytest.mark.parametrize("variant", ["baseline", "fl_acquisition_v1"])
def test_generic_api_keeps_exploratory_identity_reward_and_unselected_training(
  variant, tmp_path
):
  source = exploratory_selection(variant)
  normalized = validate_training_selection(source)
  assert normalized == source
  assert selected_mode_configuration(normalized, "preflight")["total_updates"] == 2
  with pytest.raises(
    ValueError, match="exploratory_early_v1 training dose has not been selected"
  ):
    selected_mode_configuration(normalized, "training")
  path = tmp_path / "synthetic-exploratory.json"
  path.write_text(json.dumps(source))
  sha = hashlib.sha256(path.read_bytes()).hexdigest()
  assert load_training_selection(path, sha) == (source, sha)
  with pytest.raises(ValueError, match="Partial selection API"):
    load_partial_selection(path, sha)
  with pytest.raises(ValueError, match="Partial selection API"):
    validate_partial_selection(source)
  with pytest.raises(ValueError, match="Partial selection API"):
    partial_mode_configuration(source, "preflight")


@pytest.mark.parametrize("variant", [None, False, "", "unknown", "baseline_default"])
def test_exploratory_reward_choice_cannot_be_inferred(variant):
  with pytest.raises(ValueError, match="reward_variant"):
    validate_training_selection(exploratory_selection(variant))


def test_exploratory_recipe_cannot_use_partial_contract_or_omit_reward():
  source = exploratory_selection()
  source["contract"] = CONTRACT
  with pytest.raises(ValueError, match="contract/recipe"):
    validate_training_selection(source)
  source["contract"] = EXPLORATORY_CONTRACT
  del source["reward_variant"]
  with pytest.raises(ValueError, match="exactly"):
    validate_training_selection(source)


def test_partial_contract_does_not_gain_reward_override_from_generic_api():
  source = selected()
  source["reward_variant"] = "fl_acquisition_v1"
  with pytest.raises(ValueError, match="exactly"):
    validate_training_selection(source)


def test_exploratory_production_dose_remains_exactly_explicit():
  source = exploratory_selection("fl_acquisition_v1")
  source["training"] = training_config()
  assert selected_mode_configuration(source, "training") == training_config()
  assert validate_training_selection(source)["algorithm"] == selected()["algorithm"]
