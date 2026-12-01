"""Reset-selection tensor/config tests; fake entities perform no physics."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from test_board_mount_curriculum import _reset_env

from mjlab.asset_zoo.robots.mini_cruiser.skateboard_constants import (
  SkateboardParams,
  get_skateboard_cfg,
)
from mjlab.tasks.pupper_skate.board_reset_profile import (
  reset_profile,
  validate_reset_profile,
)
from mjlab.tasks.pupper_skate.mdp import mount_curriculum as curriculum
from mjlab.tasks.pupper_skate.pupper_skate_mount_board_env_cfg import (
  pupper_skate_mount_board_env_cfg,
)


def _legacy_reset_before_profile(env, ids, name, fraction):
  """Frozen pre-profile sampler: used only as the RNG/backward-compatibility oracle."""
  stage = curriculum.get_board_mount_stage(name)
  distribution = curriculum.board_mount_start_distribution(name, fraction)
  chosen = torch.full((len(ids),), stage.reset_stage, device=env.device)
  if stage.reset_stage and fraction:
    easier = torch.rand(len(ids), device=env.device) < fraction
    samples = torch.randint(stage.reset_stage, (len(ids),), device=env.device)
    chosen = torch.where(easier, samples, chosen)
  for reset_stage in range(stage.reset_stage + 1):
    component = distribution["components"][reset_stage]
    curriculum._reset_seed(
      env,
      ids[chosen == reset_stage],
      reset_stage,
      component["xy_noise"],
      component["yaw_noise"],
      component["relative_yaw_noise"],
    )


@pytest.mark.parametrize("stage", [item.name for item in curriculum.BOARD_MOUNT_STAGES])
@pytest.mark.parametrize("fraction", [0.0, 0.2, 1.0])
def test_absent_profile_is_bitwise_legacy_for_writes_and_rng(stage, fraction):
  fixed = curriculum.get_board_mount_stage(stage).fixed_board
  expected, actual = _reset_env(fixed), _reset_env(fixed)
  ids = torch.tensor([1, 3])
  torch.manual_seed(10)
  _legacy_reset_before_profile(expected, ids, stage, fraction)
  expected_rng = torch.get_rng_state().clone()
  torch.manual_seed(10)
  curriculum.reset_board_mount_layout(actual, ids, stage, fraction)
  assert torch.equal(torch.get_rng_state(), expected_rng)
  for entity in ("robot", "board"):
    for attribute in ("pose", "velocity"):
      assert torch.equal(
        getattr(actual.scene[entity], attribute),
        getattr(expected.scene[entity], attribute),
      )
    assert torch.equal(
      actual.scene[entity].data.joint_pos, expected.scene[entity].data.joint_pos
    )
  assert not hasattr(actual, "_board_mount_reset_stage")
  assert not hasattr(actual, "_board_mount_reset_counts")


def test_profile_metadata_has_exact_selected_schema_and_detached_copies():
  profile = reset_profile()
  assert profile == {
    "schema_version": 1,
    "name": "near_goal_80_10_10_v1",
    "reset_labels": [0, 1, 2],
    "probabilities": [0.8, 0.1, 0.1],
    "stage": "floor_free",
    "free_board": True,
    "legacy_default_unchanged": True,
    "explicit_profile_native_provenance": True,
    "preempt_resume_requires_exact_profile": True,
    "export_preserves_training_profile_without_modifying_evaluation_reset": True,
  }
  validated = validate_reset_profile(profile)
  profile["probabilities"][0] = 0.1
  assert validated == reset_profile()
  assert validate_reset_profile(None) is None


@pytest.mark.parametrize(
  "change",
  ["name", "probability", "nan", "bool_label", "schema_bool", "extra", "missing"],
)
def test_changed_profile_rejected(change):
  profile = reset_profile()
  if change == "name":
    profile["name"] += "_changed"
  elif change == "probability":
    profile["probabilities"] = [0.1, 0.1, 0.8]
  elif change == "nan":
    profile["probabilities"][0] = float("nan")
  elif change == "bool_label":
    profile["reset_labels"][0] = False
  elif change == "schema_bool":
    profile["schema_version"] = True
  elif change == "extra":
    profile["extra"] = None
  else:
    profile.pop("free_board")
  with pytest.raises(ValueError):
    validate_reset_profile(profile)


def test_profile_changes_only_mixture_and_reports_original_seeds_and_noise():
  old = curriculum.board_mount_start_distribution("floor_free", 0.2)
  new = curriculum.board_mount_start_distribution(
    "floor_free", reset_profile=reset_profile()
  )
  assert [item["probability"] for item in new["components"]] == [0.8, 0.1, 0.1]
  assert new["fixed_board"] is False and new["full_floor_start"] is False
  assert new["reset_profile"] == reset_profile()
  for prior, current in zip(old["components"], new["components"], strict=True):
    prior, current = deepcopy(prior), deepcopy(current)
    prior.pop("probability")
    current.pop("probability")
    assert current == prior
  legacy = curriculum.board_mount_start_distribution("floor_free")
  assert legacy["full_floor_start"] is True and "reset_profile" not in legacy


def test_explicit_sampling_thresholds_labels_counts_and_partial_reset(monkeypatch):
  env = _reset_env(False)
  calls = []
  draws = iter((torch.tensor([0.0, 0.8, 0.9, 0.999]), torch.tensor([0.85, 0.2])))
  monkeypatch.setattr(torch, "rand", lambda count, **kwargs: next(draws))

  def record(raw, ids, stage, *noise):
    calls.append((ids.tolist(), stage, noise))
    # Labels/counters are committed after the existing seed writer returns.
    if len(calls) == 1:
      assert raw._board_mount_reset_stage.tolist() == [-1, -1, -1, -1]
      assert raw._board_mount_reset_counts.tolist() == [0, 0, 0]

  monkeypatch.setattr(curriculum, "_reset_seed", record)
  curriculum.reset_board_mount_layout(
    env, None, "floor_free", reset_profile=reset_profile()
  )
  assert (
    env._board_mount_reset_stage.dtype
    == env._board_mount_reset_counts.dtype
    == torch.int64
  )
  assert env._board_mount_reset_stage.tolist() == [0, 1, 2, 2]
  assert env._board_mount_reset_counts.tolist() == [1, 1, 2]
  assert calls == [
    ([0], 0, (0.003, 0.02, 0.02)),
    ([1], 1, (0.003, 0.02, 0.02)),
    ([2, 3], 2, (0.01, 0.02, 0.05)),
  ]
  curriculum.reset_board_mount_layout(
    env, torch.tensor([0, 3]), "floor_free", reset_profile=reset_profile()
  )
  assert env._board_mount_reset_stage.tolist() == [1, 1, 2, 0]
  assert env._board_mount_reset_counts.tolist() == [2, 2, 2]


def test_profile_sampler_has_exactly_one_uniform_draw_and_counts_constructor_reset(
  monkeypatch,
):
  env = SimpleNamespace(
    scene={"board": SimpleNamespace(is_fixed_base=False)}, device="cpu", num_envs=2048
  )
  monkeypatch.setattr(curriculum, "_reset_seed", lambda *args: None)
  torch.manual_seed(10)
  draws = torch.rand(env.num_envs)
  expected_stage = (draws >= 0.8).long() + (draws >= 0.9).long()
  expected_rng = torch.get_rng_state().clone()
  torch.manual_seed(10)
  curriculum.reset_board_mount_layout(
    env, None, "floor_free", reset_profile=reset_profile()
  )
  assert torch.equal(env._board_mount_reset_stage, expected_stage)
  assert torch.equal(
    env._board_mount_reset_counts, torch.bincount(expected_stage, minlength=3)
  )
  assert torch.equal(torch.get_rng_state(), expected_rng)
  assert int(env._board_mount_reset_counts.sum()) == 2048


@pytest.mark.parametrize(
  "stage,fixed,fraction",
  [
    ("settle_fixed", True, 0.0),
    ("one_foot_fixed", True, 0.0),
    ("floor_fixed", True, 0.0),
    ("floor_free", True, 0.0),
    ("floor_free", False, 0.2),
  ],
)
def test_invalid_profile_stage_model_or_mixture_rejected_before_rng_or_writes(
  stage, fixed, fraction
):
  env = _reset_env(fixed)
  before = torch.get_rng_state().clone()
  with pytest.raises(ValueError):
    curriculum.reset_board_mount_layout(
      env, None, stage, easier_start_fraction=fraction, reset_profile=reset_profile()
    )
  assert torch.equal(torch.get_rng_state(), before)
  assert (env.scene["robot"].pose == -11).all()
  assert not hasattr(env, "_board_mount_reset_stage")


def _profile_config():
  cfg = pupper_skate_mount_board_env_cfg(stage="floor_free")
  cfg.events["reset_mount"].params["reset_profile"] = reset_profile()
  return cfg


def test_live_configuration_binds_profile_without_constructing_a_model():
  cfg = _profile_config()
  curriculum.validate_reset_profile_configuration(cfg, reset_profile())
  with pytest.raises(ValueError):
    curriculum.validate_reset_profile_configuration(cfg, None)
  for stage in curriculum.BOARD_MOUNT_STAGES:
    legacy = pupper_skate_mount_board_env_cfg(stage=stage.name)
    curriculum.validate_reset_profile_configuration(legacy, None)
    with pytest.raises(ValueError):
      curriculum.validate_reset_profile_configuration(legacy, reset_profile())


@pytest.mark.parametrize(
  "change",
  [
    "stage",
    "fraction",
    "noise",
    "profile",
    "factory",
    "parameters",
    "function",
    "mode",
  ],
)
def test_live_profile_configuration_rejects_tampering(change):
  cfg = _profile_config()
  event = cfg.events["reset_mount"]
  if change == "stage":
    event.params["curriculum_stage"] = "floor_fixed"
  elif change == "fraction":
    event.params["easier_start_fraction"] = 0.2
  elif change == "noise":
    event.params["xy_noise"] = 0.0
  elif change == "profile":
    event.params["reset_profile"]["probabilities"] = [0.1, 0.1, 0.8]
  elif change == "factory":
    cfg.scene.entities["board"].spec_fn = curriculum.get_fixed_mount_board_spec
  elif change == "parameters":
    cfg.scene.entities["board"].spec_fn = get_skateboard_cfg(
      SkateboardParams(mass=9.0)
    ).spec_fn
  elif change == "function":
    event.func = lambda *args: None
  else:
    event.mode = "startup"
  with pytest.raises(ValueError):
    curriculum.validate_reset_profile_configuration(cfg, reset_profile())
