"""Exact registry and sampler regressions; no models, FK, or physics."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from test_board_mount_curriculum import _reset_env

from mjlab.tasks.pupper_skate.board_reset_profile import (
  REHEARSAL_PROFILE_NAMES,
  RESET_PROFILE_NAME,
  profile_names,
  reset_profile,
  validate_reset_profile,
)
from mjlab.tasks.pupper_skate.mdp import mount_curriculum as curriculum
from mjlab.tasks.pupper_skate.pupper_skate_mount_board_env_cfg import (
  pupper_skate_mount_board_env_cfg,
)

EXPECTED_PROFILES = (
  ("near_goal_80_10_10_v1", [0.8, 0.1, 0.1]),
  ("floor_rehearsal_10_10_80_v1", [0.1, 0.1, 0.8]),
  ("floor_rehearsal_20_10_70_v1", [0.2, 0.1, 0.7]),
)


def test_supported_names_are_bounded_and_default_recipe_remains_exact():
  assert profile_names() == tuple(name for name, _ in EXPECTED_PROFILES)
  assert REHEARSAL_PROFILE_NAMES == profile_names()[1:]
  assert RESET_PROFILE_NAME == profile_names()[0]
  assert reset_profile() == reset_profile(RESET_PROFILE_NAME)
  assert reset_profile() == {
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


@pytest.mark.parametrize("name,probabilities", EXPECTED_PROFILES)
def test_registry_recipes_only_change_name_and_mixture(name, probabilities):
  expected = reset_profile()
  expected.update(name=name, probabilities=probabilities)
  actual = reset_profile(name)
  assert actual == expected
  assert validate_reset_profile(actual) == expected
  actual["probabilities"][0] = 0.99
  assert reset_profile(name) == expected
  with pytest.raises(ValueError):
    validate_reset_profile(actual)


@pytest.mark.parametrize("name", [None, True, 1, [], "floor_rehearsal_30_10_60_v1"])
def test_registry_rejects_unregistered_or_invalid_names(name):
  with pytest.raises(ValueError):
    reset_profile(name)
  changed = reset_profile()
  changed["name"] = name
  with pytest.raises(ValueError):
    validate_reset_profile(changed)


@pytest.mark.parametrize("name", REHEARSAL_PROFILE_NAMES)
def test_name_does_not_permit_other_profile_probabilities(name):
  changed = reset_profile(name)
  changed["probabilities"] = reset_profile()["probabilities"]
  with pytest.raises(ValueError):
    validate_reset_profile(changed)


@pytest.mark.parametrize("name,probabilities", EXPECTED_PROFILES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_boundaries_and_nextafter_use_python_sum_once_cast(
  name, probabilities, dtype, monkeypatch
):
  # Python cumulative arithmetic is part of the recipe. In float64 the second
  # 20/10/70 boundary is 0.2 + 0.1, not a separately rounded decimal constant.
  first = torch.tensor(probabilities[0], dtype=dtype)
  second = torch.tensor(sum(probabilities[:2]), dtype=dtype)
  negative, positive = (
    torch.tensor(-float("inf"), dtype=dtype),
    torch.tensor(float("inf"), dtype=dtype),
  )
  draws = torch.stack(
    (
      torch.tensor(0.0, dtype=dtype),
      torch.nextafter(first, negative),
      first,
      torch.nextafter(first, positive),
      torch.nextafter(second, negative),
      second,
      torch.nextafter(second, positive),
      torch.nextafter(torch.tensor(1.0, dtype=dtype), negative),
    )
  )
  env = SimpleNamespace(
    scene={"board": SimpleNamespace(is_fixed_base=False)},
    device="cpu",
    num_envs=len(draws),
  )
  random_calls, seed_calls = [], []

  def sample(count, *, device):
    random_calls.append((count, device))
    return draws.clone()

  monkeypatch.setattr(torch, "rand", sample)
  monkeypatch.setattr(
    curriculum,
    "_reset_seed",
    lambda raw, ids, stage, *noise: seed_calls.append((ids.tolist(), stage, noise)),
  )
  curriculum.reset_board_mount_layout(
    env, None, "floor_free", reset_profile=reset_profile(name)
  )
  assert env._board_mount_reset_stage.tolist() == [0, 0, 1, 1, 1, 2, 2, 2]
  assert env._board_mount_reset_counts.tolist() == [2, 3, 3]
  assert random_calls == [(8, "cpu")]
  assert seed_calls == [
    ([0, 1], 0, (0.003, 0.02, 0.02)),
    ([2, 3, 4], 1, (0.003, 0.02, 0.02)),
    ([5, 6, 7], 2, (0.01, 0.02, 0.05)),
  ]
  if name == RESET_PROFILE_NAME and dtype == torch.float32:
    # This exact-boundary case would fail with torch.float32.cumsum.
    assert second != torch.tensor(probabilities, dtype=dtype).cumsum(0)[1]


@pytest.mark.parametrize("name,probabilities", EXPECTED_PROFILES)
@pytest.mark.parametrize("seed", [0, 10])
def test_seeded_sampling_uses_one_draw_and_actual_named_probabilities(
  name, probabilities, seed, monkeypatch
):
  env = SimpleNamespace(
    scene={"board": SimpleNamespace(is_fixed_base=False)}, device="cpu", num_envs=2048
  )
  monkeypatch.setattr(curriculum, "_reset_seed", lambda *args: None)
  torch.manual_seed(seed)
  draws = torch.rand(env.num_envs)
  expected = (draws >= probabilities[0]).long() + (
    draws >= sum(probabilities[:2])
  ).long()
  expected_rng = torch.get_rng_state().clone()
  torch.manual_seed(seed)
  curriculum.reset_board_mount_layout(
    env, None, "floor_free", reset_profile=reset_profile(name)
  )
  assert torch.equal(env._board_mount_reset_stage, expected)
  assert torch.equal(
    env._board_mount_reset_counts, torch.bincount(expected, minlength=3)
  )
  assert torch.equal(torch.get_rng_state(), expected_rng)


def _old_near_goal_reset(env, ids):
  """Frozen v13 near-goal sampler, including the original literal boundaries."""
  draws = torch.rand(len(ids), device=env.device)
  chosen = torch.bucketize(draws, draws.new_tensor((0.8, 0.9)), right=True)
  distribution = curriculum.board_mount_start_distribution(
    "floor_free", reset_profile=reset_profile()
  )
  for stage in range(3):
    component = distribution["components"][stage]
    curriculum._reset_seed(
      env,
      ids[chosen == stage],
      stage,
      component["xy_noise"],
      component["yaw_noise"],
      component["relative_yaw_noise"],
    )
  return chosen


@pytest.mark.parametrize("seed", [0, 10, 31])
def test_near_goal_seeded_writes_and_rng_remain_bitwise_v13(seed):
  expected, actual = _reset_env(False), _reset_env(False)
  ids = torch.arange(4)
  torch.manual_seed(seed)
  expected_labels = _old_near_goal_reset(expected, ids)
  expected_rng = torch.get_rng_state().clone()
  torch.manual_seed(seed)
  curriculum.reset_board_mount_layout(
    actual, ids, "floor_free", reset_profile=reset_profile()
  )
  assert torch.equal(actual._board_mount_reset_stage, expected_labels)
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


@pytest.mark.parametrize("name", REHEARSAL_PROFILE_NAMES)
def test_rehearsal_uses_actual_unmodified_seed_writes_and_live_configuration(name):
  env = _reset_env(False)
  torch.manual_seed(10)
  curriculum.reset_board_mount_layout(
    env, None, "floor_free", reset_profile=reset_profile(name)
  )
  for row, stage in enumerate(env._board_mount_reset_stage.tolist()):
    assert torch.equal(
      env.scene["robot"].data.joint_pos[row],
      torch.tensor(curriculum.board_mount_seed(stage)[2]),
    )
  cfg = pupper_skate_mount_board_env_cfg(stage="floor_free")
  cfg.events["reset_mount"].params["reset_profile"] = reset_profile(name)
  curriculum.validate_reset_profile_configuration(cfg, reset_profile(name))
  with pytest.raises(ValueError):
    curriculum.validate_reset_profile_configuration(cfg, reset_profile())
  reference = curriculum.board_mount_start_distribution(
    "floor_free", reset_profile=reset_profile()
  )
  actual = curriculum.board_mount_start_distribution(
    "floor_free", reset_profile=reset_profile(name)
  )
  for prior, current in zip(reference["components"], actual["components"], strict=True):
    prior, current = deepcopy(prior), deepcopy(current)
    prior.pop("probability")
    current.pop("probability")
    assert prior == current
