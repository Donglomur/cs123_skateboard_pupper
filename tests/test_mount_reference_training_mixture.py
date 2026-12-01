"""Training-only subset routing without constructing or stepping a simulator."""

from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace
from typing import cast

import pytest
import torch
import yaml

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.event_manager import (
  EventManager,
  EventTermCfg,
  RecomputeLevel,
  requires_model_fields,
)
from mjlab.tasks.pupper_skate.pupper_skate_mount_env_cfg import (
  pupper_skate_mount_env_cfg,
)
from mjlab.tasks.pupper_skate.reference_training_mixture import (
  _MixedMountReset,
  _RandomizedStartup,
  with_nominal_mount_anchors,
)


def _config(n=8):
  cfg = pupper_skate_mount_env_cfg()
  cfg.scene.num_envs = n
  return cfg


def _env(n=8, **kwargs):
  """Typed test double for subset/manager logic, with no physics construction."""
  return cast(ManagerBasedRlEnv, SimpleNamespace(num_envs=n, device="cpu", **kwargs))


def test_opt_in_copies_config_preserving_defaults_and_other_managers():
  cfg = _config()
  original_events = deepcopy(cfg.events)
  mixed, info = with_nominal_mount_anchors(cfg, 0.25, training=True)
  assert mixed is not cfg
  assert list(mixed.events) == list(cfg.events)
  assert cfg.events == original_events
  assert mixed.rewards == cfg.rewards
  assert mixed.observations == cfg.observations
  assert mixed.terminations == cfg.terminations
  assert mixed.actions == cfg.actions
  assert mixed.episode_length_s == cfg.episode_length_s
  assert info["nominal_env_count"] == 2
  assert info["randomized_env_count"] == 6
  assert info["realized_fraction"] == 0.25
  assert info["scope"] == "training_only"
  for name, event in mixed.events.items():
    assert event.params == cfg.events[name].params
    if event.mode == "startup":
      assert isinstance(event.func, _RandomizedStartup)
      assert event.func.original is cfg.events[name].func
      assert event.func.model_fields == getattr(
        cfg.events[name].func, "model_fields", ()
      )
      assert event.func.recompute == getattr(
        cfg.events[name].func, "recompute", RecomputeLevel.none
      )
    elif name == "reset_mount":
      assert isinstance(event.func, _MixedMountReset)
    else:
      assert event.func is cfg.events[name].func


def test_zero_fraction_has_no_wrappers_and_rounding_is_explicit():
  cfg = _config(7)
  same, info = with_nominal_mount_anchors(cfg, 0.0, training=True)
  assert same.events == cfg.events
  assert info["nominal_env_count"] == 0
  _, rounded = with_nominal_mount_anchors(cfg, 0.25, training=True)
  assert rounded["nominal_env_count"] == 1
  assert rounded["realized_fraction"] == 1 / 7


@pytest.mark.parametrize(
  "fraction", [-0.1, 1.0, 1.5, float("nan"), float("inf"), True, "0.25"]
)
def test_invalid_fractions_are_rejected(fraction):
  with pytest.raises(ValueError, match="fraction"):
    with_nominal_mount_anchors(_config(), fraction, training=True)


def test_requires_training_and_two_nonempty_groups():
  with pytest.raises(ValueError, match="training only"):
    with_nominal_mount_anchors(_config(), 0.25, training=False)
  with pytest.raises(ValueError, match="each group"):
    with_nominal_mount_anchors(_config(3), 0.25, training=True)


def test_unknown_startup_and_already_wrapped_configs_fail_closed():
  cfg = _config()
  cfg.events["new_unreviewed"] = EventTermCfg(
    func=lambda env, env_ids: None, mode="startup"
  )
  with pytest.raises(ValueError, match="not reviewed"):
    with_nominal_mount_anchors(cfg, 0.25, training=True)
  mixed, _ = with_nominal_mount_anchors(_config(), 0.25, training=True)
  for fraction in (0.0, 0.25):
    with pytest.raises(ValueError, match="already configured"):
      with_nominal_mount_anchors(mixed, fraction, training=True)


def test_event_manager_keeps_fields_recomputation_and_subset():
  seen = []
  recomputations = []

  @requires_model_fields("body_mass", recompute=RecomputeLevel.set_const)
  def event(env, env_ids):
    seen.append(env_ids.clone())

  env = _env(sim=SimpleNamespace(recompute_constants=recomputations.append))
  manager = EventManager(
    {"x": EventTermCfg(func=_RandomizedStartup(event, 2, 8), mode="startup")}, env
  )
  assert manager.domain_randomization_fields == getattr(event, "model_fields", ())
  manager.apply("startup")
  assert seen[0].tolist() == list(range(2, 8))
  assert recomputations == [RecomputeLevel.set_const]


@pytest.mark.parametrize(
  "ids, expected",
  [
    (None, [2, 3, 4, 5, 6, 7]),
    (slice(0, 5, 2), [2, 4]),
    (torch.tensor([7, 1, 4, 0]), [7, 4]),
    (torch.tensor([0, 1]), []),
    (torch.tensor([], dtype=torch.long), []),
  ],
)
def test_startup_intersects_partial_selection(ids, expected):
  seen = []
  event = _RandomizedStartup(
    lambda env, subset, **kw: seen.append((subset.tolist(), kw)), 2, 8
  )
  event(_env(), ids, ranges=(0.6, 1.1))
  assert seen == ([(expected, {"ranges": (0.6, 1.1)})] if expected else [])


def test_runtime_world_count_and_invalid_ids_rejected():
  event = _RandomizedStartup(lambda env, subset: None, 2, 8)
  with pytest.raises(ValueError, match="world count"):
    event(_env(4), None)
  env = _env()
  for ids in (
    torch.tensor([True, False]),
    torch.tensor([[0]]),
    torch.tensor([0.0]),
    torch.tensor([-1]),
    torch.tensor([8]),
  ):
    with pytest.raises(ValueError, match="env_ids"):
      event(env, ids)


def test_reset_routes_original_params_and_changes_only_anchor_noise(monkeypatch):
  seen = []

  def reset(env, env_ids, **params):
    seen.append((env_ids.tolist(), params))

  monkeypatch.setattr(
    "mjlab.tasks.pupper_skate.reference_training_mixture.reset_mount_layout", reset
  )
  cfg = _config()
  params = deepcopy(cfg.events["reset_mount"].params)
  original = deepcopy(params)
  resetter = _MixedMountReset(2, 8)
  resetter(_env(), torch.tensor([5, 1, 7, 0]), **params)
  assert seen[0] == ([5, 7], original)
  assert seen[1] == (
    [1, 0],
    {**original, "xy_noise": 0.0, "yaw_noise": 0.0, "relative_yaw_noise": 0.0},
  )
  assert params == original


def test_config_dump_records_wrapper_and_membership_without_local_closure():
  mixed, _ = with_nominal_mount_anchors(_config(), 0.25, training=True)
  saved = yaml.dump(asdict(mixed))
  assert "nominal_count: 2" in saved
  assert "expected_num_envs: 8" in saved
  assert "<locals>" not in saved
  # The event manager deep-copies configuration; wrappers remain callable.
  copied = deepcopy(mixed.events)
  assert callable(copied["pd_gains"].func)
  copied_func = copied["pd_gains"].func
  original_func = mixed.events["pd_gains"].func
  assert isinstance(copied_func, _RandomizedStartup)
  assert isinstance(original_func, _RandomizedStartup)
  assert copied_func.model_fields == original_func.model_fields
