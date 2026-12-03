"""Reward arithmetic, static geometry and fake configuration; no model/rollout."""

import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch
from skateboard.caster_mount import exploratory_env as reward
from skateboard.caster_mount import robust_env
from skateboard.caster_mount.robust_margin import REWARD_NAME as MARGIN_NAME

from mjlab.tasks.tracking.config.pupper.skate_mount_env_cfg import (
  pupper_skate_mount_tracking_env_cfg,
)


def values(ticks, *, gap=0.025, y=0.0, loaded=False, touching=False, top=0.015):
  n = len(ticks)
  return reward.front_left_acquisition_value(
    torch.tensor(ticks),
    torch.tensor([[0.076, y, top + 0.01995 + gap]] * n),
    torch.full((n,), top),
    torch.full((n,), loaded),
    torch.full((n,), touching),
    outside_target_y_m=reward.geometry_contract()["outside_target_y_m"],
  )


def test_exact_phase_gate_and_loaded_handoff_to_existing_due_reward():
  ticks = [0, 57, 58, 156, 198, 228, 229, 650, 780, 935]
  actual = values(ticks, loaded=True, touching=True)
  torch.testing.assert_close(
    actual, torch.tensor([0, 0, 0.5, 0.5, 0.5, 0.5, 0, 0, 0, 0])
  )
  old_due = 0.5 * (torch.tensor(ticks, dtype=torch.float64) / 52 >= 4.4)
  assert actual[5].item() == old_due[6].item() == 0.5


def test_geometric_approach_before_first_failure_and_no_side_touch_credit():
  assert values([156]).item() == 0.5
  assert values([156], y=0.06).item() < 0.5
  assert values([156], gap=-0.05).item() < values([156]).item()
  assert values([156], touching=True).item() == 0
  assert values([156], loaded=True, touching=True).item() == 0.5


def test_clearance_switch_does_not_drop_approach_credit():
  outside = reward.geometry_contract()["outside_target_y_m"]
  before = values([156], gap=0.008 - 1e-6, y=outside).item()
  after = values([156], gap=0.008 + 1e-6, y=outside).item()
  assert 0 <= before <= 0.25 <= after <= 0.5


def test_actual_deck_height_shift_preserves_relative_clearance_and_score():
  low = values([156], gap=0.013, y=-0.04, top=0.015)
  high = values([156], gap=0.013, y=-0.04, top=0.01918)
  torch.testing.assert_close(low, high, atol=1e-7, rtol=0)


def test_real_reward_manager_scales_candidate_once_per_control():
  from mjlab.managers.reward_manager import RewardManager, RewardTermCfg

  env = SimpleNamespace(num_envs=1, device="cpu")
  manager = RewardManager(
    {reward.REWARD_NAME: RewardTermCfg(func=lambda _: values([156]), weight=1.0)},
    cast(Any, env),
  )
  torch.testing.assert_close(manager.compute(1 / 52), torch.tensor([0.5 / 52]))


def test_synthetic_grid_stays_bounded_and_nonfinite_state_gets_zero():
  xyz = torch.cartesian_prod(
    torch.linspace(-0.3, 0.3, 7),
    torch.linspace(-0.2, 0.2, 7),
    torch.linspace(-0.1, 0.2, 7),
  )
  n = len(xyz)
  for loaded, touching in ((False, False), (False, True), (True, True)):
    result = reward.front_left_acquisition_value(
      torch.full((n,), 156),
      xyz,
      torch.full((n,), 0.015),
      torch.full((n,), loaded),
      torch.full((n,), touching),
      outside_target_y_m=reward.geometry_contract()["outside_target_y_m"],
    )
    assert bool(((result >= 0) & (result <= 0.5)).all())
  xyz[:3, 0] = torch.tensor([float("nan"), float("inf"), -float("inf")])
  result = reward.front_left_acquisition_value(
    torch.full((n,), 156),
    xyz,
    torch.full((n,), 0.015),
    torch.zeros(n, dtype=torch.bool),
    torch.zeros(n, dtype=torch.bool),
    outside_target_y_m=-0.1,
  )
  assert torch.isfinite(result).all() and torch.equal(result[:3], torch.zeros(3))


def test_actual_traced_deck_and_pupper_xml_center_radius_contract():
  from mjlab.asset_zoo.robots.mini_cruiser import skateboard_constants as board
  from mjlab.asset_zoo.robots.pupper_v3 import pupper_constants as pupper

  geometry = reward.geometry_contract()
  expected_half = np.interp(
    0.076, board.DECK_STATIONS_X, board.DECK_STATIONS_HALF_WIDTH
  )
  assert geometry["target_half_width_m"] == expected_half
  assert geometry["outside_target_y_m"] == -expected_half - 0.01995 - 0.008
  # The reward's sphere-bottom height uses the same physical sphere centre as
  # mount_metrics' foot site; inspect XML without compiling or doing kinematics.
  root = ET.parse(Path(pupper.__file__).parent / "xmls/pupper_v3.xml").getroot()
  sphere = root.find(".//geom[@name='leg_front_l_3_collision']")
  site = root.find(".//site[@name='leg_front_l_3_foot_site']")
  assert sphere is not None and site is not None
  assert float(sphere.attrib["size"]) == geometry["foot_radius_m"]
  assert sphere.attrib["pos"] == site.attrib["pos"]
  assert geometry["target_half_width_m"] > 0.01995 + 0.005


def test_reward_uses_actual_front_left_only_with_reordered_sensor_slots():
  class Monitor:
    def __init__(self):
      self.metrics = {
        "left_foot_deck_pos": torch.tensor([[[0.076, 0.0, 0.05995], [9.0, 9.0, 9.0]]]),
        "deck_top": torch.tensor([0.015]),
        "deck_contacts": torch.tensor([[False, True]]),
      }
      self.failed = torch.tensor([False])

    def update(self):
      pass

  monitor = Monitor()
  found = torch.tensor([[1, 0]])
  env = SimpleNamespace(
    _caster_robust_monitor=monitor,
    command_manager=SimpleNamespace(
      get_term=lambda _: SimpleNamespace(reference_control_ticks=torch.tensor([156]))
    ),
    scene={
      "deck_feet_contact": SimpleNamespace(
        primary_names=["robot/leg_back_l_3", "robot/leg_front_l_3"],
        data=SimpleNamespace(found=found),
      )
    },
  )
  before = reward.front_left_acquisition(env)
  monitor.metrics["left_foot_deck_pos"][:, 1] *= -100
  monitor.metrics["deck_contacts"][:, 1] = False
  found[:, 0] = 0
  torch.testing.assert_close(reward.front_left_acquisition(env), before)
  found[:, 1] = 1
  assert reward.front_left_acquisition(env).item() == 0
  assert monitor.failed.tolist() == [False]


def test_matched_configurations_differ_only_by_one_reward_and_receipt(monkeypatch):
  from skateboard.caster_mount import exploratory_inputs

  monkeypatch.setattr(
    exploratory_inputs,
    "read_exploratory_bank",
    lambda _: ({}, {}, {"fixture": "verified clean prefix"}),
  )
  calls = []

  def configure(*args, **kwargs):
    calls.append(kwargs)
    return {
      "contract": "caster_robust_entry_v1",
      "restore_semantics": {"strict_recorded_restore": True},
    }

  monkeypatch.setattr(
    "skateboard.caster_mount.robust_entry.configure_robust_entry", configure
  )
  configs = [pupper_skate_mount_tracking_env_cfg() for _ in range(2)]
  for cfg in configs:
    cfg.scene.num_envs = 512
  receipts = [
    reward.configure_exploratory_env(cfg, Path("unused"), reward_variant=variant)
    for cfg, variant in zip(configs, reward.REWARD_VARIANTS, strict=True)
  ]
  baseline, candidate = configs
  assert (
    calls[0]["require_strict_restore"] is calls[1]["require_strict_restore"] is True
  )
  assert candidate.rewards.pop(reward.REWARD_NAME).weight == 1
  assert baseline.rewards == candidate.rewards
  assert baseline.observations == candidate.observations
  assert baseline.terminations == candidate.terminations
  assert baseline.curriculum == candidate.curriculum
  assert baseline.actions == candidate.actions
  assert baseline.rewards[MARGIN_NAME].weight == -5
  assert all(
    r["end_reference_tick"] == 936
    and r["hold_controls"] == 156
    and r["terminal_ready_controls"] == 78
    and r["actor_board_inputs"] is False
    for r in receipts
  )
  assert receipts[0]["front_left_reward"]["enabled"] is False
  assert receipts[1]["front_left_reward"]["maximum"] == 0.5


def test_invalid_recipe_and_dt_are_rejected(monkeypatch):
  from skateboard.caster_mount import exploratory_inputs

  monkeypatch.setattr(
    exploratory_inputs, "read_exploratory_bank", lambda _: ({}, {}, {})
  )
  cfg = pupper_skate_mount_tracking_env_cfg()
  cfg.scene.num_envs = 512
  with pytest.raises(ValueError, match="explicit"):
    reward.configure_exploratory_env(cfg, Path("unused"), reward_variant="anything")
  cfg.scale_rewards_by_dt = False
  with pytest.raises(ValueError, match="dt"):
    reward.configure_exploratory_env(cfg, Path("unused"), reward_variant="baseline")


def test_explicit_strict_restore_keyword_keeps_existing_default(monkeypatch):
  calls = []

  def configure(*args, **kwargs):
    calls.append(kwargs)
    return {
      "contract": "caster_robust_entry_v1",
      "restore_semantics": {"strict_recorded_restore": True},
    }

  monkeypatch.setattr(
    "skateboard.caster_mount.robust_entry.configure_robust_entry", configure
  )
  robust_env.configure_robust_env(pupper_skate_mount_tracking_env_cfg(), Path("unused"))
  robust_env.configure_robust_env(
    pupper_skate_mount_tracking_env_cfg(), Path("unused"), require_strict_restore=True
  )
  assert "require_strict_restore" not in calls[0]
  assert calls[1]["require_strict_restore"] is True
