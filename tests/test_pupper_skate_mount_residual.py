"""Tests for the mount trick's playback-plus-corrections task."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from rsl_rl.modules import MLP

from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import (
  DEFAULT_POSE,
  PUPPER_ACTION_SCALE,
)
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.tracking.config.pupper import skate_mount_residual_env_cfg as res
from mjlab.tasks.tracking.config.pupper import skate_mount_residual_rl as rl
from mjlab.tasks.tracking.config.pupper.export_trick import TRICK_OBS_COMPONENTS
from mjlab.tasks.tracking.config.pupper.skate_mount_env_cfg import (
  SKATE_MOUNT_MOTION,
  pupper_skate_mount_tracking_env_cfg,
)
from mjlab.tasks.tracking.config.pupper.tricks import skate_mount

TASK = "Mjlab-Tracking-SkateMount-Residual-Caster1-Pupper-v3"
BASE_TASK = "Mjlab-Tracking-SkateMount-Caster1-Pupper-v3"


def _actor_mlp() -> MLP:
  torch.manual_seed(0)
  return MLP(69, 12, (256, 128, 128), "elu")


def test_init_reproduces_playback_on_every_reference_frame():
  mlp = _actor_mlp()
  rl.init_playback_actor(mlp)
  ref = torch.tensor(np.load(SKATE_MOUNT_MOTION)["joint_pos"], dtype=torch.float32)
  obs = 3.0 * torch.randn(len(ref), 69)  # whatever the robot senses
  obs[:, :12] = ref
  with torch.no_grad():
    target = torch.tensor(DEFAULT_POSE) + PUPPER_ACTION_SCALE * mlp(obs)
  assert (target - ref).abs().max() < 1e-5


def test_init_keeps_live_features_with_zeroed_corrections():
  mlp = _actor_mlp()
  rl.init_playback_actor(mlp)
  layers = [m for m in mlp.modules() if isinstance(m, torch.nn.Linear)]
  n = rl.PLAYBACK_UNITS
  assert torch.all(layers[-1].weight[:, n:] == 0.0)
  # The other hidden units keep their random weights and see the whole input.
  assert layers[0].weight[n:].abs().mean() > 1e-3
  assert (layers[0].weight[n:, n:].abs() > 0).all()
  # The correction weights get gradient from the first update on.
  obs = torch.randn(64, 69)
  mlp(obs).square().sum().backward()
  grad = layers[-1].weight.grad
  assert grad is not None and grad[:, n:].abs().max() > 0.0


def test_runner_cfg_explores_little_and_keeps_the_trick_architecture():
  cfg = load_rl_cfg(TASK)
  base = load_rl_cfg(BASE_TASK)
  assert isinstance(cfg, RslRlOnPolicyRunnerCfg)
  assert isinstance(base, RslRlOnPolicyRunnerCfg)
  assert cfg.actor.hidden_dims == base.actor.hidden_dims
  assert cfg.actor.activation == base.actor.activation
  assert cfg.actor.obs_normalization is False
  dist = cfg.actor.distribution_cfg
  assert dist is not None
  assert dist["init_std"] <= 0.05
  assert dist["std_range"][0] <= dist["init_std"] <= dist["std_range"][1] <= 0.1
  assert cfg.algorithm.entropy_coef == 0.0
  assert cfg.algorithm.learning_rate <= rl.MAX_LEARNING_RATE < 1e-3
  assert load_runner_cls(TASK) is rl.SkateMountResidualRunner
  # The scratch task is as it was.
  assert base.actor.obs_normalization is True
  assert base.actor.distribution_cfg is not None
  assert base.actor.distribution_cfg["init_std"] == 1.0


def test_env_cfg_keeps_the_trick_contract_and_adds_the_mount_rewards():
  cfg = load_env_cfg(TASK)
  base = pupper_skate_mount_tracking_env_cfg()
  assert list(cfg.observations["actor"].terms) == list(base.observations["actor"].terms)
  assert len(cfg.observations["actor"].terms) == len(TRICK_OBS_COMPONENTS)
  assert set(cfg.terminations) == set(base.terminations)
  for name in ("playback_deviation", "board_path"):
    assert cfg.rewards[name].weight < 0
  for name in ("deck_feet_on_time", "mount_settled", "mounted"):
    assert cfg.rewards[name].weight > 0
  for name in res._TRACKING_TERMS:
    assert cfg.rewards[name].weight == pytest.approx(
      res.TRACKING_SCALE * base.rewards[name].weight
    )
  board = cfg.events["reset_board"].params
  assert board["x_range"] == (-res.ENVELOPE_NARROW["x"], res.ENVELOPE_NARROW["x"])
  assert base.events["reset_board"].params["x_range"] == (-0.02, 0.02)
  assert "mount_envelope" in cfg.curriculum
  assert "mount_envelope" not in load_env_cfg(TASK, play=True).curriculum
  phases = dict((name, t) for t, name in skate_mount.PHASES)
  assert res.FRONT_LEFT_DOWN_S == phases["shift left"]
  assert res.BACK_LEFT_DOWN_S == phases["press down"]


def _fake_env(step: int) -> SimpleNamespace:
  cfgs = {
    "reset_board": SimpleNamespace(params={}),
    "reset_caster_swivel": SimpleNamespace(params={}),
  }
  manager = SimpleNamespace(get_term_cfg=lambda name: cfgs[name])
  return SimpleNamespace(common_step_counter=step, event_manager=manager, cfgs=cfgs)


def test_envelope_widens_linearly_between_its_steps():
  kw = {
    "start_step": 100,
    "end_step": 300,
    "narrow": res.ENVELOPE_NARROW,
    "wide": res.ENVELOPE_WIDE,
  }
  for step, progress in ((0, 0.0), (100, 0.0), (200, 0.5), (300, 1.0), (900, 1.0)):
    env = _fake_env(step)
    assert res.mount_envelope(env, slice(None), **kw) == pytest.approx(progress)  # type: ignore[arg-type]
    half = res.envelope_at(progress, res.ENVELOPE_NARROW, res.ENVELOPE_WIDE)
    board = env.cfgs["reset_board"].params
    assert board["y_range"] == pytest.approx((-half["y"], half["y"]))
    assert board["yaw_range"] == pytest.approx((-half["yaw"], half["yaw"]))
    caster = env.cfgs["reset_caster_swivel"].params["position_range"]
    assert caster == pytest.approx((-half["caster"], half["caster"]))
  assert res.envelope_at(0.0, res.ENVELOPE_NARROW, res.ENVELOPE_WIDE) == (
    res.ENVELOPE_NARROW
  )
  assert res.envelope_at(1.0, res.ENVELOPE_NARROW, res.ENVELOPE_WIDE) == (
    res.ENVELOPE_WIDE
  )


def test_board_path_adds_speed_and_weighted_yaw_rate():
  lin = torch.tensor([[0.3, 0.4, 9.0], [0.0, 0.0, 0.0]])
  ang = torch.tensor([[5.0, 5.0, -2.0], [0.0, 0.0, 0.0]])
  data = SimpleNamespace(root_link_lin_vel_w=lin, root_link_ang_vel_w=ang)
  env = SimpleNamespace(scene={"board": SimpleNamespace(data=data)})
  out = res.board_path(env, yaw_arm=0.1)  # type: ignore[arg-type]
  assert out.tolist() == pytest.approx([0.7, 0.0])
