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
from mjlab.tasks.tracking.mdp import MotionCommandCfg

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
  assert dist["init_std"] <= 0.02
  assert dist["std_range"][0] <= dist["init_std"] <= dist["std_range"][1] <= 0.1
  assert cfg.algorithm.entropy_coef == 0.0
  assert cfg.algorithm.schedule == "fixed"
  assert cfg.algorithm.learning_rate == rl.ACTOR_LEARNING_RATE <= 1e-5
  assert rl.CRITIC_LEARNING_RATE >= 100 * rl.ACTOR_LEARNING_RATE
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
  first = res.ENVELOPE_START
  board = cfg.events["reset_board"].params
  assert board["x_range"] == (-first["x"], first["x"])
  assert base.events["reset_board"].params["x_range"] == (-0.02, 0.02)
  # The gains and the deck height follow the envelope, so they redraw per reset.
  assert cfg.events["pd_gains"].mode == "reset"
  assert cfg.events["pd_gains"].params["kp_range"] == (0.98, 1.02)
  assert base.events["pd_gains"].mode == "startup"
  assert cfg.events["wheel_drag"].mode == "reset"
  assert cfg.events["wheel_drag"].params["scale_range"] == (1.0, 1.5)
  assert cfg.events["deck_height"].mode == "reset"
  assert cfg.events["deck_height"].params["ranges"] == (-0.001, 0.001)
  assert all(v == (0.0, 0.0) for v in _push(cfg).values())
  assert cfg.events["base_com"].params["ranges"][0] == (-0.0015, 0.0015)
  assert base.events["base_com"].params["ranges"][0] == (-0.01, 0.01)
  assert cfg.events["inertial"].params["alpha_range"] == res.INERTIAL_ALPHA_RANGE
  assert cfg.events["encoder_bias"].params["bias_range"] == res.ENCODER_BIAS_RANGE
  motion = cfg.commands["motion"]
  assert isinstance(motion, MotionCommandCfg)
  assert motion.joint_position_range == res.RESET_JOINT_RANGE
  assert "mount_envelope" in cfg.curriculum
  assert "mount_envelope" not in load_env_cfg(TASK, play=True).curriculum
  phases = dict((name, t) for t, name in skate_mount.PHASES)
  assert res.FRONT_LEFT_DOWN_S == phases["shift left"]
  assert res.BACK_LEFT_DOWN_S == phases["press down"]


def _push(cfg) -> dict[str, tuple[float, float]]:
  return cfg.events["push_robot"].params["velocity_range"]


def _fake_env() -> SimpleNamespace:
  names = (
    "reset_board",
    "reset_caster_swivel",
    "deck_height",
    "pd_gains",
    "wheel_drag",
  )
  cfgs = {name: SimpleNamespace(params={}) for name in (*names, "push_robot")}
  manager = SimpleNamespace(get_term_cfg=lambda name: cfgs[name])
  return SimpleNamespace(event_manager=manager, cfgs=cfgs)


def test_envelope_interpolates_and_reaches_every_event():
  start, end = res.ENVELOPE_START, res.ENVELOPE_END
  assert res.envelope_at(0.0, start, end) == start
  assert res.envelope_at(1.0, start, end) == pytest.approx(end)
  assert res.envelope_at(7.0, start, end) == pytest.approx(end)
  half = res.envelope_at(0.5, start, end)
  assert half["kp_min"] == pytest.approx(0.89)
  assert half["deck"] == pytest.approx(0.0055)
  env = _fake_env()
  res.apply_envelope(env, half)  # type: ignore[arg-type]
  assert env.cfgs["reset_board"].params["y_range"] == (-half["y"], half["y"])
  assert env.cfgs["reset_board"].params["yaw_range"] == (-half["yaw"], half["yaw"])
  caster = env.cfgs["reset_caster_swivel"].params["position_range"]
  assert caster == (-half["caster"], half["caster"])
  assert env.cfgs["deck_height"].params["ranges"] == (-half["deck"], half["deck"])
  gains = env.cfgs["pd_gains"].params
  assert gains["kp_range"] == (half["kp_min"], half["kp_max"])
  assert gains["kd_range"] == (half["kd_min"], half["kd_max"])
  assert env.cfgs["wheel_drag"].params["scale_range"] == (1.0, half["drag_max"])
  push = env.cfgs["push_robot"].params["velocity_range"]
  assert push["x"] == pytest.approx(
    tuple(0.5 * v for v in res.PUSH_VELOCITY_RANGE["x"])
  )
  # Every range only widens from the start to the end.
  for key in start:
    wider = end[key] <= start[key] if key.endswith("_min") else end[key] >= start[key]
    assert wider, key


def test_level_follows_the_share_of_mounted_episodes():
  kw = {"step": 0.05, "raise_at": 0.6, "lower_at": 0.3}
  assert res.next_level(0.2, 60, 100, **kw) == pytest.approx(0.25)
  assert res.next_level(0.2, 59, 100, **kw) == pytest.approx(0.2)
  assert res.next_level(0.2, 30, 100, **kw) == pytest.approx(0.2)
  assert res.next_level(0.2, 29, 100, **kw) == pytest.approx(0.15)
  assert res.next_level(0.0, 0, 100, **kw) == 0.0
  assert res.next_level(1.0, 100, 100, **kw) == 1.0


def test_board_path_adds_speed_and_weighted_yaw_rate():
  lin = torch.tensor([[0.3, 0.4, 9.0], [0.0, 0.0, 0.0]])
  ang = torch.tensor([[5.0, 5.0, -2.0], [0.0, 0.0, 0.0]])
  data = SimpleNamespace(root_link_lin_vel_w=lin, root_link_ang_vel_w=ang)
  env = SimpleNamespace(scene={"board": SimpleNamespace(data=data)})
  out = res.board_path(env, yaw_arm=0.1)  # type: ignore[arg-type]
  assert out.tolist() == pytest.approx([0.7, 0.0])
