"""Mounting reset geometry, completion semantics, and real simulator smoke."""

from __future__ import annotations

import itertools
import math
from types import SimpleNamespace
from typing import cast

import mujoco
import numpy as np
import pytest
import torch
from conftest import get_test_device

from mjlab.asset_zoo.robots.mini_cruiser.skateboard_constants import (
  CASTER_SINGLE_PARAMS,
  SkateboardParams,
  wheel_geom_names,
)
from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import (
  DEFAULT_POSE,
  JOINT_NAMES,
  SKATE_SPLIT_POSE,
  get_spec,
)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.pupper.rl import PupperOnPolicyRunner
from mjlab.tasks.pupper_skate.mdp import mount
from mjlab.tasks.pupper_skate.pupper_skate_mount_env_cfg import (
  CASTER1_MOUNT_BOARD_X_TOLERANCE,
  CASTER1_MOUNT_ONE_FOOT_MIX_DY,
  CASTER1_MOUNT_ONE_FOOT_MIX_SHARE,
  CASTER1_MOUNT_TRAIN_ANG_SPEED,
  CASTER1_MOUNT_WIDE2_BOARD_DY,
  CASTER1_MOUNT_WIDE_BOARD_DY,
  CASTER1_MOUNT_YAW_WEIGHT,
  pupper_skate_mount_caster1_env_cfg,
  pupper_skate_mount_env_cfg,
  pupper_skate_mount_one_foot_mix_caster1_env_cfg,
  pupper_skate_mount_settle_wide_caster1_env_cfg,
)
from mjlab.tasks.pupper_skate.pupper_skate_split_env_cfg import (
  CASTER_SWIVEL_START_RANGE,
  STEER_TRUCK_STIFFNESS_SCALE,
  _caster_board,
  pupper_skate_split_balance_env_cfg,
  pupper_skate_split_caster_back_carve_env_cfg,
  pupper_skate_split_caster_env_cfg,
  pupper_skate_split_caster_ramp_env_cfg,
  pupper_skate_split_steer_env_cfg,
)
from mjlab.tasks.registry import (
  list_tasks,
  load_env_cfg,
  load_rl_cfg,
  load_runner_cls,
)


def _seed_geometry(stage: int, dx=0.0, dy=0.0, yaw=0.0):
  """Evaluate a reset against a conservative rectangular deck and the floor."""
  cfg = pupper_skate_mount_env_cfg(play=True, stage=stage)
  reset = cfg.events["reset_mount"].params
  spec = cfg.scene.entities["robot"].spec_fn()
  board = SkateboardParams()
  spec.worldbody.add_geom(
    name="test_floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(5, 5, 0.1)
  )
  spec.worldbody.add_geom(
    name="test_deck",
    type=mujoco.mjtGeom.mjGEOM_BOX,
    size=(board.deck_length / 2, board.deck_width / 2, board.deck_thickness / 2),
    pos=(*reset["board_offset"], board.deck_top_height - board.deck_thickness / 2),
  )
  model = spec.compile()
  data = mujoco.MjData(model)
  data.qpos[:3] = np.asarray(reset["robot_pos"]) + (dx, dy, 0.0)
  mujoco.mju_mulQuat(
    data.qpos[3:7],
    np.array((math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))),
    np.asarray(reset["robot_quat"]),
  )
  for name, angle in zip(JOINT_NAMES, reset["joint_pos"], strict=True):
    joint = model.joint(name)
    assert joint.range[0] < angle < joint.range[1], name
    data.qpos[joint.qposadr[0]] = angle
  mujoco.mj_forward(model, data)
  return cfg, model, data


@pytest.mark.parametrize("stage", [0, 1, 2])
def test_mount_seeds_do_not_start_inside_the_board_or_floor(stage):
  _, model, data = _seed_geometry(stage)
  # Contact tolerance permits numerical touch, but not the legacy centimetre
  # penetration that was hidden when only knee/foot spheres collided.
  for contact in data.contact:
    assert contact.dist >= -0.0002, (
      stage,
      model.geom(contact.geom1).name,
      model.geom(contact.geom2).name,
      contact.dist,
    )


def test_ground_start_has_four_floor_side_feet_clear_of_the_deck():
  cfg, _, data = _seed_geometry(2)
  near_edge = (
    cfg.events["reset_mount"].params["board_offset"][1]
    - SkateboardParams().deck_width / 2
  )
  for leg in ("front_r", "front_l", "back_r", "back_l"):
    foot = data.site(f"leg_{leg}_3_foot_site").xpos
    assert 0.019 < foot[2] < SkateboardParams().deck_top_height
    assert foot[1] + 0.01995 < near_edge - 0.008


def test_ground_start_noise_extremes_do_not_spawn_a_foot_through_the_deck():
  reset = pupper_skate_mount_env_cfg(stage=2).events["reset_mount"].params
  xy = reset["xy_noise"]
  yaw = reset["relative_yaw_noise"]
  near_edge = reset["board_offset"][1] - SkateboardParams().deck_width / 2
  # Common scene rotation preserves clearance. Exercise all corners of the
  # independent robot position/heading box, where the minimum gap occurs.
  for dx, dy, angle in itertools.product((-xy, xy), (-xy, xy), (-yaw, yaw)):
    _, model, data = _seed_geometry(2, dx=dx, dy=dy, yaw=angle)
    for leg in ("front_r", "front_l", "back_r", "back_l"):
      foot = data.site(f"leg_{leg}_3_foot_site").xpos
      assert foot[1] + 0.01995 < near_edge - 0.008
    for contact in data.contact:
      assert contact.dist >= -0.0002, (
        model.geom(contact.geom1).name,
        model.geom(contact.geom2).name,
        contact.dist,
      )


def test_one_foot_seed_has_one_deck_foot_and_three_floor_feet():
  _, _, data = _seed_geometry(1)
  for leg in ("front_r", "back_r", "back_l"):
    assert data.site(f"leg_{leg}_3_foot_site").xpos[2] == pytest.approx(
      0.02295, abs=0.0001
    )
  assert data.site("leg_front_l_3_foot_site").xpos[2] == pytest.approx(
    SkateboardParams().deck_top_height + 0.02295, abs=0.0001
  )


def test_mount_collision_geometry_does_not_modify_existing_rider_model():
  original = get_spec().compile()
  cfg = pupper_skate_mount_env_cfg()
  mounting = cfg.scene.entities["robot"].spec_fn().compile()
  original_meshes = original.geom_type == mujoco.mjtGeom.mjGEOM_MESH
  mounting_meshes = mounting.geom_type == mujoco.mjtGeom.mjGEOM_MESH
  assert original_meshes.sum() == mounting_meshes.sum() > 0
  assert not original.geom_contype[original_meshes].any()
  assert mounting.geom_contype[mounting_meshes].all()
  np.testing.assert_allclose(original.body_mass, mounting.body_mass)
  np.testing.assert_allclose(original.body_inertia, mounting.body_inertia)


def test_success_requires_continuous_dwell_and_resets_only_selected_envs(monkeypatch):
  stub = SimpleNamespace(num_envs=3, device="cpu", step_dt=0.1)
  failed = torch.zeros(3, dtype=torch.bool)
  stub.termination_manager = SimpleNamespace(
    active_terms=["fell", "time_out", "mount_success"],
    get_term_cfg=lambda name: SimpleNamespace(time_out=name == "time_out"),
    get_term=lambda name: failed if name == "fell" else torch.ones(3, dtype=torch.bool),
  )
  ready = torch.tensor([True, True, False])
  monkeypatch.setattr(mount, "mount_ready", lambda _: ready)
  # Only the termination's narrow environment interface is needed in this
  # unit test; the separate simulator tests below exercise the concrete env.
  env = cast(ManagerBasedRlEnv, stub)
  success = mount.mount_success(TerminationTermCfg(func=mount.mount_success), env)
  for _ in range(4):
    assert not success(env, dwell_s=0.5).any()
  ready[1] = False
  assert success(env, dwell_s=0.5).tolist() == [True, False, False]
  ready[1:] = True
  success.reset(torch.tensor([0]))
  assert success.stable_time.tolist() == [0.0, 0.0, 0.0]
  for _ in range(3):
    success(env, dwell_s=0.5)
  before = success.stable_time.clone()
  success.reset(torch.tensor([1]))
  assert success.stable_time[1] == 0
  torch.testing.assert_close(success.stable_time[[0, 2]], before[[0, 2]])
  success.reset()
  assert not success.stable_time.any()
  # A failure in the same physics step suppresses completion even if its
  # contact/pose readiness signal would otherwise pass.
  failed[2] = True
  done = torch.zeros(3, dtype=torch.bool)
  for _ in range(5):
    done = success(env, dwell_s=0.5)
  assert done.tolist() == [True, True, False]


@pytest.mark.parametrize("stage", [0, 1, 2])
def test_mount_stage_preserves_floor_standing_controller_coordinates(stage):
  cfg = pupper_skate_mount_env_cfg(stage=stage)
  defaults = cfg.scene.entities["robot"].init_state.joint_pos
  assert defaults is not None
  assert tuple(defaults[name] for name in JOINT_NAMES) == DEFAULT_POSE
  assert "feet_off_deck" not in cfg.terminations
  assert "deck_feet_on_ground" not in cfg.rewards
  assert not cfg.terminations["mount_success"].time_out
  assert "mount_body_on_deck" in cfg.terminations
  assert "mount_body_on_ground" in cfg.terminations


@pytest.mark.slow
@pytest.mark.parametrize("stage", [0, 1, 2])
def test_mount_stages_build_and_step_with_deployable_observations(stage):
  cfg = pupper_skate_mount_env_cfg(play=True, stage=stage)
  cfg.scene.num_envs = 2
  cfg.seed = 0
  cfg.events["reset_mount"].params.update(xy_noise=0.0, yaw_noise=0.0)
  env = ManagerBasedRlEnv(cfg=cfg, device=get_test_device())
  try:
    observations, _ = env.reset()
    actor_obs = observations["actor"]
    assert isinstance(actor_obs, torch.Tensor)
    assert actor_obs.shape == (2, 48 * 20)
    assert torch.isfinite(actor_obs).all()
    command = env.command_manager.get_command("twist")
    assert command is not None and not command.any()
    np.testing.assert_allclose(
      env.scene["robot"].data.default_joint_pos[0].cpu().numpy(), DEFAULT_POSE
    )
    for _ in range(5):
      observations, reward, _, _, _ = env.step(torch.zeros(2, 12, device=env.device))
      actor_obs = observations["actor"]
      assert isinstance(actor_obs, torch.Tensor)
      assert torch.isfinite(actor_obs).all()
      assert torch.isfinite(reward).all()
    command = env.command_manager.get_command("twist")
    assert command is not None and not command.any()
  finally:
    env.close()


@pytest.mark.slow
def test_nominal_terminal_pose_can_complete_with_full_collision_geometry():
  """The intended goal must be physically attainable and observable.

  The lower-leg visual hull includes the foot, so looking only at the old
  foot sphere misses most of its load. This regression uses real contacts
  and the real dwell termination rather than injecting a success signal.
  It establishes the terminal hold, not the ability to mount from the floor.
  """
  cfg = pupper_skate_mount_env_cfg(play=True, stage=0)
  cfg.scene.num_envs = 1
  cfg.seed = 0
  cfg.events["reset_mount"].params.update(
    xy_noise=0.0, yaw_noise=0.0, relative_yaw_noise=0.0
  )
  for name in tuple(cfg.events):
    if cfg.events[name].mode == "startup":
      del cfg.events[name]
  env = ManagerBasedRlEnv(cfg=cfg, device=get_test_device())
  try:
    env.reset()
    target = torch.tensor(SKATE_SPLIT_POSE, device=env.device)
    action = (target - env.scene["robot"].data.default_joint_pos) / 0.75
    completed = False
    for step in range(120):
      _, reward, terminated, truncated, _ = env.step(action)
      assert torch.isfinite(reward).all()
      assert not truncated.any()
      if terminated.any():
        assert env.termination_manager.get_term("mount_success").all()
        for name in env.termination_manager.active_terms:
          if name != "mount_success":
            assert not env.termination_manager.get_term(name).any(), name
        assert (step + 1) * env.step_dt >= 1.5
        completed = True
        break
    assert completed, "The physical terminal stance never satisfied the success dwell"
  finally:
    env.close()


##
# Caster1: the mount stages on the single front caster board (our branch).
##

CASTER1_MOUNT_TASKS = (
  "Mjlab-SkateSplit-MountSettle-Caster1-Pupper-v3",
  "Mjlab-SkateSplit-MountOneFoot-Caster1-Pupper-v3",
  "Mjlab-SkateSplit-Mount-Caster1-Pupper-v3",
)
WIDE_TASK = "Mjlab-SkateSplit-MountSettleWide-Caster1-Pupper-v3"
WIDE2_TASK = "Mjlab-SkateSplit-MountSettleWide2-Caster1-Pupper-v3"
MIX_TASK = "Mjlab-SkateSplit-MountOneFootMix-Caster1-Pupper-v3"
CASTER1_RIDE_TASKS = (
  "Mjlab-SkateSplit-Steer-Caster1-Pupper-v3",
  "Mjlab-SkateSplit-Steer-Back-Carve-Caster1-Pupper-v3",
  "Mjlab-SkateSplit-Steer-Hold-Ramp-Caster1-Pupper-v3",
)


def _cfg_text(cfg) -> dict[str, str]:
  """A task config as text, so two builds in one process compare.

  The board's spec function is a fresh closure per build, so the board goes
  in as its compiled XML and its start state.
  """
  board = cfg.scene.entities["board"]
  xml = board.spec_fn().to_xml().replace(' content_type="model/stl"', "")
  return {
    "entities": repr(list(cfg.scene.entities)),
    "robot": repr(cfg.scene.entities["robot"]),
    "board": xml,
    "board_init": repr(board.init_state),
    "sensors": repr(cfg.scene.sensors),
    "commands": repr(cfg.commands),
    "rewards": repr(cfg.rewards),
    "events": repr(cfg.events),
    "terminations": repr(cfg.terminations),
    "observations": repr(cfg.observations),
    "actions": repr(cfg.actions),
    "episode_length_s": repr(cfg.episode_length_s),
    "sim": repr(cfg.sim),
  }


def test_caster1_mount_tasks_are_registered_with_the_staged_runner():
  tasks = list_tasks()
  for stage, task in enumerate(CASTER1_MOUNT_TASKS):
    assert task in tasks
    assert load_runner_cls(task) is PupperOnPolicyRunner
    rl = load_rl_cfg(task)
    assert isinstance(rl, RslRlOnPolicyRunnerCfg)
    assert (
      rl.experiment_name
      == (
        "pupper_skate_mount_settle_caster1",
        "pupper_skate_mount_one_foot_caster1",
        "pupper_skate_mount_caster1",
      )[stage]
    )
    assert rl.algorithm.gamma == 0.99
    assert rl.actor.distribution_cfg is not None
    assert rl.actor.distribution_cfg["init_std"] == 0.35
    for play in (False, True):
      assert _cfg_text(load_env_cfg(task, play=play)) == _cfg_text(
        pupper_skate_mount_caster1_env_cfg(play=play, stage=stage)
      ), (task, play)


@pytest.mark.parametrize("stage", [0, 1, 2])
def test_caster1_mount_reset_is_the_prs_stage(stage):
  cfg = pupper_skate_mount_caster1_env_cfg(stage=stage)
  pr = pupper_skate_mount_env_cfg(stage=stage)
  assert cfg.events["reset_mount"].params == pr.events["reset_mount"].params
  # The PR's rewards, plus the yaw term.
  rewards = dict(cfg.rewards)
  assert list(rewards).pop() == "mount_yaw"
  rewards.pop("mount_yaw")
  assert repr(rewards) == repr(pr.rewards)
  assert cfg.episode_length_s == pr.episode_length_s


@pytest.mark.parametrize("stage", [0, 1, 2])
def test_caster1_mount_actor_is_the_ride_proprio_frame(stage):
  cfg = pupper_skate_mount_caster1_env_cfg(stage=stage)
  actor = cfg.observations["actor"]
  ride = load_env_cfg(CASTER1_RIDE_TASKS[0]).observations["actor"]
  assert list(actor.terms) == list(ride.terms) == ["policy"]
  assert actor.history_length == ride.history_length == 20
  assert actor.terms["policy"].func is ride.terms["policy"].func
  # No actor term reads the board or the mount state.
  for term in actor.terms.values():
    assert "mount" not in term.func.__module__
    assert "board" not in repr(term.params)


@pytest.mark.parametrize("stage", [0, 1, 2])
def test_caster1_mount_critic_has_the_privileged_mount_state(stage):
  critic = pupper_skate_mount_caster1_env_cfg(stage=stage).observations["critic"]
  assert critic.terms["mount_state"].func is mount.mount_observations
  for name in ("board_pose", "board_lin_vel", "board_ang_vel", "deck_roll"):
    assert name in critic.terms


@pytest.mark.parametrize("play", [False, True])
@pytest.mark.parametrize("stage", [0, 1, 2])
def test_caster1_mount_is_on_the_single_caster_board(stage, play):
  cfg = pupper_skate_mount_caster1_env_cfg(play=play, stage=stage)
  board = cfg.scene.entities["board"]
  assert board.spec_fn is not None
  model = board.spec_fn().compile()
  wheels = [
    model.geom(i).name
    for i in range(model.ngeom)
    if model.geom(i).name in wheel_geom_names(CASTER_SINGLE_PARAMS)
  ]
  assert sorted(wheels) == sorted(wheel_geom_names(CASTER_SINGLE_PARAMS))
  assert len(wheels) == 3
  assert model.joint("caster_f_swivel") is not None
  friction = cfg.events["wheel_friction"].params["asset_cfg"]
  assert tuple(friction.geom_names) == wheel_geom_names(CASTER_SINGLE_PARAMS)
  # The single rear truck's bushing, at the steer tasks' loosened share.
  stiffness = cfg.events["truck_stiffness"].params
  assert stiffness["ranges"] == STEER_TRUCK_STIFFNESS_SCALE
  assert "swivel_drag" in cfg.events
  # The swivel reset runs after the mount reset, which zeroes every board joint.
  events = list(cfg.events)
  assert events.index("reset_caster_swivel") > events.index("reset_mount")
  swivel = cfg.events["reset_caster_swivel"].params
  assert swivel["position_range"] == CASTER_SWIVEL_START_RANGE


@pytest.mark.parametrize("play", [False, True])
@pytest.mark.parametrize("stage", [0, 1, 2])
def test_caster1_mount_terminations(stage, play):
  cfg = pupper_skate_mount_caster1_env_cfg(play=play, stage=stage)
  terms = cfg.terminations
  assert terms["board_tipped"].params["limit_angle"] == 0.3
  assert not terms["board_tipped"].time_out
  # Success last, so a failure on the same step vetoes it; the board's
  # fore-aft offset inside the Caster1 ride's start spread (+-3 cm).
  assert list(terms)[-1] == "mount_success"
  success = terms["mount_success"]
  assert success.func is mount.mount_success_within
  # Training loosens the angular-speed bounds against exploration noise;
  # play (the audits) keeps mount_metrics' strict 0.3 rad/s.
  assert success.params == {
    "dwell_s": 1.5,
    "max_board_x": 0.03,
    "max_angular_speed": 0.3 if play else 0.8,
  }
  assert CASTER1_MOUNT_BOARD_X_TOLERANCE == 0.03
  assert CASTER1_MOUNT_TRAIN_ANG_SPEED == 0.8
  # Training only, as PR #1's train_mount installs it.
  if play:
    assert "mount_joint_limit_violation" not in terms
  else:
    limit = terms["mount_joint_limit_violation"]
    assert limit.func is mount.mount_joint_limit_violation
    assert not limit.time_out
    assert list(terms)[-2] == "mount_joint_limit_violation"


def test_mount_success_within_bounds_the_board_fore_aft_offset(monkeypatch):
  stub = SimpleNamespace(num_envs=3, device="cpu", step_dt=0.5)
  stub.termination_manager = SimpleNamespace(
    active_terms=["mount_success"],
    get_term_cfg=lambda name: SimpleNamespace(time_out=False),
    get_term=lambda name: torch.zeros(3, dtype=torch.bool),
  )
  offset = torch.tensor([[0.02, 0.0], [0.035, 0.0], [-0.045, 0.0]])
  metrics = {"stable": torch.ones(3, dtype=torch.bool), "offset_error": offset}
  monkeypatch.setattr(mount, "mount_metrics", lambda _: metrics)
  env = cast(ManagerBasedRlEnv, stub)
  success = mount.mount_success_within(
    TerminationTermCfg(func=mount.mount_success_within), env
  )
  assert not success(env, dwell_s=1.0, max_board_x=0.03).any()
  done = success(env, dwell_s=1.0, max_board_x=0.03)
  assert done.tolist() == [True, False, False]
  metrics["stable"] = torch.tensor([False, True, True])
  assert not success(env, dwell_s=1.0, max_board_x=0.03).any()
  assert success.stable_time.tolist() == [0.0, 0.0, 0.0]


def _stub_env(num_envs: int) -> ManagerBasedRlEnv:
  stub = SimpleNamespace(num_envs=num_envs, device="cpu", step_dt=0.5)
  stub.termination_manager = SimpleNamespace(
    active_terms=["mount_success"],
    get_term_cfg=lambda name: SimpleNamespace(time_out=False),
    get_term=lambda name: torch.zeros(num_envs, dtype=torch.bool),
  )
  return cast(ManagerBasedRlEnv, stub)


def _settled_metrics(num_envs: int) -> dict[str, torch.Tensor]:
  """``mount_metrics`` fields of a robot at rest in the split stance."""
  zeros = torch.zeros(num_envs)
  return {
    "deck_contacts": torch.ones(num_envs, 2, dtype=torch.bool),
    "ground_contacts": torch.ones(num_envs, 2, dtype=torch.bool),
    "offset_error": torch.zeros(num_envs, 2),
    "yaw_error": zeros.clone(),
    "joint_rms": zeros.clone(),
    "body_tilt": torch.zeros(num_envs, 2),
    "board_speed": zeros.clone(),
    "robot_speed": zeros.clone(),
    "robot_angular_speed": zeros.clone(),
    "board_angular_speed": zeros.clone(),
    "body_collision": torch.zeros(num_envs, dtype=torch.bool),
    "stable": torch.ones(num_envs, dtype=torch.bool),
  }


def test_mount_yaw_pays_for_yaw_alignment_on_four_valid_contacts(monkeypatch):
  metrics = _settled_metrics(5)
  metrics["yaw_error"] = torch.tensor([0.0, 0.08, -0.16, 0.0, 0.0])
  metrics["deck_contacts"][3, 1] = False
  metrics["ground_contacts"][4, 0] = False
  monkeypatch.setattr(mount, "mount_metrics", lambda _: metrics)
  value = mount.mount_yaw(_stub_env(5))
  expected = [1.0, math.exp(-1.0), math.exp(-4.0), 0.0, 0.0]
  assert value.tolist() == pytest.approx(expected)


def test_mount_yaw_is_on_the_caster1_mount_tasks_alone():
  for play in (False, True):
    for stage in (0, 1, 2):
      cfg = pupper_skate_mount_caster1_env_cfg(play=play, stage=stage)
      term = cfg.rewards["mount_yaw"]
      assert term.func is mount.mount_yaw
      assert term.weight == 2.0
    for task in list_tasks():
      rewards = load_env_cfg(task, play=play).rewards
      if task in (*CASTER1_MOUNT_TASKS, WIDE_TASK, WIDE2_TASK, MIX_TASK):
        assert rewards["mount_yaw"].weight == 2.0, task
      else:
        assert "mount_yaw" not in rewards, task
  assert CASTER1_MOUNT_YAW_WEIGHT == 2.0


def test_mount_success_within_loosens_only_the_angular_speed_bounds(monkeypatch):
  # Env 0 spins at 0.5 rad/s, env 1's board at 0.5, env 2 at 0.9, env 3 is
  # still but 0.1 rad off in yaw. mount_metrics marks only stillness stable.
  metrics = _settled_metrics(4)
  metrics["robot_angular_speed"] = torch.tensor([0.5, 0.0, 0.9, 0.0])
  metrics["board_angular_speed"] = torch.tensor([0.0, 0.5, 0.0, 0.0])
  metrics["yaw_error"] = torch.tensor([0.0, 0.0, 0.0, 0.1])
  metrics["stable"] = torch.zeros(4, dtype=torch.bool)
  monkeypatch.setattr(mount, "mount_metrics", lambda _: metrics)
  env = _stub_env(4)
  cfg = TerminationTermCfg(func=mount.mount_success_within)
  strict = mount.mount_success_within(cfg, env)
  loose = mount.mount_success_within(cfg, env)
  for _ in range(2):
    done_strict = strict(env, dwell_s=1.0, max_board_x=0.03, max_angular_speed=0.3)
    done_loose = loose(env, dwell_s=1.0, max_board_x=0.03, max_angular_speed=0.8)
  assert done_strict.tolist() == [False, False, False, False]
  assert done_loose.tolist() == [True, True, False, False]
  # The loose check still bounds the board's fore-aft offset.
  metrics["offset_error"][0, 0] = 0.035
  assert not loose(env, dwell_s=1.0, max_board_x=0.03, max_angular_speed=0.8)[0]


def test_caster_board_touches_only_the_board_and_its_events():
  cfg = pupper_skate_split_steer_env_cfg()
  before = _cfg_text(cfg)
  _caster_board(cfg, "single")
  after = _cfg_text(cfg)
  for key in ("sensors", "commands", "rewards", "terminations", "observations"):
    assert after[key] == before[key], key
  assert after["robot"] == before["robot"]
  assert after["board"] != before["board"]
  assert after["events"] != before["events"]


@pytest.mark.parametrize("play", [False, True])
def test_caster1_mount_tasks_leave_the_other_tasks_as_they_were(play):
  makers = {
    "steer_caster1": lambda play: pupper_skate_split_caster_env_cfg(
      play=play, layout="single"
    ),
    "back_carve_caster1": lambda play: pupper_skate_split_caster_back_carve_env_cfg(
      play=play, layout="single"
    ),
    "ramp_caster1": lambda play: pupper_skate_split_caster_ramp_env_cfg(
      play=play, layout="single"
    ),
    "caster_front": pupper_skate_split_caster_env_cfg,
    "balance": pupper_skate_split_balance_env_cfg,
    "steer": pupper_skate_split_steer_env_cfg,
    "mount": pupper_skate_mount_env_cfg,
    "mount_settle": lambda play: pupper_skate_mount_env_cfg(play=play, stage=0),
    "mount_settle_caster1": lambda play: pupper_skate_mount_caster1_env_cfg(
      play=play, stage=0
    ),
    "mount_one_foot_caster1": lambda play: pupper_skate_mount_caster1_env_cfg(
      play=play, stage=1
    ),
    "mount_settle_wide_caster1": pupper_skate_mount_settle_wide_caster1_env_cfg,
  }
  before = {name: _cfg_text(make(play=play)) for name, make in makers.items()}
  # Built in between, so a shared dict or range object would show.
  for stage in (0, 1, 2):
    pupper_skate_mount_caster1_env_cfg(play=play, stage=stage)
  pupper_skate_mount_settle_wide_caster1_env_cfg(play=play)
  pupper_skate_mount_settle_wide_caster1_env_cfg(
    play=play, board_dy=CASTER1_MOUNT_WIDE2_BOARD_DY
  )
  pupper_skate_mount_one_foot_mix_caster1_env_cfg(play=play)
  for name, make in makers.items():
    assert _cfg_text(make(play=play)) == before[name], name


@pytest.fixture(scope="module")
def caster1_mount_env():
  cfg = pupper_skate_mount_caster1_env_cfg(play=True, stage=2)
  cfg.scene.num_envs = 64
  cfg.seed = 0
  env = ManagerBasedRlEnv(cfg=cfg, device=get_test_device())
  env.reset()
  yield env
  env.close()


@pytest.mark.slow
def test_caster1_mount_swivel_starts_at_any_angle(caster1_mount_env):
  env = caster1_mount_env
  board = env.scene["board"]
  ids, _ = board.find_joints(("caster_f_swivel",))
  angle = board.data.joint_pos[:, ids[0]]
  assert angle.min() > -math.pi - 1e-6 and angle.max() < math.pi + 1e-6
  assert float(angle.max() - angle.min()) > 3.0


@pytest.mark.slow
def test_caster1_mount_builds_three_wheels_and_proprio_obs(caster1_mount_env):
  env = caster1_mount_env
  board = env.scene["board"]
  geoms, _ = board.find_geoms(wheel_geom_names(CASTER_SINGLE_PARAMS))
  assert len(geoms) == 3
  obs = env.observation_manager.compute()
  actor = obs["actor"]
  assert isinstance(actor, torch.Tensor) and actor.shape == (64, 48 * 20)
  assert torch.isfinite(actor).all()


@pytest.mark.slow
@pytest.mark.parametrize("task", CASTER1_MOUNT_TASKS)
def test_caster1_mount_tasks_build_and_step(task):
  cfg = load_env_cfg(task)
  cfg.scene.num_envs = 2
  cfg.seed = 0
  env = ManagerBasedRlEnv(cfg=cfg, device=get_test_device())
  try:
    obs, _ = env.reset()
    actor = obs["actor"]
    assert isinstance(actor, torch.Tensor) and actor.shape == (2, 48 * 20)
    for _ in range(5):
      obs, reward, _, _, _ = env.step(torch.zeros(2, 12, device=env.device))
      assert torch.isfinite(reward).all()
  finally:
    env.close()


@pytest.mark.slow
def test_caster1_nominal_terminal_pose_can_complete():
  """The split stance on the Caster1 board meets the tighter success window.

  PR #1's terminal-hold check on the single-caster board, swivel at a random
  angle: the goal is attainable, not that the dog can mount from the floor.
  """
  cfg = pupper_skate_mount_caster1_env_cfg(play=True, stage=0)
  cfg.scene.num_envs = 1
  cfg.seed = 0
  cfg.events["reset_mount"].params.update(
    xy_noise=0.0, yaw_noise=0.0, relative_yaw_noise=0.0
  )
  for name in tuple(cfg.events):
    if cfg.events[name].mode == "startup":
      del cfg.events[name]
  env = ManagerBasedRlEnv(cfg=cfg, device=get_test_device())
  try:
    env.reset()
    target = torch.tensor(SKATE_SPLIT_POSE, device=env.device)
    action = (target - env.scene["robot"].data.default_joint_pos) / 0.75
    completed = False
    for step in range(120):
      _, reward, terminated, truncated, _ = env.step(action)
      assert torch.isfinite(reward).all()
      assert not truncated.any()
      if terminated.any():
        assert env.termination_manager.get_term("mount_success").all()
        assert (step + 1) * env.step_dt >= 1.5
        completed = True
        break
    assert completed, "The terminal stance never met the Caster1 success dwell"
  finally:
    env.close()


##
# Caster1 MountSettleWide: the settle start with the board further out.
##


def test_settle_wide_task_is_registered_after_the_settle_stage():
  assert WIDE_TASK in list_tasks()
  assert load_runner_cls(WIDE_TASK) is PupperOnPolicyRunner
  rl = load_rl_cfg(WIDE_TASK)
  settle = load_rl_cfg(CASTER1_MOUNT_TASKS[0])
  assert isinstance(rl, RslRlOnPolicyRunnerCfg)
  assert rl.experiment_name == "pupper_skate_mount_settle_wide_caster1"
  rl.experiment_name = settle.experiment_name
  assert repr(rl) == repr(settle)
  for play in (False, True):
    assert _cfg_text(load_env_cfg(WIDE_TASK, play=play)) == _cfg_text(
      pupper_skate_mount_settle_wide_caster1_env_cfg(play=play)
    ), play


@pytest.mark.parametrize("play", [False, True])
def test_settle_wide_differs_from_the_settle_stage_only_in_its_board_offset(play):
  wide = pupper_skate_mount_settle_wide_caster1_env_cfg(play=play)
  stage = pupper_skate_mount_caster1_env_cfg(play=play, stage=0)
  a, b = _cfg_text(wide), _cfg_text(stage)
  for key in a:
    if key != "events":
      assert a[key] == b[key], key
  assert list(wide.events) == list(stage.events)
  for name in wide.events:
    if name != "reset_mount":
      assert repr(wide.events[name]) == repr(stage.events[name]), name
  reset = wide.events["reset_mount"]
  assert reset.func is mount.reset_mount_mixed and reset.mode == "reset"
  settle = stage.events["reset_mount"].params
  x, y = settle["board_offset"]
  assert reset.params["starts"] == tuple(
    {**settle, "board_offset": (x, y + dy)} for dy in CASTER1_MOUNT_WIDE_BOARD_DY
  )
  assert reset.params["shares"] == (1.0,) * 5
  assert CASTER1_MOUNT_WIDE_BOARD_DY == (0.0, 0.01, 0.02, 0.03, 0.04)
  # The stage's own start is one of them; success still asks for its offset.
  assert reset.params["starts"][0] == settle
  assert repr(wide.terminations) == repr(stage.terminations)


def test_settle_wide_left_feet_stay_inside_the_deck_outline():
  """At every offset both left foot centres are inside the success inset."""
  _, _, data = _seed_geometry(0)
  board_x, board_y = (
    pupper_skate_mount_env_cfg(stage=0).events["reset_mount"].params["board_offset"]
  )
  for dy in CASTER1_MOUNT_WIDE_BOARD_DY:
    for leg in ("front_l", "back_l"):
      foot = data.site(f"leg_{leg}_3_foot_site").xpos
      x = torch.tensor([foot[0] - board_x])
      lateral = abs(foot[1] - (board_y + dy))
      assert lateral <= float(mount._half_width(x)) - mount.MOUNT_DECK_INSET, (dy, leg)


def test_reset_mount_mixed_resets_each_env_once_by_share(monkeypatch):
  calls = []
  monkeypatch.setattr(
    mount, "reset_mount_layout", lambda env, ids, **p: calls.append((ids, p))
  )
  env = cast(ManagerBasedRlEnv, SimpleNamespace(num_envs=4000, device="cpu"))
  torch.manual_seed(0)
  mount.reset_mount_mixed(env, None, starts=({"k": 0}, {"k": 1}), shares=(1, 3))
  assert [p for _, p in calls] == [{"k": 0}, {"k": 1}]
  ids = torch.cat([i for i, _ in calls])
  assert sorted(ids.tolist()) == list(range(4000))
  assert len(calls[0][0]) == pytest.approx(1000, abs=120)
  calls.clear()
  subset = torch.tensor([3, 7])
  mount.reset_mount_mixed(env, subset, starts=({"k": 0}, {"k": 1}), shares=(0, 1))
  assert len(calls) == 1 and calls[0][0].tolist() == [3, 7]
  with pytest.raises(ValueError):
    mount.reset_mount_mixed(env, None, starts=({"k": 0},), shares=(1, 1))


@pytest.mark.slow
def test_settle_wide_task_builds_steps_and_spreads_its_board():
  cfg = load_env_cfg(WIDE_TASK)
  cfg.scene.num_envs = 40
  cfg.seed = 0
  env = ManagerBasedRlEnv(cfg=cfg, device=get_test_device())
  try:
    obs, _ = env.reset()
    actor = obs["actor"]
    assert isinstance(actor, torch.Tensor) and actor.shape == (40, 48 * 20)
    lateral = (
      env.scene["board"].data.root_link_pos_w[:, 1]
      - env.scene["robot"].data.root_link_pos_w[:, 1]
    ).cpu()
    # Board offset 0.146 + dy, robot xy noise 3 mm, scene yaw 0.02 rad.
    dy = (
      lateral
      - pupper_skate_mount_env_cfg(stage=0)
      .events["reset_mount"]
      .params["board_offset"][1]
    )
    levels = torch.tensor(CASTER1_MOUNT_WIDE_BOARD_DY)
    nearest = (dy[:, None] - levels[None]).abs().min(dim=1)
    assert (nearest.values < 0.006).all()
    assert len(set(nearest.indices.tolist())) >= 4
    for _ in range(5):
      obs, reward, _, _, _ = env.step(torch.zeros(40, 12, device=env.device))
      assert torch.isfinite(reward).all()
  finally:
    env.close()


##
# Caster1 MountSettleWide2 and MountOneFootMix.
##


def test_wide2_and_mix_tasks_are_registered_with_their_own_log_dirs():
  for task, cfg_fn, base, log in (
    (
      WIDE2_TASK,
      lambda play: pupper_skate_mount_settle_wide_caster1_env_cfg(
        play=play, board_dy=CASTER1_MOUNT_WIDE2_BOARD_DY
      ),
      CASTER1_MOUNT_TASKS[0],
      "pupper_skate_mount_settle_wide2_caster1",
    ),
    (
      MIX_TASK,
      pupper_skate_mount_one_foot_mix_caster1_env_cfg,
      CASTER1_MOUNT_TASKS[1],
      "pupper_skate_mount_one_foot_mix_caster1",
    ),
  ):
    assert task in list_tasks()
    assert load_runner_cls(task) is PupperOnPolicyRunner
    rl = load_rl_cfg(task)
    assert isinstance(rl, RslRlOnPolicyRunnerCfg)
    assert rl.experiment_name == log
    rl.experiment_name = load_rl_cfg(base).experiment_name
    assert repr(rl) == repr(load_rl_cfg(base))
    for play in (False, True):
      assert _cfg_text(load_env_cfg(task, play=play)) == _cfg_text(cfg_fn(play)), (
        task,
        play,
      )


def test_wide2_overlaps_the_first_bridge_and_reaches_the_one_foot_gap():
  assert CASTER1_MOUNT_WIDE2_BOARD_DY == (0.03, 0.04, 0.05, 0.06, 0.07)
  assert CASTER1_MOUNT_WIDE2_BOARD_DY[0] < CASTER1_MOUNT_WIDE_BOARD_DY[-1]
  wide2 = load_env_cfg(WIDE2_TASK)
  settle = pupper_skate_mount_caster1_env_cfg(stage=0).events["reset_mount"].params
  x, y = settle["board_offset"]
  starts = wide2.events["reset_mount"].params["starts"]
  assert starts == tuple(
    {**settle, "board_offset": (x, y + dy)} for dy in CASTER1_MOUNT_WIDE2_BOARD_DY
  )
  # The top start is within 1 mm of the one-foot start's lateral gap.
  one_foot = pupper_skate_mount_env_cfg(stage=1).events["reset_mount"].params
  assert one_foot["board_offset"][1] - starts[-1]["board_offset"][1] == (
    pytest.approx(-0.001)
  )


@pytest.mark.parametrize("play", [False, True])
def test_one_foot_mix_differs_from_the_one_foot_stage_only_in_its_reset(play):
  mix = pupper_skate_mount_one_foot_mix_caster1_env_cfg(play=play)
  stage = pupper_skate_mount_caster1_env_cfg(play=play, stage=1)
  a, b = _cfg_text(mix), _cfg_text(stage)
  for key in a:
    if key != "events":
      assert a[key] == b[key], key
  assert list(mix.events) == list(stage.events)
  for name in mix.events:
    if name != "reset_mount":
      assert repr(mix.events[name]) == repr(stage.events[name]), name
  reset = mix.events["reset_mount"]
  assert reset.func is mount.reset_mount_mixed
  wide, one_foot = reset.params["starts"]
  assert one_foot == stage.events["reset_mount"].params
  settle = pupper_skate_mount_env_cfg(play=play, stage=0).events["reset_mount"].params
  assert wide == {
    **settle,
    "board_offset": (
      settle["board_offset"][0],
      settle["board_offset"][1] + CASTER1_MOUNT_ONE_FOOT_MIX_DY,
    ),
  }
  assert reset.params["shares"] == (0.5, 0.5)
  assert CASTER1_MOUNT_ONE_FOOT_MIX_SHARE == 0.5
  assert CASTER1_MOUNT_ONE_FOOT_MIX_DY == 0.06


@pytest.mark.slow
@pytest.mark.parametrize("task", [WIDE2_TASK, MIX_TASK])
def test_wide2_and_mix_tasks_build_and_step(task):
  cfg = load_env_cfg(task)
  cfg.scene.num_envs = 16
  cfg.seed = 0
  env = ManagerBasedRlEnv(cfg=cfg, device=get_test_device())
  try:
    obs, _ = env.reset()
    actor = obs["actor"]
    assert isinstance(actor, torch.Tensor) and actor.shape == (16, 48 * 20)
    for _ in range(5):
      obs, reward, _, _, _ = env.step(torch.zeros(16, 12, device=env.device))
      assert torch.isfinite(reward).all()
  finally:
    env.close()
