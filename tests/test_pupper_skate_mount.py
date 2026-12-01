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

from mjlab.asset_zoo.robots.mini_cruiser.skateboard_constants import SkateboardParams
from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import (
  DEFAULT_POSE,
  JOINT_NAMES,
  SKATE_SPLIT_POSE,
  get_spec,
)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.pupper_skate.mdp import mount
from mjlab.tasks.pupper_skate.pupper_skate_mount_env_cfg import (
  pupper_skate_mount_env_cfg,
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
