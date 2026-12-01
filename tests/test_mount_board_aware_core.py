"""Geometry and issued-command contracts without simulator or training runs."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import (
  DEFAULT_POSE,
  JOINT_NAMES,
)
from mjlab.tasks.pupper_skate.mdp import mount_board_aware as core
from mjlab.utils.buffers import CircularBuffer
from mjlab.utils.lab_api.math import quat_apply, quat_from_euler_xyz, quat_mul


def _quat(roll: float = 0.0, pitch: float = 0.0, yaw: float = 0.0):
  return quat_from_euler_xyz(
    torch.tensor([roll]), torch.tensor([pitch]), torch.tensor([yaw])
  )


def _geometry():
  robot_position = torch.tensor([[0.3, -0.2, 0.17]])
  robot_quaternion = _quat(0.13, -0.2, 0.7)
  deck_position = torch.tensor([[0.25, 0.02, 0.095]])
  deck_quaternion = _quat(-0.1, 0.04, 0.3)
  feet = torch.tensor(
    [[[0.4, -0.3, 0.02], [0.4, 0.0, 0.12], [0.2, -0.3, 0.02], [0.2, 0.0, 0.12]]]
  )
  return robot_position, robot_quaternion, deck_position, deck_quaternion, feet


def test_rigid_features_are_invariant_to_common_world_rotation_and_translation():
  values = _geometry()
  expected = core.board_pose_features(*values)
  global_rotation = _quat(-0.4, 0.23, -0.9)
  translation = torch.tensor([[2.1, -1.4, 0.4]])
  rp, rq, dp, dq, feet = values
  transformed = (
    quat_apply(global_rotation, rp) + translation,
    quat_mul(global_rotation, rq),
    quat_apply(global_rotation, dp) + translation,
    quat_mul(global_rotation, dq),
    quat_apply(global_rotation[:, None].expand(-1, 4, -1), feet) + translation[:, None],
  )
  for actual, reference in zip(
    core.board_pose_features(*transformed), expected, strict=True
  ):
    torch.testing.assert_close(actual, reference, atol=7e-7, rtol=1e-5)


def test_identity_and_quaternion_sign_produce_correct_rotation_columns():
  zero = torch.zeros(1, 3)
  feet = torch.arange(12, dtype=torch.float32).reshape(1, 4, 3) * 0.01
  position, rotation, actual_feet = core.board_pose_features(
    zero, _quat(), torch.tensor([[1.0, 2.0, 3.0]]), _quat(), feet
  )
  torch.testing.assert_close(position, torch.tensor([[1.0, 2.0, 3.0]]))
  torch.testing.assert_close(rotation, torch.tensor([[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]]))
  torch.testing.assert_close(actual_feet, feet.flatten(1))
  values = list(_geometry())
  reference = core.board_pose_features(*values)
  values[1] *= -1
  values[3] *= -1
  for actual, expected in zip(
    core.board_pose_features(*values), reference, strict=True
  ):
    torch.testing.assert_close(actual, expected)


def test_rotation_encoding_is_column_major_and_uses_roll_not_only_yaw():
  zero = torch.zeros(1, 3)
  _, rotation, _ = core.board_pose_features(
    zero, _quat(), zero, _quat(roll=torch.pi / 2), torch.zeros(1, 4, 3)
  )
  torch.testing.assert_close(
    rotation, torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 1.0]]), atol=1e-6, rtol=0
  )


def _frame_inputs(batch: int = 2):
  return [
    torch.full((batch, size), float(index + 1))
    for index, (_, size) in enumerate(core.BOARD_AWARE_OBS_COMPONENTS)
  ]


def test_frame_layout_scales_and_support_order_are_exact():
  values = _frame_inputs()
  values[-1] = torch.tensor([[True, False, False, True], [False, True, True, False]])
  frame = core.assemble_board_aware_frame(*values)
  assert frame.shape == (2, 67)
  torch.testing.assert_close(frame[:, :3], torch.full((2, 3), 0.25))
  torch.testing.assert_close(frame[:, 18:30], torch.full((2, 12), 0.2))
  torch.testing.assert_close(frame[:, 30:42], values[4])
  torch.testing.assert_close(frame[:, 42:45], values[5])
  torch.testing.assert_close(frame[:, 45:51], values[6])
  torch.testing.assert_close(frame[:, 51:63], values[7])
  torch.testing.assert_close(frame[:, 63:67], values[8].float())


@pytest.mark.parametrize("component", range(9))
def test_wrong_feature_dimensions_cannot_silently_shift_other_fields(component):
  values = _frame_inputs()
  values[component] = values[component][:, :-1]
  with pytest.raises(ValueError, match="feature shape"):
    core.assemble_board_aware_frame(*values)


def test_frame_clips_finite_extremes_and_preserves_nonfinite_faults():
  values = _frame_inputs()
  values[2][:] = 1000.0
  values[4][:] = -1000.0
  values[5][0, 0] = torch.nan
  values[5][0, 1] = torch.inf
  values[5][0, 2] = -torch.inf
  frame = core.assemble_board_aware_frame(*values)
  assert torch.equal(frame[:, 6:18], torch.full((2, 12), 100.0))
  assert torch.equal(frame[:, 30:42], torch.full((2, 12), -100.0))
  assert torch.isnan(frame[0, 42])
  assert torch.isposinf(frame[0, 43])
  assert torch.isneginf(frame[0, 44])


def test_native_four_frame_history_and_subset_reset_match_export_contract():
  buffer = CircularBuffer(4, 2, "cpu")
  frame = torch.zeros(2, 67)
  for tick in range(5):
    frame = torch.zeros(2, 67)
    frame[:, 42] = torch.tensor([tick, tick + 10])
    buffer.append(frame)
  flat = buffer.buffer.flatten(1)
  assert flat.shape == (2, 268)
  assert flat[:, 42::67].tolist() == [[1, 2, 3, 4], [11, 12, 13, 14]]
  buffer.reset(torch.tensor([0]))
  frame[:, 42] = torch.tensor([99, 15])
  buffer.append(frame)
  assert buffer.buffer.flatten(1)[:, 42::67].tolist() == [
    [99, 99, 99, 99],
    [12, 13, 14, 15],
  ]


def _action():
  action = cast(Any, object.__new__(core.BoardAwareMountAction))
  home = torch.tensor(DEFAULT_POSE).expand(2, -1).clone()
  bounds = torch.stack((home - 0.1, home + 0.2), dim=-1)
  bounds[1] += 0.01
  action._entity = SimpleNamespace(
    data=SimpleNamespace(default_joint_pos=home, joint_pos_limits=bounds)
  )
  action.cfg = SimpleNamespace(clip=None)
  action._target_ids = torch.arange(12)
  action._scale = 0.75
  action._offset = home.clone()
  action._raw_actions = torch.zeros(2, 12)
  action._processed_actions = torch.zeros(2, 12)
  action.total_action = torch.zeros(2, 12)
  action.previous_total_action = torch.zeros(2, 12)
  return action


def test_constructor_rejects_nonhome_offset_and_noncanonical_defaults(monkeypatch):
  cfg = core.BoardAwareMountActionCfg(
    entity_name="robot",
    actuator_names=JOINT_NAMES,
    scale=0.75,
    use_default_offset=False,
  )
  env = cast(Any, SimpleNamespace(step_dt=0.02))
  with pytest.raises(ValueError, match="HOME offset"):
    core.BoardAwareMountAction(cfg, env)

  def initialize(self, *_):
    prepared = _action()
    self.__dict__.update(prepared.__dict__)
    self._target_names = list(JOINT_NAMES)
    self._entity.data.default_joint_pos[0, 0] += 0.01

  cfg.use_default_offset = True
  monkeypatch.setattr(core.JointPositionAction, "__init__", initialize)
  with pytest.raises(ValueError, match="HOME defaults"):
    core.BoardAwareMountAction(cfg, env)


def test_actual_action_path_clamps_per_world_and_preserves_raw_ppo_actions():
  action = _action()
  raw = torch.tensor([[100.0] * 12, [-100.0] * 12])
  action.process_actions(raw)
  bounds = action._entity.data.joint_pos_limits
  torch.testing.assert_close(action._processed_actions[0], bounds[0, :, 1])
  torch.testing.assert_close(action._processed_actions[1], bounds[1, :, 0])
  torch.testing.assert_close(action.raw_action, raw)
  home = action._entity.data.default_joint_pos
  torch.testing.assert_close(
    action.total_action, (action._processed_actions - home) / 0.75
  )
  first = action.total_action.clone()
  action.process_actions(torch.zeros_like(raw))
  torch.testing.assert_close(action.previous_total_action, first)
  assert not action.total_action.any()


def test_reset_clears_only_selected_world_feedback_and_processed_target():
  action = _action()
  action.process_actions(torch.full((2, 12), 0.1))
  processed = action._processed_actions.clone()
  feedback = action.total_action.clone()
  action.reset(torch.tensor([0]))
  assert not action.raw_action[0].any()
  assert not action.total_action[0].any()
  assert not action.previous_total_action[0].any()
  torch.testing.assert_close(
    action._processed_actions[0], action._entity.data.default_joint_pos[0]
  )
  torch.testing.assert_close(action._processed_actions[1], processed[1])
  torch.testing.assert_close(action.total_action[1], feedback[1])


def _env(monkeypatch):
  rp, rq, dp, dq, feet = (
    value.expand(2, *value.shape[1:]).clone() for value in _geometry()
  )
  action = _action()
  data = SimpleNamespace(
    root_link_pos_w=rp,
    root_link_quat_w=rq,
    site_pos_w=feet,
    root_link_ang_vel_b=torch.full((2, 3), 0.2),
    projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]).expand(2, -1).clone(),
    joint_pos=action._entity.data.default_joint_pos.clone(),
    default_joint_pos=action._entity.data.default_joint_pos.clone(),
    joint_vel=torch.full((2, 12), 0.4),
  )
  robot = SimpleNamespace(
    data=data,
    find_joints=lambda *_args, **_kwargs: (list(range(12)), list(JOINT_NAMES)),
    find_sites=lambda *_args, **_kwargs: (
      list(range(4)),
      list(core.BOARD_AWARE_FOOT_SITES),
    ),
  )
  board = SimpleNamespace(
    data=SimpleNamespace(body_link_pos_w=dp[:, None], body_link_quat_w=dq[:, None]),
    find_bodies=lambda *_args: ([0], ["deck"]),
  )
  env = SimpleNamespace(
    num_envs=2,
    device="cpu",
    scene={"robot": robot, "board": board},
    action_manager=SimpleNamespace(get_term=lambda _: action),
  )
  monkeypatch.setattr(
    core,
    "mount_metrics",
    lambda _: {
      "deck_contacts": torch.tensor([[True, False], [False, True]]),
      "ground_contacts": torch.tensor([[False, True], [True, False]]),
    },
  )
  return cast(Any, env)


def test_actor_observes_changed_board_pose_without_any_proprioceptive_change(
  monkeypatch,
):
  env = _env(monkeypatch)
  initial_rng = torch.get_rng_state()
  before = core.mount_board_aware_actor_obs(env, add_noise=False)
  assert torch.equal(initial_rng, torch.get_rng_state())
  env.scene["board"].data.body_link_pos_w[0, 0, 1] += 0.02
  after = core.mount_board_aware_actor_obs(env, add_noise=False)
  torch.testing.assert_close(after[:, :42], before[:, :42])
  assert not torch.equal(after[0, 42:45], before[0, 42:45])
  torch.testing.assert_close(after[1], before[1])
  torch.testing.assert_close(after[:, 45:], before[:, 45:])


def test_noise_preserves_rotation_and_gravity_geometry_without_noising_feedback(
  monkeypatch,
):
  env = _env(monkeypatch)
  clean = core.mount_board_aware_actor_obs(env, add_noise=False)
  torch.manual_seed(7)
  noisy = core.mount_board_aware_actor_obs(env, add_noise=True)
  torch.testing.assert_close(noisy[:, 3:6].norm(dim=-1), torch.ones(2))
  axes = noisy[:, 45:51].reshape(2, 2, 3)
  torch.testing.assert_close(axes.norm(dim=-1), torch.ones(2, 2))
  torch.testing.assert_close(
    (axes[:, 0] * axes[:, 1]).sum(-1), torch.zeros(2), atol=1e-6, rtol=0
  )
  torch.testing.assert_close(noisy[:, 30:42], clean[:, 30:42])
  torch.testing.assert_close(noisy[:, 63:67], clean[:, 63:67])
  assert (noisy[:, 42:45] - clean[:, 42:45]).abs().max() <= 0.005001


def test_actor_advances_shared_imu_latency_once_and_only_for_six_imu_values(
  monkeypatch,
):
  env = _env(monkeypatch)
  seen = []

  def step(frame):
    seen.append(frame.clone())
    return frame + 0.1

  monkeypatch.setattr(
    core, "get_imu_latency_buffer", lambda *_: SimpleNamespace(step=step)
  )
  clean = core.mount_board_aware_actor_obs(env, add_noise=False)
  delayed = core.mount_board_aware_actor_obs(
    env, add_noise=False, imu_latency_distribution=(0.5, 0.5)
  )
  assert len(seen) == 1 and seen[0].shape == (2, 6)
  torch.testing.assert_close(delayed[:, :3], clean[:, :3] + 0.025)
  torch.testing.assert_close(delayed[:, 3:6], clean[:, 3:6] + 0.1)
  torch.testing.assert_close(delayed[:, 6:], clean[:, 6:])


def test_metadata_is_fresh_complete_and_strictly_typed():
  metadata = core.board_aware_mount_metadata()
  core.validate_board_aware_mount_metadata(metadata)
  assert sum(item["size"] for item in metadata["components"]) == 67
  assert metadata["components"][-1]["offset"] == 63
  metadata["joint_names"][0] = "changed"
  assert core.board_aware_mount_metadata()["joint_names"][0] == JOINT_NAMES[0]
  for key, bad in (("version", True), ("frame_size", 67.0), ("history_length", 4.0)):
    wrong = deepcopy(core.board_aware_mount_metadata())
    wrong[key] = bad
    with pytest.raises(ValueError, match="contract"):
      core.validate_board_aware_mount_metadata(wrong)
  with pytest.raises(ValueError, match="contract"):
    core.validate_board_aware_mount_metadata({})
