"""An export must describe the same controls/reference that gets evaluated."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from skateboard.caster_mount.evaluate import validate_export_contract

from mjlab.tasks.tracking.config.pupper.export_trick import TRICK_OBS_COMPONENTS


def contract():
  q = torch.zeros(2, 12)
  quat = torch.tensor([[[1.0, 0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0, 0.0]]])
  motion = SimpleNamespace(
    time_step_total=2, joint_pos=q, joint_vel=q, body_quat_w=quat
  )
  cmd = SimpleNamespace(motion=motion, motion_anchor_body_index=0)
  data = SimpleNamespace(
    default_joint_pos=torch.zeros(1, 12),
    joint_pos_limits=torch.tensor([[[-1.0, 1.0]] * 12]),
  )
  env = SimpleNamespace(
    step_dt=0.02,
    scene={"robot": SimpleNamespace(data=data)},
    command_manager=SimpleNamespace(get_term=lambda _name: cmd),
  )
  policy = {
    "single_observation_size": 69,
    "observation_history": 1,
    "obs_spec": {
      "frame_order": "newest_first",
      "history": 1,
      "components": [{"name": n, "size": s} for n, s in TRICK_OBS_COMPONENTS],
    },
    "kp": 5.5,
    "kd": 0.25,
    "action_scale": 0.75,
    "default_joint_pos": [0.0] * 12,
    "joint_lower_limits": [-1.0] * 12,
    "joint_upper_limits": [1.0] * 12,
    "trick": {"name": "skate_mount", "frames": 2, "fps": 50, "duration_s": 0.04},
    "motion": {
      "joint_pos": q.tolist(),
      "joint_vel": q.tolist(),
      "anchor_quat_wxyz": quat[:, 0].tolist(),
    },
  }
  return policy, env


def test_valid_export_contract():
  policy, env = contract()
  validate_export_contract(policy, env)


@pytest.mark.parametrize("key", ["kp", "kd", "action_scale"])
def test_changed_control_semantics_rejected(key):
  policy, env = contract()
  policy[key] *= 2
  with pytest.raises(ValueError, match=key):
    validate_export_contract(policy, env)


@pytest.mark.parametrize("key", ["joint_pos", "joint_vel", "anchor_quat_wxyz"])
def test_changed_motion_channels_rejected(key):
  policy, env = contract()
  policy["motion"] = deepcopy(policy["motion"])
  policy["motion"][key][0][0] += 0.1
  with pytest.raises(ValueError, match=key):
    validate_export_contract(policy, env)


def test_changed_clock_rejected():
  policy, env = contract()
  policy["trick"]["fps"] = 52
  with pytest.raises(ValueError, match="timing"):
    validate_export_contract(policy, env)


def test_changed_observation_order_rejected():
  policy, env = contract()
  policy["obs_spec"]["components"].reverse()
  with pytest.raises(ValueError, match="observation"):
    validate_export_contract(policy, env)
