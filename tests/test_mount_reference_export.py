"""Pure export parity and opt-in reference contracts; no simulator stepping."""

import hashlib
import importlib.util
import json
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest
import torch
from rsl_rl.modules import EmpiricalNormalization

from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import DEFAULT_POSE, JOINT_NAMES
from mjlab.envs.mdp.actions.actions import JointPositionAction, JointPositionActionCfg
from mjlab.tasks.pupper.export import (
  BASE_OBS_COMPONENTS,
  CONTRACT_VERSION,
  MOUNT_REFERENCE_OBS_COMPONENTS,
  convert_pupper_policy,
  export_pupper_policy_from_env,
  json_forward,
  to_robot_order,
)
from mjlab.tasks.pupper_gait.export import (
  GAIT_OBS_COMPONENTS,
  export_pupper_gait_policy_from_env,
  gait_frame_kind,
)
from mjlab.tasks.pupper_skate.mdp.mount_reference import (
  MountReferenceAction,
  load_mount_reference,
  mount_reference_actor_obs,
)

if TYPE_CHECKING:
  from mjlab.entity import Entity


class _Actor(torch.nn.Module):
  """Actual nonlinear network and empirical normalization, with a small head."""

  def __init__(self, frame=48, history=20, zero=False):
    super().__init__()
    self.mlp = torch.nn.Sequential(
      torch.nn.Linear(frame * history, 32),
      torch.nn.ELU(),
      torch.nn.Linear(32, 16),
      torch.nn.ELU(),
      torch.nn.Linear(16, 12),
    )
    self.obs_normalizer = EmpiricalNormalization(frame * history)
    with torch.no_grad():
      cast(torch.Tensor, self.obs_normalizer._mean).copy_(
        torch.linspace(-0.4, 0.6, frame * history).reshape(1, -1)
      )
      cast(torch.Tensor, self.obs_normalizer._std).copy_(
        torch.linspace(0.5, 1.7, frame * history).reshape(1, -1)
      )
      if zero:
        head = self.mlp[-1]
        assert isinstance(head, torch.nn.Linear) and head.bias is not None
        head.weight.zero_()
        head.bias.zero_()
    self.eval()

  def forward(self, values):
    return self.mlp(self.obs_normalizer(values))


def _env(
  reference: bool = True,
) -> tuple[SimpleNamespace, JointPositionAction, SimpleNamespace]:
  """Supply exporter metadata and a concrete action without physics objects."""
  home = torch.tensor(DEFAULT_POSE).repeat(2, 1)
  limits = torch.tensor([-3.0, 3.0]).repeat(2, 12, 1)
  robot = SimpleNamespace(
    joint_names=JOINT_NAMES,
    data=SimpleNamespace(default_joint_pos=home, joint_pos_limits=limits),
    indexing=SimpleNamespace(ctrl_ids=torch.arange(12)),
  )
  action_cls = MountReferenceAction if reference else JointPositionAction
  action = object.__new__(action_cls)
  action._target_names = list(JOINT_NAMES)
  action._target_ids = torch.arange(12)
  action._action_dim = 12
  action._scale = 0.75
  action._offset = home.clone()
  # These are deliberate partial metadata doubles, never physics entities or
  # instantiated action configs. Cast only at their concrete action boundary.
  action._entity = cast("Entity", robot)
  action.cfg = cast(
    JointPositionActionCfg, SimpleNamespace(entity_name="robot", clip=None)
  )
  provider: Callable[..., object]
  if reference:
    assert isinstance(action, MountReferenceAction)
    action.reference_tick = torch.tensor([0, 327])
    action.reference_active = torch.tensor([True, True])
    action.total_action = torch.linspace(-0.4, 0.7, 24).reshape(2, 12)
    params = {"mount_reference": True}
    provider = mount_reference_actor_obs
  else:
    params = {
      "zero_reference": True,
      "frequency": 1.0,
      "blend_speed": 0.2,
      "n_samples": 3,
      "gallop_speed": 0.8,
    }

    def legacy_provider(*_: object) -> None:
      return None

    provider = legacy_provider
  observation = SimpleNamespace(func=provider, params=params, history_length=20)
  ranges = SimpleNamespace(
    lin_vel_x=(0.0, 0.0), lin_vel_y=(0.0, 0.0), ang_vel_z=(0.0, 0.0)
  )
  twist = SimpleNamespace(
    ranges=ranges,
    rel_standing_envs=1.0,
    heading_hold_kp=0.0,
    heading_hold_clip=0.1,
    heading_hold_yaw_threshold=0.1,
    heading_hold_walk_threshold=0.01,
  )
  gains = np.zeros((12, 10))
  biases = np.zeros((12, 10))
  gains[:, 0] = 5.5
  biases[:, 2] = -0.25
  env = SimpleNamespace(
    num_envs=2,
    device="cpu",
    step_dt=0.02,
    scene={"robot": robot},
    action_manager=SimpleNamespace(
      active_terms=["joint_pos"], get_term=lambda _: action
    ),
    observation_manager=SimpleNamespace(
      get_term_cfg=lambda *_: observation, group_obs_dim={"actor": (960,)}
    ),
    sim=SimpleNamespace(
      mj_model=SimpleNamespace(actuator_gainprm=gains, actuator_biasprm=biases)
    ),
    cfg=SimpleNamespace(
      commands={"twist": twist}, scene=SimpleNamespace(entities={"robot": robot})
    ),
  )
  return env, action, observation


@pytest.fixture(scope="module")
def audit_module():
  path = Path(__file__).parents[1] / "skateboard/tools/mount_audit.py"
  spec = importlib.util.spec_from_file_location("mount_reference_export_audit", path)
  assert spec is not None and spec.loader is not None
  module = importlib.util.module_from_spec(spec)
  sys.modules[spec.name] = module
  spec.loader.exec_module(module)
  return module


def test_reference_export_is_explicit_self_contained_and_does_not_advance_clock():
  env, action, _ = _env()
  assert isinstance(action, MountReferenceAction)
  actor = _Actor()
  ticks, previous = action.reference_tick.clone(), action.total_action.clone()
  actor_before = {key: value.clone() for key, value in actor.state_dict().items()}
  policy = export_pupper_policy_from_env(actor, env)
  # JSON roundtrip proves the reference is data, not a live tensor or local path.
  policy = json.loads(json.dumps(policy, allow_nan=False))
  reference = policy["mount_reference"]
  assert CONTRACT_VERSION == 2
  assert policy["contract_version"] == 3
  assert policy["mount_skill"] == {
    "schema_version": 2,
    "stage": "mount",
    "entry": "manually_aligned_floor_stand",
    "hardware_qualified": False,
    "board_center_offset_m": [-0.01, 0.23],
    "deck_top_m": 0.103,
  }
  assert policy["in_shape"] == [None, 960]
  assert policy["obs_spec"] == {
    "frame_order": "newest_first",
    "history": 20,
    "components": [
      {"name": name, "size": size} for name, size in MOUNT_REFERENCE_OBS_COMPONENTS
    ],
  }
  assert policy["action_scale"] == 0.75
  assert policy["heading_hold"]["kp"] == 0
  assert "gait_reference" not in policy
  assert reference == load_mount_reference()
  assert reference["version"] == 1
  assert reference["clock"] == "policy_inference_ticks_from_activation"
  assert reference["sample_period_s"] == 0.02
  assert reference["interpolation"] == "none"
  assert reference["end_behavior"] == "hold_last"
  table = np.asarray(reference["joint_targets"], dtype="<f4")
  assert table.shape == (751, 12)
  assert hashlib.sha256(table.tobytes()).hexdigest() == reference["target_table_sha256"]
  assert not any("path" in key for key in reference)
  torch.testing.assert_close(action.reference_tick, ticks, rtol=0, atol=0)
  torch.testing.assert_close(action.total_action, previous, rtol=0, atol=0)
  for key, value in actor.state_dict().items():
    torch.testing.assert_close(value, actor_before[key], rtol=0, atol=0)
  reference["joint_targets"][0][0] += 1
  assert reference != load_mount_reference()


@pytest.mark.parametrize("zero", [False, True])
def test_reference_actor_export_preserves_mean_with_folded_normalizer_and_history(zero):
  torch.manual_seed(411)
  actor = _Actor(zero=zero)
  env, _, _ = _env()
  # Deliberately distinct history frames catch an accidentally unreversed fold.
  values = torch.randn(9, 20, 48) + torch.arange(20).reshape(1, 20, 1) / 10
  values = values.flatten(1)
  with torch.no_grad():
    expected = actor(values).numpy()
  policy = export_pupper_policy_from_env(actor, env)
  predicted = json_forward(policy, to_robot_order(values, 20, 48))
  if zero:
    np.testing.assert_array_equal(expected, np.zeros((9, 12)))
    np.testing.assert_array_equal(predicted, expected)
  else:
    assert np.ptp(expected) > 0.1
    np.testing.assert_allclose(predicted, expected, atol=2e-6, rtol=1e-5)
    wrong_order = json_forward(policy, values.numpy())
    assert np.max(np.abs(wrong_order - expected)) > 0.01


def test_reference_dispatch_does_not_add_legacy_gait_tables():
  env, _, observation = _env()
  # Even stale legacy clock keys cannot turn a declared new family into gait.
  observation.params.update(
    frequency=1.0, blend_speed=0.2, n_samples=3, gallop_speed=0.8
  )
  assert gait_frame_kind(env) is None
  policy = export_pupper_gait_policy_from_env(_Actor(), env)
  assert policy["contract_version"] == 3
  assert "mount_reference" in policy and "gait_reference" not in policy


@pytest.mark.parametrize("reference", [True, False])
def test_exported_policy_satisfies_matching_public_audit_contract(
  audit_module, reference
):
  env, _, _ = _env(reference=reference)
  policy = export_pupper_gait_policy_from_env(_Actor(zero=True), env)
  audit_module.validate_mount_export(policy, env)
  # The interface has the same input/action dimensions, but its family cannot
  # be swapped merely by changing a version number or replacing a clock table.
  policy["contract_version"] = 2 if reference else 3
  with pytest.raises(ValueError, match="contract_version"):
    audit_module.validate_mount_export(policy, env)


@pytest.mark.parametrize(
  "fault", ["provider", "legacy_action", "extra_action", "home", "scale", "joint_order"]
)
def test_reference_export_rejects_incompatible_runtime_metadata(fault):
  env, action, observation = _env()
  if fault == "provider":
    observation.func = lambda *_: None
  elif fault == "legacy_action":
    env.action_manager.get_term = lambda _: object.__new__(JointPositionAction)
  elif fault == "extra_action":
    env.action_manager.active_terms.append("other")
  elif fault == "home":
    env.scene["robot"].data.default_joint_pos[0, 0] += 0.01
  elif fault == "scale":
    action._scale = 0.25
  else:
    action._target_names = list(reversed(JOINT_NAMES))
  with pytest.raises(ValueError):
    export_pupper_policy_from_env(_Actor(), env)


@pytest.mark.parametrize("marker", [None, False, 1])
def test_reference_action_cannot_be_exported_as_legacy_zero_reference(marker):
  env, _, observation = _env()
  if marker is None:
    observation.params.pop("mount_reference")
  else:
    observation.params["mount_reference"] = marker
  with pytest.raises(ValueError):
    export_pupper_policy_from_env(
      _Actor(), env, single_obs_dim=48, obs_components=GAIT_OBS_COMPONENTS
    )


@pytest.mark.parametrize(
  "fault",
  [
    "nonzero_command",
    "missing_command",
    "wrong_frame",
    "wrong_components",
    "no_imu",
    "wrong_history",
  ],
)
def test_reference_export_rejects_incompatible_declared_interface(fault):
  env, _, _ = _env()
  actor = _Actor(history=19 if fault == "wrong_history" else 20)
  kwargs: dict[str, Any] = {}
  if fault == "nonzero_command":
    kwargs["command_clip"] = {"vx": (0.0, 0.1), "vy": (0.0, 0.0), "wz": (0.0, 0.0)}
  elif fault == "missing_command":
    kwargs["command_clip"] = {"vx": (0.0, 0.0)}
  elif fault == "wrong_frame":
    kwargs["single_obs_dim"] = 36
  elif fault == "wrong_components":
    kwargs["obs_components"] = GAIT_OBS_COMPONENTS
  elif fault == "no_imu":
    kwargs["use_imu"] = False
  with pytest.raises(ValueError):
    export_pupper_policy_from_env(actor, env, **kwargs)


def test_legacy_zero_reference_export_keeps_contract2_and_constant_home_tables():
  env, _, _ = _env(reference=False)
  actor = _Actor()
  assert gait_frame_kind(env) == "zeroref"
  policy = export_pupper_gait_policy_from_env(actor, env)
  assert policy["contract_version"] == 2
  assert "mount_reference" not in policy and "mount_skill" not in policy
  assert policy["obs_spec"]["components"][-1] == {"name": "gait_reference", "size": 12}
  for name in ("trot_table", "gallop_table"):
    table = np.asarray(policy["gait_reference"][name])
    np.testing.assert_array_equal(
      table, np.tile(np.asarray(DEFAULT_POSE, dtype=np.float32), (3, 1))
    )
  assert policy["heading_hold"]["kp"] == 0


def test_generic_converter_retains_legacy_default_version_and_36_value_layout():
  actor = _Actor(frame=36)
  policy = convert_pupper_policy(
    actor,
    action_scale=0.75,
    kp=5.5,
    kd=0.25,
    default_joint_pos=DEFAULT_POSE,
    joint_lower_limits=[-3.0] * 12,
    joint_upper_limits=[3.0] * 12,
    observation_history=20,
    single_obs_dim=36,
  )
  assert policy["contract_version"] == 2
  assert policy["in_shape"] == [None, 720]
  assert policy["obs_spec"]["components"] == [
    {"name": name, "size": size} for name, size in BASE_OBS_COMPONENTS
  ]
  assert not {"mount_reference", "mount_skill", "gait_reference"}.intersection(policy)
