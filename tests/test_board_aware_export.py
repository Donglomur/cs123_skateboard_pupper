"""Board-aware export contracts and native-order network parity, without physics."""

import json
from collections.abc import Callable
from copy import deepcopy
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest
import torch
from rsl_rl.modules import EmpiricalNormalization

from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import DEFAULT_POSE, JOINT_NAMES
from mjlab.envs.mdp.actions.actions import JointPositionActionCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.tasks.pupper.export import json_forward, to_robot_order
from mjlab.tasks.pupper_skate import board_aware_export as export
from mjlab.tasks.pupper_skate.mdp.mount_board_aware import (
  BoardAwareMountAction,
  board_aware_mount_metadata,
  mount_board_aware_actor_obs,
)

if TYPE_CHECKING:
  from mjlab.entity import Entity


class _Actor(torch.nn.Module):
  def __init__(self, *, normalized: bool = True) -> None:
    super().__init__()
    self.mlp = torch.nn.Sequential(
      torch.nn.Linear(268, 32),
      torch.nn.ELU(),
      torch.nn.Linear(32, 16),
      torch.nn.ELU(),
      torch.nn.Linear(16, 12),
    )
    self.obs_normalizer: torch.nn.Module = (
      EmpiricalNormalization(268) if normalized else torch.nn.Identity()
    )
    if normalized:
      with torch.no_grad():
        cast(torch.Tensor, self.obs_normalizer._mean).copy_(
          torch.linspace(-0.3, 0.7, 268).reshape(1, -1)
        )
        cast(torch.Tensor, self.obs_normalizer._std).copy_(
          torch.linspace(0.4, 1.8, 268).reshape(1, -1)
        )
    self.eval()

  def forward(self, values: torch.Tensor) -> torch.Tensor:
    return self.mlp(self.obs_normalizer(values))


def _env(stage: str = "floor_free") -> tuple[SimpleNamespace, BoardAwareMountAction]:
  home = torch.tensor(DEFAULT_POSE).repeat(2, 1)
  robot = SimpleNamespace(
    joint_names=JOINT_NAMES,
    data=SimpleNamespace(
      default_joint_pos=home,
      joint_pos_limits=torch.tensor([-3.0, 3.0]).repeat(2, 12, 1),
    ),
    # Nontrivial actuator indices catch accidental use of the first twelve rows.
    indexing=SimpleNamespace(ctrl_ids=torch.arange(12) + 3),
  )
  action = object.__new__(BoardAwareMountAction)
  action._target_names = list(JOINT_NAMES)
  action._target_ids = torch.arange(12)
  action._action_dim = 12
  action._scale = 0.75
  action._offset = home.clone()
  action._entity = cast("Entity", robot)
  action.cfg = cast(
    JointPositionActionCfg, SimpleNamespace(entity_name="robot", clip=None)
  )
  action.total_action = torch.linspace(-0.3, 0.7, 24).reshape(2, 12)
  observation = ObservationTermCfg(
    func=mount_board_aware_actor_obs,
    params={"board_aware_mount": True},
    history_length=4,
    flatten_history_dim=True,
  )
  gains, biases = np.zeros((15, 10)), np.zeros((15, 10))
  gains[3:, 0], biases[3:, 2] = 5.5, -0.25
  env = SimpleNamespace(
    num_envs=2,
    device="cpu",
    step_dt=0.02,
    scene={
      "robot": robot,
      "board": SimpleNamespace(is_fixed_base=stage != "floor_free"),
    },
    action_manager=SimpleNamespace(
      active_terms=["joint_pos"], get_term=lambda _: action
    ),
    observation_manager=SimpleNamespace(
      get_term_cfg=lambda *_: observation,
      active_terms={"actor": ["policy"]},
      group_obs_concatenate={"actor": True},
      group_obs_dim={"actor": (268,)},
    ),
    sim=SimpleNamespace(
      mj_model=SimpleNamespace(actuator_gainprm=gains, actuator_biasprm=biases)
    ),
    cfg=SimpleNamespace(
      commands={},
      events={"reset_mount": SimpleNamespace(params={"curriculum_stage": stage})},
    ),
  )
  return env, action


@pytest.mark.parametrize("normalized", [False, True])
def test_native_oldest_first_json_matches_nonlinear_actor_without_reversal(
  normalized: bool,
) -> None:
  torch.manual_seed(177)
  actor = _Actor(normalized=normalized)
  env, action = _env()
  actor_before = {key: value.clone() for key, value in actor.state_dict().items()}
  feedback_before = action.total_action.clone()
  # Strongly distinct frames expose both wrong column order and normalization.
  x = torch.randn(7, 268) * 0.2
  x += torch.arange(4).repeat_interleave(67) * 0.6
  with torch.no_grad():
    expected = actor(x).numpy()
  policy = export.export_board_aware_policy_from_env(actor, env)
  policy = json.loads(json.dumps(policy, allow_nan=False))
  np.testing.assert_allclose(json_forward(policy, x.numpy()), expected, atol=2e-6)
  reversed_result = json_forward(policy, to_robot_order(x, 4, 67))
  assert np.max(np.abs(reversed_result - expected)) > 0.01
  assert policy["in_shape"] == [None, 268]
  assert policy["layers"][-1]["shape"] == [None, 12]
  assert [layer["activation"] for layer in policy["layers"]] == ["elu", "elu", ""]
  assert policy["kp"] == 5.5 and policy["kd"] == 0.25
  assert (
    policy["default_joint_pos"] == env.scene["robot"].data.default_joint_pos[0].tolist()
  )
  assert policy["joint_lower_limits"] == [-3.0] * 12
  assert policy["joint_upper_limits"] == [3.0] * 12
  assert policy["contract_version"] == 4
  assert policy["control_orientation"] is False
  assert policy["use_imu"] is True
  assert policy["action_scale"] == 0.75
  assert policy["board_aware_mount"] == board_aware_mount_metadata()
  assert policy["obs_spec"] == {
    "frame_order": "oldest_first",
    "history": 4,
    "components": [
      {"name": component["name"], "size": component["size"]}
      for component in board_aware_mount_metadata()["components"]
    ],
  }
  for forbidden in (
    "gait_reference",
    "mount_reference",
    "heading_hold",
    "command_clip",
  ):
    assert forbidden not in policy
  torch.testing.assert_close(action.total_action, feedback_before, rtol=0, atol=0)
  for key, value in actor_before.items():
    torch.testing.assert_close(actor.state_dict()[key], value, rtol=0, atol=0)


@pytest.mark.parametrize(
  ("stage", "full_floor", "fixed", "entry"),
  [
    ("settle_fixed", False, True, "curriculum_partial_start"),
    ("one_foot_fixed", False, True, "curriculum_partial_start"),
    ("floor_fixed", True, True, "manually_aligned_floor_stand"),
    ("floor_free", True, False, "manually_aligned_floor_stand"),
  ],
)
def test_curriculum_exports_never_relabel_partial_or_fixed_starts(
  stage: str, full_floor: bool, fixed: bool, entry: str
) -> None:
  env, _ = _env(stage)
  policy = export.export_board_aware_policy_from_env(_Actor(), env)
  assert policy["mount_skill"] == {
    "schema_version": 3,
    "stage": stage,
    "entry": entry,
    "full_floor_start": full_floor,
    "fixed_board": fixed,
    "hardware_qualified": False,
    "board_center_offset_m": [-0.01, 0.23],
    "deck_top_m": 0.103,
  }


def _observation(env: SimpleNamespace) -> ObservationTermCfg:
  return env.observation_manager.get_term_cfg("actor", "policy")


@pytest.mark.parametrize(
  ("change", "message"),
  [
    (lambda env, _: _observation(env).params.clear(), "marker must match"),
    (lambda env, _: setattr(_observation(env), "func", lambda *_: None), "provider"),
    (
      lambda env, _: setattr(env.action_manager, "get_term", lambda _: object()),
      "action",
    ),
    (lambda env, _: _observation(env).params.update(zero_reference=True), "legacy"),
    (lambda env, _: _observation(env).params.update(mount_reference=True), "legacy"),
    (
      lambda env, _: _observation(env).params.update(frame_order="newest_first"),
      "unsupported",
    ),
    (lambda env, _: setattr(_observation(env), "history_length", 20), "67 x 4"),
    (lambda env, _: setattr(_observation(env), "flatten_history_dim", False), "67 x 4"),
    (
      lambda env, _: env.observation_manager.group_obs_dim.update(actor=(960,)),
      "67 x 4",
    ),
    (
      lambda env, _: env.observation_manager.active_terms["actor"].append("extra"),
      "67 x 4",
    ),
    (lambda env, _: setattr(_observation(env), "scale", 2.0), "scaling"),
    (lambda env, _: setattr(_observation(env), "clip", (-1.0, 1.0)), "clipping"),
    (lambda env, _: setattr(env, "step_dt", 0.04), "50 Hz"),
    (lambda _, action: setattr(action, "_scale", 0.5), "0.75"),
    (lambda _, action: setattr(action, "_scale", float("nan")), "0.75"),
    (lambda _, action: setattr(action, "_offset", torch.zeros(2, 12)), "HOME"),
    (lambda env, _: env.scene["robot"].data.default_joint_pos.add_(0.1), "HOME"),
    (lambda _, action: action._target_names.reverse(), "canonical"),
    (
      lambda _, action: setattr(action, "_target_ids", torch.arange(12).flip(0)),
      "canonical",
    ),
    (
      lambda env, _: setattr(env.scene["robot"], "joint_names", JOINT_NAMES[::-1]),
      "canonical",
    ),
    (lambda env, _: env.action_manager.active_terms.append("extra"), "one joint"),
  ],
)
def test_incompatible_live_contract_is_rejected(
  change: Callable[[SimpleNamespace, BoardAwareMountAction], Any], message: str
) -> None:
  env, action = _env()
  change(env, action)
  with pytest.raises(ValueError, match=message):
    export.board_aware_export_metadata(env)


def test_unrelated_legacy_task_is_not_recognized() -> None:
  env, _ = _env()
  _observation(env).params = {"zero_reference": True}
  _observation(env).func = lambda *_: None
  env.action_manager.get_term = lambda _: object()
  assert export.board_aware_export_metadata(env) is None
  with pytest.raises(ValueError, match="not a board-aware"):
    export.export_board_aware_policy_from_env(_Actor(), env)


def test_noncanonical_history_metadata_is_rejected(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  metadata = deepcopy(board_aware_mount_metadata())
  metadata["frame_order"] = "newest_first"
  monkeypatch.setattr(export, "board_aware_mount_metadata", lambda _: metadata)
  env, _ = _env()
  with pytest.raises(ValueError, match="Invalid board-aware"):
    export.board_aware_export_metadata(env)


@pytest.mark.parametrize("where", ["caller", "environment"])
def test_nonzero_command_ranges_are_rejected(where: str) -> None:
  env, _ = _env()
  commands = {"vx": (0.0, 0.2), "vy": (0.0, 0.0), "wz": (0.0, 0.0)}
  if where == "environment":
    env.cfg.commands["twist"] = SimpleNamespace(
      ranges=SimpleNamespace(
        lin_vel_x=(0.0, 0.2), lin_vel_y=(0.0, 0.0), ang_vel_z=(0.0, 0.0)
      ),
      rel_standing_envs=1.0,
    )
    commands = None
  with pytest.raises(ValueError, match="commands must remain zero"):
    export.export_board_aware_policy_from_env(_Actor(), env, command_clip=commands)


def test_zero_command_override_is_accepted_without_legacy_fields() -> None:
  env, _ = _env()
  policy = export.export_board_aware_policy_from_env(
    _Actor(), env, command_clip={axis: (0.0, 0.0) for axis in ("vx", "vy", "wz")}
  )
  assert "command_clip" not in policy and "heading_hold" not in policy
  with pytest.raises(ValueError, match="requires IMU"):
    export.export_board_aware_policy_from_env(_Actor(), env, use_imu=False)


@pytest.mark.parametrize(
  "defect", ["width", "output", "activation", "normalizer", "weight", "std"]
)
def test_unsupported_or_nonfinite_networks_are_rejected(defect: str) -> None:
  env, _ = _env()
  actor = _Actor()
  if defect == "width":
    actor.mlp[0] = torch.nn.Linear(960, 32)
  elif defect == "output":
    actor.mlp[-1] = torch.nn.Linear(16, 11)
  elif defect == "activation":
    actor.mlp[1] = torch.nn.Tanh()
  elif defect == "normalizer":
    actor.obs_normalizer = torch.nn.LayerNorm(268)
  elif defect == "weight":
    head = actor.mlp[0]
    assert isinstance(head, torch.nn.Linear)
    with torch.no_grad():
      head.weight[0, 0] = float("nan")
  else:
    with torch.no_grad():
      cast(torch.Tensor, actor.obs_normalizer._std).fill_(-1.0)
  with pytest.raises(ValueError):
    export.export_board_aware_policy_from_env(actor, env)


@pytest.mark.parametrize("defect", ["stage", "fixed", "limits", "gains"])
def test_invalid_live_physics_metadata_is_rejected(defect: str) -> None:
  env, _ = _env()
  if defect == "stage":
    env.cfg.events["reset_mount"].params["curriculum_stage"] = "mount"
  elif defect == "fixed":
    env.scene["board"].is_fixed_base = True
  elif defect == "limits":
    env.scene["robot"].data.joint_pos_limits[1, 0, 0] = float("nan")
  else:
    env.sim.mj_model.actuator_gainprm[5, 0] = 7.0
  with pytest.raises(ValueError):
    export.export_board_aware_policy_from_env(_Actor(), env)
