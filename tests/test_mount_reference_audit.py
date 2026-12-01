"""Reference audit contracts and entry clocks without a physical rollout."""

import copy
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

PATH = Path(__file__).parent.parent / "skateboard" / "tools" / "mount_audit.py"
SPEC = importlib.util.spec_from_file_location("mount_reference_audit_tests", PATH)
assert SPEC is not None and SPEC.loader is not None
ma = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = ma
SPEC.loader.exec_module(ma)


@pytest.fixture
def contract_fixture(monkeypatch):
  """Exercise deploy validation against explicit live-action/observation metadata."""
  from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import JOINT_NAMES
  from mjlab.tasks.pupper.export import BASE_OBS_COMPONENTS
  from mjlab.tasks.pupper_skate.mdp import mount_reference as mr

  home = np.tile([0.26, 0.0, -0.52], 4).astype(np.float32)
  bounds = np.tile([-2.0, 2.0], (1, 12, 1)).astype(np.float32)
  action = SimpleNamespace(
    target_names=JOINT_NAMES,
    scale=np.full((1, 12), 0.75),
    offset=home[None, :],
    reference_tick=torch.zeros(1, dtype=torch.long),
  )
  term = SimpleNamespace(
    func=mr.mount_reference_actor_obs,
    params={"mount_reference": True},
    history_length=20,
  )
  gain = np.zeros((12, 3))
  gain[:, 0] = 5.5
  bias = np.zeros((12, 3))
  bias[:, 2] = -0.25
  raw = SimpleNamespace(
    num_envs=1,
    step_dt=0.02,
    scene={
      "robot": SimpleNamespace(
        joint_names=JOINT_NAMES,
        data=SimpleNamespace(default_joint_pos=home[None, :], joint_pos_limits=bounds),
        indexing=SimpleNamespace(ctrl_ids=np.arange(12)),
      )
    },
    action_manager=SimpleNamespace(get_term=lambda _: action),
    observation_manager=SimpleNamespace(
      get_term_cfg=lambda *_: term, group_obs_dim={"actor": (960,)}
    ),
    sim=SimpleNamespace(
      mj_model=SimpleNamespace(actuator_gainprm=gain, actuator_biasprm=bias)
    ),
  )
  metadata = {
    "version": 1,
    "sample_period_s": 0.02,
    "clock": "policy_inference_ticks_from_activation",
    "activation_tick": 0,
    "end_behavior": "hold_last",
    "interpolation": "none",
    "target_units": "radians",
    "target_frame": "absolute_joint_position",
    "joint_names": list(JOINT_NAMES),
    "source_trajectory_sha256": "1" * 64,
    "target_table_sha256": "2" * 64,
    "joint_targets": [home.tolist(), home.tolist(), home.tolist()],
  }
  monkeypatch.setattr(mr, "mount_reference_metadata", lambda _: copy.deepcopy(metadata))
  monkeypatch.setattr(ma, "_mount_reference_action", lambda _: action)
  policy = {
    "contract_version": 3,
    "mount_skill": {"schema_version": 2, "stage": "mount"},
    "mount_reference": copy.deepcopy(metadata),
    "use_imu": True,
    "control_orientation": True,
    "observation_history": 20,
    "single_observation_size": 48,
    "in_shape": [None, 960],
    "obs_spec": {
      "frame_order": "newest_first",
      "history": 20,
      "components": [
        {"name": name, "size": size}
        for name, size in BASE_OBS_COMPONENTS + (("mount_reference", 12),)
      ],
    },
    "default_joint_pos": home.tolist(),
    "action_scale": 0.75,
    "joint_lower_limits": bounds[0, :, 0].tolist(),
    "joint_upper_limits": bounds[0, :, 1].tolist(),
    "kp": 5.5,
    "kd": 0.25,
    "command_clip": {axis: [0.0, 0.0] for axis in ("vx", "vy", "wz")},
    "heading_hold": {"kp": 0.0},
  }
  return SimpleNamespace(
    raw=raw, policy=policy, action=action, term=term, metadata=metadata, home=home
  )


def test_reference_export_matches_action_observation_and_frozen_table(contract_fixture):
  f = contract_fixture
  ma.validate_mount_export(f.policy, f.raw)


@pytest.mark.parametrize(
  ("keys", "value"),
  [
    (("contract_version",), 2),
    (("mount_skill", "schema_version"), 1),
    (("mount_skill", "schema_version"), True),
    (("mount_skill", "stage"), "settle"),
    (("action_scale",), 0.1),
    (("action_scale",), 0.7500001),
    (("obs_spec", "components", 6, "name"), "gait_reference"),
    (("mount_reference", "activation_tick"), False),
    (("mount_reference", "sample_period_s"), 0.04),
    (("mount_reference", "clock"), "wall_time"),
    (("mount_reference", "interpolation"), "linear"),
    (("mount_reference", "target_table_sha256"), "3" * 64),
    (("mount_reference", "source_trajectory_sha256"), "4" * 64),
    (("mount_reference", "joint_targets", 0, 1), False),
    (("mount_reference", "joint_targets", 0, 1), 1e-9),
    (("mount_reference", "unknown"), 0),
    (("gait_reference",), {}),
  ],
)
def test_reference_metadata_cannot_silently_change_execution(
  contract_fixture, keys, value
):
  f = contract_fixture
  policy = copy.deepcopy(f.policy)
  target = policy
  for key in keys[:-1]:
    target = target[key]
  target[keys[-1]] = value
  with pytest.raises(ValueError, match="audit contract"):
    ma.validate_mount_export(policy, f.raw)


def test_reference_validation_checks_runtime_clock_and_observation_function(
  contract_fixture,
):
  f = contract_fixture
  f.raw.step_dt = 0.01
  with pytest.raises(ValueError, match="reference sample period"):
    ma.validate_mount_export(f.policy, f.raw)
  f.raw.step_dt = 0.02
  f.term.func = lambda *_: None
  with pytest.raises(ValueError, match="mount-reference actor"):
    ma.validate_mount_export(f.policy, f.raw)


def test_reference_export_cannot_enter_a_legacy_action(contract_fixture, monkeypatch):
  f = contract_fixture
  monkeypatch.setattr(ma, "_mount_reference_action", lambda _: None)
  f.term.params = {"zero_reference": True}
  with pytest.raises(ValueError, match="reference family"):
    ma.validate_mount_export(f.policy, f.raw)


@pytest.mark.parametrize("with_skill", [False, True])
def test_legacy_full_action_contract_remains_valid_and_rejects_schema2(
  contract_fixture, monkeypatch, with_skill
):
  f = contract_fixture
  monkeypatch.setattr(ma, "_mount_reference_action", lambda _: None)
  f.term.params = {"zero_reference": True}
  policy = copy.deepcopy(f.policy)
  policy.pop("mount_reference")
  policy["contract_version"] = 2
  policy["obs_spec"]["components"][-1]["name"] = "gait_reference"
  policy.pop("mount_skill")
  if with_skill:
    policy["mount_skill"] = {"schema_version": 1, "stage": "mount"}
  policy["gait_reference"] = {
    "joint_names": list(f.action.target_names),
    "reference_index": 36,
    "clamp_lower": [-2.0] * 12,
    "clamp_upper": [2.0] * 12,
    "n_samples": 2,
    "frequency": 1.0,
    "blend_speed": 1.0,
    "gallop_speed": 1.0,
    "gallop_freq_mult": 1.0,
    "dir_threshold": 1.0,
    "trot_table": [f.home.tolist(), f.home.tolist()],
    "gallop_table": [f.home.tolist(), f.home.tolist()],
  }
  ma.validate_mount_export(policy, f.raw)
  policy["mount_skill"] = {"schema_version": 2, "stage": "mount"}
  with pytest.raises(ValueError, match="mount_skill"):
    ma.validate_mount_export(policy, f.raw)


def test_clock_snapshot_is_copied_and_clamps_the_table_index(contract_fixture):
  f = contract_fixture
  f.action.reference_tick = torch.tensor([0, 1000])
  before = ma.reference_clock_state(f.raw)
  assert before["reference_tick"] == [0, 1000]
  assert before["reference_index"] == [0, 2]
  f.action.reference_tick += 10
  assert before["reference_tick"] == [0, 1000]


@pytest.fixture
def home_hold_fixture(monkeypatch):
  events = []
  action = SimpleNamespace(reference_tick=17, paused=False, previous_total=0.0)

  def pause():
    events.append("pause")
    action.paused = True

  def activate():
    events.append("activate")
    action.paused = False
    action.reference_tick = 0

  action.pause_reference = pause
  action.activate_reference = activate
  monkeypatch.setattr(ma, "_mount_reference_action", lambda _: action)
  data = SimpleNamespace(
    joint_pos=torch.zeros(1, 12),
    joint_vel=torch.zeros(1, 12),
    joint_pos_limits=torch.tensor([[[-1.0, 1.0]] * 12]),
    actuator_force=torch.zeros(1, 12),
  )
  raw = SimpleNamespace(
    num_envs=1,
    step_dt=0.02,
    device="cpu",
    common_step_counter=0,
    episode_length_buf=torch.zeros(1, dtype=torch.long),
    cfg=SimpleNamespace(auto_reset=False, episode_length_s=15.0),
    action_manager=SimpleNamespace(total_action_dim=12),
    scene={"robot": SimpleNamespace(data=data)},
    termination_manager=SimpleNamespace(active_terms=[]),
  )

  def step(command):
    assert action.paused
    assert action.reference_tick == 17
    assert not command.any()
    events.append("step")
    raw.common_step_counter += 1
    raw.episode_length_buf += 1
    action.previous_total = 0.0
    return {}, None, torch.zeros(1), {}

  def reset():
    assert not action.paused and action.reference_tick == 0
    events.append("reset_history")

  def compute(update_history=False):
    assert update_history is True
    assert not action.paused and action.reference_tick == 0
    assert action.previous_total == 0.0
    events.append("seed_history")
    frame = torch.zeros(1, 48)
    frame[:, 5] = -1
    frame[:, 36:] = 0.1  # q_ref(0) - HOME, not a delayed zero reference.
    return {"actor": frame[:, None, :].repeat(1, 20, 1).flatten(1)}

  raw.observation_manager = SimpleNamespace(reset=reset, compute=compute)
  return SimpleNamespace(
    raw=raw, env=SimpleNamespace(step=step), action=action, events=events
  )


def test_home_hold_pauses_reference_and_activates_before_history_seed(
  home_hold_fixture,
):
  f = home_hold_fixture
  info, failed = ma.hold_home_before_policy(f.raw, f.env, 0.04)
  assert not failed.any()
  assert f.events == [
    "pause",
    "step",
    "step",
    "activate",
    "reset_history",
    "seed_history",
  ]
  assert f.raw.common_step_counter == 2
  assert not f.raw.episode_length_buf.any()
  assert info["history_seed"]["measured_frame"][0][36:] == pytest.approx([0.1] * 12)


def test_failed_home_hold_never_activates_reference_or_reseeds(home_hold_fixture):
  f = home_hold_fixture
  f.raw.scene["robot"].data.joint_pos[0, 0] = 1.1
  info, failed = ma.hold_home_before_policy(f.raw, f.env, 0.04)
  assert failed.tolist() == [True]
  assert info["status"] == "aborted"
  assert f.events == ["pause", "step"]
  assert f.action.paused and f.action.reference_tick == 17


def test_reference_zero_hold_is_still_an_exact_noop(home_hold_fixture):
  f = home_hold_fixture
  info, failed = ma.hold_home_before_policy(f.raw, f.env, 0.0)
  assert info["status"] == "not_requested" and not failed.any()
  assert f.events == [] and not f.action.paused


def test_audit_rejects_a_stale_reference_clock_before_policy_activation(monkeypatch):
  from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import JOINT_NAMES

  closed = []
  raw = SimpleNamespace(
    scene={"robot": SimpleNamespace(joint_names=JOINT_NAMES), "board": object()}
  )
  env = SimpleNamespace(close=lambda: closed.append(True))
  monkeypatch.setattr(ma, "_load_policy", lambda *args: (raw, env, None, 1.5))
  monkeypatch.setattr(ma, "reference_clock_state", lambda _: {"reference_tick": [17]})
  with pytest.raises(RuntimeError, match="tick zero"):
    ma.run_audit("mount-reference", Path("unused.json"), 1, 10, "cpu")
  assert closed == [True]
