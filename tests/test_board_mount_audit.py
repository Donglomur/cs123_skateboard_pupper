"""Board-aware audit contracts and unperturbed surviving first episodes."""

import copy
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

PATH = Path(__file__).parent.parent / "skateboard" / "tools" / "mount_audit.py"
SPEC = importlib.util.spec_from_file_location("board_mount_audit", PATH)
assert SPEC is not None and SPEC.loader is not None
ma = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = ma
SPEC.loader.exec_module(ma)


def test_board_guard_needs_all_supports_and_does_not_override_proprioception():
  base = np.array([True, True, True, True, True, False])
  deck = np.array([[1, 1], [0, 1], [1, 0], [1, 1], [1, 1], [1, 1]], dtype=bool)
  floor = np.array([[1, 1], [1, 1], [1, 1], [0, 1], [1, 0], [1, 1]], dtype=bool)
  np.testing.assert_array_equal(
    ma.board_readiness_proxy(base, deck, floor),
    [True, False, False, False, False, False],
  )
  np.testing.assert_array_equal(base, [True, True, True, True, True, False])
  with pytest.raises(ValueError, match="front/back"):
    ma.board_readiness_proxy(base, deck[:, :1], floor)
  assert not ma.board_readiness_proxy(
    np.array([True]), np.array([[1.0, np.nan]]), np.ones((1, 2))
  ).any()


def test_board_support_loss_restarts_guard_dwell_without_relaxing_physical_goal():
  stats = ma.FirstEpisodeAudit(1, 0.1, goal_dwell_s=1.5)
  for step in range(20):
    support = np.array([[True, step != 9]])
    proxy = ma.board_readiness_proxy(
      np.array([True]), support, np.ones((1, 2), dtype=bool)
    )
    stats.update(
      stable=np.array([False]),
      proxy=proxy,
      deck_contacts=support,
      ground_contacts=np.ones((1, 2), dtype=bool),
      done=np.array([step == 19]),
      failure=np.array([False]),
      joint_limit=np.array([False]),
      joint_speed=np.array([0.1]),
      torque_use=np.array([0.1]),
      board_travel=np.array([0.0]),
    )
    if step == 18:
      assert stats.summary()["proxy_ready_trials"] == 0
  report = stats.summary()
  assert report["first_proxy_ready_time_s"] == pytest.approx([2.0])
  assert report["false_ready_trials"] == 1
  assert report["strict_physical_accepted_trials"] == 0
  assert report["verdict"] == "FAIL"


def test_partial_reset_preserves_survivor_motor_delay_and_observation_history():
  """A failed sibling must not insert an extra command into the live trial."""
  import torch

  import mjlab.tasks  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.registry import load_env_cfg

  cfg = load_env_cfg(ma.TASKS["settle"], play=True)
  cfg.scene.num_envs = 2
  cfg.seed = 123
  ma.configure_audit(cfg)
  env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  try:
    env.reset()
    env.step(torch.full((2, 12), 0.1))
    robot = env.scene["robot"]
    buffers = {
      id(act._delay_buffer): act._delay_buffer
      for act in robot.actuators
      if act._delay_buffer is not None
    }
    assert buffers, "The real Pupper test must exercise delayed motors"
    history = env.observation_manager._group_obs_term_history_buffer["actor"]["policy"]
    history_before = history.buffer[1].clone()
    history_pushes = history._num_pushes[1].clone()
    q_before = robot.data.joint_pos[1].clone()
    dq_before = robot.data.joint_vel[1].clone()
    queues = [
      (
        buffer,
        buffer._buffer.buffer[1].clone(),
        buffer._buffer._num_pushes[1].clone(),
        buffer._buffer._pointer,
        buffer._step_count[1].clone(),
        buffer._current_lags[1].clone(),
      )
      for buffer in buffers.values()
    ]
    env._manual_reset_pending[0] = True
    ma.reset_finished_envs(env, torch.tensor([0]))
    assert not env._manual_reset_pending[0]
    torch.testing.assert_close(robot.data.joint_pos[1], q_before, rtol=0, atol=0)
    torch.testing.assert_close(robot.data.joint_vel[1], dq_before, rtol=0, atol=0)
    torch.testing.assert_close(history.buffer[1], history_before, rtol=0, atol=0)
    assert history._num_pushes[1] == history_pushes
    for buffer, values, pushes, pointer, steps, lag in queues:
      torch.testing.assert_close(buffer._buffer.buffer[1], values, rtol=0, atol=0)
      assert buffer._buffer._num_pushes[1] == pushes
      assert buffer._buffer._pointer == pointer
      assert buffer._step_count[1] == steps
      assert buffer._current_lags[1] == lag
      assert buffer._buffer._num_pushes[0] == 0
    # The ordinary next control step resumes both worlds and appends only the
    # configured number of real physics commands to the surviving motor queue.
    env.step(torch.zeros((2, 12)))
    assert history._num_pushes[1] == history_pushes + 1
    for buffer, _, pushes, _, steps, _ in queues:
      assert buffer._buffer._num_pushes[1] == pushes + cfg.decimation
      assert buffer._step_count[1] == steps + cfg.decimation
  finally:
    env.close()


@pytest.fixture
def board_contract():
  """Concrete action/provider identities without constructing a simulator."""
  import torch

  from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import (
    DEFAULT_POSE,
    JOINT_NAMES,
  )
  from mjlab.tasks.pupper_skate.mdp.mount_board_aware import (
    BOARD_AWARE_OBS_COMPONENTS,
    BoardAwareMountAction,
    BoardAwareMountActionCfg,
    board_aware_mount_metadata,
    mount_board_aware_actor_obs,
  )

  home = torch.tensor(DEFAULT_POSE).repeat(2, 1)
  limits = torch.tensor([[-2.0, 2.0]] * 12).repeat(2, 1, 1)
  action = BoardAwareMountAction.__new__(BoardAwareMountAction)
  action._target_names = list(JOINT_NAMES)
  action._scale = 0.75
  action._offset = home.clone()
  action._target_ids = torch.arange(12)
  action.cfg = BoardAwareMountActionCfg(entity_name="robot", actuator_names=(".*",))
  robot = SimpleNamespace(
    joint_names=JOINT_NAMES,
    data=SimpleNamespace(default_joint_pos=home, joint_pos_limits=limits),
    indexing=SimpleNamespace(ctrl_ids=torch.arange(12)),
  )
  gain = np.zeros((12, 10))
  bias = np.zeros((12, 10))
  gain[:, 0], bias[:, 2] = 5.5, -0.25
  term = SimpleNamespace(
    history_length=4,
    flatten_history_dim=True,
    scale=None,
    clip=None,
    func=mount_board_aware_actor_obs,
    params={"board_aware_mount": True},
  )
  raw = SimpleNamespace(
    num_envs=2,
    step_dt=0.02,
    scene={"robot": robot},
    action_manager=SimpleNamespace(
      get_term=lambda name: action, active_terms=["joint_pos"]
    ),
    observation_manager=SimpleNamespace(
      get_term_cfg=lambda group, name: term,
      group_obs_dim={"actor": (268,)},
      active_terms={"actor": ["policy"]},
      group_obs_concatenate={"actor": True},
    ),
    sim=SimpleNamespace(
      mj_model=SimpleNamespace(actuator_gainprm=gain, actuator_biasprm=bias)
    ),
  )
  policy = {
    "contract_version": 4,
    "use_imu": True,
    "control_orientation": False,
    "observation_history": 4,
    "single_observation_size": 67,
    "in_shape": [None, 268],
    "obs_spec": {
      "frame_order": "oldest_first",
      "history": 4,
      "components": [
        {"name": name, "size": size} for name, size in BOARD_AWARE_OBS_COMPONENTS
      ],
    },
    "default_joint_pos": home[0].tolist(),
    "action_scale": 0.75,
    "joint_lower_limits": limits[0, :, 0].tolist(),
    "joint_upper_limits": limits[0, :, 1].tolist(),
    "kp": 5.5,
    "kd": 0.25,
    "board_aware_mount": board_aware_mount_metadata(),
    "mount_skill": {
      "schema_version": 3,
      "stage": "floor_free",
      "full_floor_start": True,
      "fixed_board": False,
      "entry": "manually_aligned_floor_stand",
      "hardware_qualified": False,
    },
  }
  return raw, policy


def test_board_export_accepts_exact_contract_and_cross_stage_weights(board_contract):
  from mjlab.tasks.pupper_skate.mdp.mount_curriculum import get_board_mount_stage

  raw, policy = board_contract
  for stage in ma.BOARD_AUDIT_STAGES.values():
    descriptor = get_board_mount_stage(stage)
    policy["mount_skill"].update(
      stage=stage,
      full_floor_start=descriptor.full_floor_start,
      fixed_board=descriptor.fixed_board,
      entry=(
        "manually_aligned_floor_stand"
        if descriptor.full_floor_start
        else "curriculum_partial_start"
      ),
    )
    ma.validate_mount_export(policy, raw)


@pytest.mark.parametrize(
  ("keys", "value"),
  [
    (("contract_version",), 3),
    (("contract_version",), 4.0),
    (("control_orientation",), True),
    (("single_observation_size",), 48),
    (("observation_history",), 20),
    (("in_shape",), [None, 268.0]),
    (("obs_spec", "frame_order"), "newest_first"),
    (("obs_spec", "components", 0, "size"), 3.0),
    (("board_aware_mount", "frame_order"), "newest_first"),
    (("board_aware_mount", "components", 1, "scale"), 1),
    (("board_aware_mount", "board_frame"), "board_root"),
    (("board_aware_mount", "action_feedback"), "unclipped_policy_output"),
    (("board_aware_mount", "hardware_qualified"), True),
    (("mount_skill", "schema_version"), 2),
    (("mount_skill", "stage"), "mount"),
    (("mount_skill", "full_floor_start"), 1),
    (("mount_skill", "fixed_board"), True),
    (("action_scale",), 0.75000001),
    (("gait_reference",), {}),
    (("mount_reference",), {}),
  ],
)
def test_board_export_rejects_changed_semantics(board_contract, keys, value):
  raw, original = board_contract
  policy = copy.deepcopy(original)
  target = policy
  for key in keys[:-1]:
    target = target[key]
  target[keys[-1]] = value
  with pytest.raises(ValueError, match="audit contract"):
    ma.validate_mount_export(policy, raw)


def test_board_export_requires_actual_observation_provider(board_contract):
  raw, policy = board_contract
  raw.observation_manager.get_term_cfg("actor", "policy").func = lambda: None
  with pytest.raises(ValueError, match="board-aware actor"):
    ma.validate_mount_export(policy, raw)


@pytest.mark.parametrize(
  "mutation",
  ["missing_marker", "extra_terms", "scale", "clip", "legacy_parameter", "target_ids"],
)
def test_board_export_rejects_live_transform_or_action_mismatch(
  board_contract, mutation
):
  import torch

  raw, policy = board_contract
  observation = raw.observation_manager.get_term_cfg("actor", "policy")
  if mutation == "missing_marker":
    observation.params.pop("board_aware_mount")
  elif mutation == "extra_terms":
    raw.observation_manager.active_terms["actor"].append("other")
  elif mutation in ("scale", "clip"):
    setattr(observation, mutation, 0.5 if mutation == "scale" else (-1, 1))
  elif mutation == "legacy_parameter":
    observation.params["zero_reference"] = True
  else:
    raw.action_manager.get_term("joint_pos")._target_ids = torch.arange(12).flip(0)
  with pytest.raises(ValueError, match="audit contract"):
    ma.validate_mount_export(policy, raw)


def test_json_inference_preserves_new_history_but_reverses_legacy():
  import torch

  from mjlab.tasks.pupper.export import json_forward

  observations = torch.arange(268, dtype=torch.float32).reshape(1, -1)
  board = {
    "contract_version": 4,
    "observation_history": 4,
    "single_observation_size": 67,
    "layers": [{"weights": [np.eye(268).tolist(), [0.0] * 268], "activation": ""}],
  }
  native = ma.exported_actor_input(board, observations)
  np.testing.assert_array_equal(native, observations.numpy())
  np.testing.assert_array_equal(json_forward(board, native), observations.numpy())
  legacy = {**board, "contract_version": 3}
  np.testing.assert_array_equal(
    ma.exported_actor_input(legacy, observations),
    observations.numpy().reshape(1, 4, 67)[:, ::-1].reshape(1, 268),
  )


def board_stage_cfg(stage, **reset_changes):
  from mjlab.tasks.pupper_skate.mdp.mount_curriculum import reset_board_mount_layout

  return SimpleNamespace(
    events={
      "reset_mount": SimpleNamespace(
        func=reset_board_mount_layout,
        mode="reset",
        params={
          "curriculum_stage": stage,
          "easier_start_fraction": 0.0,
          **reset_changes,
        },
      ),
      "random_mass": SimpleNamespace(mode="startup"),
      "reset_imu_latency": SimpleNamespace(mode="reset"),
    },
    observations={
      "actor": SimpleNamespace(
        terms={"policy": SimpleNamespace(params={"add_noise": True})}
      )
    },
  )


@pytest.mark.parametrize("task,stage", ma.BOARD_AUDIT_STAGES.items())
def test_board_scope_requires_stage_and_actual_physics(task, stage):
  cfg = board_stage_cfg(stage)
  fixed = stage != "floor_free"
  board = SimpleNamespace(is_fixed_base=fixed, is_mocap=fixed)
  context = ma.board_audit_context(task, cfg, board)
  assert context["board_root_fixed"] == fixed
  assert context["root_constraint_verified_in_runtime"]
  assert context["full_floor_free_board"] == (stage == "floor_free")
  if stage != "floor_free":
    assert "curriculum-stage diagnostic" in context["scope"]
  board.is_fixed_base = not fixed
  with pytest.raises(ValueError, match="root constraint disagree"):
    ma.board_audit_context(task, cfg, board)


@pytest.mark.parametrize("fraction", [0.01, 0.25, 1.0, float("nan"), False, "0"])
def test_full_floor_audit_rejects_training_mixture(fraction):
  cfg = board_stage_cfg("floor_free", easier_start_fraction=fraction)
  with pytest.raises(ValueError, match="training mixture"):
    ma.board_audit_context(ma.TASKS["board-floor-free"], cfg)


def test_stage_label_cannot_disguise_partial_start():
  cfg = board_stage_cfg("settle_fixed")
  with pytest.raises(ValueError, match="actual reset stage disagree"):
    ma.board_audit_context(ma.TASKS["board-floor-free"], cfg)


def test_nominal_board_entry_removes_only_physics_and_placement_randomization():
  cfg = board_stage_cfg("floor_free")
  ma.configure_entry(cfg, nominal=True)
  assert "random_mass" not in cfg.events
  assert "reset_imu_latency" in cfg.events
  assert cfg.observations["actor"].terms["policy"].params["add_noise"]
  assert cfg.events["reset_mount"].params == {
    "curriculum_stage": "floor_free",
    "easier_start_fraction": 0.0,
    "xy_noise": 0.0,
    "yaw_noise": 0.0,
    "relative_yaw_noise": 0.0,
  }


def test_partial_board_start_cannot_be_called_home_entry_diagnostic(monkeypatch):
  monkeypatch.setattr(ma, "_load_policy", lambda *args: pytest.fail("loaded policy"))
  with pytest.raises(ValueError, match="floor-start stage"):
    ma.run_audit(
      "board-settle-fixed", Path("unused.json"), 1, 10, "cpu", home_hold_seconds=1.0
    )


def test_board_home_hold_seeds_four_measured_frames(board_contract):
  import torch

  raw, _ = board_contract
  raw.device = "cpu"
  raw.cfg = SimpleNamespace(auto_reset=False, episode_length_s=15.0)
  raw.action_manager.total_action_dim = 12
  raw.termination_manager = SimpleNamespace(active_terms=[])
  raw.episode_length_buf = torch.zeros(2, dtype=torch.long)
  raw.common_step_counter = 0
  data = raw.scene["robot"].data
  data.joint_pos = data.default_joint_pos.clone()
  data.joint_vel = torch.zeros((2, 12))
  data.actuator_force = torch.zeros((2, 12))
  frame = torch.arange(67, dtype=torch.float32).repeat(2, 1)
  observed = frame.repeat(1, 4)
  resets = []
  raw.observation_manager.reset = lambda: resets.append(True)
  raw.observation_manager.compute = lambda update_history: {"actor": observed}
  actions = []

  def step(action):
    actions.append(action.clone())
    raw.episode_length_buf += 1
    raw.common_step_counter += 1
    return {}, None, torch.zeros(2, dtype=torch.bool), {}

  info, failed = ma.hold_home_before_policy(raw, SimpleNamespace(step=step), 0.02)
  assert not failed.any()
  assert len(actions) == 1 and not actions[0].any()
  assert resets == [True]
  assert not raw.episode_length_buf.any()
  assert raw.common_step_counter == 1
  seed = info["history_seed"]
  assert seed["history_length"] == 4 and seed["frame_size"] == 67
  assert seed["frame_order"] == "oldest_first" and seed["all_frames_repeat"]
  assert "all20frames_repeat" not in seed
  np.testing.assert_array_equal(seed["measured_frame"], frame.numpy())


def test_board_report_identifies_free_floor_without_creating_success(
  board_contract, monkeypatch
):
  import torch

  raw, _ = board_contract
  raw.cfg = board_stage_cfg("floor_free")
  raw.scene["board"] = SimpleNamespace(
    is_fixed_base=False,
    is_mocap=False,
    data=SimpleNamespace(root_link_pos_w=torch.zeros((2, 3))),
  )
  raw.extras = {"mount_audit_policy_source_stage": "settle_fixed"}
  closed = []
  env = SimpleNamespace(get_observations=lambda: {}, close=lambda: closed.append(True))
  monkeypatch.setattr(ma, "_load_policy", lambda *args: (raw, env, None, 1.5))
  result = ma.run_audit(
    "board-floor-free", Path("unused.pt"), 2, 10, "cpu", on_frame=lambda *_: False
  )
  context = result["board_aware_evaluation"]
  assert context["evaluated_stage"] == "floor_free"
  assert context["policy_source_stage"] == "settle_fixed"
  assert context["full_floor_free_board"]
  assert context["actor_observation_noise_enabled"]
  assert result["aligned_start_distribution"]["easier_start_fraction"] == 0
  assert result["aligned_start_distribution"]["board_offset"] == [-0.01, 0.23]
  assert result["unfinished_trials"] == 2
  assert result["strict_physical_accepted_trials"] == 0
  assert result["physical_verdict"] == "FAIL"
  assert result["partial_reset_protocol"]["version"] == 2
  assert closed == [True]
