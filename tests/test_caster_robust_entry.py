"""Robust replay bookkeeping; no simulation or neural-network inference."""

import copy
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch
from skateboard.caster_mount.robust_entry import (
  CONTRACT,
  JOINT_NAMES,
  MODEL_FIELDS,
  RobustEntryMotionCommand,
  advance_robust_clock,
  array_sha256,
  ensure_per_world_meaninertia,
  read_robust_bank,
  restore_motor_history,
)

from mjlab.actuator.builtin_group import BuiltinActuatorGroup, _FusedDelayGroup
from mjlab.utils.buffers import DelayBuffer


def populate(delay, steps=13):
  for step in range(steps):
    values = (
      torch.arange(delay.batch_size * 12, dtype=torch.float32).reshape(
        delay.batch_size, 12
      )
      + 100 * step
    )
    delay.append(values)
    delay.compute()


def chronological_history(rows=2):
  """Distinct times, worlds, and joints expose ring/order mixups."""
  return (
    torch.arange(rows, dtype=torch.float32)[:, None, None] * 1000
    + torch.arange(9, dtype=torch.float32)[None, :, None] * 10
    + torch.arange(12, dtype=torch.float32)[None, None, :] / 100
  )


def test_integer_clock_repeats_frames_and_clamps_without_wrapping():
  ticks = torch.tensor([0, 156, 780, 936], dtype=torch.long)
  fresh = torch.ones(4, dtype=torch.bool)
  frames = advance_robust_clock(ticks, fresh)
  torch.testing.assert_close(frames, torch.tensor([0, 150, 750, 750]))
  torch.testing.assert_close(ticks, torch.tensor([0, 156, 780, 936]))
  assert not fresh.any()

  frames = advance_robust_clock(ticks, fresh)
  torch.testing.assert_close(frames, torch.tensor([0, 150, 750, 750]))
  frames = advance_robust_clock(ticks, fresh)
  torch.testing.assert_close(frames, torch.tensor([1, 151, 750, 750]))


def test_partial_reset_only_holds_fresh_rows():
  ticks = torch.tensor([25, 156, 779, 936], dtype=torch.long)
  fresh = torch.tensor([False, True, False, False])
  frames = advance_robust_clock(ticks, fresh)
  torch.testing.assert_close(frames, torch.tensor([25, 150, 750, 750]))
  torch.testing.assert_close(ticks, torch.tensor([26, 156, 780, 937]))


def test_three_second_suffix_has_exact_active_and_hold_durations():
  ticks = torch.tensor([156], dtype=torch.long)
  fresh = torch.tensor([True])
  observed = []
  for _ in range(780):
    observed.append(int(advance_robust_clock(ticks, fresh)[0]))
  expected = [min((156 + k) * 25 // 26, 750) for k in range(780)]
  assert observed == expected
  assert observed[:5] == [150, 150, 151, 152, 153]
  assert observed[623] == 749
  assert observed[624:] == [750] * 156


@pytest.mark.parametrize("initialized", [False, True])
def test_chronological_motor_history_survives_subset_restore(initialized):
  delay = DelayBuffer(min_lag=8, max_lag=8, batch_size=4, device="cpu")
  reference = DelayBuffer(min_lag=8, max_lag=8, batch_size=4, device="cpu")
  if initialized:
    populate(delay)
    populate(reference)
  selected = torch.tensor([3, 1])
  live = torch.tensor([0, 2])
  delay.reset(selected)
  ring = delay._buffer
  pointer = ring._pointer
  ring_before = None if ring._buffer is None else ring._buffer.clone()
  pushes_before = ring._num_pushes.clone()
  lags_before = delay._current_lags.clone()
  steps_before = delay._step_count.clone()
  phases_before = delay._phase_offsets.clone()
  history = chronological_history()

  restore_motor_history(delay, selected, history)

  assert ring._pointer == pointer
  assert ring._buffer is not None
  torch.testing.assert_close(ring._num_pushes[live], pushes_before[live])
  torch.testing.assert_close(delay._current_lags[live], lags_before[live])
  torch.testing.assert_close(delay._step_count[live], steps_before[live])
  torch.testing.assert_close(delay._phase_offsets[live], phases_before[live])
  if ring_before is None:
    assert not ring._buffer.is_inference()
    assert torch.all(ring._buffer[:, live] == 0)
  else:
    torch.testing.assert_close(ring._buffer[:, live], ring_before[:, live])
  for age in range(9):
    torch.testing.assert_close(
      ring._buffer[(pointer - age) % 9, selected], history[:, 8 - age]
    )

  # The first newly appended command is delayed for eight physics steps.
  # Nonconstant history distinguishes chronological reconstruction from filling
  # all slots with the most recent target.
  new_target = torch.full((4, 12), -5.0)
  for step in range(9):
    delay.append(new_target)
    reference.append(new_target)
    got, untouched = delay.compute(), reference.compute()
    expected = history[:, step + 1] if step < 8 else new_target[selected]
    torch.testing.assert_close(got[selected], expected)
    torch.testing.assert_close(got[live], untouched[live])


def test_motor_restore_handles_inference_allocated_storage():
  delay = DelayBuffer(min_lag=8, max_lag=8, batch_size=3, device="cpu")
  with torch.inference_mode():
    populate(delay)
  assert delay._buffer._buffer is not None
  assert delay._buffer._buffer.is_inference()
  pointer = delay._buffer._pointer
  history = chronological_history(1)
  restore_motor_history(delay, torch.tensor([2]), history)
  assert delay._buffer._pointer == pointer
  with torch.inference_mode():
    delay.append(torch.zeros(3, 12))
    torch.testing.assert_close(delay.compute()[2], history[0, 1])


@pytest.mark.parametrize("bad_kind", ["variable_lag", "short_history", "nan"])
def test_invalid_motor_history_is_rejected_before_mutation(bad_kind):
  delay = DelayBuffer(
    min_lag=0 if bad_kind == "variable_lag" else 8,
    max_lag=8,
    batch_size=3,
    device="cpu",
  )
  populate(delay)
  assert delay._buffer._buffer is not None
  before = delay._buffer._buffer.clone()
  pointer = delay._buffer._pointer
  metadata = {
    "pushes": delay._buffer._num_pushes,
    "lags": delay._current_lags,
    "steps": delay._step_count,
    "phases": delay._phase_offsets,
  }
  metadata_before = {name: value.clone() for name, value in metadata.items()}
  history = chronological_history(1)
  if bad_kind == "short_history":
    history = history[:, :-1]
  if bad_kind == "nan":
    history[0, 3, 2] = float("nan")
  with pytest.raises(ValueError):
    restore_motor_history(delay, torch.tensor([1]), history)
  assert delay._buffer._pointer == pointer
  torch.testing.assert_close(delay._buffer._buffer, before)
  for name, value in metadata.items():
    torch.testing.assert_close(value, metadata_before[name], msg=name)


def test_invalid_npz_is_rejected(tmp_path):
  path = tmp_path / "corrupt.npz"
  path.write_bytes(b"not an NPZ archive")
  with pytest.raises((ValueError, OSError)):
    read_robust_bank(path)


MODEL_SHAPES = {
  "actuator_acc0": (12,),
  "actuator_biasprm": (12, 10),
  "actuator_gainprm": (12, 10),
  "body_inertia": (24, 3),
  "body_invweight0": (24, 2),
  "body_ipos": (24, 3),
  "body_iquat": (24, 4),
  "body_mass": (24,),
  "body_subtreemass": (24,),
  "dof_damping": (30,),
  "dof_frictionloss": (30,),
  "dof_invweight0": (30,),
  "geom_friction": (32, 3),
  "geom_pos": (32, 3),
  "jnt_stiffness": (20,),
  "tendon_invweight0": (0,),
  "tendon_length0": (0,),
}


def synthetic_bank():
  """Finite, distinguishable storage rows, without constructing a physical model."""
  default = np.array([0.26, 0.0, -0.52, -0.26, 0.0, 0.52] * 2, dtype=np.float32)
  qpos = np.arange(64, dtype=np.float32).reshape(2, 32) / 100
  qpos[:, 3:7] = qpos[:, 22:26] = [1, 0, 0, 0]
  target = np.linspace(-0.3, 0.4, 24, dtype=np.float32).reshape(2, 12)
  bias = np.zeros((2, 12), dtype=np.float32)
  bias[1] = np.linspace(-0.009, 0.008, 12)
  arrays = {
    "qpos": qpos,
    "qvel": np.arange(60, dtype=np.float32).reshape(2, 30) / 100,
    "joint_target": target,
    "action_history": np.arange(72, dtype=np.float32).reshape(2, 3, 12) / 100,
    "encoder_bias": bias,
    "yaw_offset": np.array([0.1, -0.2], dtype=np.float32),
    "reference_translation": np.array(
      [[0.12, 0.01, 0], [0.11, -0.02, 0]], dtype=np.float32
    ),
    "motor_history": np.repeat((target - bias)[:, None, :], 9, axis=1),
    "start_control_tick": np.array([0, 156], dtype=np.int64),
    "mocap_pos": np.tile(np.array([[[0, 0, -0.01]]], dtype=np.float32), (2, 1, 1)),
    "mocap_quat": np.tile(np.array([[[1, 0, 0, 0]]], dtype=np.float32), (2, 1, 1)),
  }
  for index, (name, shape) in enumerate(MODEL_SHAPES.items()):
    arrays[f"model__{name}"] = np.stack(
      [np.full(shape, index + row / 10, dtype=np.float32) for row in range(2)]
    )
  metadata = {
    "contract": CONTRACT,
    "entries": [
      {
        "source_name": "nominal",
        "profile": "nominal",
        "start_control_tick": 0,
        "start_elapsed_s": 0,
        "next_reference_frame": 0,
        "source_boundary_s": 11,
        "first_failure_boundary_s": None,
      },
      {
        "source_name": "prepared",
        "profile": "prepared",
        "start_control_tick": 156,
        "start_elapsed_s": 3,
        "next_reference_frame": 150,
        "source_boundary_s": 14,
        "first_failure_boundary_s": 14.807692307692308,
      },
    ],
    "model_fields": list(MODEL_FIELDS),
    "model_shapes": {name: list(shape) for name, shape in MODEL_SHAPES.items()},
    "joint_names": list(JOINT_NAMES),
    "default_joint_pos": default.tolist(),
    "action_scale": 0.75,
    "kp": 5.5,
    "kd": 0.25,
    "control_hz": 52,
    "physics_hz": 520,
    "motor_lag": 8,
    "array_sha256": {name: array_sha256(value) for name, value in arrays.items()},
  }
  return metadata, arrays


def write_bank(path, metadata, arrays, *, rehash=False):
  metadata = copy.deepcopy(metadata)
  if rehash:
    metadata["array_sha256"] = {
      name: array_sha256(value) for name, value in arrays.items()
    }
  np.savez_compressed(path, **arrays, metadata_json=np.asarray(json.dumps(metadata)))


def test_bank_roundtrip_preserves_integer_clock_and_empty_model_fields(tmp_path):
  metadata, arrays = synthetic_bank()
  path = tmp_path / "valid.npz"
  write_bank(path, metadata, arrays)
  loaded_metadata, loaded = read_robust_bank(path)
  assert loaded_metadata == metadata
  for name, value in arrays.items():
    np.testing.assert_array_equal(loaded[name], value)
  assert loaded["start_control_tick"].dtype == np.int64
  assert loaded["model__tendon_length0"].shape == (2, 0)


@pytest.mark.parametrize(
  "change",
  [
    "changed_content",
    "wrong_shape",
    "nan",
    "floating_ticks",
    "tick_disagreement",
    "wrong_next_frame",
    "at_failure",
    "physical_queue_bias",
    "extra_array",
    "missing_array",
    "joint_order",
    "cadence",
    "profile",
    "same_source_model_mismatch",
  ],
)
def test_malformed_or_corrupt_bank_is_rejected(tmp_path, change):
  metadata, arrays = synthetic_bank()
  if change == "changed_content":
    arrays["qpos"][0, 0] += 0.1
  elif change == "wrong_shape":
    arrays["qvel"] = arrays["qvel"][:, :-1]
  elif change == "nan":
    arrays["model__body_mass"][0, 2] = np.nan
  elif change == "floating_ticks":
    arrays["start_control_tick"] = arrays["start_control_tick"].astype(np.float32)
  elif change == "tick_disagreement":
    arrays["start_control_tick"][1] = 157
  elif change == "wrong_next_frame":
    metadata["entries"][1]["next_reference_frame"] = 149
  elif change == "at_failure":
    metadata["entries"][1]["first_failure_boundary_s"] = 14
  elif change == "physical_queue_bias":
    arrays["motor_history"][1] = arrays["joint_target"][1]
  elif change == "extra_array":
    arrays["unexpected"] = np.zeros(2)
  elif change == "missing_array":
    del arrays["model__body_mass"]
  elif change == "joint_order":
    metadata["joint_names"].reverse()
  elif change == "cadence":
    metadata["control_hz"] = 50
  elif change == "profile":
    metadata["entries"][1]["profile"] = "unpaired"
  elif change == "same_source_model_mismatch":
    metadata["entries"][1]["source_name"] = "nominal"
    metadata["entries"][1]["profile"] = "nominal"
  path = tmp_path / "bad.npz"
  # Most cases are well-hashed but semantically invalid; corruption is tested
  # separately so hash checks cannot mask absent validation of the contract.
  write_bank(path, metadata, arrays, rehash=change != "changed_content")
  with pytest.raises(ValueError):
    read_robust_bank(path)


def fake_robust_command():
  """Real actuator buffers with storage doubles, never a simulation environment."""
  num_envs = 3
  group_ids = torch.arange(12).flip(0)
  actuators: list[Any] = [SimpleNamespace(), SimpleNamespace()]
  group = _FusedDelayGroup(
    target_attr="joint_pos_target",
    target_ids=group_ids,
    ctrl_ids=group_ids,
    min_lag=8,
    max_lag=8,
    hold_prob=0.0,
    update_period=1,
    per_env_phase=False,
    absorbed_actuators=actuators,
  )
  builtin = BuiltinActuatorGroup({}, [group])
  builtin.initialize(num_envs, "cpu")
  populate(group.delay_buffer)
  metadata, arrays = synthetic_bank()

  def storage(width, offset):
    return (
      torch.arange(num_envs * width, dtype=torch.float32).reshape(num_envs, width)
      + offset
    )

  robot_data = SimpleNamespace(
    encoder_bias=storage(12, 0.001),
    joint_pos_target=storage(12, 200),
    ctrl=storage(12, 300),
  )
  robot_data.write_ctrl = lambda value, ids: robot_data.ctrl.__setitem__(
    (slice(None), ids), value
  )
  robot = SimpleNamespace(
    joint_names=JOINT_NAMES, data=robot_data, _builtin_group=builtin
  )
  term = SimpleNamespace(
    _target_ids=torch.arange(12),
    scale=0.75,
    offset=torch.tensor(metadata["default_joint_pos"]).expand(num_envs, -1).clone(),
    _raw_actions=storage(12, 400),
    _processed_actions=storage(12, 500),
  )
  manager = SimpleNamespace(
    _action=storage(12, 600),
    _prev_action=storage(12, 700),
    _prev_prev_action=storage(12, 800),
    get_term=lambda name: term if name == "joint_pos" else None,
  )
  model = SimpleNamespace(
    **{
      name: torch.full((num_envs, *shape), -100.0 - i)
      for i, (name, shape) in enumerate(MODEL_SHAPES.items())
    }
  )
  recomputes = []
  sim = SimpleNamespace(
    model=model,
    recompute_constants=lambda level: recomputes.append(level),
    data=SimpleNamespace(
      qpos=storage(32, 900),
      qvel=storage(30, 1000),
      mocap_pos=torch.zeros(num_envs, 1, 3),
      mocap_quat=torch.zeros(num_envs, 1, 4),
    ),
  )
  env = SimpleNamespace(
    num_envs=num_envs,
    device="cpu",
    sim=sim,
    action_manager=manager,
    scene=SimpleNamespace(
      env_origins=torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    ),
  )
  command = cast(Any, object.__new__(RobustEntryMotionCommand))
  command._env = env
  command.robot = robot
  command.bank_metadata = metadata
  command.entry = {name: torch.as_tensor(value) for name, value in arrays.items()}
  command.motion = SimpleNamespace(time_step_total=751)
  command.time_steps = torch.tensor([11, 22, 33])
  command.selected_entry_ids = torch.tensor([1, 0, 1])
  command._bank_world_ids = torch.tensor([0, 1], dtype=torch.long)
  command._restored_world_ids = torch.full((num_envs,), -1, dtype=torch.long)
  command.reference_control_ticks = torch.tensor([13, 24, 35])
  command.entry_start_s = torch.tensor([0.1, 0.2, 0.3])
  command.entry_stage = torch.tensor([1, 2, 3])
  command.entry_prepared = torch.zeros(num_envs, dtype=torch.bool)
  command._entry_fresh = torch.zeros(num_envs, dtype=torch.bool)
  command._entry_yaw = torch.zeros(num_envs, 4)
  command._entry_translation = torch.zeros(num_envs, 3)
  return command, group, actuators, recomputes


def test_full_subset_restore_preserves_live_world_and_nonzero_bias_coordinates():
  command, group, actuators, recomputes = fake_robust_command()
  env = command._env
  term = env.action_manager.get_term("joint_pos")
  selected, entries, live = (
    torch.tensor([2, 0]),
    torch.tensor([0, 1]),
    torch.tensor([1]),
  )
  storage = {
    **vars(env.sim.data),
    **vars(command.robot.data),
    **{name: getattr(env.sim.model, name) for name in MODEL_FIELDS},
    "action": env.action_manager._action,
    "previous_action": env.action_manager._prev_action,
    "previous_previous_action": env.action_manager._prev_prev_action,
    "raw_actions": term._raw_actions,
    "processed_actions": term._processed_actions,
    **{
      name: getattr(command, name)
      for name in (
        "time_steps",
        "selected_entry_ids",
        "reference_control_ticks",
        "entry_start_s",
        "entry_stage",
        "entry_prepared",
        "_entry_fresh",
        "_entry_yaw",
        "_entry_translation",
        "_restored_world_ids",
      )
    },
  }
  storage = {
    name: value for name, value in storage.items() if isinstance(value, torch.Tensor)
  }
  before = {name: value.clone() for name, value in storage.items()}
  delay = group.delay_buffer
  assert delay is not None and delay._buffer._buffer is not None
  pointer, ring_before = delay._buffer._pointer, delay._buffer._buffer.clone()

  command.restore_entries(selected, entries)

  assert len(recomputes) == 1 and recomputes[0].name == "set_const"
  for name, value in storage.items():
    torch.testing.assert_close(value[live], before[name][live], msg=name)
  assert delay._buffer._pointer == pointer
  torch.testing.assert_close(delay._buffer._buffer[:, live], ring_before[:, live])
  assert all(actuator._delay_buffer is delay for actuator in actuators)
  expected_qpos = command.entry["qpos"][entries].clone()
  for start in (0, 19):
    expected_qpos[:, start : start + 3] += env.scene.env_origins[selected]
  torch.testing.assert_close(env.sim.data.qpos[selected], expected_qpos)
  torch.testing.assert_close(
    env.sim.data.qvel[selected], command.entry["qvel"][entries]
  )
  torch.testing.assert_close(
    env.sim.data.mocap_pos[selected],
    command.entry["mocap_pos"][entries] + env.scene.env_origins[selected, None],
  )
  torch.testing.assert_close(
    env.sim.data.mocap_quat[selected], command.entry["mocap_quat"][entries]
  )
  for name in MODEL_FIELDS:
    torch.testing.assert_close(
      getattr(env.sim.model, name)[selected], command.entry[f"model__{name}"][entries]
    )
  history = command.entry["action_history"][entries]
  for column, actual in enumerate(
    [
      env.action_manager._action,
      env.action_manager._prev_action,
      env.action_manager._prev_prev_action,
    ]
  ):
    torch.testing.assert_close(actual[selected], history[:, column])
  target, bias = (
    command.entry["joint_target"][entries],
    command.entry["encoder_bias"][entries],
  )
  torch.testing.assert_close(term._raw_actions[selected], history[:, 0])
  torch.testing.assert_close(term._processed_actions[selected], target)
  torch.testing.assert_close(command.robot.data.encoder_bias[selected], bias)
  torch.testing.assert_close(
    command.robot.data.joint_pos_target[selected], target - bias
  )
  torch.testing.assert_close(
    command.reference_control_ticks[selected], torch.tensor([0, 156])
  )
  torch.testing.assert_close(command.selected_entry_ids[selected], entries)
  torch.testing.assert_close(
    command._restored_world_ids[selected], torch.tensor([0, 1])
  )
  torch.testing.assert_close(command.entry_start_s[selected], torch.tensor([0.0, 3.0]))
  torch.testing.assert_close(command.entry_stage[selected], torch.tensor([0, 3]))
  torch.testing.assert_close(command.time_steps[selected], torch.tensor([0, 150]))
  torch.testing.assert_close(
    command.entry_prepared[selected], torch.tensor([False, True])
  )
  assert command._entry_fresh[selected].all()
  yaw = command.entry["yaw_offset"][entries]
  torch.testing.assert_close(command._entry_yaw[selected, 0], torch.cos(yaw / 2))
  torch.testing.assert_close(command._entry_yaw[selected, 3], torch.sin(yaw / 2))
  torch.testing.assert_close(
    command._entry_translation[selected],
    command.entry["reference_translation"][entries],
  )

  # The ordinary reset path writes once at zero elapsed time. These captured
  # histories are constant; the write must preserve their physical coordinates.
  command.robot._builtin_group.apply_controls(command.robot.data)
  torch.testing.assert_close(command.robot.data.ctrl[selected], target - bias)


def test_invalid_late_model_field_cannot_partially_restore_world():
  command, _, _, recomputes = fake_robust_command()
  command._env.sim.model.tendon_length0 = torch.zeros(3, 1)
  before = command._env.sim.model.body_mass.clone()
  with pytest.raises(ValueError, match="Model field"):
    command.restore_entries(torch.tensor([0]), torch.tensor([1]))
  torch.testing.assert_close(command._env.sim.model.body_mass, before)
  assert not recomputes


def test_same_world_stage_reset_skips_recompute_but_world_change_recomputes():
  command, _, _, recomputes = fake_robust_command()
  other_stage = copy.deepcopy(command.bank_metadata["entries"][1])
  other_stage.update(start_control_tick=0, start_elapsed_s=0, next_reference_frame=0)
  command.bank_metadata["entries"].append(other_stage)
  for name, value in command.entry.items():
    command.entry[name] = torch.cat((value, value[1:2].clone()), dim=0)
  command.entry["start_control_tick"][2] = 0
  command.entry["qpos"][2, 0] += 0.025
  command._bank_world_ids = torch.tensor([0, 1, 1], dtype=torch.long)
  selected = torch.tensor([0])

  command.restore_entries(selected, torch.tensor([1]))
  assert len(recomputes) == 1
  first_qpos = command._env.sim.data.qpos[0].clone()
  command.restore_entries(selected, torch.tensor([2]))
  assert len(recomputes) == 1
  assert command.reference_control_ticks[0] == 0
  torch.testing.assert_close(command._env.sim.data.qpos[0, 0], first_qpos[0] + 0.025)
  command.restore_entries(selected, torch.tensor([0]))
  assert len(recomputes) == 2
  torch.testing.assert_close(
    command._env.sim.model.body_mass[0], command.entry["model__body_mass"][0]
  )


def test_zero_time_subset_reset_preserves_all_clocks_then_advances_normally():
  command, _, _, _ = fake_robust_command()
  command.reference_control_ticks[:] = torch.tensor([156, 260, 780])
  command.time_steps[:] = torch.tensor([150, 250, 750])
  command._entry_fresh[:] = torch.tensor([True, False, False])
  command.time_left = torch.full((3,), 100.0, dtype=torch.float64)
  calls = []
  command._update_metrics = lambda: calls.append("metrics")
  command.update_relative_body_poses = lambda: calls.append("poses")
  before_ticks = command.reference_control_ticks.clone()
  before_frames = command.time_steps.clone()
  before_time_left = command.time_left.clone()

  # Explicit env.reset(selected) makes this global call without elapsed time.
  # Both the fresh row and still-running rows must retain their clocks.
  command.compute(dt=0.0)
  torch.testing.assert_close(command.reference_control_ticks, before_ticks)
  torch.testing.assert_close(command.time_steps, before_frames)
  torch.testing.assert_close(command.time_left, before_time_left)
  assert not command._entry_fresh.any()
  assert calls == ["metrics", "poses"]
  command.compute(dt=0.0)
  torch.testing.assert_close(command.reference_control_ticks, before_ticks)
  torch.testing.assert_close(command.time_steps, before_frames)

  # The next physical interval advances every row, including the one whose
  # initial observation was already exposed by the zero-time reset.
  command.compute(dt=1 / 52)
  torch.testing.assert_close(command.reference_control_ticks, before_ticks + 1)
  torch.testing.assert_close(command.time_steps, torch.tensor([150, 250, 750]))
  torch.testing.assert_close(command.time_left, before_time_left - 1 / 52)
  assert calls == ["metrics", "poses"] * 3


@pytest.mark.parametrize(
  "old_size", [1, 4, 2], ids=["expand", "already_expanded", "invalid"]
)
def test_meaninertia_expansion_preserves_value_and_refreshes_graph(
  monkeypatch, old_size
):
  dtype, device = object(), object()
  initial = np.float32(0.4528862)
  previous = SimpleNamespace(
    shape=(old_size,),
    dtype=dtype,
    device=device,
    numpy=lambda: np.full(old_size, initial, dtype=np.float32),
  )
  replacement = SimpleNamespace(shape=(4,))
  calls = []

  def allocate(shape, value, *, dtype, device):
    calls.append(("allocate", shape, value, dtype, device))
    replacement.dtype, replacement.device = dtype, device
    replacement.value = value
    return replacement

  def clear_cache():
    assert sim.wp_model.stat.meaninertia is replacement
    calls.append(("clear_cache",))

  def create_graph():
    assert calls[-1] == ("clear_cache",)
    assert sim.wp_model.stat.meaninertia is replacement
    calls.append(("create_graph",))

  # Replacing the import prevents even a Warp allocation. This fake records
  # address replacement and ordering, not physical solver behavior.
  fake_warp = ModuleType("warp")
  fake_warp.__dict__["full"] = allocate
  monkeypatch.setitem(sys.modules, "warp", fake_warp)
  sim = SimpleNamespace(
    wp_model=SimpleNamespace(stat=SimpleNamespace(meaninertia=previous)),
    model=SimpleNamespace(clear_cache=clear_cache),
    create_graph=create_graph,
  )
  if old_size == 2:
    with pytest.raises(ValueError, match="meaninertia layout"):
      ensure_per_world_meaninertia(sim, 4)
  else:
    ensure_per_world_meaninertia(sim, 4)
  if old_size == 1:
    assert sim.wp_model.stat.meaninertia is replacement
    assert calls == [
      ("allocate", (4,), float(initial), dtype, device),
      ("clear_cache",),
      ("create_graph",),
    ]
    assert replacement.dtype is dtype and replacement.device is device
    assert replacement.value == float(initial)
    # Repeating setup must retain the array address captured by the new graph.
    ensure_per_world_meaninertia(sim, 4)
    assert len(calls) == 3
  else:
    assert sim.wp_model.stat.meaninertia is previous
    assert calls == []


def test_captured_paired_bank_has_four_worlds_and_both_clean_boundaries():
  path = (
    Path(__file__).resolve().parents[2]
    / "caster_mount_runs/robust_entry_v1/paired_bank.npz"
  )
  if not path.exists():
    pytest.skip("Recorded local bank is not a repository fixture")
  metadata, arrays = read_robust_bank(path)
  assert len(metadata["entries"]) == 8
  assert len(metadata["sources"]) == 4
  for source in metadata["sources"]:
    rows = [
      i for i, entry in enumerate(metadata["entries"]) if entry["source_name"] == source
    ]
    assert len(rows) == 2
    assert set(arrays["start_control_tick"][rows].tolist()) == {0, 156}
    np.testing.assert_array_equal(
      arrays["reference_translation"][rows[0]], arrays["reference_translation"][rows[1]]
    )
  assert {entry["profile"] for entry in metadata["entries"]} == {"nominal", "prepared"}
  assert np.any(arrays["encoder_bias"] != 0)


def successful_report(*, contracted=True):
  """Report contract double; no invented physical rollout is executed."""
  from dataclasses import asdict

  from skateboard.caster_mount.metrics import CRITERIA
  from skateboard.caster_mount.robust_entry import (
    CAPTURE_HARNESS,
    CONTRACTION_SOURCE,
    SOURCE_HARNESS,
    SOURCE_RUNTIME,
  )

  report = {
    "profile": "prepared_contracted" if contracted else "nominal",
    "mount_kind": "learned_exported_policy",
    "harness_source_sha256": CAPTURE_HARNESS if contracted else SOURCE_HARNESS,
    "runtime_source_sha256": SOURCE_RUNTIME,
    "policies": {"mount": {"sha256": "a" * 64}},
    "failure": None,
    "physical_stop": None,
    "no_reset_after_initialization": True,
    "reset_ever": [False],
    "contract": "caster_controller_sequence_v2",
    "control_hz": 52,
    "physics_hz": 520,
    "actuator_delay_steps": 8,
    "decimation": 10,
    "pass": True,
    "learned_goal_pass": True,
    "require_ride": True,
    "trials": 1,
    "passed": 1,
    "pass_per_trial": [True],
    "failure_reasons": [[]],
    "criteria": asdict(CRITERIA),
    "terminal_hold": {
      "criteria": asdict(CRITERIA),
      "pass": True,
      "hold_duration_s": 3.0,
      "hold_terminal_ready_s": [3.0],
    },
    "ride_duration_s": [10.0],
    "approach_required": True,
    "approach_pass": True,
    "joint_limit_ever": [False],
    "shell_collision_ever": [False],
    "tipped_ever": [False],
    "nonfinite_ever": [False],
    "torque_saturated_fraction": [0.01],
  }
  if contracted:
    report.update(
      base_profile="prepared",
      prepared_contraction={
        "contract": "caster_prepared_contraction_v1",
        "alpha": 0.125,
        "source_sha256": CONTRACTION_SOURCE,
        "applied_before_first_reset": True,
        "state_transplant": False,
        "compiled_primary_sha256": "b" * 64,
        "prepared_draw_sha256": "c" * 64,
        "contracted_primary_sha256": "d" * 64,
      },
    )
  return report


def test_contracted_source_keeps_distribution_separate_from_curriculum_category():
  from skateboard.caster_mount.robust_entry import validate_source_report

  info = validate_source_report(
    successful_report(), "a" * 64, successful_trajectory=True
  )
  assert info["profile"] == "prepared_contracted"
  assert info["curriculum_profile"] == "prepared"
  assert info["base_profile"] == "prepared"
  assert info["contraction_alpha"] == 0.125
  assert info["prepared_contraction"]["prepared_draw_sha256"] == "c" * 64


@pytest.mark.parametrize(
  "change",
  [
    "failed",
    "relaxed_criteria",
    "bad_hold",
    "bad_ride",
    "bad_approach",
    "shell",
    "stop",
    "wrong_harness",
    "wrong_runtime",
    "wrong_helper",
    "relabeled",
    "nan_alpha",
    "full_alpha",
    "missing_draw",
    "transplant",
    "late_contraction",
    "old_prefix_mode",
  ],
)
def test_contracted_source_rejects_unqualified_or_relabelled_provenance(change):
  from skateboard.caster_mount.robust_entry import validate_source_report

  report = successful_report()
  if change == "failed":
    report["pass"] = False
  elif change == "relaxed_criteria":
    report["criteria"]["joint_limit_tolerance_rad"] = 0.01
  elif change == "bad_hold":
    report["terminal_hold"]["hold_terminal_ready_s"] = [0.5]
  elif change == "bad_ride":
    report["ride_duration_s"] = [9.0]
  elif change == "bad_approach":
    report["approach_pass"] = False
  elif change == "shell":
    report["shell_collision_ever"] = [True]
  elif change == "stop":
    report["physical_stop"] = {"time_s": 14}
  elif change == "wrong_harness":
    report["harness_source_sha256"] = "f" * 64
  elif change == "wrong_runtime":
    report["runtime_source_sha256"] = "f" * 64
  elif change == "wrong_helper":
    report["prepared_contraction"]["source_sha256"] = "f" * 64
  elif change == "relabeled":
    report["profile"] = "prepared"
  elif change == "nan_alpha":
    report["prepared_contraction"]["alpha"] = float("nan")
  elif change == "full_alpha":
    report["prepared_contraction"]["alpha"] = 1.0
  elif change == "missing_draw":
    del report["prepared_contraction"]["prepared_draw_sha256"]
  elif change == "transplant":
    report["prepared_contraction"]["state_transplant"] = True
  elif change == "late_contraction":
    report["prepared_contraction"]["applied_before_first_reset"] = False
  with pytest.raises(ValueError):
    validate_source_report(
      report, "a" * 64, successful_trajectory=change != "old_prefix_mode"
    )


def test_new_source_report_and_every_paired_artifact_must_match_pinned_hashes(tmp_path):
  from skateboard.caster_mount.robust_entry import (
    file_sha256,
    load_verified_source_report,
  )

  report = successful_report()
  report["artifacts"] = {}
  for name in ("trace.npz", "template_model.mjb", "model_fields.npz"):
    (tmp_path / name).write_bytes(name.encode())
    report["artifacts"][name] = {"sha256": file_sha256(tmp_path / name)}
  report_path = tmp_path / "report.json"
  report_path.write_text(json.dumps(report))
  digest = file_sha256(report_path)
  _, info = load_verified_source_report(
    tmp_path, "a" * 64, successful_trajectory=True, expected_report_sha256=digest
  )
  assert info["contraction_alpha"] == 0.125
  with pytest.raises(ValueError, match="expected report"):
    load_verified_source_report(tmp_path, "a" * 64, successful_trajectory=True)
  with pytest.raises(ValueError, match="Changed source report"):
    load_verified_source_report(
      tmp_path, "a" * 64, successful_trajectory=True, expected_report_sha256="f" * 64
    )
  for name in report["artifacts"]:
    original = (tmp_path / name).read_bytes()
    (tmp_path / name).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed source artifact"):
      load_verified_source_report(
        tmp_path, "a" * 64, successful_trajectory=True, expected_report_sha256=digest
      )
    (tmp_path / name).write_bytes(original)


def successful_bank_double():
  from skateboard.caster_mount.robust_entry import (
    CONTRACT_V2,
    SUCCESSFUL_START_LEVELS_S,
    source_profile_metadata,
  )

  meta, original = synthetic_bank()
  arrays = {k: np.repeat(v, 6, axis=0) for k, v in original.items()}
  meta["contract"] = CONTRACT_V2
  meta["prepared_start_levels_s"] = list(SUCCESSFUL_START_LEVELS_S)
  meta["source_policy_sha256"] = "a" * 64
  meta["sources"] = {}
  meta["entries"] = []
  for source_index, name in enumerate(("nominal", "contracted")):
    report = successful_report(contracted=source_index == 1)
    info = source_profile_metadata(report)
    meta["sources"][name] = {
      **info,
      "source_full_sequence_pass": True,
      "first_failure_boundary_s": None,
      "source_report_sha256": "1" * 64,
      "source_trace_npz_sha256": "2" * 64,
      "source_template_model_mjb_sha256": "3" * 64,
      "source_model_fields_npz_sha256": "4" * 64,
      "source_harness_sha256": report["harness_source_sha256"],
      "source_runtime_sha256": report["runtime_source_sha256"],
      "source_policy_sha256": "a" * 64,
    }
    for level in SUCCESSFUL_START_LEVELS_S:
      tick = int(level * 52)
      arrays["start_control_tick"][len(meta["entries"])] = tick
      meta["entries"].append(
        {
          **{k: v for k, v in info.items() if k != "prepared_contraction"},
          "source_name": name,
          "start_control_tick": tick,
          "start_elapsed_s": level,
          "next_reference_frame": tick * 50 // 52,
          "source_boundary_s": 11 + level,
          "first_failure_boundary_s": None,
        }
      )
  return meta, arrays


def test_successful_v2_bank_preserves_all_recorded_levels_and_actual_profiles(tmp_path):
  meta, arrays = successful_bank_double()
  path = tmp_path / "synthetic_v2.npz"
  write_bank(path, meta, arrays, rehash=True)
  loaded, _ = read_robust_bank(path)
  assert loaded["sources"]["contracted"]["profile"] == "prepared_contracted"
  assert loaded["sources"]["contracted"]["contraction_alpha"] == 0.125
  assert loaded["entries"][6]["start_control_tick"] == 780
  assert loaded["entries"][6]["next_reference_frame"] == 750


@pytest.mark.parametrize(
  "change",
  [
    "missing_level",
    "relabeled_entry",
    "source_alpha",
    "receipt_alpha",
    "source_hash",
    "not_full_pass",
    "source_failure",
    "missing_source",
  ],
)
def test_v2_bank_rejects_changed_source_or_level_provenance(tmp_path, change):
  meta, arrays = successful_bank_double()
  if change == "missing_level":
    meta["prepared_start_levels_s"].pop()
  elif change == "relabeled_entry":
    meta["entries"][6]["profile"] = "prepared"
  elif change == "source_alpha":
    meta["sources"]["contracted"]["contraction_alpha"] = 0.25
  elif change == "receipt_alpha":
    meta["sources"]["contracted"]["prepared_contraction"]["alpha"] = 0.25
  elif change == "source_hash":
    meta["sources"]["contracted"]["source_runtime_sha256"] = "f" * 64
  elif change == "not_full_pass":
    meta["sources"]["contracted"]["source_full_sequence_pass"] = False
  elif change == "source_failure":
    meta["sources"]["contracted"]["first_failure_boundary_s"] = 30.0
  elif change == "missing_source":
    del meta["sources"]["contracted"]
  path = tmp_path / "invalid_v2.npz"
  write_bank(path, meta, arrays, rehash=True)
  with pytest.raises(ValueError):
    read_robust_bank(path)
