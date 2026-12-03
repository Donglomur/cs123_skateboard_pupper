"""Prepared-entry bookkeeping using real Torch buffers, without simulation."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from skateboard.caster_mount.prepared_entry import (
  JOINT_NAMES,
  PreparedEntryMotionCommand,
  advance_reference_frames,
  read_bank,
  restore_constant_motor_history,
)

from mjlab.actuator.builtin_group import BuiltinActuatorGroup, _FusedDelayGroup
from mjlab.utils.buffers import DelayBuffer


def populate(delay, *, steps, targets=12):
  for tick in range(steps):
    value = (
      torch.arange(delay.batch_size * targets, dtype=torch.float32).reshape(
        delay.batch_size, targets
      )
      + 100 * tick
    )
    delay.append(value)
    delay.compute()


@pytest.mark.parametrize("lag", [4, 8])
def test_restored_queue_preserves_full_motor_delay(lag):
  delay = DelayBuffer(min_lag=lag, max_lag=lag, batch_size=3, device="cpu")
  populate(delay, steps=lag + 3)
  env_ids = torch.tensor([2, 0])
  delay.reset(env_ids)
  old_target = torch.stack((torch.full((12,), 0.3), torch.full((12,), -0.2)))
  restore_constant_motor_history(delay, env_ids, old_target)

  # A new command must take lag physics steps to arrive. Merely filling the
  # ring without restoring valid history makes this command arrive too early.
  new_target = torch.full((3, 12), 0.8)
  for _ in range(lag):
    delay.append(new_target)
    torch.testing.assert_close(delay.compute()[env_ids], old_target)
  delay.append(new_target)
  torch.testing.assert_close(delay.compute()[env_ids], new_target[env_ids])


@pytest.mark.parametrize("lag", [4, 8])
def test_subset_restore_does_not_shift_or_change_running_envs(lag):
  delay = DelayBuffer(min_lag=lag, max_lag=lag, batch_size=4, device="cpu")
  untouched = DelayBuffer(min_lag=lag, max_lag=lag, batch_size=4, device="cpu")
  populate(delay, steps=lag + 3)
  populate(untouched, steps=lag + 3)
  env_ids = torch.tensor([1, 3])
  others = torch.tensor([0, 2])
  delay.reset(env_ids)
  circular = delay._buffer
  assert circular._buffer is not None
  pointer_before = circular._pointer
  ring_before = circular._buffer.clone()
  pushes_before = circular._num_pushes.clone()
  lags_before = delay._current_lags.clone()
  steps_before = delay._step_count.clone()
  phases_before = delay._phase_offsets.clone()

  target = torch.stack((torch.full((12,), -0.3), torch.full((12,), 0.4)))
  restore_constant_motor_history(delay, env_ids, target)

  assert circular._pointer == pointer_before
  torch.testing.assert_close(circular._buffer[:, others], ring_before[:, others])
  torch.testing.assert_close(circular._num_pushes[others], pushes_before[others])
  torch.testing.assert_close(delay._current_lags[others], lags_before[others])
  torch.testing.assert_close(delay._step_count[others], steps_before[others])
  torch.testing.assert_close(delay._phase_offsets[others], phases_before[others])
  torch.testing.assert_close(
    circular._buffer[:, env_ids], target.unsqueeze(0).expand(lag + 1, -1, -1)
  )
  assert torch.all(circular._num_pushes[env_ids] >= lag + 1)
  assert torch.all(delay._current_lags[env_ids] == lag)
  assert torch.all(delay._step_count[env_ids] == 0)

  # Compare ongoing rows against a queue that never reset: restoring another
  # world's entry cannot change their next delayed motor command.
  for i in range(lag + 2):
    next_target = torch.full((4, 12), 1000.0 + i)
    delay.append(next_target)
    untouched.append(next_target)
    torch.testing.assert_close(delay.compute()[others], untouched.compute()[others])


@pytest.mark.parametrize("lag", [4, 8])
def test_subset_restore_allocates_uninitialized_ring_without_global_append(lag):
  delay = DelayBuffer(min_lag=lag, max_lag=lag, batch_size=4, device="cpu")
  env_ids = torch.tensor([1, 3])
  others = torch.tensor([0, 2])
  targets = torch.full((2, 12), -0.25)
  restore_constant_motor_history(delay, env_ids, targets)
  circular = delay._buffer
  assert circular._buffer is not None
  assert circular.is_initialized
  assert circular._pointer == -1
  assert torch.all(circular._num_pushes[others] == 0)
  assert torch.all(circular._buffer[:, others] == 0)
  assert torch.all(delay._step_count[others] == 0)
  assert torch.all(delay._current_lags[others] == 0)
  delay.append(torch.full((4, 12), 0.75))
  torch.testing.assert_close(delay.compute()[env_ids], targets)


@pytest.mark.parametrize("lag", [4, 8])
def test_restore_handles_buffer_allocated_in_inference_mode(lag):
  delay = DelayBuffer(min_lag=lag, max_lag=lag, batch_size=2, device="cpu")
  with torch.inference_mode():
    populate(delay, steps=lag + 2)
  assert delay._buffer._buffer is not None
  assert delay._buffer._buffer.is_inference()
  saved_pointer = delay._buffer._pointer
  # PPO can allocate ring storage during inference rollout but call reset from
  # an ordinary context. no_grad alone does not permit modifying that storage.
  restore_constant_motor_history(delay, torch.tensor([1]), torch.full((1, 12), 0.25))
  assert delay._buffer._pointer == saved_pointer
  with torch.inference_mode():
    delay.append(torch.full((2, 12), 0.75))
    torch.testing.assert_close(delay.compute()[1], torch.full((12,), 0.25))


def test_stochastic_lag_is_rejected_without_silent_state_changes():
  delay = DelayBuffer(min_lag=0, max_lag=8, batch_size=2, device="cpu")
  populate(delay, steps=10)
  assert delay._buffer._buffer is not None
  before = delay._buffer._buffer.clone()
  pointer = delay._buffer._pointer
  with pytest.raises(ValueError):
    restore_constant_motor_history(delay, torch.tensor([1]), torch.zeros(1, 12))
  assert delay._buffer._pointer == pointer
  torch.testing.assert_close(delay._buffer._buffer, before)


def test_fresh_reset_rows_observe_reference_zero_exactly_once():
  time_steps = torch.tensor([0, 0, 749, 750], dtype=torch.long)
  fresh = torch.tensor([True, False, False, False])
  advance_reference_frames(time_steps, fresh, 750)
  torch.testing.assert_close(time_steps, torch.tensor([0, 1, 750, 750]))
  assert not fresh.any()
  advance_reference_frames(time_steps, fresh, 750)
  torch.testing.assert_close(time_steps, torch.tensor([1, 2, 750, 750]))


def test_later_partial_reset_holds_only_newly_fresh_rows():
  time_steps = torch.tensor([25, 0, 499, 750], dtype=torch.long)
  fresh = torch.tensor([False, True, False, False])
  advance_reference_frames(time_steps, fresh, 750)
  torch.testing.assert_close(time_steps, torch.tensor([26, 0, 500, 750]))
  advance_reference_frames(time_steps, fresh, 750)
  torch.testing.assert_close(time_steps, torch.tensor([27, 1, 501, 750]))


def fake_prepared_command(lag, decimation):
  """Only storage/API fixtures: no MuJoCo model, environment, actor or dynamics."""
  num_envs = 3
  target_ids = torch.arange(12)
  # Reverse group order to catch confusing joint IDs with group-local columns.
  group_ids = target_ids.flip(0)
  actuators: list[Any] = [SimpleNamespace(), SimpleNamespace()]
  group = _FusedDelayGroup(
    target_attr="joint_pos_target",
    target_ids=group_ids,
    ctrl_ids=group_ids,
    min_lag=lag,
    max_lag=lag,
    hold_prob=0.0,
    update_period=1,
    per_env_phase=False,
    absorbed_actuators=actuators,
  )
  builtin = BuiltinActuatorGroup({}, [group])
  builtin.initialize(num_envs, "cpu")
  populate(group.delay_buffer, steps=lag + 3)

  def storage(width, offset):
    return (
      torch.arange(num_envs * width, dtype=torch.float32).reshape(num_envs, width)
      + offset
    )

  data = SimpleNamespace(
    encoder_bias=torch.zeros(num_envs, 12),
    joint_pos_target=storage(12, 200.0),
    ctrl=storage(12, 300.0),
  )

  def write_ctrl(value, ids):
    data.ctrl[:, ids] = value

  data.write_ctrl = write_ctrl
  robot = SimpleNamespace(joint_names=JOINT_NAMES, data=data, _builtin_group=builtin)
  default = torch.tensor([0.26, 0.0, -0.52, -0.26, 0.0, 0.52] * 2)
  term = SimpleNamespace(
    _target_ids=target_ids,
    offset=default.expand(num_envs, -1).clone(),
    scale=0.75,
    _raw_actions=storage(12, 400.0),
    _processed_actions=storage(12, 500.0),
  )
  manager = SimpleNamespace(
    _action=storage(12, 600.0),
    _prev_action=storage(12, 700.0),
    _prev_prev_action=storage(12, 800.0),
    get_term=lambda name: term if name == "joint_pos" else None,
  )
  sim_data = SimpleNamespace(qpos=storage(32, 900.0), qvel=storage(30, 1000.0))
  origins = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
  env = SimpleNamespace(
    num_envs=num_envs,
    device="cpu",
    sim=SimpleNamespace(data=sim_data),
    scene=SimpleNamespace(env_origins=origins),
    action_manager=manager,
    cfg=SimpleNamespace(decimation=decimation),
  )
  # This fixture injects storage doubles instead of creating a physical env.
  command: Any = object.__new__(PreparedEntryMotionCommand)
  command._env = env
  command.robot = robot
  command.entry_metadata = {"default_joint_pos": default.tolist(), "action_scale": 0.75}
  command.entry = {
    "qpos": torch.arange(32, dtype=torch.float32).reshape(1, 32) / 100,
    "qvel": torch.arange(30, dtype=torch.float32).reshape(1, 30) / 50,
    "joint_target": torch.linspace(-0.3, 0.4, 12).reshape(1, 12),
    # Different generations detect swapped/cleared actor history.
    "action_history": torch.arange(36, dtype=torch.float32).reshape(1, 3, 12) / 100,
  }
  command._free_position_addresses = [0, 19]
  command.time_steps = torch.tensor([11, 22, 33])
  command._entry_fresh = torch.zeros(num_envs, dtype=torch.bool)
  return command, group, actuators


@pytest.mark.parametrize(("lag", "decimation"), [(4, 5), (8, 10)])
@pytest.mark.parametrize("captured_bank", [False, True], ids=["synthetic", "captured"])
def test_command_subset_restore_then_scene_write_preserves_motor_history(
  lag, decimation, captured_bank
):
  command, group, actuators = fake_prepared_command(lag, decimation)
  if captured_bank:
    bank_path = (
      Path(__file__).resolve().parents[2]
      / "caster_mount_runs/bc_controller_cpu_s43/prepared_entry.npz"
    )
    if not bank_path.exists():
      pytest.skip("Local captured controller bank is not part of repository fixtures")
    command.entry_metadata, arrays = read_bank(bank_path)
    command.entry = {name: torch.as_tensor(value) for name, value in arrays.items()}
  env = command._env
  robot = command.robot
  manager = env.action_manager
  term = manager.get_term("joint_pos")
  delay = group.delay_buffer
  assert delay is not None and delay._buffer._buffer is not None
  selected = torch.tensor([2, 0])
  live = torch.tensor([1])
  delay.reset(selected)

  storage = {
    "qpos": env.sim.data.qpos,
    "qvel": env.sim.data.qvel,
    "action": manager._action,
    "prev_action": manager._prev_action,
    "prev_prev_action": manager._prev_prev_action,
    "raw_actions": term._raw_actions,
    "processed_actions": term._processed_actions,
    "joint_pos_target": robot.data.joint_pos_target,
    "ctrl": robot.data.ctrl,
    "time_steps": command.time_steps,
    "fresh": command._entry_fresh,
    "num_pushes": delay._buffer._num_pushes,
    "current_lags": delay._current_lags,
    "step_count": delay._step_count,
  }
  before = {name: value.clone() for name, value in storage.items()}
  ring_before = delay._buffer._buffer.clone()
  pointer_before = delay._buffer._pointer
  command._resample_command(selected)

  for name, value in storage.items():
    torch.testing.assert_close(value[live], before[name][live], msg=name)
  assert delay._buffer._pointer == pointer_before
  torch.testing.assert_close(delay._buffer._buffer[:, live], ring_before[:, live])
  assert all(act._delay_buffer is delay for act in actuators)

  expected_qpos = command.entry["qpos"].expand(2, -1).clone()
  expected_qpos[:, :3] += env.scene.env_origins[selected]
  expected_qpos[:, 19:22] += env.scene.env_origins[selected]
  torch.testing.assert_close(env.sim.data.qpos[selected], expected_qpos)
  torch.testing.assert_close(
    env.sim.data.qvel[selected], command.entry["qvel"].expand(2, -1)
  )
  history = command.entry["action_history"][0]
  for slot, actual in enumerate(
    [manager._action, manager._prev_action, manager._prev_prev_action]
  ):
    torch.testing.assert_close(actual[selected], history[slot].expand(2, -1))
  torch.testing.assert_close(term._raw_actions[selected], history[0].expand(2, -1))
  target = command.entry["joint_target"].expand(2, -1)
  torch.testing.assert_close(term._processed_actions[selected], target)
  torch.testing.assert_close(robot.data.joint_pos_target[selected], target)
  assert torch.all(command.time_steps[selected] == 0)
  assert command._entry_fresh[selected].all()

  # This is the real motor operation performed by scene.write_data_to_sim(),
  # including the mandatory write following an automatic episode reset.
  robot._builtin_group.apply_controls(robot.data)
  torch.testing.assert_close(robot.data.ctrl[selected], target)
  new_target = torch.full((2, 12), 0.9)
  robot.data.joint_pos_target[selected] = new_target
  for _ in range(lag):
    robot._builtin_group.apply_controls(robot.data)
    torch.testing.assert_close(robot.data.ctrl[selected], target)
  robot._builtin_group.apply_controls(robot.data)
  torch.testing.assert_close(robot.data.ctrl[selected], new_target)


def test_command_update_holds_reset_frame_then_advances_without_wrapping():
  command, _, _ = fake_prepared_command(4, 5)
  command.time_steps[:] = torch.tensor([0, 42, 750])
  command._entry_fresh[:] = torch.tensor([True, False, False])
  command.motion = SimpleNamespace(time_step_total=751)
  observed_frames = []
  command.update_relative_body_poses = lambda: observed_frames.append(
    command.time_steps.clone()
  )
  command._update_command()
  command._update_command()
  torch.testing.assert_close(observed_frames[0], torch.tensor([0, 43, 750]))
  torch.testing.assert_close(observed_frames[1], torch.tensor([1, 44, 750]))
