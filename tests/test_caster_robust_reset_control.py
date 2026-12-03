"""Real actuator/delay buffers and production reset/step wiring, mocked physics."""

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from skateboard.caster_mount import robust_entry as entry_module
from skateboard.caster_mount import robust_reset_control as gate_module

from mjlab.actuator.builtin_group import BuiltinActuatorGroup, _FusedDelayGroup
from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


def snapshot(delay):
  return {
    "history": delay._buffer.buffer.clone(),
    "pointer": delay._buffer._pointer,
    "pushes": delay._buffer._num_pushes.clone(),
    "steps": delay._step_count.clone(),
    "lags": delay._current_lags.clone(),
    "rng": torch.get_rng_state().clone(),
  }


def same(actual, expected):
  assert actual.keys() == expected.keys()
  for name in actual:
    if isinstance(actual[name], torch.Tensor):
      assert torch.equal(actual[name], expected[name]), name
    else:
      assert actual[name] == expected[name], name


def setup(strict=True):
  group = _FusedDelayGroup(
    "joint_pos_target", torch.arange(12), torch.arange(12), 8, 8, 0.0, 0, False
  )
  builtin: Any = BuiltinActuatorGroup({}, [group])
  builtin.initialize(4, "cpu")
  delay = group.delay_buffer
  assert delay is not None
  history = (
    torch.arange(9, dtype=torch.float32)[None, :, None]
    + 100 * torch.arange(4, dtype=torch.float32)[:, None, None]
    + torch.arange(12, dtype=torch.float32)[None, None, :] / 16
  )
  entry_module.restore_motor_history(delay, torch.arange(4), history)
  gate = (
    gate_module.ResetControlWriteGate(
      builtin, num_envs=4, resampling_time_range=(1e9, 1e9)
    )
    if strict
    else None
  )
  writes = []
  data = SimpleNamespace(
    joint_pos_target=history[:, -1].clone(),
    write_ctrl=lambda ctrl, ids: writes.append(ctrl.clone()),
  )
  command = cast(
    Any,
    entry_module.RobustEntryMotionCommand.__new__(
      entry_module.RobustEntryMotionCommand
    ),
  )
  command._env = SimpleNamespace(device="cpu")
  command.entry_selector = lambda _cmd, rows: rows
  command._reset_control_write = gate

  def restore(rows, _entry_ids):
    entry_module.restore_motor_history(delay, rows, history[rows] + 1000)

  command.restore_entries = restore

  def reset(rows):
    delay.reset(rows)
    command._resample_command(rows)

  def zero(*args, **kwargs):
    return None

  fake: Any = SimpleNamespace(
    num_envs=4,
    device="cpu",
    extras={},
    _reset_idx=reset,
    _manual_reset_pending=torch.zeros(4, dtype=torch.bool),
    cfg=SimpleNamespace(auto_reset=True, decimation=1),
    _sim_step_counter=0,
    common_step_counter=0,
    episode_length_buf=torch.zeros(4, dtype=torch.long),
    physics_dt=1 / 520,
    step_dt=1 / 52,
    scene=SimpleNamespace(
      write_data_to_sim=lambda: builtin.apply_controls(cast(Any, data)), update=zero
    ),
    sim=SimpleNamespace(forward=zero, sense=zero, step=zero),
    command_manager=SimpleNamespace(compute=zero),
    observation_manager=SimpleNamespace(compute=lambda **kwargs: {}),
    recorder_manager=SimpleNamespace(
      record_pre_reset=zero, record_post_reset=zero, record_post_step=zero
    ),
    action_manager=SimpleNamespace(process_action=zero, apply_action=zero),
    termination_manager=SimpleNamespace(
      compute=lambda: torch.tensor([True, False, False, False]),
      terminated=torch.tensor([True, False, False, False]),
      time_outs=torch.zeros(4, dtype=torch.bool),
    ),
    reward_manager=SimpleNamespace(compute=lambda **kwargs: torch.zeros(4)),
    metrics_manager=SimpleNamespace(compute_substep=zero, compute=zero),
    event_manager=SimpleNamespace(available_modes=[]),
  )
  return builtin, delay, gate, command, data, writes, fake, history


def test_explicit_partial_reset_preserves_nonconstant_live_history_and_all_counters():
  builtin, delay, gate, _, data, writes, env, history = setup()
  assert gate is not None
  before = snapshot(delay)
  ManagerBasedRlEnv.reset(env, env_ids=torch.tensor([0]))
  after = snapshot(delay)
  assert torch.equal(after["history"][1:], before["history"][1:])
  assert torch.equal(after["history"][0], history[0] + 1000)
  same(
    {k: v for k, v in after.items() if k != "history"},
    {k: v for k, v in before.items() if k != "history"},
  )
  assert torch.equal(writes[-1], after["history"][:, 0])
  assert gate.pending_rows is None and gate.reset_writes == 1
  # A subsequent ordinary physical-substep write advances once, not zero/twice.
  builtin.apply_controls(data)
  following = snapshot(delay)
  assert torch.equal(following["history"][:, :-1], after["history"][:, 1:])
  assert torch.equal(following["pushes"], after["pushes"] + 1)
  assert torch.equal(following["steps"], after["steps"] + 1)
  assert following["pointer"] == (after["pointer"] + 1) % 9


def test_auto_episode_reset_preserves_live_history_after_exactly_one_normal_write():
  _, delay, gate, _, _, writes, env, history = setup()
  assert gate is not None
  before = snapshot(delay)
  # Production env.step control flow; sim.step is a no-op mock, not physics.
  ManagerBasedRlEnv.step(env, torch.zeros(4, 12))
  after = snapshot(delay)
  expected_live = torch.cat((history[1:, 1:], history[1:, -1:]), dim=1)
  assert torch.equal(after["history"][1:], expected_live)
  assert torch.equal(after["history"][0], history[0] + 1000)
  assert torch.equal(after["pushes"][1:], before["pushes"][1:] + 1)
  assert torch.equal(after["steps"][1:], before["steps"][1:] + 1)
  assert after["pushes"][0] == 9 and after["steps"][0] == 0
  assert after["pointer"] == (before["pointer"] + 1) % 9
  assert len(writes) == 2 and gate.reset_writes == 1
  assert torch.equal(writes[-1], after["history"][:, 0])


def test_failed_restore_never_arms_gate_and_pending_misuse_precedes_next_restore():
  _, _, gate, command, _, _, _, _ = setup()
  assert gate is not None

  def failing(*args):
    raise RuntimeError("restore failed before completion")

  command.restore_entries = failing
  with pytest.raises(RuntimeError, match="restore failed"):
    command._resample_command(torch.tensor([0]))
  assert gate.pending_rows is None
  gate.arm(torch.tensor([0]))
  with pytest.raises(RuntimeError, match="already pending"):
    command._resample_command(torch.tensor([0]))
  with pytest.raises(RuntimeError, match="already pending"):
    gate.arm(torch.tensor([1]))


def test_unmarked_legacy_group_retains_original_reset_write_behavior():
  _, delay, gate, _, _, writes, env, history = setup(strict=False)
  assert gate is None
  before = snapshot(delay)
  ManagerBasedRlEnv.reset(env, env_ids=torch.tensor([0]))
  after = snapshot(delay)
  assert torch.equal(after["history"][1:, :-1], history[1:, 1:])
  assert torch.equal(after["pushes"][1:], before["pushes"][1:] + 1)
  assert len(writes) == 1


@pytest.mark.parametrize(
  "invalid",
  ["range", "duplicate_install", "extra_group", "non_delayed", "lag", "motors"],
)
def test_contract_rejected_before_unrelated_actuator_behavior_changes(invalid):
  builtin, _, gate, _, _, _, _, _ = setup()
  assert gate is not None
  original = builtin.apply_controls
  if invalid == "duplicate_install":
    with pytest.raises(ValueError, match="already installed"):
      gate_module.ResetControlWriteGate(
        builtin, num_envs=4, resampling_time_range=(1e9, 1e9)
      )
    assert builtin.apply_controls == original
    return
  del builtin._recorded_reset_control_gate
  builtin.apply_controls = gate.original_apply_controls
  expected_original = builtin.apply_controls
  interval = (1e9, 1e9)
  if invalid == "range":
    interval = (1, 1)
  if invalid == "extra_group":
    builtin._delayed_groups *= 2
  if invalid == "non_delayed":
    builtin._index_groups = {"unsupported": None}
  if invalid == "lag":
    builtin._delayed_groups[0].max_lag = 9
  if invalid == "motors":
    builtin._delayed_groups[0].target_ids = torch.arange(11)
  with pytest.raises(ValueError):
    gate_module.ResetControlWriteGate(
      builtin, num_envs=4, resampling_time_range=interval
    )
  assert builtin.apply_controls == expected_original
