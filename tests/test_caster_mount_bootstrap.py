"""Pure data-contract checks; these tests do not run a network or simulator."""

import numpy as np
import pytest
from skateboard.caster_mount.bootstrap import (
  balanced_indices,
  inference_environment_io,
  parse_args,
  phase_ids,
  teacher_actions,
  trajectory_split,
)


def test_teacher_uses_current_reference_with_offset_and_no_double_feedforward():
  obs = np.zeros((2, 69))
  offset = np.arange(12) / 10
  obs[:, :12] = offset + 0.15
  obs[:, 12:] = 999  # velocities/proprioception do not change this reference teacher
  np.testing.assert_allclose(teacher_actions(obs, offset, 0.75), 0.2)
  with pytest.raises(ValueError, match="69-input"):
    teacher_actions(np.zeros((2, 68)), offset, 0.75)


def test_phase_boundary_belongs_to_new_phase_and_hold_stays_last():
  starts = np.array([0.0, 1.1, 4.0, 13.1])
  np.testing.assert_array_equal(
    phase_ids(np.array([0.0, 1.099, 1.1, 4.0, 13.1, 18.0]), starts),
    [0, 0, 1, 2, 3, 3],
  )


def test_split_keeps_trajectories_entirely_held_out():
  ids = np.repeat(np.arange(10), 23)
  train, val = trajectory_split(ids, 0.2, np.random.default_rng(4))
  assert len(set(ids[train]) & set(ids[val])) == 0
  assert len(set(ids[val])) == 2
  np.testing.assert_array_equal(
    np.sort(np.concatenate([train, val])), np.arange(len(ids))
  )
  with pytest.raises(ValueError):
    trajectory_split(np.zeros(3), 0.2, np.random.default_rng(4))


def test_phase_balance_does_not_overweight_long_terminal_hold():
  groups = [np.arange(2), np.arange(2, 1002)]
  rows = balanced_indices(groups, 10000, np.random.default_rng(5))
  assert 0.47 < np.mean(rows < 2) < 0.53
  with pytest.raises(ValueError):
    balanced_indices([np.array([], dtype=int)], 10, np.random.default_rng(1))


def test_cli_rejects_impossible_hold_or_no_trajectory_validation(tmp_path):
  with pytest.raises(SystemExit):
    parse_args(["--output", str(tmp_path), "--hold-s", "1"])
  with pytest.raises(SystemExit):
    parse_args(["--output", str(tmp_path), "--episodes", "1", "--num-envs", "1"])
  args = parse_args(["--output", str(tmp_path)])
  assert args.exploration_std == 0.15 and args.minimum_teacher_passes == 1


def test_environment_reset_and_runner_read_reuse_real_inference_delay_buffer():
  import torch

  from mjlab.utils.buffers.delay_buffer import DelayBuffer

  class Observations:
    def __init__(self):
      self.buffer = DelayBuffer(min_lag=1, max_lag=1, batch_size=1)
      self.value = torch.tensor([[1.0, 2.0]])

    def get_observations(self):
      self.buffer.append(self.value)
      return self.buffer.compute()

    def reset(self):
      self.buffer.reset()

    def step(self):
      return self.get_observations()

  # Reproduce the real failure: rollout allocates the circular buffer under
  # inference mode; an unguarded episode reset cannot mutate that tensor.
  unguarded = Observations()
  with torch.inference_mode():
    unguarded.get_observations()
  with pytest.raises(RuntimeError, match="[Ii]nference tensor"):
    unguarded.reset()

  guarded = inference_environment_io(Observations())
  guarded.step()  # caller deliberately has normal autograd context
  guarded.reset()
  guarded.value = torch.tensor([[3.0, 4.0]])
  # The PPO runner's constructor likewise calls this outside inference mode.
  observed = guarded.get_observations()
  torch.testing.assert_close(observed, guarded.value)
  assert torch.is_inference(observed)
  assert not torch.is_inference_mode_enabled()  # actor construction remains normal
