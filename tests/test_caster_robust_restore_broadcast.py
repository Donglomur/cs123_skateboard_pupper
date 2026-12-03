"""Real zero-stride TorchArray views; no models, FK, NN or simulation."""

import importlib.util
from pathlib import Path

import pytest
import torch
from skateboard.caster_mount import robust_model_restore as helper

from mjlab.sim.sim_data import TorchArray


def load(path, name):
  spec = importlib.util.spec_from_file_location(name, path)
  assert spec is not None and spec.loader is not None
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


HERE = Path(__file__).parent

fixture = load(
  HERE / "test_caster_robust_model_restore.py",
  "restore_fixture",
)


def bridge(value):
  proxy = TorchArray.__new__(TorchArray)
  proxy._tensor = value
  proxy._is_cuda = False
  proxy._torch_stream = None
  return proxy


def setup():
  _old, model, scope, bank, calls, recompute = fixture.setup_storage()
  for name in ("qpos0", "eq_data", "eq_solref", "eq_solimp"):
    value = getattr(model, name)
    setattr(model, name, bridge(value.expand(3, *value.shape[1:])))
  guard = helper.RecordedModelRestorer(
    _old.metadata, fixture.FIELDS, num_envs=3, device="cpu"
  )
  return guard, model, scope, bank, calls, recompute


def test_broadcast_immutable_arrays_remain_exact_and_addresses_survive_success():
  guard, model, scope, bank, calls, recompute = setup()
  names = ("qpos0", "eq_data", "eq_solref", "eq_solimp")
  before = {n: getattr(model, n).clone() for n in names}
  pointers = {n: getattr(model, n).data_ptr() for n in names}
  result = guard.restore(
    model, scope, bank, torch.tensor([1]), torch.tensor([1]), recompute=recompute
  )
  assert result["recomputed"] and len(calls) == 1
  fixture.assert_selected(model, bank, [1], [1])
  for name in names:
    assert torch.equal(getattr(model, name)[:], before[name])
    assert getattr(model, name).data_ptr() == pointers[name]


@pytest.mark.parametrize("callback_raises", [True, False])
def test_broadcast_mutation_rolls_back_and_retains_primary_failure(callback_raises):
  guard, model, scope, bank, calls, recompute = setup()
  names = ("qpos0", "eq_data", "eq_solref", "eq_solimp")
  before = {n: getattr(model, n).clone() for n in names}
  pointers = {n: getattr(model, n).data_ptr() for n in names}
  fields_before = fixture.snapshot(model)

  def failing():
    recompute()
    for name in names:
      getattr(model, name)[0] += 7
    if callback_raises:
      raise RuntimeError("primary callback failure")

  expected = RuntimeError if callback_raises else ValueError
  message = "primary callback failure" if callback_raises else "changed pinned"
  with pytest.raises(expected, match=message) as error:
    guard.restore(
      model, scope, bank, torch.tensor([1]), torch.tensor([1]), recompute=failing
    )
  assert error.value.__context__ is None
  fixture.assert_live(model, fields_before, [0, 1, 2])
  assert (guard.restored_world_ids == -1).all()
  for name in names:
    assert torch.equal(getattr(model, name)[:], before[name])
    assert getattr(model, name).data_ptr() == pointers[name]


def test_restore_rejects_inconsistent_snapshot_and_nonbroadcast_overlap():
  backing = torch.zeros(1, 3)
  live = bridge(backing.expand(4, 3))
  inconsistent = torch.ones(4, 3)
  inconsistent[2, 1] = 2
  with pytest.raises(ValueError, match="not constant"):
    helper.restore_unique_storage(live, inconsistent)
  assert not backing.any()
  overlapping = torch.zeros(5).unfold(0, 3, 1)
  with pytest.raises(ValueError, match="nonbroadcast overlapping"):
    helper.restore_unique_storage(bridge(overlapping), torch.ones_like(overlapping))
  assert not overlapping.any()


def test_multiple_broadcast_axes_restore_once_without_replacing_storage():
  base = torch.zeros(1, 2, 1)
  live = bridge(base.expand(4, 2, 3))
  pointer = live.data_ptr()
  expected = torch.tensor([[[1.0], [2.0]]]).expand(4, 2, 3).clone()
  helper.restore_unique_storage(live, expected)
  assert torch.equal(live[:], expected)
  assert live.data_ptr() == pointer
