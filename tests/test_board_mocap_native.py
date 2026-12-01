"""Real CPU WarpBridge field-copy checks, without environment or dynamics.

Run directly: allocations and field reads only. No MuJoCo model/data, renderer,
actor, observation manager, reset or simulation step is constructed or called.
"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np
import warp as wp

ROOT = Path(__file__).resolve().parents[1]


def module_at(name: str, relative: str) -> Any:
  spec = importlib.util.spec_from_file_location(name, ROOT / relative)
  assert spec is not None and spec.loader is not None
  module = importlib.util.module_from_spec(spec)
  sys.modules[name] = module
  spec.loader.exec_module(module)
  return module


capture_module = module_at(
  "native_mocap_capture", "skateboard/tools/board_handoff/replay_capture.py"
)
display_module = module_at(
  "native_mocap_display", "skateboard/tools/board_handoff/live_display.py"
)
bridge_module = module_at("native_mocap_sim_data", "src/mjlab/sim/sim_data.py")


def raw_fields(nmocap: int):
  values = {
    "qpos": np.arange(33, dtype=np.float32).reshape(1, 33) * 0.01,
    "qvel": np.arange(31, dtype=np.float32).reshape(1, 31) * -0.02,
    "act": np.empty((1, 0), np.float32),
    "mocap_pos": np.arange(nmocap * 3, dtype=np.float32).reshape(1, nmocap, 3) + 0.25,
    "mocap_quat": np.zeros((1, nmocap, 4), np.float32),
    "time": np.asarray([0.5], np.float32),
  }
  values["mocap_quat"][:, :, 0] = 1
  arrays = {}
  for name, value in values.items():
    dtype = (
      wp.vec3
      if name == "mocap_pos"
      else wp.quat
      if name == "mocap_quat"
      else wp.float32
    )
    arrays[name] = wp.array(value, dtype=dtype, device="cpu")
  struct = SimpleNamespace(**arrays)
  data = bridge_module.WarpBridge(struct, nworld=1)
  model = SimpleNamespace(nq=33, nv=31, na=0, nmocap=nmocap)
  raw = SimpleNamespace(
    sim=SimpleNamespace(data=data, model=SimpleNamespace(), expanded_fields=set())
  )
  return raw, model, values, arrays


def recorder_for(raw: Any, model: Any):
  recorder = capture_module.ReplayCapture.__new__(capture_module.ReplayCapture)
  recorder._np, recorder._raw = np, raw
  recorder._dimensions = {"nmocap": model.nmocap}
  recorder._shapes = {
    "qpos": (model.nq,),
    "qvel": (model.nv,),
    "act": (model.na,),
    "mocap_pos": (model.nmocap, 3),
    "mocap_quat": (model.nmocap, 4),
    "sim_time": (),
  }
  return recorder


def display_for(model: Any):
  display = display_module.LiveDisplay.__new__(display_module.LiveDisplay)
  display._np, display._model = np, model
  display._data = SimpleNamespace(
    qpos=np.zeros(model.nq),
    qvel=np.zeros(model.nv),
    act=np.zeros(model.na),
    mocap_pos=np.zeros((model.nmocap, 3)),
    mocap_quat=np.zeros((model.nmocap, 4)),
    time=0.0,
  )
  return display


class NativeMocapCopyTests(unittest.TestCase):
  def check_copy(self, nmocap: int):
    # Normal pytest collection preloads mjlab/MuJoCo through conftest. Check
    # that these copies introduce no such imports, without rejecting a host
    # process that already uses them. The standalone component worker also
    # blocks all environment, physics and renderer imports before loading us.
    modules_before = set(sys.modules)
    raw, model, expected, arrays = raw_fields(nmocap)
    before = {
      name: (array.ptr, array.shape, array.dtype, array.numpy().tobytes())
      for name, array in arrays.items()
    }
    recorder = recorder_for(raw, model)
    recorded = recorder._read_states()
    display = display_for(model)
    display._copy_state(raw)
    for name, value in expected.items():
      captured_name = "sim_time" if name == "time" else name
      np.testing.assert_array_equal(recorded[captured_name], value[0])
      self.assertEqual(recorded[captured_name].dtype, np.dtype(np.float32))
      np.testing.assert_array_equal(getattr(display._data, name), value[0])
    after = {
      name: (array.ptr, array.shape, array.dtype, array.numpy().tobytes())
      for name, array in arrays.items()
    }
    self.assertEqual(before, after)
    self.assertFalse(
      any(
        name.split(".")[0] in ("mjlab", "mujoco", "glfw")
        for name in set(sys.modules) - modules_before
      )
    )
    return raw, recorded, display

  def test_real_empty_cpu_vector_fields_copy_without_wrapping(self):
    raw, captured, display = self.check_copy(0)
    self.assertEqual(captured["mocap_pos"].shape, (0, 3))
    self.assertEqual(captured["mocap_quat"].shape, (0, 4))
    self.assertNotIn("mocap_pos", raw.sim.data._wrapped_cache)
    self.assertNotIn("mocap_quat", raw.sim.data._wrapped_cache)
    self.assertEqual(display._state["mocap_pos"].shape, (0, 3))

  def test_preexisting_host_module_registry_does_not_reject_copy(self):
    # Emulate conftest having imported the host package; no import is executed.
    with mock.patch.dict(sys.modules, {"mjlab._preexisting_test_marker": None}):
      self.check_copy(0)

  def test_real_nonempty_cpu_vector_fields_preserve_values_and_copy(self):
    raw, captured, display = self.check_copy(1)
    self.assertIn("mocap_pos", raw.sim.data._wrapped_cache)
    self.assertIn("mocap_quat", raw.sim.data._wrapped_cache)
    before_pos = captured["mocap_pos"].copy()
    before_quat = captured["mocap_quat"].copy()
    raw.sim.data.mocap_pos[0, 0, 0] = 9.0
    raw.sim.data.mocap_quat[0, 0, 1] = 0.5
    np.testing.assert_array_equal(captured["mocap_pos"], before_pos)
    np.testing.assert_array_equal(captured["mocap_quat"], before_quat)
    np.testing.assert_array_equal(display._data.mocap_pos, before_pos)
    np.testing.assert_array_equal(display._data.mocap_quat, before_quat)
    updated = recorder_for(raw, display._model)._read_states()
    self.assertEqual(float(updated["mocap_pos"][0, 0]), 9.0)
    self.assertEqual(float(updated["mocap_quat"][0, 1]), 0.5)


if __name__ == "__main__":
  unittest.main()
