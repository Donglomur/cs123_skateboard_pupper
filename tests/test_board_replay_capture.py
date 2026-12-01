"""Passive replay telemetry tests with fake arrays and a tiny model round-trip.

Run this file directly to avoid importing the repository's simulation fixtures.
Most tests mock serialization; tiny-model cases compile and save MjModel objects.
No environment, physics step, rendering, observation, or policy is executed.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from enum import IntEnum
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np

sys.dont_write_bytecode = True
PACKAGE = Path(__file__).resolve().parents[1]
MODULE_PATH = PACKAGE / "skateboard/tools/board_handoff/replay_capture.py"
SPEC = importlib.util.spec_from_file_location(
  "board_replay_capture_under_test", MODULE_PATH
)
assert SPEC is not None and SPEC.loader is not None
capture_module = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = capture_module
SPEC.loader.exec_module(capture_module)
ROBOT_JOINTS = tuple(
  f"leg_{leg}_{axis}"
  for leg in ("front_r", "front_l", "back_r", "back_l")
  for axis in (1, 2, 3)
)
BOARD_JOINTS = (
  "deck_roll",
  "truck_f_yaw",
  "wheel_fl_spin",
  "wheel_fr_spin",
  "truck_r_yaw",
  "wheel_rl_spin",
  "wheel_rr_spin",
)


class ArrayView:
  """A torch-like CPU view whose numpy() deliberately aliases live storage."""

  def __init__(self, value):
    self.value = np.asarray(value)

  @property
  def shape(self):
    return self.value.shape

  def __getitem__(self, index):
    return ArrayView(self.value[index])

  def detach(self):
    return self

  def cpu(self):
    return self

  def numpy(self):
    return self.value

  def __array__(self, dtype=None, copy=None):
    result = np.asarray(self.value, dtype=dtype)
    return result.copy() if copy else result


class FakeModel:
  def __init__(self, *, na=0, nmocap=0):
    self.nq, self.nv, self.njnt, self.nbody = 33, 31, 21, 2
    self.na, self.nmocap = na, nmocap
    self.nu, self.ngeom = 2, 2
    self.jnt_qposadr = np.asarray([0, *range(7, 19), 19, *range(26, 33)], np.int32)
    self.jnt_dofadr = np.asarray([0, *range(6, 18), 18, *range(24, 31)], np.int32)
    self.jnt_type = np.asarray([0, *([3] * 12), 0, *([3] * 7)], np.int32)
    self.geom_friction = np.asarray([[1.0, 0.01, 0.001], [0.8, 0.02, 0.002]])
    self.body_mass = np.asarray([0.0, 2.0])
    self.actuator_gainprm = np.zeros((2, 10))
    self.opt = SimpleNamespace(timestep=0.004)

  def joint(self, index):
    names = (
      "robot/root",
      *(f"robot/{name}" for name in ROBOT_JOINTS),
      "board/board_free",
      *(f"board/{name}" for name in BOARD_JOINTS),
    )
    return SimpleNamespace(name=names[index])

  def body(self, index):
    return SimpleNamespace(name=("world", "board/deck")[index])


class RawGuard(SimpleNamespace):
  def __getattribute__(self, name):
    if name not in ("_block_reads", "__dict__", "__class__"):
      if object.__getattribute__(self, "__dict__").get("_block_reads", False):
        raise AssertionError(f"live raw access after seal: {name}")
    return super().__getattribute__(name)


class JointType(IntEnum):
  mjJNT_FREE = 0
  mjJNT_BALL = 1
  mjJNT_SLIDE = 2
  mjJNT_HINGE = 3


def forbidden(*_args, **_kwargs):
  raise AssertionError("replay capture attempted live simulation or observation work")


def fake_raw(*, na=0, nmocap=0, worlds=1):
  model = FakeModel(na=na, nmocap=nmocap)
  values = {
    "qpos": np.arange(worlds * model.nq, dtype=np.float32).reshape(worlds, model.nq)
    * 0.01,
    "qvel": np.arange(worlds * model.nv, dtype=np.float32).reshape(worlds, model.nv)
    * -0.02,
    "act": np.arange(worlds * na, dtype=np.float32).reshape(worlds, na),
    "mocap_pos": np.arange(worlds * nmocap * 3, dtype=np.float32).reshape(
      worlds, nmocap, 3
    ),
    "mocap_quat": np.zeros((worlds, nmocap, 4), np.float32),
    "time": np.arange(worlds, dtype=np.float32),
  }
  values["qpos"][:, 3] = 1.0
  values["mocap_quat"][:, :, 0] = 1.0
  data = SimpleNamespace(**{key: ArrayView(value) for key, value in values.items()})
  live_model = SimpleNamespace(
    geom_friction=ArrayView(
      np.repeat((model.geom_friction + 0.03)[None].astype(np.float32), worlds, axis=0)
    ),
    actuator_gainprm=ArrayView(
      np.repeat(model.actuator_gainprm[None].astype(np.float32), worlds, axis=0)
    ),
  )
  sim = SimpleNamespace(
    data=data,
    mj_model=model,
    model=live_model,
    expanded_fields={"geom_friction"},
    step=forbidden,
    forward=forbidden,
    sense=forbidden,
    reset=forbidden,
    cfg=SimpleNamespace(mujoco=SimpleNamespace(timestep=0.004)),
  )

  def entity(names, free_name, joint_q, joint_v, free_q, free_v):
    return SimpleNamespace(
      joint_names=names,
      all_joint_names=(free_name, *names),
      indexing=SimpleNamespace(
        joint_q_adr=ArrayView(np.asarray(joint_q, np.int32)),
        joint_v_adr=ArrayView(np.asarray(joint_v, np.int32)),
        free_joint_q_adr=ArrayView(np.asarray(free_q, np.int32)),
        free_joint_v_adr=ArrayView(np.asarray(free_v, np.int32)),
      ),
    )

  scene = {
    "robot": entity(
      ROBOT_JOINTS, "root", range(7, 19), range(6, 18), range(7), range(6)
    ),
    "board": entity(
      BOARD_JOINTS,
      "board_free",
      range(26, 33),
      range(24, 31),
      range(19, 26),
      range(18, 24),
    ),
  }
  return RawGuard(
    sim=sim,
    scene=scene,
    num_envs=worlds,
    step_dt=0.02,
    physics_dt=0.004,
    _sim_step_counter=0,
    cfg=SimpleNamespace(decimation=5),
    step=forbidden,
    reset=forbidden,
    get_observations=forbidden,
    observation_manager=SimpleNamespace(compute=forbidden),
  )


def digest(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def advance_fake(raw, step):
  """Assign fake state, accumulating the native float32 clock each substep."""
  target = step * 5
  if target < raw._sim_step_counter:
    raise ValueError("fake fixture cannot rewind the native clock")
  while raw._sim_step_counter < target:
    raw.sim.data.time.value[0] = np.float32(
      raw.sim.data.time.value[0] + np.float32(raw.physics_dt)
    )
    raw._sim_step_counter += 1
  raw.sim.data.qpos.value[0, 0] = np.float32(step * 0.1)
  raw.sim.data.qvel.value[0, 0] = np.float32(step * -0.2)


def snapshot(raw):
  return {
    "data": {name: value.value.copy() for name, value in vars(raw.sim.data).items()},
    "model": {
      **{
        name: copy.deepcopy(getattr(raw.sim.mj_model, name))
        for name in (
          "nq",
          "nv",
          "na",
          "nmocap",
          "nu",
          "njnt",
          "nbody",
          "jnt_qposadr",
          "jnt_dofadr",
          "jnt_type",
          "geom_friction",
          "body_mass",
          "actuator_gainprm",
        )
      },
      "opt_timestep": raw.sim.mj_model.opt.timestep,
    },
    "expanded": {
      name: getattr(raw.sim.model, name).value.copy()
      for name in raw.sim.expanded_fields
    },
    "fields": set(raw.sim.expanded_fields),
  }


def tiny_compiled_raw(mujoco):
  """Pure tiny-model fixture reusable by producer/reader integration tests.

  Only MjModel XML compilation occurs; no MjData, environment, step or rendering.
  The caller passes the real mujoco module explicitly.
  """

  def chain(prefix, free_name, names):
    parts = [
      f'<body name="{prefix}/root_body"><freejoint name="{prefix}/{free_name}"/>',
      '<geom type="sphere" size=".03" mass="1"/>',
    ]
    for index, name in enumerate(names):
      parts.append(
        f'<body name="{prefix}/link_{index}" pos="0 0 .04">'
        f'<joint name="{prefix}/{name}" type="hinge" axis="0 1 0"/>'
        '<geom type="sphere" size=".01" mass=".1"/>'
      )
    return "".join(parts) + "</body>" * (len(names) + 1)

  xml = (
    '<mujoco><option timestep=".004"/><worldbody>'
    + chain("robot", "world_to_body", ROBOT_JOINTS)
    + chain("board", "board_free", BOARD_JOINTS)
    + "</worldbody></mujoco>"
  )
  model = mujoco.MjModel.from_xml_string(xml)
  raw = fake_raw()
  raw.sim.mj_model = model
  raw.sim.model.geom_friction = ArrayView(model.geom_friction[None].astype(np.float32))
  raw.sim.data.qpos.value = model.qpos0[None].astype(np.float32)
  raw.sim.data.qvel.value = np.zeros((1, model.nv), np.float32)
  return raw


class ReplayCaptureTests(unittest.TestCase):
  def setUp(self):
    self.temporary = tempfile.TemporaryDirectory(prefix="board replay host ")
    self.addCleanup(self.temporary.cleanup)
    self.root = Path(self.temporary.name)
    self.serialized_models = []

    def save_model(model, filename, buffer):
      self.assertIsNone(buffer)
      self.serialized_models.append(model)
      contents = {
        "nq": model.nq,
        "nv": model.nv,
        "geom_friction": model.geom_friction.tolist(),
      }
      Path(filename).write_bytes(b"mock MJB\n" + json.dumps(contents).encode())

    self.fake_mujoco = SimpleNamespace(
      mj_saveModel=save_model, mjtJoint=JointType, __version__="fake-serialization-only"
    )
    self.module_patch = mock.patch.dict(sys.modules, {"mujoco": self.fake_mujoco})
    self.module_patch.start()
    self.addCleanup(self.module_patch.stop)

  def new_capture(self, raw=None, **kwargs):
    raw = fake_raw() if raw is None else raw
    directory = self.root / f"capture {len(list(self.root.iterdir()))}" / "replay"
    capture = capture_module.ReplayCapture(
      raw,
      directory,
      provenance=kwargs.pop("provenance", {"test": {"source": "synthetic"}}),
      **kwargs,
    )
    return raw, directory, capture

  def advance(self, raw, step):
    """Assign a synthetic completed state directly; never call a step method."""
    advance_fake(raw, step)

  def finish_inputs(self, rows, *, status="complete"):
    suffix = len(list(self.root.iterdir()))
    trace = self.root / f"trace {suffix}.jsonl"
    manifest = self.root / f"manifest {suffix}.json"
    trace.write_text("".join(json.dumps(row) + "\n" for row in rows))
    manifest.write_text(json.dumps({"status": status, "test": "synthetic"}) + "\n")
    return trace, manifest

  def completed_rows(self, count):
    return [
      {"control_step": step, "physical_steps_attempted": step * 5}
      for step in range(1, count + 1)
    ]

  def finish(self, capture, directory, rows, *, status="complete", seal=True):
    trace, manifest = self.finish_inputs(rows, status=status)
    if seal:
      capture.seal()
    binding = capture.finish(trace, manifest)
    metadata = json.loads((directory / "replay.json").read_text())
    self.assertEqual(binding["metadata_sha256"], digest(directory / "replay.json"))
    self.assertEqual(metadata["trace_sha256"], digest(trace))
    self.assertEqual(metadata["manifest_sha256"], digest(manifest))
    self.assertEqual(
      set(metadata["files"]), {"states.npz", "model_fields.npz", "model.mjb"}
    )
    for filename, expected in metadata["files"].items():
      self.assertEqual(digest(directory / filename), expected)
    self.assertEqual(binding["frame_count"], metadata["frame_count"])
    self.assertEqual(binding["capture_complete"], metadata["capture_complete"])
    return binding, metadata

  def assert_source_unchanged(self, raw, previous):
    current = snapshot(raw)
    self.assertEqual(current["fields"], previous["fields"])
    for group in ("data", "expanded"):
      self.assertEqual(set(current[group]), set(previous[group]))
      for key in current[group]:
        np.testing.assert_array_equal(current[group][key], previous[group][key])
    for key, value in previous["model"].items():
      if isinstance(value, np.ndarray):
        np.testing.assert_array_equal(current["model"][key], value)
      else:
        self.assertEqual(current["model"][key], value)

  def test_constructor_and_capture_do_not_touch_live_model_or_call_simulation(self):
    raw = fake_raw(worlds=2)
    previous = snapshot(raw)
    _, directory, capture = self.new_capture(raw)
    capture.capture(0, 0)
    binding, _ = self.finish(capture, directory, [])
    self.assertTrue(binding["capture_complete"])
    self.assert_source_unchanged(raw, previous)
    self.assertEqual(raw._sim_step_counter, 0)
    self.assertTrue(self.serialized_models)
    self.assertIsNot(self.serialized_models[0], raw.sim.mj_model)
    np.testing.assert_array_equal(
      self.serialized_models[0].geom_friction, raw.sim.mj_model.geom_friction
    )
    self.assertFalse(
      np.shares_memory(
        self.serialized_models[0].geom_friction, raw.sim.mj_model.geom_friction
      )
    )

  def test_malformed_initial_shapes_are_rejected(self):
    for name, replacement in (
      ("qpos", np.zeros(33, np.float32)),
      ("qpos", np.zeros((1, 32), np.float32)),
      ("qvel", np.zeros((1, 33), np.float32)),
      ("act", np.zeros((1, 1), np.float32)),
      ("time", np.zeros((1, 1), np.float32)),
    ):
      with self.subTest(field=name, shape=replacement.shape):
        raw = fake_raw()
        getattr(raw.sim.data, name).value = replacement
        with self.assertRaises((ValueError, RuntimeError)):
          self.new_capture(raw)

  def test_nonzero_mocap_shapes_are_required(self):
    for name, replacement in (
      ("mocap_pos", np.zeros((1, 1, 2), np.float32)),
      ("mocap_pos", np.zeros((1, 0, 3), np.float32)),
      ("mocap_quat", np.zeros((1, 1, 3), np.float32)),
      ("mocap_quat", np.zeros((1, 0, 4), np.float32)),
    ):
      with self.subTest(field=name, shape=replacement.shape):
        raw = fake_raw(nmocap=1)
        getattr(raw.sim.data, name).value = replacement
        with self.assertRaises(ValueError):
          self.new_capture(raw)

  def test_zero_mocap_does_not_read_unwrappable_fields(self):
    class NoMocapRead(SimpleNamespace):
      def __getattribute__(self, name):
        if name in ("mocap_pos", "mocap_quat"):
          raise AssertionError("empty Warp composite field must not be accessed")
        return super().__getattribute__(name)

    raw = fake_raw()
    raw.sim.data = NoMocapRead(**vars(raw.sim.data))
    _, directory, capture = self.new_capture(raw)
    capture.capture(0, 0)
    binding, _ = self.finish(capture, directory, [])
    self.assertTrue(binding["capture_complete"])
    with np.load(directory / "states.npz", allow_pickle=False) as states:
      self.assertEqual(states["mocap_pos"].shape, (1, 0, 3))
      self.assertEqual(states["mocap_quat"].shape, (1, 0, 4))
      self.assertEqual(states["mocap_pos"].dtype, states["qpos"].dtype)
      self.assertEqual(states["mocap_quat"].dtype, states["qpos"].dtype)

  def test_nonfinite_initial_state_is_rejected(self):
    for name in ("qpos", "qvel", "act", "mocap_pos", "mocap_quat", "time"):
      for invalid in (np.nan, np.inf, -np.inf):
        with self.subTest(field=name, invalid=invalid):
          raw = fake_raw(na=2, nmocap=1)
          getattr(raw.sim.data, name).value.flat[0] = invalid
          with self.assertRaises((ValueError, RuntimeError)):
            self.new_capture(raw)

  def test_unsupported_or_malformed_expanded_model_fields_are_rejected(self):
    for kind in ("missing", "wrong shape", "nonfinite", "object dtype"):
      with self.subTest(kind=kind):
        raw = fake_raw()
        if kind == "missing":
          raw.sim.expanded_fields = {"field_without_native_model_representation"}
        elif kind == "wrong shape":
          raw.sim.model.geom_friction.value = np.zeros((1, 7), np.float32)
        elif kind == "nonfinite":
          raw.sim.model.geom_friction.value[0, 0, 0] = np.nan
        else:
          raw.sim.model.geom_friction.value = np.full((1, 2, 3), "invalid", object)
        with self.assertRaises((ValueError, RuntimeError)):
          self.new_capture(raw)

  def test_invalid_joint_mappings_are_rejected(self):
    for kind in (
      "duplicate address",
      "uncovered position",
      "wrong board names",
      "compiled joint type",
      "compiled joint address",
    ):
      with self.subTest(kind=kind):
        raw = fake_raw()
        board = raw.scene["board"]
        if kind == "duplicate address":
          board.indexing.joint_q_adr.value[0] = 7
        elif kind == "uncovered position":
          raw.sim.mj_model.nq += 1
          raw.sim.data.qpos.value = np.zeros((1, raw.sim.mj_model.nq), np.float32)
        elif kind == "wrong board names":
          board.joint_names = (*BOARD_JOINTS[:-1], "unexpected_wheel")
        elif kind == "compiled joint type":
          raw.sim.mj_model.jnt_type[1] = JointType.mjJNT_FREE
        else:
          raw.sim.mj_model.jnt_qposadr[[1, 2]] = raw.sim.mj_model.jnt_qposadr[[2, 1]]
        with self.assertRaises((ValueError, RuntimeError)):
          self.new_capture(raw)

  def test_capture_rejects_bad_indices_counters_and_cap(self):
    for control_step, physics_steps, native in (
      (1, 5, 5),
      (-1, 0, 0),
      (True, 0, 0),
      (0, -1, 0),
      (0, 0, 1),
    ):
      with self.subTest(first=(control_step, physics_steps, native)):
        raw, _, capture = self.new_capture()
        raw._sim_step_counter = native
        with self.assertRaises((ValueError, RuntimeError)):
          capture.capture(control_step, physics_steps)
    for control_step, physics_steps, native in (
      (0, 0, 0),
      (2, 10, 10),
      (1, 4, 4),
      (1, 5, 6),
    ):
      with self.subTest(after_initial=(control_step, physics_steps, native)):
        raw, _, capture = self.new_capture()
        capture.capture(0, 0)
        raw._sim_step_counter = native
        with self.assertRaises((ValueError, RuntimeError)):
          capture.capture(control_step, physics_steps)
    raw, _, capture = self.new_capture(max_control_steps=1)
    capture.capture(0, 0)
    self.advance(raw, 1)
    capture.capture(1, 5)
    self.advance(raw, 2)
    with self.assertRaises((ValueError, RuntimeError)):
      capture.capture(2, 10)

  def test_owned_frames_world_zero_mapping_and_provenance(self):
    raw = fake_raw(na=2, nmocap=1, worlds=2)
    provenance: dict[str, Any] = {"source": {"name": "original", "values": [1, 2]}}
    _, directory, capture = self.new_capture(raw, provenance=provenance)
    initial = {
      name: value.value[0].copy() for name, value in vars(raw.sim.data).items()
    }
    capture.capture(0, 0)
    provenance["source"]["values"].append(99)
    raw.sim.data.qpos.value[0, 7] += 0.5
    raw.sim.data.qvel.value[0, 3] += 0.2
    raw.sim.data.act.value[0] += 0.3
    raw.sim.data.mocap_pos.value[0] += 0.4
    self.advance(raw, 1)
    capture.capture(1, 5)
    # Unselected-world changes cannot make a selected-world snapshot incomplete.
    raw.sim.data.qpos.value[1] = 999.0
    binding, metadata = self.finish(capture, directory, self.completed_rows(1))
    self.assertTrue(binding["capture_complete"])
    self.assertEqual(binding["frame_count"], 2)
    self.assertEqual(metadata["schema_version"], 1)
    self.assertEqual(metadata["selected_world"], 0)
    self.assertEqual(metadata["physics_dt_s"], 0.004)
    self.assertEqual(metadata["input_provenance"]["source"]["values"], [1, 2])
    self.assertEqual(
      metadata["mapping"]["robot"],
      {
        "joint_names": list(ROBOT_JOINTS),
        "joint_qpos_addresses": list(range(7, 19)),
        "joint_qvel_addresses": list(range(6, 18)),
        "free_joint": {"name": "robot/root", "qpos_address": 0, "qvel_address": 0},
      },
    )
    self.assertEqual(
      metadata["mapping"]["board"],
      {
        "joint_names": list(BOARD_JOINTS),
        "joint_qpos_addresses": list(range(26, 33)),
        "joint_qvel_addresses": list(range(24, 31)),
        "free_joint": {
          "name": "board/board_free",
          "qpos_address": 19,
          "qvel_address": 18,
        },
      },
    )
    with np.load(directory / "states.npz", allow_pickle=False) as states:
      self.assertEqual(
        set(states.files),
        {
          "qpos",
          "qvel",
          "act",
          "mocap_pos",
          "mocap_quat",
          "sim_time",
          "control_step",
          "physics_step",
          "control_time_s",
        },
      )
      for name in initial:
        key = "sim_time" if name == "time" else name
        np.testing.assert_array_equal(states[key][0], initial[name])
        self.assertEqual(
          metadata["state_specs"][key],
          {
            "shape": [2, *initial[name].shape],
            "dtype": initial[name].dtype.str,
          },
        )
      self.assertEqual(states["act"].shape, (2, 2))
      self.assertEqual(states["mocap_pos"].shape, (2, 1, 3))
      self.assertEqual(states["mocap_quat"].shape, (2, 1, 4))
      self.assertEqual(states["sim_time"].shape, (2,))
      np.testing.assert_array_equal(states["control_step"], [0, 1])
      np.testing.assert_array_equal(states["physics_step"], [0, 5])
      np.testing.assert_array_equal(states["control_time_s"], [0.0, 0.02])

  def test_model_fields_store_only_changes_and_owned_values(self):
    raw, directory, capture = self.new_capture()
    original = raw.sim.model.geom_friction.value[0].copy()
    changed = original + np.float32(0.5)
    for step, field in enumerate((original, original, changed, changed, original)):
      self.advance(raw, step)
      raw.sim.model.geom_friction.value[0] = field
      capture.capture(step, step * 5)
    binding, metadata = self.finish(capture, directory, self.completed_rows(4))
    self.assertTrue(binding["capture_complete"])
    self.assertEqual(metadata["expanded_fields"], ["geom_friction"])
    spec = metadata["model_field_specs"][0]
    self.assertEqual(spec["frames_key"], "f000_frames")
    self.assertEqual(spec["values_key"], "f000_values")
    self.assertEqual(spec["shape"], [2, 3])
    self.assertEqual(spec["dtype"], original.dtype.str)
    self.assertEqual(spec["host_dtype"], raw.sim.mj_model.geom_friction.dtype.str)
    with np.load(directory / "model_fields.npz", allow_pickle=False) as fields:
      self.assertEqual(set(fields.files), {"f000_frames", "f000_values"})
      np.testing.assert_array_equal(fields["f000_frames"], [0, 2, 4])
      np.testing.assert_array_equal(
        fields["f000_values"], np.stack((original, changed, original))
      )

  def test_empty_arrays_and_cpu_flat_empty_mocap_are_preserved(self):
    for flat in (False, True):
      with self.subTest(cpu_flat_empty=flat):
        raw = fake_raw()
        raw.sim.expanded_fields.clear()
        if flat:
          raw.sim.data.mocap_pos.value = np.empty((1, 0), np.float32)
          raw.sim.data.mocap_quat.value = np.empty((1, 0), np.float32)
        _, directory, capture = self.new_capture(raw)
        capture.capture(0, 0)
        binding, metadata = self.finish(capture, directory, [])
        self.assertTrue(binding["capture_complete"])
        self.assertEqual(metadata["model_field_specs"], [])
        with np.load(directory / "states.npz", allow_pickle=False) as states:
          self.assertEqual(states["act"].shape, (1, 0))
          self.assertEqual(states["mocap_pos"].shape, (1, 0, 3))
          self.assertEqual(states["mocap_quat"].shape, (1, 0, 4))
        with np.load(directory / "model_fields.npz", allow_pickle=False) as fields:
          self.assertEqual(fields.files, [])

  def test_finish_uses_sealed_copies_after_raw_access_is_forbidden(self):
    raw, directory, capture = self.new_capture()
    capture.capture(0, 0)
    self.advance(raw, 1)
    capture.capture(1, 5)
    capture.seal()
    raw._block_reads = True
    binding, metadata = self.finish(
      capture,
      directory,
      self.completed_rows(1),
      seal=False,
      status="controlled failure after completed step",
    )
    self.assertTrue(binding["capture_complete"])
    self.assertTrue(metadata["sealed"])
    self.assertFalse(metadata["captured_prefix"])
    self.assertEqual(metadata["capture_errors"], [])

  def test_incomplete_trace_or_missing_completed_rows_mark_prefix_unplayable(self):
    for rows in (
      [],
      [{"control_step": 1}, {"control_step": 1}],
      [{"control_step": 2}],
      [{"control_step": 1, "physical_steps_attempted": 4}],
      [{"control_step": 1}, {"control_step": 2, "incomplete_step": True}],
    ):
      with self.subTest(rows=rows):
        raw, directory, capture = self.new_capture()
        capture.capture(0, 0)
        self.advance(raw, 1)
        capture.capture(1, 5)
        binding, metadata = self.finish(capture, directory, rows)
        self.assertFalse(binding["capture_complete"])
        self.assertTrue(metadata["captured_prefix"])
        self.assertTrue(metadata["capture_errors"])
        self.assertEqual(binding["frame_count"], 2)
        with np.load(directory / "states.npz", allow_pickle=False) as states:
          np.testing.assert_array_equal(states["control_step"], [0, 1])

  def test_unsealed_or_partial_native_state_cannot_become_complete(self):
    for kind in (
      "unsealed",
      "counter advanced",
      "position changed",
      "time changed",
      "field changed",
      "gain changed",
      "field set expanded",
    ):
      with self.subTest(kind=kind):
        raw = fake_raw()
        if kind == "gain changed":
          raw.sim.expanded_fields.add("actuator_gainprm")
        _, directory, capture = self.new_capture(raw)
        capture.capture(0, 0)
        self.advance(raw, 1)
        capture.capture(1, 5)
        if kind == "counter advanced":
          raw._sim_step_counter += 1
        elif kind == "position changed":
          raw.sim.data.qpos.value[0, 0] += 0.001
        elif kind == "time changed":
          raw.sim.data.time.value[0] += 0.004
        elif kind == "field changed":
          raw.sim.model.geom_friction.value[0, 0, 0] += 0.01
        elif kind == "gain changed":
          raw.sim.model.actuator_gainprm.value[0, 0, 0] += 0.5
        elif kind == "field set expanded":
          raw.sim.expanded_fields.add("actuator_gainprm")
        binding, metadata = self.finish(
          capture, directory, self.completed_rows(1), seal=kind != "unsealed"
        )
        self.assertFalse(binding["capture_complete"])
        self.assertTrue(metadata["capture_errors"])
        self.assertEqual(binding["frame_count"], 2)

  def test_failed_capture_keeps_only_accepted_prefix_and_latches_failure(self):
    raw, directory, capture = self.new_capture()
    initial = raw.sim.data.qpos.value[0].copy()
    capture.capture(0, 0)
    self.advance(raw, 1)
    raw.sim.data.qpos.value[0, 5] = np.nan
    with self.assertRaises(capture_module.ReplayCaptureError):
      capture.capture(1, 5)
    raw.sim.data.qpos.value[0, 5] = 0.0
    with self.assertRaises(capture_module.ReplayCaptureError):
      capture.capture(1, 5)
    binding, metadata = self.finish(
      capture, directory, [{"control_step": 1, "incomplete_step": True}]
    )
    self.assertFalse(binding["capture_complete"])
    self.assertTrue(metadata["captured_prefix"])
    self.assertEqual(binding["frame_count"], 1)
    with np.load(directory / "states.npz", allow_pickle=False) as states:
      self.assertEqual(states["qpos"].shape, (1, 33))
      np.testing.assert_array_equal(states["qpos"][0], initial)

  def test_real_tiny_compiled_model_serialization_without_environment(self):
    self.module_patch.stop()
    import mujoco

    raw = tiny_compiled_raw(mujoco)
    model = raw.sim.mj_model
    previous = snapshot(raw)
    _, directory, capture = self.new_capture(raw)
    capture.capture(0, 0)
    binding, metadata = self.finish(capture, directory, [])
    self.assertTrue(binding["capture_complete"])
    restored = mujoco.MjModel.from_binary_path(str(directory / "model.mjb"))
    self.assertEqual((restored.nq, restored.nv, restored.njnt), (33, 31, 21))
    self.assertEqual(metadata["mujoco_version"], mujoco.__version__)
    self.assertEqual(
      metadata["mapping"]["robot"]["free_joint"]["name"], "robot/world_to_body"
    )
    self.assertEqual(
      metadata["mapping"]["board"]["free_joint"]["name"], "board/board_free"
    )
    np.testing.assert_array_equal(restored.jnt_qposadr, model.jnt_qposadr)
    np.testing.assert_array_equal(restored.jnt_dofadr, model.jnt_dofadr)
    self.assert_source_unchanged(raw, previous)

  def test_real_producer_to_reader_and_compiled_model_verification(self):
    self.module_patch.stop()
    import mujoco

    reader_path = MODULE_PATH.with_name("replay_video.py")
    spec = importlib.util.spec_from_file_location(
      "board_replay_reader_integration", reader_path
    )
    assert spec is not None and spec.loader is not None
    reader = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = reader
    spec.loader.exec_module(reader)
    raw = tiny_compiled_raw(mujoco)
    run = self.root / "actual producer reader"
    run.mkdir()
    provenance = {
      "protocol": "synthetic-host-test",
      "task": "synthetic-host-test",
      "seed": 0,
      "nominal": True,
      "mount": {"sha256": "a" * 64},
      "rider": {"sha256": "b" * 64, "label": "v6"},
      "mount_training_state": {},
      "mount_skill": {},
      "runtime": {},
    }
    capture = capture_module.ReplayCapture(raw, run / "replay", provenance=provenance)
    capture.capture(0, 0)
    rows = []
    for step in (1, 2):
      advance_fake(raw, step)
      capture.capture(step, 5 * step)
      rows.append(
        {
          "control_step": step,
          "physical_steps_attempted": 5 * step,
          "phase": "home_settle",
          "q": raw.sim.data.qpos.value[0, 7:19].tolist(),
          "dq": raw.sim.data.qvel.value[0, 6:18].tolist(),
        }
      )
    capture.seal()
    raw._block_reads = True
    trace, manifest = run / "trace.jsonl", run / "manifest.json"
    trace.write_text("".join(json.dumps(row) + "\n" for row in rows))
    manifest.write_text(json.dumps(provenance) + "\n")
    binding = capture.finish(trace, manifest)
    self.assertTrue(binding["capture_complete"])
    (run / "report.json").write_text(
      json.dumps(
        {
          "manifest_sha256": digest(manifest),
          "replay": binding,
        }
      )
      + "\n"
    )
    bundle = reader.load_replay(run)
    model = mujoco.MjModel.from_binary_path(str(run / "replay/model.mjb"))
    with (
      mock.patch.object(mujoco, "mj_step", side_effect=forbidden),
      mock.patch.object(mujoco, "mj_forward", side_effect=forbidden),
    ):
      reader._verify_model(mujoco, model, bundle)
    self.assertEqual(bundle.metadata["frame_count"], 3)
    self.assertEqual(
      bundle.metadata["mapping"]["robot"]["free_joint"]["name"], "robot/world_to_body"
    )
    self.assertEqual(bundle.states["qpos"].shape, (3, 33))
    self.assertEqual(bundle.states["qvel"].shape, (3, 31))
    self.assertFalse(bundle.states["qpos"].flags.writeable)
    self.assertEqual(len(bundle.trace), 2)


if __name__ == "__main__":
  unittest.main(verbosity=2)
