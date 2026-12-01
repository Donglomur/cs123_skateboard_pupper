"""Offline replay checks, fake rendering, and tiny MJB serialization only.

No environment, MjData, physics, policy, or native pixel rendering is executed.
"""

from __future__ import annotations

import builtins
import importlib
import importlib.util
import io
import json
import runpy
import sys
import tempfile
import types
import unittest
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

TOOLS = Path(__file__).resolve().parents[1] / "skateboard/tools"
sys.path.insert(0, str(TOOLS))
replay = importlib.import_module("board_handoff.replay_video")


def accumulated_clock(count):
  result = np.zeros(count, np.float32)
  clock = np.float32(0)
  for frame in range(1, count):
    for _ in range(5):
      clock = np.float32(clock + np.float32(0.004))
    result[frame] = clock
  return result


class BundleFixture:
  def __init__(self, root):
    self.root = root
    self.run = root / "captured trial"
    self.capture = self.run / "replay"
    self.capture.mkdir(parents=True)
    self.output = root / "new video.mp4"
    self.manifest: dict[str, Any] = {
      "protocol": "board_aware_cpp_nominal_neutral_handoff_v1",
      "task": "Mjlab-SkateSplit-MountBoard-Pupper-v3",
      "seed": 10,
      "nominal": True,
      "mount": {"path": "/old/location/mount.json", "sha256": "a" * 64},
      "rider": {"path": "/old/location/rider.json", "sha256": "b" * 64, "label": "v6"},
    }
    self.mapping: dict[str, Any] = {
      "robot": {
        "joint_names": [
          f"leg_{p}_{s}_{j}"
          for p in ("front", "back")
          for s in ("r", "l")
          for j in (1, 2, 3)
        ],
        "joint_qpos_addresses": list(range(7, 19)),
        "joint_qvel_addresses": list(range(6, 18)),
        "free_joint": {"name": "robot/root", "qpos_address": 0, "qvel_address": 0},
      },
      "board": {
        "joint_names": sorted(replay.BOARD_JOINTS),
        "joint_qpos_addresses": list(range(26, 33)),
        "joint_qvel_addresses": list(range(24, 31)),
        "free_joint": {
          "name": "board/board_free",
          "qpos_address": 19,
          "qvel_address": 18,
        },
      },
    }
    self.states: dict[str, Any] = {
      "qpos": np.zeros((4, 33), np.float32),
      "qvel": np.zeros((4, 31), np.float32),
      "act": np.zeros((4, 0), np.float32),
      "mocap_pos": np.zeros((4, 0, 3), np.float32),
      "mocap_quat": np.zeros((4, 0, 4), np.float32),
      "sim_time": accumulated_clock(4),
      "control_step": np.arange(4, dtype=np.int64),
      "physics_step": np.arange(4, dtype=np.int64) * 5,
      "control_time_s": np.arange(4, dtype=np.float64) * 0.02,
    }
    self.states["qpos"][:, [3, 22]] = 1
    self.states["qpos"][:, 7:19] = np.arange(4, dtype=np.float32)[:, None] * 0.001
    self.states["qpos"][:, 26:33] = np.arange(4, dtype=np.float32)[:, None] * 0.003
    self.states["qvel"][:, 6:18] = 0.1
    self.trace = []
    for frame, phase in enumerate(
      ("home_settle", "measured_hold", "inference"), start=1
    ):
      self.trace.append(
        {
          "control_step": frame,
          "physical_steps_attempted": frame * 5,
          "phase": phase,
          "q": self.states["qpos"][frame, 7:19].tolist(),
          "dq": self.states["qvel"][frame, 6:18].tolist(),
          "controller": {
            "policy": "RIDER" if frame == 3 else "HOLD",
            "snapshot": {"stage": "RIDING" if frame == 3 else "MOUNTING"},
          },
        }
      )
    self.fields: dict[str, Any] = {
      "f000_frames": np.array([0, 2], np.int64),
      "f000_values": np.stack(
        [np.ones((12, 10), np.float32), np.full((12, 10), 2, np.float32)]
      ),
    }
    self.metadata: dict[str, Any] = {
      "schema_version": 1,
      "format": replay.FORMAT,
      "capture_complete": True,
      "frame_count": 4,
      "control_dt_s": 0.02,
      "physics_dt_s": 0.004,
      "physics_steps_per_control_step": 5,
      "mujoco_version": "fixture-only",
      "byteorder": sys.byteorder,
      "dimensions": {"nq": 33, "nv": 31, "na": 0, "nmocap": 0, "nu": 12},
      "mapping": self.mapping,
      "state_specs": {
        name: {"shape": list(value.shape), "dtype": value.dtype.str}
        for name, value in self.states.items()
      },
      "expanded_fields": ["actuator_biasprm"],
      "model_field_specs": [
        {
          "name": "actuator_biasprm",
          "frames_key": "f000_frames",
          "values_key": "f000_values",
          "shape": [12, 10],
          "dtype": "<f4",
          "host_dtype": "<f8",
        }
      ],
      "input_provenance": {
        **self.manifest,
        "mount_training_state": {
          "status": "untrained_constant_split_baseline",
          "actor_updates_completed": 0,
        },
        "mount_skill": {"hardware_qualified": False},
        "runtime": {},
      },
    }
    self.report: dict[str, Any] = {"passed": False, "status": "completed"}
    (self.capture / "model.mjb").write_bytes(
      b"inert compiled-model fixture; never loaded"
    )
    self.write_arrays()
    self.seal()

  def write_arrays(self):
    np.savez_compressed(self.capture / "states.npz", **self.states)
    np.savez_compressed(self.capture / "model_fields.npz", **self.fields)

  def seal(self):
    (self.run / "manifest.json").write_text(json.dumps(self.manifest))
    (self.run / "trace.jsonl").write_text(
      "".join(json.dumps(row) + "\n" for row in self.trace)
    )
    self.metadata["manifest_sha256"] = replay.digest(
      (self.run / "manifest.json").read_bytes()
    )
    self.metadata["trace_sha256"] = replay.digest(
      (self.run / "trace.jsonl").read_bytes()
    )
    self.metadata["files"] = {
      name: replay.digest((self.capture / name).read_bytes()) for name in replay.FILES
    }
    (self.capture / "replay.json").write_text(json.dumps(self.metadata))
    self.report["manifest_sha256"] = self.metadata["manifest_sha256"]
    self.report["replay"] = {
      "enabled": True,
      "capture_complete": self.metadata["capture_complete"],
      "directory": "replay",
      "metadata_file": "replay/replay.json",
      "metadata_sha256": replay.digest((self.capture / "replay.json").read_bytes()),
      "frame_count": self.metadata["frame_count"],
    }
    (self.run / "report.json").write_text(json.dumps(self.report))


def snapshot(root):
  return {
    str(path.relative_to(root)): path.read_bytes()
    for path in root.rglob("*")
    if path.is_file()
  }


class ReplayTests(unittest.TestCase):
  def setUp(self):
    self.temporary = tempfile.TemporaryDirectory(prefix="replay paths with spaces ")
    self.addCleanup(self.temporary.cleanup)
    self.fixture = BundleFixture(Path(self.temporary.name))

  def load(self):
    return replay.load_replay(self.fixture.run)

  def assert_refused(self, text):
    with self.assertRaisesRegex(ValueError, text):
      self.load()

  def test_check_entrypoint_is_read_only_and_has_no_native_imports(self):
    original_import = builtins.__import__

    def guarded(name, *args, **kwargs):
      if name.split(".")[0] in {"mujoco", "mjlab", "torch", "warp", "imageio", "PIL"}:
        raise AssertionError(f"forbidden import during check: {name}")
      return original_import(name, *args, **kwargs)

    before = snapshot(self.fixture.root)
    output = io.StringIO()
    argv = [
      str(TOOLS / "replay_button_mount.py"),
      "--run",
      str(self.fixture.run),
      "--output",
      str(self.fixture.output),
      "--check",
    ]
    with (
      patch.object(sys, "argv", argv),
      patch.object(sys, "dont_write_bytecode", True),
      patch.object(builtins, "__import__", guarded),
      redirect_stdout(output),
      self.assertRaises(SystemExit) as result,
    ):
      runpy.run_path(argv[0], run_name="__main__")
    self.assertEqual(result.exception.code, 0)
    self.assertTrue(json.loads(output.getvalue())["validated"])
    self.assertEqual(snapshot(self.fixture.root), before)

  def test_missing_capture_refuses_old_partial_trace(self):
    self.fixture.report.pop("replay")
    (self.fixture.run / "report.json").write_text(json.dumps(self.fixture.report))
    self.assert_refused("no complete replay capture")

  def test_incomplete_binding_refused(self):
    self.fixture.metadata["capture_complete"] = False
    self.fixture.seal()
    self.assert_refused("no complete replay capture")

  def test_any_incomplete_trace_row_is_refused(self):
    self.fixture.trace[-1]["incomplete_step"] = True
    self.fixture.seal()
    self.assert_refused("incomplete trace rows")

  def test_all_input_hashes_are_enforced(self):
    for relative in (
      "replay/model.mjb",
      "replay/states.npz",
      "replay/model_fields.npz",
      "replay/replay.json",
      "trace.jsonl",
      "manifest.json",
    ):
      with self.subTest(relative=relative):
        path = self.fixture.run / relative
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        self.assert_refused("hash mismatch")
        path.write_bytes(original)

  def test_missing_board_joint_cannot_be_filled_from_defaults(self):
    self.fixture.mapping["board"]["joint_names"][-1] = "invented_joint"
    self.fixture.seal()
    self.assert_refused("all seven board")

  def test_joint_mapping_cannot_alias_or_omit_coordinates(self):
    self.fixture.mapping["board"]["joint_qpos_addresses"][-1] = 26
    self.fixture.seal()
    self.assert_refused("without gaps or aliases")

  def test_missing_qvel_and_nonfinite_state_are_refused(self):
    for modification, message in (
      ("missing", "missing or unexpected"),
      ("nan", "finite"),
    ):
      with self.subTest(modification=modification):
        saved = self.fixture.states["qvel"].copy()
        if modification == "missing":
          del self.fixture.states["qvel"]
        else:
          self.fixture.states["qvel"][2, 24] = np.nan
        self.fixture.write_arrays()
        self.fixture.seal()
        self.assert_refused(message)
        self.fixture.states["qvel"] = saved

  def test_wrong_state_dtype_or_shape_is_refused(self):
    self.fixture.states["qpos"] = self.fixture.states["qpos"].astype(np.float64)
    self.fixture.write_arrays()
    self.fixture.seal()
    self.assert_refused("shape/dtype")

  def test_trace_counters_and_measured_joint_states_are_bound(self):
    for key, replacement, message in (
      ("control_step", 9, "control-step"),
      ("physical_steps_attempted", 6, "physics-step"),
      ("q", [0.0] * 12, "trace q differs"),
    ):
      with self.subTest(key=key):
        saved = self.fixture.trace[0][key]
        self.fixture.trace[0][key] = replacement
        self.fixture.seal()
        self.assert_refused(message)
        self.fixture.trace[0][key] = saved

  def test_missing_terminal_frame_is_refused(self):
    self.fixture.trace.pop()
    self.fixture.seal()
    self.assert_refused("trace/frame count")

  def test_control_and_physics_times_are_not_resampled(self):
    for key in ("control_step", "physics_step", "control_time_s", "sim_time"):
      with self.subTest(key=key):
        saved = self.fixture.states[key].copy()
        self.fixture.states[key][2] += 1
        self.fixture.write_arrays()
        self.fixture.seal()
        self.assert_refused("steps|timestamps|sim_time")
        self.fixture.states[key] = saved

  def test_float32_substep_clock_accumulation_for_full_bound(self):
    for count in (901, 1401):
      with self.subTest(physics_steps=(count - 1) * 5):
        states = {
          name: np.repeat(array[:1], count, axis=0)
          for name, array in self.fixture.states.items()
        }
        steps = np.arange(count, dtype=np.int64)
        states["control_step"] = steps
        states["physics_step"] = steps * 5
        states["control_time_s"] = steps * 0.02
        states["sim_time"] = accumulated_clock(count)
        metadata = {
          **self.fixture.metadata,
          "frame_count": count,
          "state_specs": {
            name: {"shape": list(value.shape), "dtype": value.dtype.str}
            for name, value in states.items()
          },
        }
        replay._states(metadata, states)
        self.assertGreater(
          abs(float(states["sim_time"][-1]) - (count - 1) * 0.02), 0.0005
        )
        states["sim_time"][-1] = np.nextafter(
          states["sim_time"][-1], np.float32(np.inf)
        )
        with self.assertRaisesRegex(ValueError, "sim_time"):
          replay._states(metadata, states)

  def test_real_tiny_mjb_producer_reader_and_model_contract_without_physics(self):
    import mujoco

    fixture_path = Path(__file__).with_name("test_board_replay_capture.py")
    spec = importlib.util.spec_from_file_location(
      "capture_fixture_for_replay", fixture_path
    )
    assert spec is not None and spec.loader is not None
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    run = self.fixture.root / "producer reader integration"
    run.mkdir()
    manifest_path, trace_path = run / "manifest.json", run / "trace.jsonl"
    manifest_path.write_text(json.dumps(self.fixture.manifest))
    with (
      patch.object(mujoco, "MjData", side_effect=AssertionError("no native data")),
      patch.object(mujoco, "mj_step", side_effect=AssertionError("no physics")),
      patch.object(mujoco, "mj_forward", side_effect=AssertionError("no forward")),
      patch.object(mujoco, "Renderer", side_effect=AssertionError("no graphics")),
    ):
      raw = helper.tiny_compiled_raw(mujoco)
      capture = helper.capture_module.ReplayCapture(
        raw, run / "replay", provenance=self.fixture.metadata["input_provenance"]
      )
      capture.capture(0, 0)
      rows = []
      for frame in (1, 2):
        raw._sim_step_counter = frame * 5
        raw.sim.data.time.value[0] = accumulated_clock(3)[frame]
        raw.sim.data.qpos.value[0, 7] = np.float32(frame * 0.01)
        capture.capture(frame, frame * 5)
        rows.append(
          {
            "control_step": frame,
            "physical_steps_attempted": frame * 5,
            "phase": "home_settle",
            "q": raw.sim.data.qpos.value[0, 7:19].tolist(),
            "dq": raw.sim.data.qvel.value[0, 6:18].tolist(),
          }
        )
      trace_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
      capture.seal()
      binding = capture.finish(trace_path, manifest_path)
      (run / "report.json").write_text(
        json.dumps(
          {
            "replay": binding,
            "manifest_sha256": replay.digest(manifest_path.read_bytes()),
            "passed": False,
            "status": "completed",
          }
        )
      )
      loaded = replay.load_replay(run)
      model = mujoco.MjModel.from_binary_path(str(run / "replay/model.mjb"))
      replay._verify_model(mujoco, model, loaded)
      self.assertEqual(loaded.metadata["frame_count"], 3)
      self.assertEqual(
        loaded.metadata["mapping"]["robot"]["free_joint"]["name"],
        raw.sim.mj_model.joint(0).name,
      )

  def test_model_field_changes_require_frame_zero_and_strict_order(self):
    for changes in ([1, 2], [0, 0], [0, 4]):
      with self.subTest(changes=changes):
        self.fixture.fields["f000_frames"] = np.asarray(changes, np.int64)
        self.fixture.write_arrays()
        self.fixture.seal()
        self.assert_refused("invalid change frames")

  def test_model_field_specs_cannot_hide_unlisted_changes(self):
    self.fixture.metadata["expanded_fields"] = []
    self.fixture.seal()
    self.assert_refused("expanded_fields")

  def test_duplicate_json_keys_and_nonfinite_constants_are_refused(self):
    for payload in (
      b'{"passed":false,"passed":true}',
      b'{"passed":NaN}',
      b'{"value":1e999}',
    ):
      with self.subTest(payload=payload):
        (self.fixture.run / "report.json").write_bytes(payload)
        self.assert_refused("duplicate|nonfinite")

  def test_object_npz_and_duplicate_archive_members_are_refused(self):
    with self.assertRaisesRegex(ValueError, "Object arrays"):
      content = io.BytesIO()
      np.savez(content, data=np.array([object()], dtype=object))
      replay._npz(content.getvalue(), "object fixture")
    content = io.BytesIO()
    with zipfile.ZipFile(content, "w") as archive:
      archive.writestr("same.npy", b"first")
      with self.assertWarns(UserWarning):
        archive.writestr("same.npy", b"second")
    with self.assertRaisesRegex(ValueError, "duplicate archive"):
      replay._npz(content.getvalue(), "duplicate fixture")

  def test_provenance_cannot_relabel_a_different_policy(self):
    self.fixture.metadata["input_provenance"]["rider"] = {
      "label": "v13",
      "sha256": "c" * 64,
    }
    self.fixture.seal()
    self.assert_refused("provenance differs")

  def test_failure_and_untrained_metadata_remain_visible(self):
    lines = "\n".join(replay._caption_lines(self.load(), 3))
    self.assertIn("untrained_constant_split_baseline", lines)
    self.assertIn("actor updates=0", lines)
    self.assertIn("RIDER", lines)
    self.assertIn("RIDING", lines)
    self.assertIn("FAIL", lines)

  def test_output_alias_existing_output_and_existing_sidecar_are_refused(self):
    for path in (self.fixture.run / "new.mp4", self.fixture.output):
      if path == self.fixture.output:
        path.write_bytes(b"preserve")
      with self.assertRaises(ValueError):
        replay._destination(path, self.fixture.run)
    self.assertEqual(self.fixture.output.read_bytes(), b"preserve")
    self.fixture.output.unlink()
    self.fixture.output.with_suffix(".replay.json").write_text("preserve")
    with self.assertRaises(ValueError):
      replay._destination(self.fixture.output, self.fixture.run)

  def test_output_symlink_is_refused_without_changing_target(self):
    target = self.fixture.root / "keep.mp4"
    target.write_bytes(b"preserve")
    self.fixture.output.symlink_to(target)
    with self.assertRaisesRegex(ValueError, "symlink"):
      replay._destination(self.fixture.output, self.fixture.run)
    self.assertEqual(target.read_bytes(), b"preserve")

  def test_live_caption_distinguishes_interactive_result_from_qualification(self):
    self.fixture.manifest["buttons"] = {"mode": "live"}
    self.fixture.report["interactive_criteria_met"] = True
    self.fixture.seal()
    lines = "\n".join(replay._caption_lines(self.load(), 3))
    self.assertIn("INTERACTIVE criteria met", lines)
    self.assertIn("no deterministic qualification", lines)
    self.assertIn("recorded live controls", lines)
    self.assertNotIn("Original trial: PASS", lines)

  def fake_model(self, bundle):
    model = types.SimpleNamespace(**bundle.metadata["dimensions"])
    model.actuator_biasprm = np.zeros((12, 10), np.float64)
    names, pos, vel, kinds = [], [], [], []
    for entity, entry in bundle.metadata["mapping"].items():
      for name, qp, qv in zip(
        entry["joint_names"],
        entry["joint_qpos_addresses"],
        entry["joint_qvel_addresses"],
        strict=True,
      ):
        names.append(f"{entity}/{name}")
        pos.append(qp)
        vel.append(qv)
        kinds.append(3)
      free = entry["free_joint"]
      names.append(free["name"])
      pos.append(free["qpos_address"])
      vel.append(free["qvel_address"])
      kinds.append(0)
    model.jnt_qposadr, model.jnt_dofadr, model.jnt_type = map(
      np.asarray, (pos, vel, kinds)
    )
    native = types.SimpleNamespace(
      mjtObj=types.SimpleNamespace(mjOBJ_JOINT=3),
      mj_name2id=lambda model, kind, name: names.index(name) if name in names else -1,
    )
    return model, native

  def test_compiled_model_dimensions_mapping_and_field_shapes_are_checked(self):
    bundle = self.load()
    model, native = self.fake_model(bundle)
    replay._verify_model(native, model, bundle)
    model.nq = 32
    with self.assertRaisesRegex(ValueError, "compiled model nq"):
      replay._verify_model(native, model, bundle)
    model.nq = 33
    model.jnt_qposadr[0] = 32
    with self.assertRaisesRegex(ValueError, "joint addresses"):
      replay._verify_model(native, model, bundle)
    model.jnt_qposadr[0] = 7
    model.actuator_biasprm = np.zeros((10, 12), np.float64)
    with self.assertRaisesRegex(ValueError, "field shape"):
      replay._verify_model(native, model, bundle)

  def render_fake(self, *, fail=False, mutate_input=False):
    bundle = self.load()
    model, native = self.fake_model(bundle)
    recorded, pictures, closed = [], [], []
    data = types.SimpleNamespace(
      **{
        name: np.zeros_like(bundle.states[name][0], dtype=np.float64)
        for name in ("qpos", "qvel", "act", "mocap_pos", "mocap_quat")
      },
      time=0.0,
    )

    def forward(model, data):
      recorded.append(
        (data.qpos.copy(), data.qvel.copy(), data.time, model.actuator_biasprm.copy())
      )

    native.mj_forward = forward

    class Renderer:
      def update_scene(self, data, camera):
        if fail:
          raise ValueError("fake graphics failure")

      def render(self):
        return np.zeros((8, 8, 3), np.uint8)

      def close(self):
        closed.append("renderer")

    class Writer:
      def __init__(self, path):
        self.path = path

      def append_data(self, frame):
        pictures.append(frame.copy())

      def close(self):
        closed.append("writer")
        self.path.write_bytes(b"fake encoded bytes")
        if mutate_input:
          (bundle.run / "trace.jsonl").write_text("changed")

    with (
      patch.object(
        replay, "_native_backend", return_value=(native, model, data, None, Renderer())
      ),
      patch.object(replay, "_writer", Writer),
      patch.object(replay, "_annotate", side_effect=lambda image, lines: image),
    ):
      result = replay.render_replay(
        bundle,
        self.fixture.output,
        self.fixture.output.with_suffix(".replay.json"),
        960,
        540,
      )
    return bundle, result, recorded, pictures, closed

  def test_fake_renderer_applies_exact_recorded_state_and_gain_changes(self):
    before = snapshot(self.fixture.run)
    bundle, result, recorded, pictures, closed = self.render_fake()
    self.assertEqual(len(pictures), 4)
    self.assertEqual(closed, ["writer", "renderer"])
    for frame, (qpos, qvel, now, bias) in enumerate(recorded):
      np.testing.assert_array_equal(qpos, bundle.states["qpos"][frame])
      np.testing.assert_array_equal(qvel, bundle.states["qvel"][frame])
      self.assertEqual(now, bundle.states["sim_time"][frame])
      self.assertTrue(np.all(bias == (1 if frame < 2 else 2)))
    self.assertEqual(snapshot(self.fixture.run), before)
    self.assertFalse(result["original_trial_passed"])
    self.assertEqual(result["fps"], 50)
    self.assertEqual(
      result["source_hashes"]["report.json"],
      replay.digest((self.fixture.run / "report.json").read_bytes()),
    )

  def test_graphics_failure_publishes_no_partial_video_or_report(self):
    before = snapshot(self.fixture.root)
    with self.assertRaisesRegex(ValueError, "fake graphics failure"):
      self.render_fake(fail=True)
    self.assertEqual(snapshot(self.fixture.root), before)

  def test_input_mutation_during_render_prevents_publication(self):
    with self.assertRaisesRegex(ValueError, "input changed"):
      self.render_fake(mutate_input=True)
    self.assertFalse(self.fixture.output.exists())
    self.assertFalse(self.fixture.output.with_suffix(".replay.json").exists())

  def test_cli_rejection_does_not_open_renderer(self):
    with (
      patch.object(
        replay, "_native_backend", side_effect=AssertionError("must not render")
      ),
      redirect_stderr(io.StringIO()),
    ):
      code = replay.main(
        [
          "--run",
          str(self.fixture.run),
          "--output",
          str(self.fixture.output),
          "--width",
          "333",
        ]
      )
    self.assertEqual(code, 2)


if __name__ == "__main__":
  unittest.main()
