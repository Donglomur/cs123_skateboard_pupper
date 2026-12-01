"""Walking replay validation with inert captures only; no native model or render."""

from __future__ import annotations

import builtins
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
from test_board_replay_video import BundleFixture, accumulated_clock, replay, snapshot

WALKING_PROTOCOLS = (
  "board_aware_cpp_walking_neutral_handoff_v2",
  "board_aware_cpp_walking_fade20ms_handoff_v1",
  "board_aware_cpp_walking_board_relative_yaw_hold_v1",
)
PHASES = (
  "initializing",
  "fading",
  "walking",
  "home_alignment",
  "measured_hold",
  "inference",
)


class WalkingBundleFixture(BundleFixture):
  """Reproduce the two saved row schemas, without a simulator dependency."""

  def __init__(self, root, phases=PHASES, protocol=WALKING_PROTOCOLS[-1]):
    super().__init__(root)
    self.manifest.update(entry_mode="walking", protocol=protocol)
    # Actual schema-1 provenance binds the protocol, but does not copy entry_mode.
    self.metadata["input_provenance"]["protocol"] = protocol
    count = len(phases) + 1
    self.states = {
      name: np.repeat(value[:1], count, axis=0) for name, value in self.states.items()
    }
    steps = np.arange(count, dtype=np.int64)
    self.states.update(
      control_step=steps,
      physics_step=steps * 5,
      control_time_s=steps * 0.02,
      sim_time=accumulated_clock(count),
    )
    self.states["qpos"][:, 7:19] = steps[:, None] * np.float32(0.001)
    self.states["qpos"][:, 26:33] = steps[:, None] * np.float32(0.003)
    self.states["qvel"][:, 6:18] = steps[:, None] * np.float32(0.002)
    self.states["qvel"][:, 24:31] = steps[:, None] * np.float32(0.004)
    self.trace = []
    for frame, phase in enumerate(phases, start=1):
      row = {
        "control_step": frame,
        "phase": phase,
        "q": self.states["qpos"][frame, 7:19].tolist(),
        "dq": self.states["qvel"][frame, 6:18].tolist(),
      }
      if phase == "inference":
        row["physical_steps_attempted"] = frame * 5
      else:
        row.update(
          command_time_s=(frame - 1) * 0.02,
          measurement_time_s=frame * 0.02,
          measurement_sequence_before=frame + 1,
          measurement_sequence_after=frame + 2,
          qpos=self.states["qpos"][frame : frame + 1].tolist(),
          qvel=self.states["qvel"][frame : frame + 1].tolist(),
        )
      self.trace.append(row)
    self.metadata.update(
      frame_count=count,
      state_specs={
        name: {"shape": list(value.shape), "dtype": value.dtype.str}
        for name, value in self.states.items()
      },
    )
    # A complete failed capture may end during the first phase.
    self.fields["f000_frames"] = np.asarray([0], np.int64)
    self.fields["f000_values"] = self.fields["f000_values"][:1]
    self.write_arrays()
    self.seal()


class WalkingReplayTests(unittest.TestCase):
  def setUp(self):
    temporary = tempfile.TemporaryDirectory(prefix="walking replay fixture ")
    self.addCleanup(temporary.cleanup)
    self.root = Path(temporary.name)
    self.fixture_count = 0

  def fixture(self, phases=PHASES, protocol=WALKING_PROTOCOLS[-1]):
    self.fixture_count += 1
    return WalkingBundleFixture(self.root / str(self.fixture_count), phases, protocol)

  def refused(self, fixture):
    fixture.seal()
    with self.assertRaises(ValueError):
      replay.load_replay(fixture.run)

  def test_existing_full_walking_protocols_admit_both_row_schemas(self):
    for protocol in WALKING_PROTOCOLS:
      with self.subTest(protocol=protocol):
        fixture = self.fixture(protocol=protocol)
        loaded = replay.load_replay(fixture.run)
        self.assertEqual([row["phase"] for row in loaded.trace], list(PHASES))
        self.assertFalse(loaded.report["passed"])
        self.assertEqual(loaded.metadata["frame_count"], len(PHASES) + 1)

  def test_optional_settling_and_repeated_completed_phases_are_valid(self):
    phases = (
      "initializing",
      "initializing",
      "fading",
      "walking",
      "walking",
      "settling_for_mount",
      "settling_for_mount",
      "home_alignment",
      "measured_hold",
      "inference",
      "inference",
    )
    fixture = self.fixture(phases)
    self.assertEqual(len(replay.load_replay(fixture.run).trace), len(phases))

  def test_complete_failed_capture_can_end_in_each_prefix_phase(self):
    for count in range(1, len(PHASES)):
      with self.subTest(last_phase=PHASES[count - 1]):
        fixture = self.fixture(PHASES[:count])
        loaded = replay.load_replay(fixture.run)
        self.assertEqual(loaded.trace[-1]["phase"], PHASES[count - 1])
        self.assertFalse(loaded.report["passed"])

  def test_walking_check_is_read_only_and_does_not_import_native_dependencies(self):
    fixture = self.fixture()
    original_import = builtins.__import__

    def guarded(name, *args, **kwargs):
      if name.split(".")[0] in {"mujoco", "mjlab", "torch", "warp", "imageio", "PIL"}:
        raise AssertionError(f"forbidden import during check: {name}")
      return original_import(name, *args, **kwargs)

    before = snapshot(self.root)
    output = io.StringIO()
    with patch.object(builtins, "__import__", guarded), redirect_stdout(output):
      result = replay.main(
        ["--run", str(fixture.run), "--output", str(fixture.output), "--check"]
      )
    self.assertEqual(result, 0)
    receipt = json.loads(output.getvalue())
    self.assertTrue(receipt["validated"])
    self.assertFalse(receipt["rendered"])
    self.assertFalse(receipt["compiled_model_checked"])
    self.assertEqual(snapshot(self.root), before)

  def test_nominal_manifest_cannot_admit_walking_phases(self):
    fixture = self.fixture()
    fixture.manifest.pop("entry_mode")
    protocol = "board_aware_cpp_nominal_neutral_handoff_v1"
    fixture.manifest["protocol"] = protocol
    fixture.metadata["input_provenance"]["protocol"] = protocol
    self.refused(fixture)

  def test_walking_requires_explicit_mode_and_closed_protocol(self):
    for mode, protocol in (
      (None, WALKING_PROTOCOLS[-1]),
      ("nominal", WALKING_PROTOCOLS[-1]),
      ("walking-preparation", WALKING_PROTOCOLS[-1]),
      ("walking", "board_aware_cpp_nominal_neutral_handoff_v1"),
      ("walking", "board_aware_cpp_walking_invented_v1"),
    ):
      with self.subTest(mode=mode, protocol=protocol):
        fixture = self.fixture()
        if mode is None:
          fixture.manifest.pop("entry_mode")
        else:
          fixture.manifest["entry_mode"] = mode
        fixture.manifest["protocol"] = protocol
        fixture.metadata["input_provenance"]["protocol"] = protocol
        self.refused(fixture)

  def test_walking_protocol_is_still_bound_to_captured_provenance(self):
    fixture = self.fixture()
    fixture.manifest["protocol"] = WALKING_PROTOCOLS[0]
    self.refused(fixture)

  def test_unknown_and_uncompleted_phase_labels_are_refused(self):
    for phase in ("walking_prepare", "unknown", "home_settle", None):
      with self.subTest(phase=phase):
        fixture = self.fixture()
        fixture.trace[2]["phase"] = phase
        self.refused(fixture)

  def test_walking_phase_order_cannot_skip_restart_or_regress(self):
    for phases in (
      PHASES[1:],
      ("initializing", "walking"),
      ("initializing", "fading", "home_alignment"),
      ("initializing", "fading", "walking", "measured_hold"),
      ("initializing", "fading", "walking", "home_alignment", "inference"),
      (*PHASES[:3], "initializing"),
      (*PHASES, "walking"),
    ):
      with self.subTest(phases=phases):
        self.refused(self.fixture(phases))

  def test_prefix_command_and_measurement_clocks_match_completed_frame(self):
    for key in ("command_time_s", "measurement_time_s"):
      for action in ("change", "missing", "wrong_type"):
        with self.subTest(key=key, action=action):
          fixture = self.fixture()
          if action == "missing":
            fixture.trace[1].pop(key)
          elif action == "wrong_type":
            fixture.trace[1][key] = "0.02"
          else:
            fixture.trace[1][key] += 0.02
          self.refused(fixture)

  def test_prefix_measurement_sequences_require_one_contiguous_sample(self):
    for action in ("reused", "jump", "missing", "noninteger", "paired_jump"):
      with self.subTest(action=action):
        fixture = self.fixture()
        row = fixture.trace[2]
        if action == "reused":
          row["measurement_sequence_after"] = row["measurement_sequence_before"]
        elif action == "jump":
          row["measurement_sequence_after"] += 1
        elif action == "missing":
          row.pop("measurement_sequence_before")
        elif action == "noninteger":
          row["measurement_sequence_before"] = float(row["measurement_sequence_before"])
        else:
          row["measurement_sequence_before"] += 1
          row["measurement_sequence_after"] += 1
        self.refused(fixture)

  def test_prefix_full_state_binds_robot_root_and_board_coordinates(self):
    for key, coordinate in (("qpos", 0), ("qpos", 26), ("qvel", 0), ("qvel", 24)):
      with self.subTest(key=key, coordinate=coordinate):
        fixture = self.fixture()
        fixture.trace[2][key][0][coordinate] += 0.01
        self.refused(fixture)

  def test_prefix_full_state_cannot_be_missing_or_reshaped(self):
    for key in ("qpos", "qvel"):
      for action in ("missing", "unbatched"):
        with self.subTest(key=key, action=action):
          fixture = self.fixture()
          if action == "missing":
            fixture.trace[2].pop(key)
          else:
            fixture.trace[2][key] = fixture.trace[2][key][0]
          self.refused(fixture)

  def test_prefix_and_inference_keep_existing_joint_state_alignment(self):
    for row_index in (2, -1):
      for key in ("q", "dq"):
        with self.subTest(row=row_index, key=key):
          fixture = self.fixture()
          fixture.trace[row_index][key][0] += 0.01
          self.refused(fixture)

  def test_walking_inference_requires_its_actual_physics_step_counter(self):
    for action in ("missing", "wrong"):
      with self.subTest(action=action):
        fixture = self.fixture()
        if action == "missing":
          fixture.trace[-1].pop("physical_steps_attempted")
        else:
          fixture.trace[-1]["physical_steps_attempted"] -= 5
        self.refused(fixture)

  def test_completed_walking_rows_preserve_completeness_and_step_checks(self):
    for action in ("incomplete", "wrong_step", "missing_frame"):
      with self.subTest(action=action):
        fixture = self.fixture()
        if action == "incomplete":
          fixture.trace[1]["incomplete_step"] = True
        elif action == "wrong_step":
          fixture.trace[1]["control_step"] += 1
        else:
          fixture.trace.pop()
        self.refused(fixture)


if __name__ == "__main__":
  unittest.main()
