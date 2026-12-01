"""Pure tensor checks for instrumentation; no environment or physics."""

import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import unittest

import numpy as np
import torch
from skateboard.tools.board_handoff.measurements import (
  FEATURE_NAMES,
  FEATURE_SIZES,
  CaptureBoardMeasurements,
)


class CaptureTests(unittest.TestCase):
  def setUp(self):
    self.values = [
      torch.arange(n, dtype=torch.float32)[None] + i
      for i, n in enumerate(FEATURE_SIZES)
    ]
    self.result = torch.arange(67, dtype=torch.float32)[None]
    self.calls = 0

    def assembler(*values):
      self.calls += 1
      self.assertEqual(len(values), 9)
      return self.result

    self.original = assembler
    self.module = types.SimpleNamespace(assemble_board_aware_frame=assembler)

  def test_one_call_same_tensor_exact_prescale_measurements(self):
    rng = torch.random.get_rng_state().clone()
    with CaptureBoardMeasurements(self.module) as capture:
      output = self.module.assemble_board_aware_frame(*self.values)
      self.assertIs(output, self.result)
      self.assertEqual(self.calls, 1)
      measured = capture.require_latest()
      self.assertEqual(measured.sequence, 1)
      for name, value in zip(FEATURE_NAMES, self.values, strict=True):
        np.testing.assert_array_equal(measured.features[name], value[0].numpy())
      self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
      # Snapshot is detached from mutable native tensors.
      self.values[0].fill_(123)
      self.assertNotEqual(float(measured.features[FEATURE_NAMES[0]][0]), 123)
    self.assertIs(self.module.assemble_board_aware_frame, self.original)

  def test_refuse_absent_or_reused_measurement(self):
    with CaptureBoardMeasurements(self.module) as capture:
      with self.assertRaisesRegex(RuntimeError, "no canonical"):
        capture.require_latest()
      self.module.assemble_board_aware_frame(*self.values)
      with self.assertRaisesRegex(RuntimeError, "no new canonical"):
        capture.require_latest(after_sequence=1)
      self.module.assemble_board_aware_frame(*self.values)
      self.assertEqual(capture.require_latest(after_sequence=1).sequence, 2)

  def test_nested_capture_refused_and_exception_restores(self):
    with self.assertRaisesRegex(ValueError, "intentional"):
      with CaptureBoardMeasurements(self.module):
        with self.assertRaisesRegex(RuntimeError, "already instrumented"):
          with CaptureBoardMeasurements(self.module):
            pass
        raise ValueError("intentional")
    self.assertIs(self.module.assemble_board_aware_frame, self.original)

  def test_bad_measurements_refused(self):
    with CaptureBoardMeasurements(self.module) as capture:
      self.values[3][0, 2] = float("nan")
      with self.assertRaisesRegex(ValueError, "nonfinite"):
        self.module.assemble_board_aware_frame(*self.values)
      self.assertEqual(capture.calls, 0)


if __name__ == "__main__":
  torch.set_num_threads(2)
  unittest.main()
