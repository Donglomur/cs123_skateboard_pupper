"""No physics: verify exact targets, bias path, single commit and failures."""

import sys
from pathlib import Path
from typing import Any, cast

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import unittest

import numpy as np
import torch
from skateboard.tools.board_handoff.target_transport import ExactTargetTransport


class FakeNativeAction:
  def __init__(self):
    self.offset = torch.tensor([[0.26, 0, -0.52, -0.26, 0, 0.52] * 2])
    self.scale = 0.75
    self.raw_action = torch.zeros((1, 12))
    self.total_action = self.raw_action.clone()
    self.previous_total_action = self.raw_action.clone()
    self._processed_actions = self.offset.clone()
    self.encoder_bias = torch.full((1, 12), 0.001)
    self.writes = []

  def process_actions(self, actions):
    self.previous_total_action.copy_(self.total_action)
    self.raw_action.copy_(actions)
    self._processed_actions = actions * self.scale + self.offset
    self.total_action.copy_((self._processed_actions - self.offset) / self.scale)

  def apply_actions(self):
    self.writes.append((self._processed_actions - self.encoder_bias).clone())


class TransportTests(unittest.TestCase):
  def setUp(self):
    self.term = FakeNativeAction()
    self.home = self.term.offset[0].numpy().copy()
    self.commits, self.errors = [], []

  def test_exact_target_bias_and_one_commit_across_five_substeps(self):
    target = np.nextafter(self.home + np.float32(0.037), np.float32(10))
    with ExactTargetTransport(self.term, self.home, [-2] * 12, [2] * 12) as transport:
      transport.arm(
        target, commit=lambda: self.commits.append(1), fail=self.errors.append
      )
      action = torch.tensor(((target - self.home) / np.float32(0.75))[None])
      self.term.process_actions(action)
      for _ in range(5):
        self.term.apply_actions()
      self.assertEqual(self.commits, [1])
      self.assertEqual(self.errors, [])
      self.assertTrue(
        torch.equal(self.term._processed_actions, torch.tensor(target[None]))
      )
      expected = torch.tensor(target[None]) - self.term.encoder_bias
      self.assertTrue(all(torch.equal(write, expected) for write in self.term.writes))
      self.assertLessEqual(transport.max_round_trip_error, 2e-7)

  def test_wrong_action_coordinate_fault_has_no_write_or_commit(self):
    with ExactTargetTransport(self.term, self.home, [-2] * 12, [2] * 12) as transport:
      transport.arm(
        self.home, commit=lambda: self.commits.append(1), fail=self.errors.append
      )
      with self.assertRaisesRegex(RuntimeError, "coordinates"):
        self.term.process_actions(torch.ones((1, 12)))
      self.assertEqual(self.commits, [])
      self.assertEqual(self.term.writes, [])
      self.assertEqual(len(self.errors), 1)

  def test_valid_one_ulp_round_trip_is_preserved_without_absolute_tolerance(self):
    target = np.full(12, np.float32(-3.14))
    with ExactTargetTransport(self.term, self.home, [-4] * 12, [4] * 12) as transport:
      transport.arm(
        target, commit=lambda: self.commits.append(1), fail=self.errors.append
      )
      self.term.process_actions(
        torch.tensor(((target - self.home) / np.float32(0.75))[None])
      )
      self.term.apply_actions()
      self.assertGreater(transport.max_round_trip_error, 2e-7)
      self.assertTrue(
        torch.equal(self.term._processed_actions, torch.tensor(target[None]))
      )
      self.assertEqual(self.errors, [])

  def test_duplicate_prepare_and_out_of_bounds_rejected(self):
    with ExactTargetTransport(self.term, self.home, [-2] * 12, [2] * 12) as transport:
      with self.assertRaisesRegex(ValueError, "limits"):
        transport.arm([3] * 12, commit=lambda: None, fail=self.errors.append)
      transport.arm(self.home, commit=lambda: None, fail=self.errors.append)
      with self.assertRaisesRegex(RuntimeError, "never issued"):
        transport.arm(self.home, commit=lambda: None, fail=self.errors.append)

  def test_native_write_and_commit_failures_revoke_all_transport_authority(self):
    for failure_site in ("write", "commit"):
      with self.subTest(failure_site=failure_site):
        term = FakeNativeAction()
        writes, failures = [], []
        original_apply = term.apply_actions

        def native_write(
          writes=writes, failure_site=failure_site, original_apply=original_apply
        ):
          writes.append(1)
          if failure_site == "write":
            raise RuntimeError("native write failure")
          original_apply()

        def commit():
          raise RuntimeError("commit failure")

        cast(Any, term).apply_actions = native_write
        with ExactTargetTransport(term, self.home, [-2] * 12, [2] * 12) as transport:
          transport.arm(self.home, commit=commit, fail=failures.append)
          term.process_actions(torch.zeros((1, 12)))
          with self.assertRaisesRegex(RuntimeError, "failure"):
            term.apply_actions()
          for operation in (
            term.apply_actions,
            lambda term=term: term.process_actions(torch.zeros((1, 12))),
            lambda transport=transport, commit=commit, failures=failures: transport.arm(
              self.home, commit=commit, fail=failures.append
            ),
          ):
            with self.assertRaisesRegex(RuntimeError, "latched"):
              operation()
          self.assertEqual(writes, [1])
          self.assertEqual(len(failures), 1)


if __name__ == "__main__":
  torch.set_num_threads(2)
  unittest.main()
