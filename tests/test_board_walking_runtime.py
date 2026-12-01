"""Attempt accounting and mode isolation; no controller or physics execution."""

from __future__ import annotations

import unittest

import test_board_runtime as fixtures

runtime = fixtures.runtime


class WalkingAttemptTests(unittest.TestCase):
  mocks = fixtures.AttemptTests.mocks
  report = fixtures.AttemptTests.report
  success = staticmethod(fixtures.AttemptTests.success)

  def setUp(self):
    fixtures.AttemptTests.setUp(self)
    self.config.entry_mode = "walking-preparation"

  def test_preparation_success_is_not_a_mount_qualification(self):
    def preparation(config, data, budget, report, bridge, buttons):
      self.assertFalse(buttons.advance(449)["square"])
      self.assertEqual(buttons.advance(450)["rises"], ["square"])
      self.assertFalse(buttons.advance(451)["square"])
      report.update(
        status="completed", passed=False, entry_preparation_criteria_met=True
      )

    with self.mocks(trial=preparation):
      self.assertEqual(runtime.execute(self.config, self.data), 0)
    report = self.report()
    self.assertTrue(report["entry_preparation_criteria_met"])
    self.assertFalse(report["passed"])
    self.assertTrue(report["source_hashes_unchanged"])

  def test_changed_source_revokes_entry_result(self):
    def preparation(config, data, budget, report, bridge, buttons):
      report.update(
        status="completed", passed=False, entry_preparation_criteria_met=True
      )
      self.source.write_text("# changed after preflight\n")

    with self.mocks(trial=preparation):
      self.assertEqual(runtime.execute(self.config, self.data), 1)
    self.assertFalse(self.report()["entry_preparation_criteria_met"])

  def test_incomplete_attempt_cannot_keep_entry_success(self):
    def preparation(config, data, budget, report, bridge, buttons):
      report.update(status="running", entry_preparation_criteria_met=True)
      raise RuntimeError("fixture cleanup or transport failure")

    with self.mocks(trial=preparation):
      self.assertEqual(runtime.execute(self.config, self.data), 1)
    self.assertFalse(self.report()["entry_preparation_criteria_met"])
    self.assertEqual(self.report()["status"], "failed")


if __name__ == "__main__":
  unittest.main()
