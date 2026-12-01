"""Closed startup wiring and replay validation; inert data only."""

from types import SimpleNamespace

import pytest
from skateboard.tools.board_handoff import runtime
from skateboard.tools.teleop_mount.entry import PreparedEntryEnvelope
from test_board_walking_replay_video import WalkingBundleFixture, replay


def test_prepared_runtime_selects_exact_settle_and_separate_entry_reference():
  result = runtime.walking_startup_options(SimpleNamespace(prepared_walking_entry=True))
  assert result["handoff_start_mode"] == "measured_q"
  assert result["home_settle_controls"] == 75
  assert isinstance(result["policy_entry_envelope"], PreparedEntryEnvelope)


def test_extra_settle_effort_cannot_hide_inside_overall_preparation_budget():
  counts = {
    "walking": {"samples": 450, "saturated_samples": 0},
    "home_alignment": {"samples": 100, "saturated_samples": 0},
    "measured_hold": {"samples": 100, "saturated_samples": 0},
  }
  assert runtime.preparation_effort_pass(counts)
  assert not runtime.preparation_effort_pass(counts, home_settle_controls=75)
  counts["home_settle"] = {"samples": 75, "saturated_samples": 3}
  assert runtime.preparation_effort_pass(counts, home_settle_controls=75)
  counts["home_settle"]["saturated_samples"] = 4
  assert not runtime.preparation_effort_pass(counts, home_settle_controls=75)
  counts["home_settle"] = {"samples": 74, "saturated_samples": 0}
  assert not runtime.preparation_effort_pass(counts, home_settle_controls=75)


def phases(*, settle=75, hold=100, alignment=100):
  return (
    ("initializing",) * 100
    + ("fading",) * 100
    + ("walking",) * 250
    + ("home_alignment",) * alignment
    + ("home_settle",) * settle
    + ("measured_hold",) * hold
    + ("inference",)
  )


def test_prepared_replay_accepts_exact_725_prefix_and_first_mount(tmp_path):
  fixture = WalkingBundleFixture(
    tmp_path / "run", phases(), replay.PREPARED_WALKING_PROTOCOL
  )
  result = replay.load_replay(fixture.run)
  assert len(result.trace) == 726
  assert result.trace[625]["phase"] == "measured_hold"
  assert result.trace[725]["phase"] == "inference"


@pytest.mark.parametrize(
  "changed",
  [{"settle": 74}, {"settle": 76}, {"settle": 0}, {"hold": 99}, {"alignment": 99}],
)
def test_prepared_replay_rejects_short_skipped_or_excess_phase(tmp_path, changed):
  fixture = WalkingBundleFixture(
    tmp_path / "run", phases(**changed), replay.PREPARED_WALKING_PROTOCOL
  )
  with pytest.raises(ValueError, match="phase"):
    replay.load_replay(fixture.run)


def test_prepared_replay_preserves_complete_negative_during_settle(tmp_path):
  fixture = WalkingBundleFixture(
    tmp_path / "run", phases()[:573], replay.PREPARED_WALKING_PROTOCOL
  )
  assert len(replay.load_replay(fixture.run).trace) == 573


def test_old_walking_protocol_does_not_admit_new_settle_phase(tmp_path):
  fixture = WalkingBundleFixture(tmp_path / "run", phases())
  with pytest.raises(ValueError, match="phase"):
    replay.load_replay(fixture.run)
