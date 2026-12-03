"""Bookkeeping tests only: fixture outcomes are not simulated success evidence."""

import copy
import json

import pytest
import torch
from skateboard.caster_mount.robust_curriculum import ReverseStartCurriculum


def metadata():
  # Deliberately unsorted input checks that assignments use sorted names,
  # while entry IDs continue to reference the original bank list.
  return {
    "contract": "test_bookkeeping_bank",
    "entries": [
      {"source_name": source, "profile": profile, "start_elapsed_s": elapsed}
      for source, profile in (
        ("gpu_prepared", "prepared"),
        ("gpu_nominal", "nominal"),
        ("cpu_prepared", "prepared"),
        ("cpu_nominal", "nominal"),
      )
      for elapsed in (3.0, 0.0)
    ],
  }


def source_entry(bank, source, elapsed):
  return next(
    i
    for i, entry in enumerate(bank["entries"])
    if entry["source_name"] == source and entry["start_elapsed_s"] == elapsed
  )


def complete_all(curriculum, successes=1, failures=0):
  entries = curriculum.select(torch.arange(4))
  ids = entries.repeat_interleave(successes + failures)
  outcomes = torch.tensor(([True] * successes + [False] * failures) * len(entries))
  return curriculum.observe(ids, outcomes)


def test_exact_balance_sorted_source_assignment_and_subset_order():
  bank = metadata()
  curriculum = ReverseStartCurriculum(bank, 512)
  selected = curriculum.select(torch.arange(512))
  entries = [bank["entries"][i] for i in selected.tolist()]
  assert sum(e["profile"] == "nominal" for e in entries) == 256
  assert sum(e["profile"] == "prepared" for e in entries) == 256
  assert [e["source_name"] for e in entries[:4]] == [
    "cpu_nominal",
    "cpu_prepared",
    "gpu_nominal",
    "gpu_prepared",
  ]
  assert all(
    e["start_elapsed_s"] == (0 if e["profile"] == "nominal" else 3) for e in entries
  )
  assert curriculum.min_episodes_per_source == 64
  subset = torch.tensor([511, 3, 0, 117, 3], dtype=torch.int32)
  assert torch.equal(curriculum.select(subset), selected[subset.long()])
  assert selected.dtype == torch.long and selected.device == subset.device


def test_no_outcomes_no_promotion_and_selection_does_not_count():
  curriculum = ReverseStartCurriculum(metadata(), 4)
  before = curriculum.state_dict()
  curriculum.select(torch.arange(4))
  assert not curriculum.observe(
    torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.bool)
  )
  assert curriculum.state_dict() == before


def test_promotion_needs_every_source_not_only_overall_success():
  curriculum = ReverseStartCurriculum(metadata(), 40)
  entries = curriculum.select(torch.arange(4))
  assert not curriculum.observe(
    entries[:3].repeat_interleave(20), torch.ones(60, dtype=torch.bool)
  )
  assert not curriculum.observe(entries[3:].repeat(5), torch.zeros(5, dtype=torch.bool))
  failed = curriculum.state_dict()
  assert not failed["last_window"]["passed_gate"]
  assert set(failed["window_attempts"].values()) == {0}
  # A fresh successful batch can promote despite the earlier failures.
  assert complete_all(curriculum, successes=3, failures=2)
  assert curriculum.stage == curriculum.promotions == 1
  assert curriculum.completed_windows == 2


def test_minimum_episode_count_blocks_even_perfect_small_sample():
  curriculum = ReverseStartCurriculum(metadata(), 40)
  assert curriculum.min_episodes_per_source == 5
  assert not complete_all(curriculum, successes=4)
  assert complete_all(curriculum)


def test_exact_sixty_percent_promotes_and_clears_window_only():
  curriculum = ReverseStartCurriculum(metadata(), 40)
  assert complete_all(curriculum, successes=3, failures=2)
  state = curriculum.state_dict()
  assert set(state["lifetime_attempts"].values()) == {5}
  assert set(state["lifetime_successes"].values()) == {3}
  assert set(state["window_attempts"].values()) == {0}
  assert set(state["window_successes"].values()) == {0}
  assert state["last_window"]["passed_gate"] and state["last_window"]["promoted"]
  selected = curriculum.select(torch.arange(40))
  assert all(
    metadata()["entries"][i]["start_elapsed_s"] == 0 for i in selected.tolist()
  )


def test_stale_prepared_suffix_ignored_after_promotion():
  curriculum = ReverseStartCurriculum(metadata(), 4)
  initial = curriculum.select(torch.arange(4))
  assert complete_all(curriculum)
  before = curriculum.state_dict()
  assert not curriculum.observe(initial[[1, 3]], torch.tensor([False, True]))
  after = curriculum.state_dict()
  assert after["ignored_stale_episodes"] == 2
  for key in (
    "lifetime_attempts",
    "lifetime_successes",
    "window_attempts",
    "window_successes",
  ):
    assert after[key] == before[key]
  assert not complete_all(curriculum, successes=10)
  assert curriculum.promotions == 1


def test_invalid_observation_is_atomic():
  bank = metadata()
  curriculum = ReverseStartCurriculum(bank, 4)
  before = curriculum.state_dict()
  valid = curriculum.select(torch.arange(1)).item()
  wrong_stage = source_entry(bank, "cpu_prepared", 0)
  with pytest.raises(ValueError, match="active curriculum"):
    curriculum.observe(torch.tensor([valid, wrong_stage]), torch.tensor([True, True]))
  assert curriculum.state_dict() == before
  with pytest.raises(ValueError, match="bank range"):
    curriculum.observe(torch.tensor([valid, -1]), torch.tensor([True, True]))
  assert curriculum.state_dict() == before


def test_state_roundtrip_before_and_after_promotion_without_rng():
  for promote in (False, True):
    original = ReverseStartCurriculum(metadata(), 40)
    complete_all(original, successes=3 if promote else 1, failures=2 if promote else 1)
    if promote:
      complete_all(original, successes=1, failures=1)
    state = json.loads(json.dumps(original.state_dict()))
    restored = ReverseStartCurriculum(metadata(), 40)
    restored.load_state_dict(state)
    assert restored.state_dict() == state
    assert torch.equal(
      restored.select(torch.arange(40)), original.select(torch.arange(40))
    )
    # State returned to the caller cannot mutate the running curriculum.
    state["lifetime_attempts"]["cpu_nominal"] = 999
    assert restored.state_dict() == original.state_dict()


def test_resume_rejects_wrong_contract_bank_environment_and_configuration():
  curriculum = ReverseStartCurriculum(metadata(), 4)
  before = curriculum.state_dict()
  changes = {
    "contract": "other",
    "bank_metadata_sha256": "0" * 64,
    "num_envs": 6,
    "source_names": ["wrong"],
    "source_assignment": {},
    "configuration": {},
  }
  for key, value in changes.items():
    state = copy.deepcopy(before)
    state[key] = value
    with pytest.raises(ValueError, match=key):
      curriculum.load_state_dict(state)
    assert curriculum.state_dict() == before


def test_resume_rejects_negative_inconsistent_and_fabricated_counts():
  curriculum = ReverseStartCurriculum(metadata(), 4)
  before = curriculum.state_dict()
  changes = [
    ("lifetime_attempts", "cpu_nominal", -1),
    ("lifetime_successes", "cpu_nominal", 1),
    ("window_attempts", "cpu_nominal", 1),
    ("lifetime_attempts", "cpu_nominal", True),
  ]
  for key, source, value in changes:
    state = copy.deepcopy(before)
    state[key][source] = value
    with pytest.raises(ValueError):
      curriculum.load_state_dict(state)
    assert curriculum.state_dict() == before
  state = copy.deepcopy(before)
  state.update(stage=1, promotions=1)
  with pytest.raises(ValueError, match="earlier evidence"):
    curriculum.load_state_dict(state)


def test_metadata_digest_covers_extra_provenance_and_entry_order():
  bank = metadata()
  first = ReverseStartCurriculum(bank, 4)
  for changed in (
    {**bank, "motion_sha256": "new"},
    {**bank, "entries": bank["entries"][::-1]},
  ):
    other = ReverseStartCurriculum(changed, 4)
    with pytest.raises(ValueError, match="bank_metadata_sha256"):
      other.load_state_dict(first.state_dict())


def test_invalid_bank_metadata_rejected():
  bank = metadata()
  malformed = [
    {},
    {"entries": []},
    {"entries": [None]},
    {"entries": [dict(bank["entries"][0], profile="other")]},
    {"entries": [dict(bank["entries"][0], start_elapsed_s=2)]},
    {"entries": bank["entries"] + [bank["entries"][0]]},
    {"entries": bank["entries"][1:]},
    {"entries": [e for e in bank["entries"] if e["profile"] == "nominal"]},
    {"entries": bank["entries"], "nonfinite": float("nan")},
    {
      "entries": [
        dict(e, profile="nominal") if i == 0 else e
        for i, e in enumerate(bank["entries"])
      ]
    },
  ]
  for bad in malformed:
    with pytest.raises(ValueError):
      ReverseStartCurriculum(bad, 4)


def test_invalid_environment_counts_and_tensor_arguments_rejected():
  for count in (0, 1, 3, -2, True, 4.0):
    with pytest.raises(ValueError):
      ReverseStartCurriculum(metadata(), count)
  curriculum = ReverseStartCurriculum(metadata(), 4)
  for ids in (
    torch.tensor([-1]),
    torch.tensor([4]),
    torch.tensor([0.0]),
    torch.tensor([[0]]),
  ):
    with pytest.raises(ValueError):
      curriculum.select(ids)
  with pytest.raises(ValueError, match="boolean"):
    curriculum.observe(torch.tensor([0]), torch.tensor([1]))
  with pytest.raises(ValueError, match="equal lengths"):
    curriculum.observe(torch.tensor([0]), torch.tensor([], dtype=torch.bool))


def test_nominal_suffix_is_never_an_active_outcome():
  bank = metadata()
  curriculum = ReverseStartCurriculum(bank, 4)
  nominal_suffix = source_entry(bank, "cpu_nominal", 3)
  for _ in range(2):
    with pytest.raises(ValueError, match="active curriculum"):
      curriculum.observe(torch.tensor([nominal_suffix]), torch.tensor([True]))
    complete_all(curriculum)


def test_failed_windows_do_not_lock_out_improving_policy_and_resume():
  curriculum = ReverseStartCurriculum(metadata(), 40)
  for _ in range(3):
    assert not complete_all(curriculum, successes=0, failures=5)
  assert set(curriculum.state_dict()["lifetime_attempts"].values()) == {15}
  restored = ReverseStartCurriculum(metadata(), 40)
  restored.load_state_dict(json.loads(json.dumps(curriculum.state_dict())))
  assert complete_all(restored, successes=3, failures=2)
  assert set(restored.state_dict()["lifetime_successes"].values()) == {3}
  assert restored.completed_windows == 4


def metadata_v2():
  return {
    "contract": "caster_robust_entry_v2",
    "prepared_start_levels_s": [15.0, 12.0, 9.0, 6.0, 3.0, 0.0],
    "entries": [
      {
        "source_name": source,
        "profile": profile,
        "curriculum_profile": role,
        "start_elapsed_s": elapsed,
        "recorded_source_hash": source + "_fixture",
      }
      for source, profile, role in (
        ("gpu_prepared", "prepared_contracted", "prepared"),
        ("gpu_nominal", "nominal", "nominal"),
        ("cpu_prepared", "prepared_contracted", "prepared"),
        ("cpu_nominal", "nominal", "nominal"),
      )
      for elapsed in (15.0, 12.0, 9.0, 6.0, 3.0, 0.0)
    ],
  }


def complete_v2(curriculum, outcomes=(True, True, True, True)):
  rows = torch.arange(4)
  entries = curriculum.select(rows)
  return curriculum.observe(entries, torch.tensor(outcomes), env_ids=rows)


def test_v2_uses_recorded_goal_starts_retains_nominal_and_requires_full_window():
  bank = metadata_v2()
  curriculum = ReverseStartCurriculum(bank, 40)
  selected = curriculum.select(torch.arange(40))
  entries = [bank["entries"][i] for i in selected.tolist()]
  assert sum(e["profile"] == "prepared_contracted" for e in entries) == 20
  assert all(
    e["start_elapsed_s"] == (15 if e["curriculum_profile"] == "prepared" else 0)
    for e in entries
  )
  # Each call below supplies four completed episode records, one per source;
  # no physical success evidence is invented by this bookkeeping fixture.
  for _ in range(4):
    assert not complete_v2(curriculum)
    assert curriculum.prepared_start_elapsed_s == 15
  assert complete_v2(curriculum)
  assert curriculum.prepared_start_elapsed_s == 12
  state = curriculum.state_dict()
  assert state["contract"] == "caster_reverse_start_curriculum_v2"
  assert state["promotion_history"] == [
    {
      "stage": 0,
      "window_index": 1,
      "attempts": dict.fromkeys(curriculum.source_names, 5),
      "successes": dict.fromkeys(curriculum.source_names, 5),
    }
  ]


def test_v2_each_stage_needs_fresh_nominal_and_prepared_success_evidence():
  curriculum = ReverseStartCurriculum(metadata_v2(), 40)
  # Perfect prepared outcomes cannot compensate for failed nominal retention.
  for _ in range(5):
    assert not complete_v2(curriculum, (False, True, True, True))
  assert curriculum.completed_windows == 1 and curriculum.stage == 0
  for level in (15, 12, 9, 6, 3):
    assert curriculum.prepared_start_elapsed_s == level
    for episode in range(5):
      promoted = complete_v2(curriculum, (episode < 3,) * 4)
      assert promoted == (episode == 4)
    assert len(curriculum.state_dict()["promotion_history"]) == curriculum.stage
  assert curriculum.prepared_start_elapsed_s == 0
  for _ in range(5):
    assert not complete_v2(curriculum)
  assert curriculum.stage == curriculum.promotions == 5
  assert curriculum.completed_windows == 7


def test_v2_stale_nominal_and_prepared_episodes_are_ignored_and_consumed_once():
  curriculum = ReverseStartCurriculum(metadata_v2(), 8)
  old_rows = torch.tensor([4, 5, 6, 7])
  old_entries = curriculum.select(old_rows)
  assert complete_v2(curriculum)  # min source count is one at8env
  before = curriculum.state_dict()
  assert not curriculum.observe(
    old_entries, torch.ones(4, dtype=torch.bool), env_ids=old_rows
  )
  after = curriculum.state_dict()
  assert after["ignored_stale_episodes"] == 4
  for key in (
    "lifetime_attempts",
    "lifetime_successes",
    "window_attempts",
    "window_successes",
  ):
    assert after[key] == before[key]
  with pytest.raises(ValueError, match="active selected episode"):
    curriculum.observe(old_entries, torch.ones(4, dtype=torch.bool), env_ids=old_rows)


def test_v2_wrong_episode_and_future_entries_reject_atomically():
  bank = metadata_v2()
  curriculum = ReverseStartCurriculum(bank, 4)
  rows = torch.arange(4)
  entries = curriculum.select(rows)
  invalid = entries.clone()
  invalid[1] = source_entry(bank, "cpu_prepared", 12)
  before = curriculum.state_dict()
  for entry_ids, env_ids in ((invalid, rows), (entries, torch.tensor([0, 1, 2, 2]))):
    with pytest.raises(ValueError):
      curriculum.observe(entry_ids, torch.ones(4, dtype=torch.bool), env_ids=env_ids)
    assert curriculum.state_dict() == before
  with pytest.raises(ValueError, match="require selected environment"):
    curriculum.observe(entries, torch.ones(4, dtype=torch.bool))
  assert curriculum.observe(entries, torch.ones(4, dtype=torch.bool), env_ids=rows)


def test_v2_roundtrip_every_stage_requires_fresh_episode_selection_after_resume():
  for stage in range(6):
    original = ReverseStartCurriculum(metadata_v2(), 40)
    for _ in range(stage):
      for _ in range(5):
        complete_v2(original)
    complete_v2(original, (True, False, True, True))
    selected = original.select(torch.arange(4))
    state = json.loads(json.dumps(original.state_dict()))
    restored = ReverseStartCurriculum(metadata_v2(), 40)
    restored.load_state_dict(state)
    assert restored.state_dict() == state
    with pytest.raises(ValueError, match="active selected episode"):
      restored.observe(
        selected, torch.ones(4, dtype=torch.bool), env_ids=torch.arange(4)
      )
    assert torch.equal(restored.select(torch.arange(4)), selected)
    assert complete_v2(restored) == complete_v2(original)
    assert restored.state_dict() == original.state_dict()


def test_v2_resume_rejects_missing_corrupt_or_reused_promotion_evidence_atomically():
  curriculum = ReverseStartCurriculum(metadata_v2(), 4)
  assert complete_v2(curriculum)
  assert complete_v2(curriculum)
  before = curriculum.state_dict()
  corruptions = []
  for missing in ([], before["promotion_history"][:1]):
    bad = copy.deepcopy(before)
    bad["promotion_history"] = missing
    corruptions.append(bad)
  for field, value in (("window_index", 1), ("stage", 0)):
    bad = copy.deepcopy(before)
    bad["promotion_history"][1][field] = value
    corruptions.append(bad)
  bad = copy.deepcopy(before)
  bad["promotion_history"][0]["successes"]["cpu_nominal"] = 0
  corruptions.append(bad)
  bad = copy.deepcopy(before)
  bad["last_window"]["stage"] = 0
  corruptions.append(bad)
  for bad in corruptions:
    with pytest.raises(ValueError):
      curriculum.load_state_dict(bad)
    assert curriculum.state_dict() == before


def test_v2_metadata_requires_explicit_roles_all_levels_and_source_coverage():
  bank = metadata_v2()
  mutations = [
    {**bank, "prepared_start_levels_s": [15, 0]},
    {**bank, "entries": bank["entries"][1:]},
    {
      **bank,
      "entries": [
        dict(e, curriculum_profile="nominal") if i == 0 else e
        for i, e in enumerate(bank["entries"])
      ],
    },
    {
      **bank,
      "entries": [
        {k: v for k, v in e.items() if k != "curriculum_profile"}
        for e in bank["entries"]
      ],
    },
  ]
  for bad in mutations:
    with pytest.raises(ValueError):
      ReverseStartCurriculum(bad, 4)
  with pytest.raises(ValueError, match="cover every source"):
    ReverseStartCurriculum(bank, 2)


def test_v1_serialized_contract_and_optional_bridge_argument_remain_unchanged():
  old = ReverseStartCurriculum(metadata(), 4)
  state = old.state_dict()
  assert state["contract"] == "caster_reverse_start_curriculum_v1"
  assert "promotion_history" not in state
  assert state["configuration"]["prepared_start_levels_s"] == [3.0, 0.0]
  entries = old.select(torch.arange(4))
  assert old.observe(entries, torch.ones(4, dtype=torch.bool), env_ids=torch.arange(4))
  restored = ReverseStartCurriculum(metadata(), 4)
  restored.load_state_dict(json.loads(json.dumps(old.state_dict())))
  assert restored.state_dict() == old.state_dict()


def test_v2_resume_rejects_already_complete_undecided_window():
  curriculum = ReverseStartCurriculum(metadata_v2(), 4)
  before = curriculum.state_dict()
  bad = copy.deepcopy(before)
  for key in (
    "lifetime_attempts",
    "lifetime_successes",
    "window_attempts",
    "window_successes",
  ):
    bad[key] = dict.fromkeys(curriculum.source_names, 1)
  with pytest.raises(ValueError, match="completed decision"):
    curriculum.load_state_dict(bad)
  assert curriculum.state_dict() == before


def test_v2_resume_cannot_reuse_promotion_evidence_for_last_failed_window():
  curriculum = ReverseStartCurriculum(metadata_v2(), 4)
  assert complete_v2(curriculum)
  before = curriculum.state_dict()
  bad = copy.deepcopy(before)
  bad["completed_windows"] = 2
  bad["lifetime_attempts"] = dict.fromkeys(curriculum.source_names, 6)
  bad["lifetime_successes"] = dict.fromkeys(curriculum.source_names, 5)
  bad["promotion_history"][0]["attempts"] = dict.fromkeys(curriculum.source_names, 5)
  bad["promotion_history"][0]["successes"] = dict.fromkeys(curriculum.source_names, 5)
  bad["last_window"] = {
    "stage": 1,
    "attempts": dict.fromkeys(curriculum.source_names, 5),
    "successes": {s: 0 if s == "cpu_nominal" else 5 for s in curriculum.source_names},
    "passed_gate": False,
    "promoted": False,
  }
  with pytest.raises(ValueError, match="lifetime evidence"):
    curriculum.load_state_dict(bad)
  assert curriculum.state_dict() == before


def test_v2_resume_rejects_closed_evidence_with_no_remaining_completed_window():
  curriculum = ReverseStartCurriculum(metadata_v2(), 4)
  assert complete_v2(curriculum)
  before = curriculum.state_dict()
  bad = copy.deepcopy(before)
  bad["lifetime_attempts"] = dict.fromkeys(curriculum.source_names, 2)
  bad["lifetime_successes"] = dict.fromkeys(curriculum.source_names, 2)
  with pytest.raises(ValueError, match="lifetime evidence"):
    curriculum.load_state_dict(bad)
  assert curriculum.state_dict() == before
