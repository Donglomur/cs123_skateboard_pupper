"""Pure bookkeeping fixtures, not evidence of successful robot trajectories."""

import copy
import json

import pytest
import torch
from skateboard.caster_mount.robust_curriculum import (
  BANK_CONTRACT_PARTIAL,
  CONTRACT_PARTIAL,
  ReverseStartCurriculum,
)


def partial_metadata(*, cpu_available=(780, 650), gpu_available=(780, 650)):
  availability = {
    "gpu_prepared": list(gpu_available),
    "gpu_nominal": [0],
    "cpu_prepared": list(cpu_available),
    "cpu_nominal": [0],
  }
  common = [
    tick for tick in (780, 650) if tick in cpu_available and tick in gpu_available
  ]
  return {
    "contract": BANK_CONTRACT_PARTIAL,
    "prepared_start_control_ticks": common,
    "prepared_start_levels_s": [tick / 52 for tick in common],
    "sources": {
      source: {"available_start_control_ticks": ticks}
      for source, ticks in availability.items()
    },
    "entries": [
      {
        "source_name": source,
        "profile": "nominal" if source.endswith("nominal") else "prepared",
        "curriculum_profile": "nominal" if source.endswith("nominal") else "prepared",
        "start_elapsed_s": tick / 52,
        "start_control_tick": tick,
        "kind": "bookkeeping_fixture_not_physical_evidence",
      }
      for source, ticks in availability.items()
      for tick in ticks
    ],
  }


def complete_sources(curriculum, outcomes=(True, True, True, True)):
  rows = torch.arange(4)
  entries = curriculum.select(rows)
  return curriculum.observe(entries, torch.tensor(outcomes), env_ids=rows)


def test_partial_contract_balances_worlds_without_claiming_v2_or_full_starts():
  bank = partial_metadata()
  curriculum = ReverseStartCurriculum(bank, 40)
  assert curriculum.is_partial and not curriculum.is_v2
  assert curriculum.requires_episode_tokens
  assert curriculum.contract == CONTRACT_PARTIAL
  selected = curriculum.select(torch.arange(40))
  entries = [bank["entries"][i] for i in selected.tolist()]
  assert [e["source_name"] for e in entries[:4]] == [
    "cpu_nominal",
    "cpu_prepared",
    "gpu_nominal",
    "gpu_prepared",
  ]
  assert sum(e["profile"] == "nominal" for e in entries) == 20
  assert sum(e["profile"] == "prepared" for e in entries) == 20
  assert all(
    e["start_control_tick"] == (0 if e["profile"] == "nominal" else 780)
    for e in entries
  )
  subset = torch.tensor([39, 0, 13, 2], dtype=torch.int32)
  assert torch.equal(curriculum.select(subset), selected[subset.long()])
  assert selected.dtype == torch.long and selected.device == subset.device
  state = curriculum.state_dict()
  assert state["promotion_history"] == []
  assert state["configuration"]["prepared_start_control_ticks"] == [780, 650]


def test_partial_requires_every_source_minimum_and_exact_sixty_percent():
  curriculum = ReverseStartCurriculum(partial_metadata(), 40)
  assert curriculum.min_episodes_per_source == 5
  # Perfect prepared performance cannot hide a failed nominal source.
  for _ in range(5):
    assert not complete_sources(curriculum, (False, True, True, True))
  state = curriculum.state_dict()
  assert state["completed_windows"] == 1 and state["stage"] == 0
  assert state["last_window"]["passed_gate"] is False
  assert set(state["window_attempts"].values()) == {0}
  for episode in range(5):
    assert complete_sources(curriculum, (episode < 3,) * 4) == (episode == 4)
  assert curriculum.prepared_start_elapsed_s == 12.5
  state = curriculum.state_dict()
  assert state["promotion_history"] == [
    {
      "stage": 0,
      "window_index": 2,
      "attempts": dict.fromkeys(curriculum.source_names, 5),
      "successes": dict.fromkeys(curriculum.source_names, 3),
    }
  ]
  assert curriculum.stage == curriculum.promotions == 1


def test_partial_final_level_records_success_without_promoting_further():
  bank = partial_metadata()
  curriculum = ReverseStartCurriculum(bank, 4)
  assert complete_sources(curriculum)
  for _ in range(3):
    assert not complete_sources(curriculum)
  assert curriculum.stage == curriculum.promotions == 1
  assert curriculum.prepared_start_elapsed_s == 12.5
  selected = curriculum.select(torch.arange(4))
  assert [bank["entries"][i]["start_control_tick"] for i in selected] == [
    0,
    650,
    0,
    650,
  ]
  state = curriculum.state_dict()
  assert state["last_window"]["passed_gate"] is True
  assert state["last_window"]["promoted"] is False
  assert len(state["promotion_history"]) == 1
  restored = ReverseStartCurriculum(bank, 4)
  restored.load_state_dict(json.loads(json.dumps(state)))
  assert restored.state_dict() == state


@pytest.mark.parametrize("other_available", [(780,), (780, 650)])
def test_missing_650_world_keeps_all_worlds_at_780(other_available):
  bank = partial_metadata(cpu_available=(780,), gpu_available=other_available)
  curriculum = ReverseStartCurriculum(bank, 4)
  assert curriculum.start_levels == (15.0,)
  assert curriculum.profile_sources["prepared"] == ("cpu_prepared", "gpu_prepared")
  for _ in range(3):
    assert not complete_sources(curriculum)
  assert curriculum.stage == curriculum.promotions == 0
  state = curriculum.state_dict()
  assert state["promotion_history"] == []
  assert state["last_window"]["passed_gate"] is True
  assert state["last_window"]["promoted"] is False
  selected = curriculum.select(torch.arange(4))
  assert [bank["entries"][i]["start_control_tick"] for i in selected] == [
    0,
    780,
    0,
    780,
  ]
  restored = ReverseStartCurriculum(bank, 4)
  restored.load_state_dict(state)
  assert restored.state_dict() == state


def test_partial_empty_outcomes_and_selections_do_not_count_or_promote():
  curriculum = ReverseStartCurriculum(partial_metadata(), 4)
  before = curriculum.state_dict()
  rng = torch.random.get_rng_state().clone()
  curriculum.select(torch.arange(4))
  assert not curriculum.observe(
    torch.empty(0, dtype=torch.long),
    torch.empty(0, dtype=torch.bool),
    env_ids=torch.empty(0, dtype=torch.long),
  )
  assert curriculum.state_dict() == before
  assert torch.equal(torch.random.get_rng_state(), rng)


def test_partial_stale_nominal_and_prepared_episodes_are_ignored_once():
  curriculum = ReverseStartCurriculum(partial_metadata(), 8)
  old_rows = torch.tensor([4, 5, 6, 7])
  old_entries = curriculum.select(old_rows)
  assert complete_sources(curriculum)
  before = curriculum.state_dict()
  assert not curriculum.observe(
    old_entries, torch.ones(4, dtype=torch.bool), env_ids=old_rows
  )
  after = curriculum.state_dict()
  assert after["ignored_stale_episodes"] == 4
  for key in (
    "window_attempts",
    "window_successes",
    "lifetime_attempts",
    "lifetime_successes",
  ):
    assert after[key] == before[key]
  with pytest.raises(ValueError, match="active selected episode"):
    curriculum.observe(old_entries, torch.ones(4, dtype=torch.bool), env_ids=old_rows)


def test_partial_invalid_episode_batch_does_not_consume_valid_tokens():
  bank = partial_metadata()
  curriculum = ReverseStartCurriculum(bank, 4)
  rows = torch.arange(4)
  entries = curriculum.select(rows)
  wrong = entries.clone()
  wrong[1] = next(
    i
    for i, e in enumerate(bank["entries"])
    if e["source_name"] == "cpu_prepared" and e["start_control_tick"] == 650
  )
  before = curriculum.state_dict()
  for ids, envs in (
    (wrong, rows),
    (entries, torch.tensor([0, 1, 2, 2])),
    (entries, None),
  ):
    with pytest.raises(ValueError):
      curriculum.observe(ids, torch.ones(4, dtype=torch.bool), env_ids=envs)
    assert curriculum.state_dict() == before
  assert curriculum.observe(entries, torch.ones(4, dtype=torch.bool), env_ids=rows)


@pytest.mark.parametrize("stage", [0, 1])
def test_partial_resume_retains_incomplete_window_but_requires_fresh_tokens(stage):
  bank = partial_metadata()
  original = ReverseStartCurriculum(bank, 40)
  if stage:
    for _ in range(5):
      complete_sources(original)
  complete_sources(original, (True, False, True, True))
  rows = torch.arange(4)
  selected = original.select(rows)
  state = json.loads(json.dumps(original.state_dict()))
  restored = ReverseStartCurriculum(bank, 40)
  restored.select(rows)  # Existing tokens must also be discarded by loading.
  restored.load_state_dict(state)
  assert restored.state_dict() == state
  with pytest.raises(ValueError, match="active selected episode"):
    restored.observe(selected, torch.ones(4, dtype=torch.bool), env_ids=rows)
  assert torch.equal(restored.select(rows), selected)
  assert complete_sources(restored) == complete_sources(original)
  assert restored.state_dict() == original.state_dict()


@pytest.mark.parametrize(
  "corruption",
  [
    "history",
    "history_success",
    "stage",
    "last_stage",
    "closed_evidence",
    "complete_window",
    "negative",
  ],
)
def test_partial_corrupt_resume_rejects_atomically(corruption):
  curriculum = ReverseStartCurriculum(partial_metadata(), 4)
  assert complete_sources(curriculum)
  before = curriculum.state_dict()
  bad = copy.deepcopy(before)
  if corruption == "history":
    bad["promotion_history"] = []
  elif corruption == "history_success":
    bad["promotion_history"][0]["successes"]["cpu_nominal"] = 0
  elif corruption == "stage":
    bad["stage"] = bad["promotions"] = 2
  elif corruption == "last_stage":
    bad["last_window"]["stage"] = 1
  elif corruption == "closed_evidence":
    bad["lifetime_attempts"] = bad["lifetime_successes"] = dict.fromkeys(
      curriculum.source_names, 2
    )
  elif corruption == "complete_window":
    for key in ("lifetime_attempts", "lifetime_successes"):
      bad[key] = dict.fromkeys(curriculum.source_names, 2)
    for key in ("window_attempts", "window_successes"):
      bad[key] = dict.fromkeys(curriculum.source_names, 1)
  else:
    bad["ignored_stale_episodes"] = -1
  with pytest.raises(ValueError):
    curriculum.load_state_dict(bad)
  assert curriculum.state_dict() == before


def test_partial_resume_cannot_reuse_promotion_for_later_failed_window():
  curriculum = ReverseStartCurriculum(partial_metadata(), 4)
  assert complete_sources(curriculum)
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
    "successes": {
      source: 0 if source == "cpu_nominal" else 5 for source in curriculum.source_names
    },
    "passed_gate": False,
    "promoted": False,
  }
  with pytest.raises(ValueError, match="lifetime evidence"):
    curriculum.load_state_dict(bad)
  assert curriculum.state_dict() == before


@pytest.mark.parametrize("change", ["contract", "num_envs", "configuration", "bank"])
def test_partial_resume_rejects_incompatible_contract_configuration_and_bank(change):
  bank = partial_metadata()
  curriculum = ReverseStartCurriculum(bank, 4)
  state = curriculum.state_dict()
  if change == "contract":
    state["contract"] = "caster_reverse_start_curriculum_v2"
  elif change == "num_envs":
    state["num_envs"] = 8
  elif change == "configuration":
    state["configuration"]["prepared_start_levels_s"] = [15.0, 0.0]
  else:
    changed = copy.deepcopy(bank)
    changed["sources"]["cpu_prepared"]["new_provenance"] = "different world"
    curriculum = ReverseStartCurriculum(changed, 4)
  before = curriculum.state_dict()
  with pytest.raises(ValueError):
    curriculum.load_state_dict(state)
  assert curriculum.state_dict() == before


@pytest.mark.parametrize(
  "change",
  [
    "levels",
    "ticks",
    "bool_tick",
    "entry_tick",
    "nominal_suffix",
    "prepared_floor",
    "missing_row",
    "duplicate_row",
    "missing_role",
    "wrong_role",
    "contracted_profile",
    "availability",
    "nominal_availability",
    "source_inventory",
    "nonintersection",
  ],
)
def test_partial_metadata_rejects_missing_or_invented_starts(change):
  bank = partial_metadata()
  prepared = next(e for e in bank["entries"] if e["profile"] == "prepared")
  nominal = next(e for e in bank["entries"] if e["profile"] == "nominal")
  if change == "levels":
    bank["prepared_start_levels_s"] = [15.0, 12.0]
  elif change == "ticks":
    bank["prepared_start_control_ticks"] = [780, 624]
  elif change == "bool_tick":
    bank["prepared_start_control_ticks"] = [True]
  elif change == "entry_tick":
    prepared["start_control_tick"] = 650
  elif change == "nominal_suffix":
    nominal.update(start_elapsed_s=15.0, start_control_tick=780)
  elif change == "prepared_floor":
    prepared.update(start_elapsed_s=0.0, start_control_tick=0)
  elif change == "missing_row":
    bank["entries"].remove(prepared)
  elif change == "duplicate_row":
    bank["entries"].append(prepared.copy())
  elif change == "missing_role":
    prepared.pop("curriculum_profile")
  elif change == "wrong_role":
    prepared["curriculum_profile"] = "nominal"
  elif change == "contracted_profile":
    prepared["profile"] = "prepared_contracted"
  elif change == "availability":
    bank["sources"][prepared["source_name"]]["available_start_control_ticks"] = [780]
  elif change == "nominal_availability":
    bank["sources"][nominal["source_name"]]["available_start_control_ticks"] = [False]
  elif change == "source_inventory":
    bank["sources"].pop(nominal["source_name"])
  else:
    bank = partial_metadata(cpu_available=(780,))
    bank["prepared_start_control_ticks"] = [780, 650]
    bank["prepared_start_levels_s"] = [15.0, 12.5]
  with pytest.raises(ValueError):
    ReverseStartCurriculum(bank, 4)


def test_partial_rejects_insufficient_environment_source_coverage():
  with pytest.raises(ValueError, match="cover every source"):
    ReverseStartCurriculum(partial_metadata(), 2)


@pytest.mark.parametrize("version", [1, 2])
def test_partial_checkpoint_cannot_load_into_legacy_contracts(version):
  levels = (3.0, 0.0) if version == 1 else (15.0, 12.0, 9.0, 6.0, 3.0, 0.0)
  bank = {
    "contract": f"caster_robust_entry_v{version}",
    "entries": [
      {
        "source_name": source,
        "profile": profile,
        "curriculum_profile": profile,
        "start_elapsed_s": level,
      }
      for source, profile in (("cpu_nominal", "nominal"), ("cpu_prepared", "prepared"))
      for level in levels
    ],
  }
  if version == 2:
    bank["prepared_start_levels_s"] = list(levels)
  legacy = ReverseStartCurriculum(bank, 4)
  legacy_state = legacy.state_dict()
  assert legacy_state["contract"] == f"caster_reverse_start_curriculum_v{version}"
  assert not legacy.is_partial
  assert ("promotion_history" in legacy_state) == (version == 2)
  assert legacy_state["configuration"] == {
    "success_threshold": 0.6,
    "min_episodes_per_source": 1,
    "nominal_start_elapsed_s": 0.0,
    "prepared_start_levels_s": list(levels),
    "window_policy": "clear after every complete per-source batch, including failed gates",
  }
  partial = ReverseStartCurriculum(partial_metadata(), 4)
  for target, state in ((legacy, partial.state_dict()), (partial, legacy_state)):
    with pytest.raises(ValueError):
      target.load_state_dict(state)
  assert legacy.state_dict() == legacy_state
