"""Probe phase selection is identity based; these tests run no environment."""

import copy

import pytest
from skateboard.caster_mount.robust_restore_probe import select_probe_entries


def metadata():
  return {
    "contract": "caster_robust_entry_v2",
    "entries": [
      {"source_name": name, "curriculum_profile": role, "start_elapsed_s": level}
      for name, role in (
        ("cpu_nominal", "nominal"),
        ("gpu_nominal", "nominal"),
        ("contracted_43", "prepared"),
        ("contracted_44", "prepared"),
      )
      for level in (15, 12, 9, 6, 3, 0)
    ],
  }


def test_v1_probe_keeps_previous_entry_plan():
  assert select_probe_entries({"contract": "caster_robust_entry_v1"}) == {
    "initial": [0, 3, 4, 7],
    "subset_rows": [1, 3],
    "subset_entries": [2, 6],
  }


@pytest.mark.parametrize("reversed_rows", [False, True])
def test_v2_probe_resolves_four_worlds_and_actual_levels(reversed_rows):
  meta = metadata()
  if reversed_rows:
    meta["entries"].reverse()
  plan = select_probe_entries(meta)
  initial = [meta["entries"][i] for i in plan["initial"]]
  reset = [meta["entries"][i] for i in plan["subset_entries"]]
  assert [e["source_name"] for e in initial] == [
    "cpu_nominal",
    "gpu_nominal",
    "contracted_43",
    "contracted_44",
  ]
  assert [e["start_elapsed_s"] for e in initial] == [0, 0, 15, 15]
  assert plan["subset_rows"] == [1, 3]
  assert [e["source_name"] for e in reset] == ["gpu_nominal", "contracted_44"]
  assert [e["start_elapsed_s"] for e in reset] == [3, 9]
  assert len(set(plan["initial"])) == 4


def test_duplicate_world_phase_is_rejected():
  meta = metadata()
  meta["entries"].append(copy.deepcopy(meta["entries"][0]))
  with pytest.raises(ValueError, match="Duplicate"):
    select_probe_entries(meta)


def test_missing_source_world_is_rejected():
  meta = metadata()
  meta["entries"] = [e for e in meta["entries"] if e["source_name"] != "contracted_44"]
  with pytest.raises(ValueError, match="two nominal and two prepared"):
    select_probe_entries(meta)
