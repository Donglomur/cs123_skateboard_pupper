"""Deterministic bookkeeping for the two-level caster reverse-start curriculum.

The environment supplies completed episode outcomes measured by the unchanged
physical criteria. This module never inspects physics or changes those criteria.
Half of the environment IDs retain nominal full starts; the other half use
recorded prepared-world suffixes, advancing to full starts only after every
source has sufficient successful episodes. There is no sampling RNG to restore.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from typing import Any

import torch

CONTRACT = "caster_reverse_start_curriculum_v1"
_INTEGER_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)


def _nonnegative_int(value: Any, label: str) -> int:
  if isinstance(value, bool) or not isinstance(value, int) or value < 0:
    raise ValueError(f"{label} must be a nonnegative integer")
  return value


class ReverseStartCurriculum:
  """Assign fixed sources and promote prepared starts from 3 s to 0 s.

  ``bank_metadata['entries']`` contains dictionaries with ``source_name``,
  ``profile`` (nominal/prepared), and ``start_elapsed_s`` (0/3). Every source
  must have both starts. Entry IDs are their indices in that unchanged list.

  ``select(env_ids)`` preserves environment-ID parity and cycles independently
  through each profile's sorted source names. ``observe`` receives completed
  or failed episodes only, using the entry ID selected when each began; it
  returns whether this call promoted the curriculum. Unfinished episodes and
  failed bank lookups must never be passed as completed observations.
  """

  def __init__(self, bank_metadata: dict[str, Any], num_envs: int):
    if (
      isinstance(num_envs, bool)
      or not isinstance(num_envs, int)
      or num_envs < 2
      or num_envs % 2
    ):
      raise ValueError("num_envs must be an even integer of at least two")
    if not isinstance(bank_metadata, dict):
      raise ValueError("bank metadata must be a dictionary")
    entries = bank_metadata.get("entries")
    if not isinstance(entries, list) or not entries:
      raise ValueError("bank metadata must contain a nonempty entries list")
    try:
      canonical = json.dumps(
        bank_metadata, sort_keys=True, separators=(",", ":"), allow_nan=False
      )
    except (TypeError, ValueError) as exc:
      raise ValueError("bank metadata must be finite JSON data") from exc

    self.num_envs = num_envs
    self.bank_metadata_sha256 = hashlib.sha256(canonical.encode()).hexdigest()
    self._entries: list[tuple[str, str, float]] = []
    self._entry_ids: dict[tuple[str, float], int] = {}
    source_profiles: dict[str, str] = {}
    for entry_id, entry in enumerate(entries):
      if not isinstance(entry, dict):
        raise ValueError(f"bank entry {entry_id} must be a dictionary")
      source, profile, elapsed = (
        entry.get(k) for k in ("source_name", "profile", "start_elapsed_s")
      )
      if not isinstance(source, str) or not source.strip():
        raise ValueError(f"bank entry {entry_id} needs a nonempty source_name")
      if profile not in ("nominal", "prepared"):
        raise ValueError(f"bank entry {entry_id} has an invalid profile")
      if (
        isinstance(elapsed, bool)
        or not isinstance(elapsed, (int, float))
        or elapsed not in (0, 3)
      ):
        raise ValueError(f"bank entry {entry_id} must start at 0 or 3 seconds")
      if source in source_profiles and source_profiles[source] != profile:
        raise ValueError(f"source {source!r} has inconsistent profiles")
      key = (source, float(elapsed))
      if key in self._entry_ids:
        raise ValueError(f"duplicate bank entry for {source!r} at {elapsed} seconds")
      source_profiles[source] = profile
      self._entry_ids[key] = entry_id
      self._entries.append((source, profile, float(elapsed)))
    self.source_names = tuple(sorted(source_profiles))
    self.profile_sources = {
      profile: tuple(s for s in self.source_names if source_profiles[s] == profile)
      for profile in ("nominal", "prepared")
    }
    if not all(self.profile_sources.values()):
      raise ValueError("bank must contain both nominal and prepared sources")
    for source in self.source_names:
      if any((source, elapsed) not in self._entry_ids for elapsed in (0.0, 3.0)):
        raise ValueError(f"source {source!r} must have both 0 s and 3 s entries")

    self.min_episodes_per_source = math.ceil(0.5 * num_envs / len(self.source_names))
    self.stage = 0
    self.promotions = 0
    self.ignored_stale_episodes = 0
    self.completed_windows = 0
    self.last_window: dict[str, Any] | None = None
    self._lifetime_attempts = dict.fromkeys(self.source_names, 0)
    self._lifetime_successes = dict.fromkeys(self.source_names, 0)
    self._window_attempts = dict.fromkeys(self.source_names, 0)
    self._window_successes = dict.fromkeys(self.source_names, 0)

  @property
  def prepared_start_elapsed_s(self) -> float:
    return (3.0, 0.0)[self.stage]

  def _assignment_contract(self) -> dict[str, Any]:
    return {
      "even_env_ids": "nominal",
      "odd_env_ids": "prepared",
      "source_cycle": "(env_id // 2) % len(sorted_profile_sources)",
      "profile_sources": {
        key: list(value) for key, value in self.profile_sources.items()
      },
    }

  def _configuration(self) -> dict[str, Any]:
    return {
      "success_threshold": 0.6,
      "min_episodes_per_source": self.min_episodes_per_source,
      "nominal_start_elapsed_s": 0.0,
      "prepared_start_levels_s": [3.0, 0.0],
      "window_policy": "clear after every complete per-source batch, including failed gates",
    }

  @staticmethod
  def _integer_vector(values: torch.Tensor, label: str) -> list[int]:
    if (
      not isinstance(values, torch.Tensor)
      or values.ndim != 1
      or values.dtype not in _INTEGER_DTYPES
    ):
      raise ValueError(f"{label} must be a one-dimensional integer tensor")
    return values.detach().cpu().tolist()

  def select(self, env_ids: torch.Tensor) -> torch.Tensor:
    """Return bank entry IDs without depending on call order or RNG state."""
    ids = self._integer_vector(env_ids, "env_ids")
    if any(index < 0 or index >= self.num_envs for index in ids):
      raise ValueError("env_ids are outside the configured environment range")
    selected = []
    for env_id in ids:
      profile = "nominal" if env_id % 2 == 0 else "prepared"
      sources = self.profile_sources[profile]
      source = sources[(env_id // 2) % len(sources)]
      elapsed = 0.0 if profile == "nominal" else self.prepared_start_elapsed_s
      selected.append(self._entry_ids[(source, elapsed)])
    return torch.tensor(selected, dtype=torch.long, device=env_ids.device)

  def observe(self, entry_ids: torch.Tensor, success: torch.Tensor) -> bool:
    """Record completed outcomes and return True only on a new promotion.

    Prepared 3 s episodes already in flight when promotion occurred are
    counted as ignored stale outcomes, not as evidence for the new level.
    Invalid entries raise before any state changes.
    """
    ids = self._integer_vector(entry_ids, "entry_ids")
    if (
      not isinstance(success, torch.Tensor)
      or success.ndim != 1
      or success.dtype != torch.bool
    ):
      raise ValueError("success must be a one-dimensional boolean tensor")
    if len(ids) != success.numel():
      raise ValueError("entry_ids and success must have equal lengths")
    outcomes = success.detach().cpu().tolist()
    accepted: list[tuple[str, bool]] = []
    stale = 0
    for entry_id, passed in zip(ids, outcomes, strict=True):
      if entry_id < 0 or entry_id >= len(self._entries):
        raise ValueError("entry_ids are outside the bank range")
      source, profile, elapsed = self._entries[entry_id]
      if profile == "prepared" and elapsed == 3.0 and self.stage == 1:
        stale += 1
        continue
      expected = 0.0 if profile == "nominal" else self.prepared_start_elapsed_s
      if elapsed != expected:
        raise ValueError(
          "completed entry does not belong to the active curriculum stage"
        )
      accepted.append((source, passed))
    self.ignored_stale_episodes += stale
    for source, passed in accepted:
      self._lifetime_attempts[source] += 1
      self._lifetime_successes[source] += int(passed)
      self._window_attempts[source] += 1
      self._window_successes[source] += int(passed)
    # Integer comparison makes the declared 3/5 gate exact. Every complete
    # decision batch is cleared, even when it fails, so critic warmup or an
    # old bad policy cannot permanently outweigh recent improvements.
    complete_window = bool(accepted) and all(
      self._window_attempts[source] >= self.min_episodes_per_source
      for source in self.source_names
    )
    promoted = False
    if complete_window:
      passed_gate = all(
        5 * self._window_successes[source] >= 3 * self._window_attempts[source]
        for source in self.source_names
      )
      promoted = self.stage == 0 and passed_gate
      self.last_window = {
        "stage": self.stage,
        "attempts": self._window_attempts.copy(),
        "successes": self._window_successes.copy(),
        "passed_gate": passed_gate,
        "promoted": promoted,
      }
      self.completed_windows += 1
      if promoted:
        self.stage = 1
        self.promotions += 1
      self._window_attempts = dict.fromkeys(self.source_names, 0)
      self._window_successes = dict.fromkeys(self.source_names, 0)
    return promoted

  def state_dict(self) -> dict[str, Any]:
    """Return independent JSON-serializable state, including source assignment."""
    return copy.deepcopy(
      {
        "contract": CONTRACT,
        "bank_metadata_sha256": self.bank_metadata_sha256,
        "num_envs": self.num_envs,
        "source_names": list(self.source_names),
        "source_assignment": self._assignment_contract(),
        "configuration": self._configuration(),
        "stage": self.stage,
        "promotions": self.promotions,
        "ignored_stale_episodes": self.ignored_stale_episodes,
        "completed_windows": self.completed_windows,
        "last_window": self.last_window,
        "lifetime_attempts": self._lifetime_attempts,
        "lifetime_successes": self._lifetime_successes,
        "window_attempts": self._window_attempts,
        "window_successes": self._window_successes,
      }
    )

  def load_state_dict(self, state: dict[str, Any]) -> None:
    """Restore matching state atomically; reject incompatible or corrupt state."""
    if not isinstance(state, dict) or set(state) != set(self.state_dict()):
      raise ValueError("curriculum state fields do not match the contract")
    expected = self.state_dict()
    for key in (
      "contract",
      "bank_metadata_sha256",
      "num_envs",
      "source_names",
      "source_assignment",
      "configuration",
    ):
      if state[key] != expected[key]:
        raise ValueError(f"curriculum state {key} does not match")
    stage = _nonnegative_int(state["stage"], "stage")
    promotions = _nonnegative_int(state["promotions"], "promotions")
    if stage not in (0, 1) or promotions != stage:
      raise ValueError("curriculum stage and promotion count are inconsistent")
    ignored = _nonnegative_int(
      state["ignored_stale_episodes"], "ignored_stale_episodes"
    )
    completed_windows = _nonnegative_int(
      state["completed_windows"], "completed_windows"
    )
    counts: dict[str, dict[str, int]] = {}
    for key in (
      "lifetime_attempts",
      "lifetime_successes",
      "window_attempts",
      "window_successes",
    ):
      values = state[key]
      if not isinstance(values, dict) or set(values) != set(self.source_names):
        raise ValueError(f"{key} must contain exactly the bank sources")
      counts[key] = {
        source: _nonnegative_int(values[source], f"{key}.{source}")
        for source in self.source_names
      }
    for source in self.source_names:
      la, ls, wa, ws = (
        counts[key][source]
        for key in (
          "lifetime_attempts",
          "lifetime_successes",
          "window_attempts",
          "window_successes",
        )
      )
      if ls > la or ws > wa or wa > la or ws > ls or wa - ws > la - ls:
        raise ValueError("curriculum success/attempt counts are inconsistent")
      if completed_windows == 0 and (wa != la or ws != ls):
        raise ValueError("first curriculum window must equal lifetime counts")
      if la - wa < completed_windows * self.min_episodes_per_source:
        raise ValueError("completed windows lack minimum earlier evidence")
      if stage == 1 and (
        not completed_windows or la - wa < self.min_episodes_per_source
      ):
        raise ValueError("promoted curriculum lacks minimum earlier evidence")
    last_window = state["last_window"]
    if completed_windows == 0:
      if last_window is not None:
        raise ValueError("curriculum has a last window without any completed window")
    else:
      if not isinstance(last_window, dict) or set(last_window) != {
        "stage",
        "attempts",
        "successes",
        "passed_gate",
        "promoted",
      }:
        raise ValueError("last_window fields do not match")
      previous_stage = _nonnegative_int(last_window["stage"], "last_window.stage")
      if previous_stage not in (0, 1) or previous_stage > stage:
        raise ValueError("last_window stage is inconsistent")
      for key in ("attempts", "successes"):
        values = last_window[key]
        if not isinstance(values, dict) or set(values) != set(self.source_names):
          raise ValueError(f"last_window.{key} must contain exactly the bank sources")
        for source, value in values.items():
          _nonnegative_int(value, f"last_window.{key}.{source}")
          if (
            value > counts[f"lifetime_{key}"][source] - counts[f"window_{key}"][source]
          ):
            raise ValueError("last_window exceeds completed lifetime evidence")
      if any(
        last_window["attempts"][s] < self.min_episodes_per_source
        or last_window["successes"][s] > last_window["attempts"][s]
        for s in self.source_names
      ):
        raise ValueError("last_window has inconsistent episode counts")
      passed = all(
        5 * last_window["successes"][s] >= 3 * last_window["attempts"][s]
        for s in self.source_names
      )
      if (
        type(last_window["passed_gate"]) is not bool
        or last_window["passed_gate"] != passed
      ):
        raise ValueError("last_window gate result does not match counts")
      if type(last_window["promoted"]) is not bool or last_window["promoted"] != (
        previous_stage == 0 and passed
      ):
        raise ValueError("last_window promotion result does not match counts")
      if previous_stage == 0 and stage != int(last_window["promoted"]):
        raise ValueError("last_window does not explain the active stage")
    if stage == 0 and ignored:
      raise ValueError("unpromoted curriculum cannot contain stale outcomes")
    self.stage, self.promotions, self.ignored_stale_episodes = (
      stage,
      promotions,
      ignored,
    )
    self.completed_windows, self.last_window = (
      completed_windows,
      copy.deepcopy(last_window),
    )
    self._lifetime_attempts = counts["lifetime_attempts"]
    self._lifetime_successes = counts["lifetime_successes"]
    self._window_attempts = counts["window_attempts"]
    self._window_successes = counts["window_successes"]
