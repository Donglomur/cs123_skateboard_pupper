"""Deterministic bookkeeping for recorded caster reverse-start curricula.

The environment supplies completed episode outcomes measured by the unchanged
physical criteria. This module never inspects physics or changes those criteria.
Half of the environment IDs retain nominal full starts; the other half use
prepared-world suffixes, advancing through the bank's available starts only
after every source has sufficient successful episodes. Partial banks never
imply a full start. There is no sampling RNG to restore.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from typing import Any

import torch

CONTRACT = "caster_reverse_start_curriculum_v1"
CONTRACT_V2 = "caster_reverse_start_curriculum_v2"
BANK_CONTRACT_V2 = "caster_robust_entry_v2"
V2_START_LEVELS = (15.0, 12.0, 9.0, 6.0, 3.0, 0.0)
CONTRACT_PARTIAL = "caster_partial_reverse_start_curriculum_v1"
BANK_CONTRACT_PARTIAL = "caster_partial_reverse_entry_v1"
PARTIAL_START_LEVELS = (15.0, 12.5)
PARTIAL_START_TICKS = (780, 650)
_INTEGER_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)


def _nonnegative_int(value: Any, label: str) -> int:
  if isinstance(value, bool) or not isinstance(value, int) or value < 0:
    raise ValueError(f"{label} must be a nonnegative integer")
  return value


class ReverseStartCurriculum:
  """Assign fixed sources and promote only after completed per-source windows.

  ``bank_metadata['entries']`` contains dictionaries with ``source_name``,
  ``profile`` (nominal/prepared), and ``start_elapsed_s`` (0/3). Every source
  must have both starts. Entry IDs are their indices in that unchanged list.
  Explicit v2 banks instead declare all six15/12/9/6/3/0s levels and separate
  true source ``profile`` from ``curriculum_profile``. V2 outcomes require env
  IDs so the stage recorded at selection excludes stale nominal episodes too.
  Partial banks use the same episode bookkeeping under a distinct contract:
  nominal sources have only0s, and prepared sources declare15s or15/12.5s.
  Only levels available in every prepared source can become active stages.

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
    self.is_v2 = bank_metadata.get("contract") == BANK_CONTRACT_V2
    self.is_partial = bank_metadata.get("contract") == BANK_CONTRACT_PARTIAL
    self.requires_episode_tokens = self.is_v2 or self.is_partial
    self.start_levels = V2_START_LEVELS if self.is_v2 else (3.0, 0.0)
    self.contract = CONTRACT_V2 if self.is_v2 else CONTRACT
    if self.is_partial:
      ticks = bank_metadata.get("prepared_start_control_ticks")
      levels = bank_metadata.get("prepared_start_levels_s")
      if (
        not isinstance(ticks, list)
        or any(type(value) is not int for value in ticks)
        or tuple(ticks) not in (PARTIAL_START_TICKS[:1], PARTIAL_START_TICKS)
        or not isinstance(levels, list)
        or any(type(value) not in (float, int) for value in levels)
        or tuple(levels) != tuple(tick / 52 for tick in ticks)
      ):
        raise ValueError("partial bank must declare matching15 or15/12.5 starts/ticks")
      self.start_levels = tuple(tick / 52 for tick in ticks)
      self.contract = CONTRACT_PARTIAL
    if self.is_v2:
      levels = bank_metadata.get("prepared_start_levels_s")
      if (
        not isinstance(levels, list)
        or any(type(value) not in (float, int) for value in levels)
        or tuple(levels) != V2_START_LEVELS
      ):
        raise ValueError("v2 bank must explicitly declare recorded15/12/9/6/3/0 starts")
    self.bank_metadata_sha256 = hashlib.sha256(canonical.encode()).hexdigest()
    self._entries: list[tuple[str, str, float]] = []
    self._entry_ids: dict[tuple[str, float], int] = {}
    source_profiles: dict[str, str] = {}
    physical_profiles: dict[str, str] = {}
    for entry_id, entry in enumerate(entries):
      if not isinstance(entry, dict):
        raise ValueError(f"bank entry {entry_id} must be a dictionary")
      source, profile, elapsed = (
        entry.get(k) for k in ("source_name", "profile", "start_elapsed_s")
      )
      if not isinstance(profile, str):
        raise ValueError(f"bank entry {entry_id} has an invalid physical profile")
      physical_profile = profile
      if self.requires_episode_tokens:
        expected_role = {
          "nominal": "nominal",
          "prepared": "prepared",
          **({"prepared_contracted": "prepared"} if self.is_v2 else {}),
        }.get(profile)
        profile = entry.get("curriculum_profile")
        if expected_role is None or profile != expected_role:
          raise ValueError("curriculum_profile must preserve the true source profile")
      if not isinstance(source, str) or not source.strip():
        raise ValueError(f"bank entry {entry_id} needs a nonempty source_name")
      if profile not in ("nominal", "prepared"):
        raise ValueError(f"bank entry {entry_id} has an invalid profile")
      allowed_levels = (
        ((0.0,) if profile == "nominal" else PARTIAL_START_LEVELS)
        if self.is_partial
        else self.start_levels
      )
      if (
        isinstance(elapsed, bool)
        or not isinstance(elapsed, (int, float))
        or elapsed not in allowed_levels
      ):
        raise ValueError(f"bank entry {entry_id} must use a declared recorded start")
      if self.is_partial and (
        type(entry.get("start_control_tick")) is not int
        or entry["start_control_tick"] != elapsed * 52
      ):
        raise ValueError("partial entry control tick differs from its phase time")
      if source in source_profiles and source_profiles[source] != profile:
        raise ValueError(f"source {source!r} has inconsistent profiles")
      if source in physical_profiles and physical_profiles[source] != physical_profile:
        raise ValueError(f"source {source!r} has inconsistent physical profiles")
      key = (source, float(elapsed))
      if key in self._entry_ids:
        raise ValueError(f"duplicate bank entry for {source!r} at {elapsed} seconds")
      source_profiles[source] = profile
      physical_profiles[source] = physical_profile
      self._entry_ids[key] = entry_id
      self._entries.append((source, profile, float(elapsed)))
    self.source_names = tuple(sorted(source_profiles))
    self.profile_sources = {
      profile: tuple(s for s in self.source_names if source_profiles[s] == profile)
      for profile in ("nominal", "prepared")
    }
    if not all(self.profile_sources.values()):
      raise ValueError("bank must contain both nominal and prepared sources")
    if self.requires_episode_tokens and any(
      len(sources) > num_envs // 2 for sources in self.profile_sources.values()
    ):
      raise ValueError("environment assignment must cover every source in each role")
    if self.is_partial:
      self._validate_partial_availability(bank_metadata, source_profiles)
    for source in self.source_names:
      required_levels = (
        (0.0,)
        if self.is_partial and source_profiles[source] == "nominal"
        else self.start_levels
      )
      if any((source, elapsed) not in self._entry_ids for elapsed in required_levels):
        raise ValueError(f"source {source!r} must have every declared recorded start")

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
    self._promotion_history: list[dict[str, Any]] = []
    # Per-episode tokens are intentionally not checkpointed: resumed physics
    # starts fresh, and every selected row receives the restored active stage.
    self._episode_tokens: dict[int, tuple[int, int]] = {}

  def _validate_partial_availability(self, metadata, source_profiles) -> None:
    """Keep every declared world; unavailable suffixes constrain all stages."""
    sources = metadata.get("sources")
    if not isinstance(sources, dict) or set(sources) != set(self.source_names):
      raise ValueError("partial source inventory must match its entry worlds")
    common_ticks = set(PARTIAL_START_TICKS)
    for source in self.source_names:
      info = sources[source]
      if not isinstance(info, dict):
        raise ValueError("partial source metadata must be a dictionary")
      if source_profiles[source] == "nominal":
        ticks = info.get("available_start_control_ticks")
        if (
          not isinstance(ticks, list)
          or len(ticks) != 1
          or type(ticks[0]) is not int
          or ticks[0] != 0
        ):
          raise ValueError("nominal availability must declare only0")
        continue
      ticks = info.get("available_start_control_ticks")
      if (
        not isinstance(ticks, list)
        or any(type(value) is not int for value in ticks)
        or tuple(ticks) not in (PARTIAL_START_TICKS[:1], PARTIAL_START_TICKS)
      ):
        raise ValueError("prepared availability must declare780 or780/650")
      recorded = {
        int(elapsed * 52) for name, _profile, elapsed in self._entries if name == source
      }
      if recorded != set(ticks):
        raise ValueError("prepared available starts must match its actual entry rows")
      common_ticks.intersection_update(ticks)
    declared_ticks = metadata["prepared_start_control_ticks"]
    if declared_ticks != [tick for tick in PARTIAL_START_TICKS if tick in common_ticks]:
      raise ValueError(
        "partial active starts must equal every prepared world's intersection"
      )

  @property
  def prepared_start_elapsed_s(self) -> float:
    return self.start_levels[self.stage]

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
      "prepared_start_levels_s": list(self.start_levels),
      **(
        {
          "prepared_start_control_ticks": [
            int(level * 52) for level in self.start_levels
          ]
        }
        if self.is_partial
        else {}
      ),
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
      if self.requires_episode_tokens:
        self._episode_tokens[env_id] = (selected[-1], self.stage)
    return torch.tensor(selected, dtype=torch.long, device=env_ids.device)

  def observe(
    self,
    entry_ids: torch.Tensor,
    success: torch.Tensor,
    *,
    env_ids: torch.Tensor | None = None,
  ) -> bool:
    """Record completed outcomes and return True only on a new promotion.

    Token-based contracts ignore episodes in flight when promotion occurred,
    including unchanged nominal0s starts. Legacy v1 ignores old3s suffixes.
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
    rows: list[int] = []
    if self.requires_episode_tokens:
      if env_ids is None:
        raise ValueError("completed outcomes require selected environment IDs")
      rows = self._integer_vector(env_ids, "env_ids")
      if len(rows) != len(ids) or len(set(rows)) != len(rows):
        raise ValueError("outcomes require distinct matching environment IDs")
      if any(row not in self._episode_tokens for row in rows):
        raise ValueError("outcome lacks an active selected episode")
      if any(
        self._episode_tokens[row][0] != entry
        for row, entry in zip(rows, ids, strict=True)
      ):
        raise ValueError("outcome entry differs from its selected episode")
    accepted: list[tuple[str, bool]] = []
    stale = 0
    for position, (entry_id, passed) in enumerate(zip(ids, outcomes, strict=True)):
      if entry_id < 0 or entry_id >= len(self._entries):
        raise ValueError("entry_ids are outside the bank range")
      source, profile, elapsed = self._entries[entry_id]
      stale_episode = (
        self._episode_tokens[rows[position]][1] < self.stage
        if self.requires_episode_tokens
        else profile == "prepared" and elapsed == 3.0 and self.stage == 1
      )
      if stale_episode:
        stale += 1
        continue
      expected = 0.0 if profile == "nominal" else self.prepared_start_elapsed_s
      if elapsed != expected:
        raise ValueError(
          "completed entry does not belong to the active curriculum stage"
        )
      accepted.append((source, passed))
    for row in rows:
      del self._episode_tokens[row]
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
      promoted = self.stage < len(self.start_levels) - 1 and passed_gate
      self.last_window = {
        "stage": self.stage,
        "attempts": self._window_attempts.copy(),
        "successes": self._window_successes.copy(),
        "passed_gate": passed_gate,
        "promoted": promoted,
      }
      self.completed_windows += 1
      if promoted:
        if self.requires_episode_tokens:
          self._promotion_history.append(
            {
              "stage": self.stage,
              "window_index": self.completed_windows,
              "attempts": self._window_attempts.copy(),
              "successes": self._window_successes.copy(),
            }
          )
        self.stage += 1
        self.promotions += 1
      self._window_attempts = dict.fromkeys(self.source_names, 0)
      self._window_successes = dict.fromkeys(self.source_names, 0)
    return promoted

  def state_dict(self) -> dict[str, Any]:
    """Return independent JSON-serializable state, including source assignment."""
    return copy.deepcopy(
      {
        "contract": self.contract,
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
        **(
          {"promotion_history": self._promotion_history}
          if self.requires_episode_tokens
          else {}
        ),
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
    if stage not in range(len(self.start_levels)) or promotions != stage:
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
      if stage > 0 and (
        completed_windows < stage or la - wa < stage * self.min_episodes_per_source
      ):
        raise ValueError("promoted curriculum lacks minimum earlier evidence")
    if self.requires_episode_tokens and all(
      counts["window_attempts"][source] >= self.min_episodes_per_source
      for source in self.source_names
    ):
      raise ValueError("current window cannot already be a completed decision")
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
      if previous_stage not in range(len(self.start_levels)) or previous_stage > stage:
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
        previous_stage < len(self.start_levels) - 1 and passed
      ):
        raise ValueError("last_window promotion result does not match counts")
      if (
        self.requires_episode_tokens or previous_stage == 0
      ) and stage != previous_stage + int(last_window["promoted"]):
        raise ValueError("last_window does not explain the active stage")
    if stage == 0 and ignored:
      raise ValueError("unpromoted curriculum cannot contain stale outcomes")
    history = (
      self._validate_promotion_history(state, counts)
      if self.requires_episode_tokens
      else []
    )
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
    if self.requires_episode_tokens:
      self._promotion_history = history
      self._episode_tokens.clear()

  def _validate_promotion_history(self, state: dict, counts: dict) -> list[dict]:
    """Require a successful all-source window for every token-based transition."""
    history = state["promotion_history"]
    if not isinstance(history, list) or len(history) != state["stage"]:
      raise ValueError("promotion history must explain every stage transition")
    total_attempts = dict.fromkeys(self.source_names, 0)
    total_successes = dict.fromkeys(self.source_names, 0)
    previous_index = 0
    for stage, record in enumerate(history):
      if not isinstance(record, dict) or set(record) != {
        "stage",
        "window_index",
        "attempts",
        "successes",
      }:
        raise ValueError("invalid promotion history record")
      index = _nonnegative_int(record["window_index"], "promotion window_index")
      if (
        _nonnegative_int(record["stage"], "promotion stage") != stage
        or not previous_index < index <= state["completed_windows"]
      ):
        raise ValueError("promotion history stages/windows are inconsistent")
      previous_index = index
      for key in ("attempts", "successes"):
        if not isinstance(record[key], dict) or set(record[key]) != set(
          self.source_names
        ):
          raise ValueError("promotion history requires every source")
      for source in self.source_names:
        attempts = _nonnegative_int(record["attempts"][source], "promotion attempts")
        successes = _nonnegative_int(record["successes"][source], "promotion successes")
        if (
          attempts < self.min_episodes_per_source
          or successes > attempts
          or 5 * successes < 3 * attempts
        ):
          raise ValueError(
            "promotion history lacks a successful completed source window"
          )
        total_attempts[source] += attempts
        total_successes[source] += successes
      if index == state["completed_windows"]:
        last = state["last_window"]
        if not last["promoted"] or any(
          record[key] != last[key] for key in ("stage", "attempts", "successes")
        ):
          raise ValueError("promotion history disagrees with last completed window")
    last = state["last_window"]
    if (
      last
      and last["promoted"]
      and (not history or history[-1]["window_index"] != state["completed_windows"])
    ):
      raise ValueError("last promotion is absent from history")
    # A non-promoting last window is distinct from every promotion receipt;
    # its counts cannot reuse the same closed lifetime evidence.
    known_windows = len(history)
    if last and not last["promoted"]:
      known_windows += 1
      for source in self.source_names:
        total_attempts[source] += last["attempts"][source]
        total_successes[source] += last["successes"][source]
    other_windows = state["completed_windows"] - known_windows
    for source in self.source_names:
      attempts = counts["lifetime_attempts"][source] - counts["window_attempts"][source]
      successes = (
        counts["lifetime_successes"][source] - counts["window_successes"][source]
      )
      remaining_attempts = attempts - total_attempts[source]
      remaining_successes = successes - total_successes[source]
      if (
        remaining_attempts < other_windows * self.min_episodes_per_source
        or not 0 <= remaining_successes <= remaining_attempts
        or (other_windows == 0 and (remaining_attempts or remaining_successes))
      ):
        raise ValueError("promotion history exceeds completed lifetime evidence")
    return copy.deepcopy(history)
