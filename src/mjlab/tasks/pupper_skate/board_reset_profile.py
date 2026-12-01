"""Pure, versioned reset-mixture selection; absent metadata remains legacy."""

from __future__ import annotations

import copy

RESET_PROFILE_NAME = "near_goal_80_10_10_v1"


def reset_profile() -> dict:
  """Return the exact selected free-board near-goal acquisition mixture."""
  return {
    "schema_version": 1,
    "name": RESET_PROFILE_NAME,
    "reset_labels": [0, 1, 2],
    "probabilities": [0.8, 0.1, 0.1],
    "stage": "floor_free",
    "free_board": True,
    "legacy_default_unchanged": True,
    "explicit_profile_native_provenance": True,
    "preempt_resume_requires_exact_profile": True,
    "export_preserves_training_profile_without_modifying_evaluation_reset": True,
  }


def _exact(value: object, expected: object) -> bool:
  if type(value) is not type(expected):
    return False
  if isinstance(expected, dict):
    return value.keys() == expected.keys() and all(  # type: ignore[union-attr]
      _exact(value[key], item)
      for key, item in expected.items()  # type: ignore[index]
    )
  if isinstance(expected, list):
    return len(value) == len(expected) and all(  # type: ignore[arg-type]
      _exact(left, right)
      for left, right in zip(value, expected, strict=True)  # type: ignore[arg-type]
    )
  return value == expected


def validate_reset_profile(value: object) -> dict | None:
  """Reject altered probabilities, stage labels, types, or extra metadata."""
  if value is None:
    return None
  expected = reset_profile()
  if not _exact(value, expected):
    raise ValueError("Unknown or changed board mounting reset profile")
  return copy.deepcopy(expected)
