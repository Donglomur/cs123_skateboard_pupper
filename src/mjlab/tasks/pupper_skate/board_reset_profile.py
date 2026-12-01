"""Pure, versioned reset-mixture selection; absent metadata remains legacy."""

from __future__ import annotations

import copy

RESET_PROFILE_NAME = "near_goal_80_10_10_v1"
REHEARSAL_PROFILE_NAMES = (
  "floor_rehearsal_10_10_80_v1",
  "floor_rehearsal_20_10_70_v1",
)
_PROFILE_PROBABILITIES = {
  RESET_PROFILE_NAME: (0.8, 0.1, 0.1),
  REHEARSAL_PROFILE_NAMES[0]: (0.1, 0.1, 0.8),
  REHEARSAL_PROFILE_NAMES[1]: (0.2, 0.1, 0.7),
}


def profile_names() -> tuple[str, ...]:
  """Supported exact recipes; listing one does not select an experiment."""
  return tuple(_PROFILE_PROBABILITIES)


def reset_profile(name: str = RESET_PROFILE_NAME) -> dict:
  """Return an exact free-board mixture; the default remains near-goal."""
  if type(name) is not str or name not in _PROFILE_PROBABILITIES:
    raise ValueError("Unknown or changed board mounting reset profile")
  return {
    "schema_version": 1,
    "name": name,
    "reset_labels": [0, 1, 2],
    "probabilities": list(_PROFILE_PROBABILITIES[name]),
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
  if not isinstance(value, dict):
    raise ValueError("Unknown or changed board mounting reset profile")
  expected = reset_profile(value.get("name"))
  if not _exact(value, expected):
    raise ValueError("Unknown or changed board mounting reset profile")
  return copy.deepcopy(expected)
