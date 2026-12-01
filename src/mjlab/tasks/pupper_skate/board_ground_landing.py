"""Exact, training-only first-event ground-foot landing recipe.

Targets are the full-precision saved canonical FR/BR positions, expressed in
the articulated deck body's frame. Runtime tensors cast these constants to
the simulation buffer dtype (float32 in the selected study).
"""

from __future__ import annotations

import copy

OBJECTIVE_VERSION = "physical_readiness_first_ground_landing_v2"
FOOT_ORDER = ("FR", "BR")
FOOT_SITE_NAMES = ("leg_front_r_3_foot_site", "leg_back_r_3_foot_site")
FOOT_TARGET_XY_M = (
  (0.07595416091611859, -0.23546657859375608),
  (-0.07405522741767787, -0.2241114542525765),
)
TARGET_SOURCE_SHA256 = (
  "d9a7bf6e9509c67048c0dd66c753dc5cb861a28c9db7fe9b1482404740262e7e"
)
FOOT_REWARD_WEIGHT = 2.0
FOOT_SIGMA_M = 0.02
FOOT_DWELL_S = 1.0
FOOT_MAX_NORM_M = 0.01
INCOMPATIBLE_TERM = "incompatible_first_handoff"


def ground_landing_objective() -> dict:
  """Return the single selected v2 recipe; no tunable implicit defaults."""
  # Local import allows the provenance validator to dispatch back to this
  # module without a module-initialization cycle.
  from mjlab.tasks.pupper_skate.board_aware_objective import readiness_objective

  value = readiness_objective(2.0)
  value.update(
    version=OBJECTIVE_VERSION,
    success="foot_dwell_already_complete_at_first_original_eligible_event",
    ground_foot_order=list(FOOT_ORDER),
    ground_foot_site_names=list(FOOT_SITE_NAMES),
    ground_foot_frame="articulated_deck_body",
    ground_foot_target_xy_m=[list(row) for row in FOOT_TARGET_XY_M],
    ground_foot_target_source_sha256=TARGET_SOURCE_SHA256,
    ground_foot_target_source="canonical.feet_deck_frame_m[[0,2],:2]",
    ground_foot_runtime_cast="simulation_buffer_dtype_float32_in_selected_study",
    ground_foot_reward_weight=FOOT_REWARD_WEIGHT,
    ground_foot_sigma_m=FOOT_SIGMA_M,
    ground_foot_reward=("lambda*stable*exp(-mean_FR_BR(sum_XY(error^2))/(2*sigma^2))"),
    ground_foot_max_norm_m=FOOT_MAX_NORM_M,
    ground_foot_dwell_s=FOOT_DWELL_S,
    ground_foot_dwell_requires=(
      "physical_stable_and_native_equivalent_readiness_and_no_current_failure"
    ),
    first_event="first_original_physical_1.5s_and_readiness_1s_eligible_event",
    incompatible_term=INCOMPATIBLE_TERM,
    incompatible_outcome="terminal_no_success_bonus_no_extra_penalty",
    positive_dense_bound_per_s=36.0,
    no_linger_proof_claim=True,
    deployment_guard_changed=False,
  )
  return value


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


def validate_ground_landing_objective(value: object) -> dict:
  expected = ground_landing_objective()
  if not _exact(value, expected):
    raise ValueError("Unknown or changed first-event ground landing objective recipe")
  return copy.deepcopy(expected)
