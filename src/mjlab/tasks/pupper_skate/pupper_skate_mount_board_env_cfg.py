"""Board-aware mounting with explicitly selected reverse-curriculum stages."""

from __future__ import annotations

import dataclasses
import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.tasks.pupper_skate.mdp.mount_curriculum import (
  board_mount_alignment,
  board_mount_joint_margin,
  get_board_mount_stage,
  get_fixed_mount_board_spec,
  reset_board_mount_layout,
)
from mjlab.tasks.pupper_skate.pupper_skate_mount_env_cfg import (
  pupper_skate_mount_env_cfg,
)


def pupper_skate_mount_board_env_cfg(
  play: bool = False,
  stage: str = "floor_free",
  easier_start_fraction: float = 0.0,
) -> ManagerBasedRlEnvCfg:
  """Build one fixed/free stage with the shared 67 x 4 feedback interface.

  Stage advancement belongs to explicit checkpointed training orchestration.
  The final physical audit uses floor_free without easier-start mixing. The
  actor currently receives simulator board/contact measurements; this does not
  establish an onboard estimator or qualify the policy for physical hardware.
  """
  from mjlab.tasks.pupper_skate.mdp.mount_board_aware import (
    BoardAwareMountActionCfg,
    mount_board_aware_action_rate_l2,
    mount_board_aware_actor_obs,
  )

  descriptor = get_board_mount_stage(stage)
  if not math.isfinite(easier_start_fraction) or not 0 <= easier_start_fraction <= 1:
    raise ValueError("easier_start_fraction must be finite and in [0, 1]")
  cfg = pupper_skate_mount_env_cfg(play=play, stage=descriptor.reset_stage)
  inherited_actor_params = cfg.observations["actor"].terms["policy"].params
  cfg.is_finite_horizon = True
  if descriptor.fixed_board:
    cfg.scene.entities["board"].spec_fn = get_fixed_mount_board_spec
  cfg.events["reset_mount"] = EventTermCfg(
    func=reset_board_mount_layout,
    mode="reset",
    params={
      "curriculum_stage": descriptor.name,
      "easier_start_fraction": easier_start_fraction,
    },
  )
  original = cfg.actions["joint_pos"]
  cfg.actions["joint_pos"] = BoardAwareMountActionCfg(
    **{
      field.name: getattr(original, field.name)
      for field in dataclasses.fields(original)
    }
  )
  cfg.observations["actor"] = ObservationGroupCfg(
    terms={
      "policy": ObservationTermCfg(
        func=mount_board_aware_actor_obs,
        params={
          "add_noise": True,
          "board_aware_mount": True,
          "imu_latency_distribution": inherited_actor_params[
            "imu_latency_distribution"
          ],
        },
      )
    },
    history_length=4,
    flatten_history_dim=True,
    concatenate_terms=True,
    # The provider owns noise and IMU latency, including during evaluation.
    # Observation-manager corruption would be a second independent mechanism.
    enable_corruption=False,
  )
  cfg.rewards["action_rate_l2"].func = mount_board_aware_action_rate_l2
  cfg.rewards["board_mount_alignment"] = RewardTermCfg(
    func=board_mount_alignment, weight=2.0
  )
  cfg.rewards["board_mount_joint_margin"] = RewardTermCfg(
    func=board_mount_joint_margin, weight=-1.0, params={"margin_rad": 0.02}
  )
  # Positive dense rewards are bounded by 14/s. At dt=.02 and gamma=.99,
  # their infinite-horizon upper bound is 28, below the completion bonus50.
  # The training entrypoint installs actual-q hard-limit failure before success.
  return cfg
