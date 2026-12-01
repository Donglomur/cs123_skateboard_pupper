"""A separately versioned reference-plus-residual full-floor mounting task."""

from __future__ import annotations

import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.tasks.pupper_skate.mdp.mount_reference import (
  MountReferenceActionCfg,
  mount_reference_action_rate_l2,
  mount_reference_actor_obs,
  mount_reference_critic_state,
)
from mjlab.tasks.pupper_skate.pupper_skate_mount_env_cfg import (
  pupper_skate_mount_env_cfg,
)


def pupper_skate_mount_reference_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Retain mount physics, goal and rewards; change the explicit actor/action contract."""
  cfg = pupper_skate_mount_env_cfg(play=play, stage=2)
  # The one-shot phase defines a finite 15 s task. Do not bootstrap a timeout
  # as though the reference were an infinite stationary locomotion process.
  cfg.is_finite_horizon = True
  original = cfg.actions["joint_pos"]
  fields = {
    field.name: getattr(original, field.name) for field in dataclasses.fields(original)
  }
  cfg.actions["joint_pos"] = MountReferenceActionCfg(**fields)
  actor = cfg.observations["actor"].terms["policy"]
  actor.func = mount_reference_actor_obs
  keep = {"command_name", "add_noise", "noise", "asset_cfg", "imu_latency_distribution"}
  actor.params = {name: value for name, value in actor.params.items() if name in keep}
  actor.params["mount_reference"] = True
  cfg.observations["critic"].terms["reference_state"] = ObservationTermCfg(
    func=mount_reference_critic_state
  )
  # Raw policy outputs are residuals now. Preserve the existing penalty's
  # physical-command meaning and weight rather than penalizing residuals alone.
  cfg.rewards["action_rate_l2"].func = mount_reference_action_rate_l2
  return cfg
