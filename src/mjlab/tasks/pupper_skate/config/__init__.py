from mjlab.tasks.pupper.rl import PupperOnPolicyRunner
from mjlab.tasks.pupper_gait.rl_cfg import pupper_gait_ppo_runner_cfg
from mjlab.tasks.pupper_skate.board_aware_rl import (
  BoardAwareMountOnPolicyRunner,
  board_aware_mount_runner_cfg,
)
from mjlab.tasks.pupper_skate.pupper_skate_env_cfg import (
  pupper_skate_balance_env_cfg,
  pupper_skate_ride_env_cfg,
)
from mjlab.tasks.pupper_skate.pupper_skate_mount_board_env_cfg import (
  pupper_skate_mount_board_env_cfg,
)
from mjlab.tasks.pupper_skate.pupper_skate_mount_env_cfg import (
  pupper_skate_mount_env_cfg,
)
from mjlab.tasks.pupper_skate.pupper_skate_mount_reference_env_cfg import (
  pupper_skate_mount_reference_env_cfg,
)
from mjlab.tasks.pupper_skate.pupper_skate_split_env_cfg import (
  pupper_skate_split_balance_env_cfg,
  pupper_skate_split_ride_env_cfg,
  pupper_skate_split_steer_env_cfg,
)
from mjlab.tasks.pupper_skate.rl import MountOnPolicyRunner, MountRunnerCfg
from mjlab.tasks.registry import register_mjlab_task


def _skate_runner_cfg():
  """Separate experiment dir so skate runs do not land among the gait runs."""
  cfg = pupper_gait_ppo_runner_cfg()
  cfg.experiment_name = "pupper_skate"
  return cfg


register_mjlab_task(
  task_id="Mjlab-Skate-Balance-Pupper-v3",
  env_cfg=pupper_skate_balance_env_cfg(),
  play_env_cfg=pupper_skate_balance_env_cfg(play=True),
  rl_cfg=_skate_runner_cfg(),
  runner_cls=PupperOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Skate-Ride-Pupper-v3",
  env_cfg=pupper_skate_ride_env_cfg(),
  play_env_cfg=pupper_skate_ride_env_cfg(play=True),
  rl_cfg=_skate_runner_cfg(),
  runner_cls=PupperOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-SkateSplit-Balance-Pupper-v3",
  env_cfg=pupper_skate_split_balance_env_cfg(),
  play_env_cfg=pupper_skate_split_balance_env_cfg(play=True),
  rl_cfg=_skate_runner_cfg(),
  runner_cls=PupperOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-SkateSplit-Ride-Pupper-v3",
  env_cfg=pupper_skate_split_ride_env_cfg(),
  play_env_cfg=pupper_skate_split_ride_env_cfg(play=True),
  rl_cfg=_skate_runner_cfg(),
  runner_cls=PupperOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-SkateSplit-Steer-Pupper-v3",
  env_cfg=pupper_skate_split_steer_env_cfg(),
  play_env_cfg=pupper_skate_split_steer_env_cfg(play=True),
  rl_cfg=_skate_runner_cfg(),
  runner_cls=PupperOnPolicyRunner,
)


def _mount_runner_cfg(stage: int) -> MountRunnerCfg:
  """Separate logs and a less noisy start for the multi-step mounting skill."""
  cfg = MountRunnerCfg(**vars(_skate_runner_cfg()))
  cfg.experiment_name = (
    "pupper_skate_mount_settle",
    "pupper_skate_mount_one_foot",
    "pupper_skate_mount",
  )[stage]
  cfg.algorithm.gamma = 0.99
  assert cfg.actor.distribution_cfg is not None
  cfg.actor.distribution_cfg["init_std"] = 0.35
  return cfg


for _stage, _task in enumerate(
  (
    "Mjlab-SkateSplit-MountSettle-Pupper-v3",
    "Mjlab-SkateSplit-MountOneFoot-Pupper-v3",
    "Mjlab-SkateSplit-Mount-Pupper-v3",
  )
):
  register_mjlab_task(
    task_id=_task,
    env_cfg=pupper_skate_mount_env_cfg(stage=_stage),
    play_env_cfg=pupper_skate_mount_env_cfg(play=True, stage=_stage),
    rl_cfg=_mount_runner_cfg(_stage),
    runner_cls=MountOnPolicyRunner,
  )


def _mount_reference_runner_cfg() -> MountRunnerCfg:
  cfg = _mount_runner_cfg(2)
  cfg.experiment_name = "pupper_skate_mount_reference"
  cfg.initialize_zero_residual = True
  assert cfg.actor.distribution_cfg is not None
  cfg.actor.distribution_cfg["init_std"] = 0.03
  return cfg


register_mjlab_task(
  task_id="Mjlab-SkateSplit-MountReference-Pupper-v3",
  env_cfg=pupper_skate_mount_reference_env_cfg(),
  play_env_cfg=pupper_skate_mount_reference_env_cfg(play=True),
  rl_cfg=_mount_reference_runner_cfg(),
  runner_cls=MountOnPolicyRunner,
)


for _board_stage, _board_task in (
  ("settle_fixed", "Mjlab-SkateSplit-MountBoardSettle-Pupper-v3"),
  ("one_foot_fixed", "Mjlab-SkateSplit-MountBoardOneFoot-Pupper-v3"),
  ("floor_fixed", "Mjlab-SkateSplit-MountBoardFixed-Pupper-v3"),
  ("floor_free", "Mjlab-SkateSplit-MountBoard-Pupper-v3"),
):
  register_mjlab_task(
    task_id=_board_task,
    env_cfg=pupper_skate_mount_board_env_cfg(stage=_board_stage),
    play_env_cfg=pupper_skate_mount_board_env_cfg(play=True, stage=_board_stage),
    rl_cfg=board_aware_mount_runner_cfg(_board_stage),
    runner_cls=BoardAwareMountOnPolicyRunner,
  )
