from mjlab.tasks.pupper.rl import PupperOnPolicyRunner
from mjlab.tasks.pupper_gait.rl_cfg import pupper_gait_ppo_runner_cfg
from mjlab.tasks.pupper_skate.pupper_skate_env_cfg import (
  pupper_skate_balance_env_cfg,
  pupper_skate_ride_env_cfg,
)
from mjlab.tasks.pupper_skate.pupper_skate_mount_env_cfg import (
  CASTER1_MOUNT_WIDE2_BOARD_DY,
  pupper_skate_mount_caster1_env_cfg,
  pupper_skate_mount_one_foot_mix_caster1_env_cfg,
  pupper_skate_mount_settle_wide_caster1_env_cfg,
)
from mjlab.tasks.pupper_skate.pupper_skate_split_env_cfg import (
  pupper_skate_split_back_carve_env_cfg,
  pupper_skate_split_back_env_cfg,
  pupper_skate_split_balance_env_cfg,
  pupper_skate_split_caster1_robust_env_cfg,
  pupper_skate_split_caster_back_carve_env_cfg,
  pupper_skate_split_caster_env_cfg,
  pupper_skate_split_caster_ramp_env_cfg,
  pupper_skate_split_course_env_cfg,
  pupper_skate_split_grip_env_cfg,
  pupper_skate_split_hold_env_cfg,
  pupper_skate_split_ramp_env_cfg,
  pupper_skate_split_ride_env_cfg,
  pupper_skate_split_steer_env_cfg,
)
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

register_mjlab_task(
  task_id="Mjlab-SkateSplit-Steer-Long-Pupper-v3",
  env_cfg=pupper_skate_split_course_env_cfg(),
  play_env_cfg=pupper_skate_split_course_env_cfg(play=True),
  rl_cfg=_skate_runner_cfg(),
  runner_cls=PupperOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-SkateSplit-Steer-Slope-Pupper-v3",
  env_cfg=pupper_skate_split_course_env_cfg(slope=True),
  play_env_cfg=pupper_skate_split_course_env_cfg(play=True, slope=True),
  rl_cfg=_skate_runner_cfg(),
  runner_cls=PupperOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-SkateSplit-Steer-Back-Pupper-v3",
  env_cfg=pupper_skate_split_back_env_cfg(),
  play_env_cfg=pupper_skate_split_back_env_cfg(play=True),
  rl_cfg=_skate_runner_cfg(),
  runner_cls=PupperOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-SkateSplit-Steer-Grip-Pupper-v3",
  env_cfg=pupper_skate_split_grip_env_cfg(),
  play_env_cfg=pupper_skate_split_grip_env_cfg(play=True),
  rl_cfg=_skate_runner_cfg(),
  runner_cls=PupperOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-SkateSplit-Steer-Ramp-Pupper-v3",
  env_cfg=pupper_skate_split_ramp_env_cfg(),
  play_env_cfg=pupper_skate_split_ramp_env_cfg(play=True),
  rl_cfg=_skate_runner_cfg(),
  runner_cls=PupperOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-SkateSplit-Steer-Back-Carve-Pupper-v3",
  env_cfg=pupper_skate_split_back_carve_env_cfg(),
  play_env_cfg=pupper_skate_split_back_carve_env_cfg(play=True),
  rl_cfg=_skate_runner_cfg(),
  runner_cls=PupperOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-SkateSplit-Steer-Hold-Pupper-v3",
  env_cfg=pupper_skate_split_hold_env_cfg(),
  play_env_cfg=pupper_skate_split_hold_env_cfg(play=True),
  rl_cfg=_skate_runner_cfg(),
  runner_cls=PupperOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-SkateSplit-Steer-Caster4-Pupper-v3",
  env_cfg=pupper_skate_split_caster_env_cfg(layout="four"),
  play_env_cfg=pupper_skate_split_caster_env_cfg(play=True, layout="four"),
  rl_cfg=_skate_runner_cfg(),
  runner_cls=PupperOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-SkateSplit-Steer-CasterFront-Pupper-v3",
  env_cfg=pupper_skate_split_caster_env_cfg(layout="front"),
  play_env_cfg=pupper_skate_split_caster_env_cfg(play=True, layout="front"),
  rl_cfg=_skate_runner_cfg(),
  runner_cls=PupperOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-SkateSplit-Steer-Back-Carve-CasterFront-Pupper-v3",
  env_cfg=pupper_skate_split_caster_back_carve_env_cfg(),
  play_env_cfg=pupper_skate_split_caster_back_carve_env_cfg(play=True),
  rl_cfg=_skate_runner_cfg(),
  runner_cls=PupperOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-SkateSplit-Steer-Hold-Ramp-CasterFront-Pupper-v3",
  env_cfg=pupper_skate_split_caster_ramp_env_cfg(),
  play_env_cfg=pupper_skate_split_caster_ramp_env_cfg(play=True),
  rl_cfg=_skate_runner_cfg(),
  runner_cls=PupperOnPolicyRunner,
)

# The board as built: one swivel caster at the front, the stock rear truck.
register_mjlab_task(
  task_id="Mjlab-SkateSplit-Steer-Caster1-Pupper-v3",
  env_cfg=pupper_skate_split_caster_env_cfg(layout="single"),
  play_env_cfg=pupper_skate_split_caster_env_cfg(play=True, layout="single"),
  rl_cfg=_skate_runner_cfg(),
  runner_cls=PupperOnPolicyRunner,
)

# The same, with a wider hand placement and harder shoves in training.
register_mjlab_task(
  task_id="Mjlab-SkateSplit-Steer-Caster1-Robust-Pupper-v3",
  env_cfg=pupper_skate_split_caster1_robust_env_cfg(),
  play_env_cfg=pupper_skate_split_caster1_robust_env_cfg(play=True),
  rl_cfg=_skate_runner_cfg(),
  runner_cls=PupperOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-SkateSplit-Steer-Back-Carve-Caster1-Pupper-v3",
  env_cfg=pupper_skate_split_caster_back_carve_env_cfg(layout="single"),
  play_env_cfg=pupper_skate_split_caster_back_carve_env_cfg(play=True, layout="single"),
  rl_cfg=_skate_runner_cfg(),
  runner_cls=PupperOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-SkateSplit-Steer-Hold-Ramp-Caster1-Pupper-v3",
  env_cfg=pupper_skate_split_caster_ramp_env_cfg(layout="single"),
  play_env_cfg=pupper_skate_split_caster_ramp_env_cfg(play=True, layout="single"),
  rl_cfg=_skate_runner_cfg(),
  runner_cls=PupperOnPolicyRunner,
)


def _mount_runner_cfg(stage: int):
  """PR #1's mount runner settings, one log dir per stage, on Caster1.

  The PR registers its contract-3 stages with MountOnPolicyRunner and
  MountRunnerCfg; at their defaults those add nothing to PupperOnPolicyRunner
  for these tasks, so the stock runner and cfg carry the PR's values.
  """
  cfg = _skate_runner_cfg()
  cfg.experiment_name = (
    "pupper_skate_mount_settle_caster1",
    "pupper_skate_mount_one_foot_caster1",
    "pupper_skate_mount_caster1",
  )[stage]
  cfg.algorithm.gamma = 0.99
  assert cfg.actor.distribution_cfg is not None
  cfg.actor.distribution_cfg["init_std"] = 0.35
  return cfg


# Mount reverse curriculum (PR #1) on the single front caster board: settle on
# the board, place the second left foot, then mount from the floor. Train each
# stage from the one before's checkpoint.
for _stage, _task in enumerate(
  (
    "Mjlab-SkateSplit-MountSettle-Caster1-Pupper-v3",
    "Mjlab-SkateSplit-MountOneFoot-Caster1-Pupper-v3",
    "Mjlab-SkateSplit-Mount-Caster1-Pupper-v3",
  )
):
  register_mjlab_task(
    task_id=_task,
    env_cfg=pupper_skate_mount_caster1_env_cfg(stage=_stage),
    play_env_cfg=pupper_skate_mount_caster1_env_cfg(play=True, stage=_stage),
    rl_cfg=_mount_runner_cfg(_stage),
    runner_cls=PupperOnPolicyRunner,
  )

# Between the settle and one-foot stages on the single-caster board: the settle
# start with the board up to 4 cm further out (the one-foot start's is 6.9 cm).
# Resume it from the settle run; the one-foot stage then resumes from it.
_wide_runner_cfg = _mount_runner_cfg(0)
_wide_runner_cfg.experiment_name = "pupper_skate_mount_settle_wide_caster1"
register_mjlab_task(
  task_id="Mjlab-SkateSplit-MountSettleWide-Caster1-Pupper-v3",
  env_cfg=pupper_skate_mount_settle_wide_caster1_env_cfg(),
  play_env_cfg=pupper_skate_mount_settle_wide_caster1_env_cfg(play=True),
  rl_cfg=_wide_runner_cfg,
  runner_cls=PupperOnPolicyRunner,
)

# The second wide bridge (board 3 to 7 cm out), then the one-foot stage with
# half its starts the 6 cm wide settle start. Each resumes from the one before.
_wide2_runner_cfg = _mount_runner_cfg(0)
_wide2_runner_cfg.experiment_name = "pupper_skate_mount_settle_wide2_caster1"
register_mjlab_task(
  task_id="Mjlab-SkateSplit-MountSettleWide2-Caster1-Pupper-v3",
  env_cfg=pupper_skate_mount_settle_wide_caster1_env_cfg(
    board_dy=CASTER1_MOUNT_WIDE2_BOARD_DY
  ),
  play_env_cfg=pupper_skate_mount_settle_wide_caster1_env_cfg(
    play=True, board_dy=CASTER1_MOUNT_WIDE2_BOARD_DY
  ),
  rl_cfg=_wide2_runner_cfg,
  runner_cls=PupperOnPolicyRunner,
)
_mix_runner_cfg = _mount_runner_cfg(1)
_mix_runner_cfg.experiment_name = "pupper_skate_mount_one_foot_mix_caster1"
register_mjlab_task(
  task_id="Mjlab-SkateSplit-MountOneFootMix-Caster1-Pupper-v3",
  env_cfg=pupper_skate_mount_one_foot_mix_caster1_env_cfg(),
  play_env_cfg=pupper_skate_mount_one_foot_mix_caster1_env_cfg(play=True),
  rl_cfg=_mix_runner_cfg,
  runner_cls=PupperOnPolicyRunner,
)
