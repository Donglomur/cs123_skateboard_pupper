from mjlab.tasks.pupper.rl import PupperOnPolicyRunner
from mjlab.tasks.pupper_gait.rl_cfg import pupper_gait_ppo_runner_cfg
from mjlab.tasks.pupper_skate.pupper_skate_env_cfg import (
  pupper_skate_balance_env_cfg,
  pupper_skate_ride_env_cfg,
)
from mjlab.tasks.pupper_skate.pupper_skate_split_env_cfg import (
  pupper_skate_split_back_carve_env_cfg,
  pupper_skate_split_back_env_cfg,
  pupper_skate_split_balance_env_cfg,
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
