"""Pupper v3 motion tracking (BeyondMimic) tasks.

    uv run train Mjlab-Tracking-Flat-Pupper-v3 --env.scene.num-envs 4096 \
        --env.commands.motion.motion-file path/to/your_trick.npz
    # or, from a motion uploaded with upload_motion.py:
    uv run train Mjlab-Tracking-Flat-Pupper-v3 --registry-name <entity>/mjlab/<trick>

Without a motion file it trains the worked example, tricks/sit.npz. Design
motions with motion_design.py (see tricks/sit.py).

    uv run train Mjlab-Tracking-SkateMount-Caster1-Pupper-v3 --env.scene.num-envs 4096

trains the skateboard mount (tricks/skate_mount.py) with the single-caster board
in the scene (see skate_mount_env_cfg.py).
"""

from pathlib import Path

from mjlab.tasks.registry import register_mjlab_task

from .env_cfgs import pupper_tracking_env_cfg
from .rl_cfg import pupper_tracking_ppo_runner_cfg
from .runner import PupperTrickRunner
from .skate_mount_env_cfg import pupper_skate_mount_tracking_env_cfg

DEFAULT_MOTION = str(Path(__file__).resolve().parent / "tricks" / "sit.npz")

register_mjlab_task(
  task_id="Mjlab-Tracking-Flat-Pupper-v3",
  env_cfg=pupper_tracking_env_cfg(motion_file=DEFAULT_MOTION),
  play_env_cfg=pupper_tracking_env_cfg(motion_file=DEFAULT_MOTION, play=True),
  rl_cfg=pupper_tracking_ppo_runner_cfg(),
  runner_cls=PupperTrickRunner,
)

register_mjlab_task(
  task_id="Mjlab-Tracking-SkateMount-Caster1-Pupper-v3",
  env_cfg=pupper_skate_mount_tracking_env_cfg(),
  play_env_cfg=pupper_skate_mount_tracking_env_cfg(play=True),
  rl_cfg=pupper_tracking_ppo_runner_cfg(),
  runner_cls=PupperTrickRunner,
)
