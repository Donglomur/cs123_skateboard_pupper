"""Export a corrected-mount checkpoint to the robot's trick JSON.

Uses the residual mount task's own runner (no observation normaliser), which the
stand-alone ``export_trick`` script cannot load.

  FORCE_CPU=1 uv run python skateboard/tools/export_mount_corrected.py CKPT OUT.json
"""

import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.pupper.export import json_forward
from mjlab.tasks.registry import load_rl_cfg
from mjlab.tasks.tracking.config.pupper.env_cfgs import pupper_tracking_env_cfg
from mjlab.tasks.tracking.config.pupper.export_trick import (
  export_trick_policy_from_env,
)
from mjlab.tasks.tracking.config.pupper.skate_mount_residual_rl import (
  SkateMountResidualRunner,
)

TASK = "Mjlab-Tracking-SkateMount-Residual-Caster1-Pupper-v3"
MOTION = "src/mjlab/tasks/tracking/config/pupper/tricks/skate_mount.npz"
ckpt, out = Path(sys.argv[1]), Path(sys.argv[2])
cfg = pupper_tracking_env_cfg(motion_file=str(Path(MOTION).resolve()), play=True)
cfg.scene.num_envs = 1
env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
wrapped = RslRlVecEnvWrapper(env)
runner = SkateMountResidualRunner(wrapped, asdict(load_rl_cfg(TASK)), device="cpu")
runner.load(str(ckpt), map_location="cpu")
policy = export_trick_policy_from_env(runner.alg.get_policy(), env, "skate_mount")
inference = runner.get_inference_policy(device="cpu")
wrapped.reset()
obs = wrapped.get_observations()
worst = 0.0
with torch.inference_mode():
  for _ in range(300):
    action = inference(obs)
    x = obs["actor"].detach().cpu().numpy()
    worst = max(
      worst, float(np.abs(json_forward(policy, x) - action.cpu().numpy()).max())
    )
    obs, *_ = wrapped.step(action)
assert worst < 1e-3, worst
out.write_text(json.dumps(policy))
print(f"wrote {out} parity {worst:.2e}")
