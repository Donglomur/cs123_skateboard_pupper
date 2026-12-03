# Pupper on a skateboard

CS 123 (Stanford), Team 9. A Pupper v3 quadruped walks up to a skateboard,
mounts it, then rides and steers it. It rides in a *split stance*: the left
feet stand on the deck and the right feet push on the floor, as a person
kicks a scooter. The policies are trained with PPO in MuJoCo Warp (through
this fork of the course's `pupper-mjlab`) and run on the real robot from its
gamepad.

## Demo

| Mount (reference motion plus learned corrections) | Ride straight | Steer left |
| --- | --- | --- |
| ![Mount, mid-way](media/split_caster1_mount_corrected_v1_300.png) | ![Ride straight at 0.3 m/s](media/split_caster1_v19_straight_0.3ms_300.png) | ![Steer left, stick 0.5](media/split_caster1_v19_left_0.5_300.png) |
| [mp4](media/split_caster1_mount_corrected_v1.mp4) | [mp4](media/split_caster1_v19_straight_0.3ms.mp4) | [mp4](media/split_caster1_v19_left_0.5.mp4), [right turn mp4](media/split_caster1_v19_right_0.5.mp4) |

These are simulation clips. On the real board, the ride and steer policy
rides and steers in both directions on thin carpet tiles and on a polished
hard floor under gamepad control.

## Development stages

| Stage (simulation) | Clip |
| --- | --- |
| Balance with all four feet on the stock board | ![balance](media/centred_balance_v2_125.png) [mp4](media/centred_balance_v2.mp4) |
| First split-stance ride policy (v0) | ![ride v0](media/split_ride_v0_0.4ms_250.png) [mp4](media/split_ride_v0_0.4ms.mp4) |
| Ride v7: straight ride on the stock trucks | ![ride v7](media/split_ride_v7_0.3ms_250.png) [mp4](media/split_ride_v7_0.3ms.mp4) |
| Steer v2: carving on the stock trucks | ![steer v2](media/split_steer_v2_carve_left_0.3ms_250.png) [mp4](media/split_steer_v2_carve_left_0.3ms.mp4) |

Stock trucks turn too little under a 3 kg robot, so the final board replaces
the front truck with a single swivel caster. The policies in the Demo section
run on that board.

## Method

- **Split stance.** The left feet hold the deck and the right legs push on the
  floor, so the robot never steps on and off the board to push.
- **One front caster.** The front truck of a 23 inch mini cruiser is replaced
  by one swivel caster on the centre line, on a printed adapter; the stock rear
  truck stays and is kept loose. When the robot leans the deck, the rear truck
  steers and the caster follows. The model is `running_gear="front_caster_single"`
  in [`skateboard_constants.py`](../src/mjlab/asset_zoo/robots/mini_cruiser/skateboard_constants.py).
- **Ride and steer policy.** One policy maps a speed and yaw command and 20
  frames of proprioceptive history to 12 joint targets. Each simulated board
  draws its own wheel drag (carpet to hard floor), grip, deck height, truck
  stiffness, motor gains, start placement and shoves.
- **Mount.** A scripted 15 s reference motion (751 frames at 50 Hz) places the
  front left foot on the deck, steps the right feet in, then places the back
  left foot. A tracking policy initialised to reproduce the reference exactly
  learns corrections on top. Its randomisation starts where plain playback
  still mounts and widens only while enough episodes end mounted.
- **Deployment.** Each policy is exported as a `policy.json` that the robot's
  `neural_controller` loads, one per gamepad button.

Rewards, observations, randomisation ranges and results are in
[`TECHNICAL_APPENDIX.md`](TECHNICAL_APPENDIX.md).

## On the robot

| Button | What it does | Policy |
| --- | --- | --- |
| X | Walk up to the board. | The course's walking policy (not in this repo). |
| Circle | Mount: from a stand beside the board into the split stance. | `skate_mount_corrected_v1` |
| Square | Ride and steer: left stick for speed and turn. | `split_caster1_steer_v19` |
| Triangle | Ease the legs to the split stance and hold, after an e-stop. | Same JSON as square, with a fade-in that never ends. |

Board placement, the mount sequence and the e-stop reset are in
[`MOUNT_RUNBOOK.md`](MOUNT_RUNBOOK.md). Every policy file and its sim results
are listed in [`policies/README.md`](policies/README.md).

## Install

Needs Python 3.10 to 3.13. Training needs an NVIDIA GPU; a Mac (CPU) is enough
for the tests, the viewer, the evaluation tools and the exports. Clone this
repository and run from its root.

**uv (supported).** [uv](https://docs.astral.sh/uv/) reads `pyproject.toml`
and `uv.lock`:

```bash
uv sync
FORCE_CPU=1 uv run pytest tests/test_pupper_skate*.py -q
```

`FORCE_CPU=1` is for machines without an NVIDIA GPU.

**pip.** [`requirements.txt`](../requirements.txt) is exported from `uv.lock`
with pinned versions. It leaves out this package itself, so install that
without dependencies:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .
pip install pytest
FORCE_CPU=1 pytest tests/test_pupper_skate*.py -q
```

To refresh it after a dependency change:
`uv export --frozen --no-hashes --no-emit-project --no-dev -o requirements.txt`.

## Reproduce

Commands run from the repo root. Training runs log to `logs/rsl_rl/`.

**Train the ride and steer policy** (GPU). The Colab notebook
[`notebooks/CS123_Pupper_Skate.ipynb`](../notebooks/CS123_Pupper_Skate.ipynb)
does the same with a pass check at the end (set `TASK` in section 3). From a
shell:

```bash
uv run train Mjlab-SkateSplit-Steer-Caster1-Pupper-v3 \
  --env.scene.num-envs 4096 --agent.max-iterations 1500
```

The released v19 is 2500 iterations resumed from the stock-truck steer
policy.

**Train the mount corrections** (GPU). The actor starts as exact playback of
[`tricks/skate_mount.npz`](../src/mjlab/tasks/tracking/config/pupper/tricks/skate_mount.npz):

```bash
uv run train Mjlab-Tracking-SkateMount-Residual-Caster1-Pupper-v3 \
  --env.scene.num-envs 2048 --agent.max-iterations 1500
```

**Evaluate on CPU** with the saved policies:

```bash
# Watch the ride in the viewer
FORCE_CPU=1 uv run play Mjlab-SkateSplit-Steer-Caster1-Pupper-v3 \
  --checkpoint-file skateboard/policies/split_caster1_steer_v19_model_34495.pt \
  --num-envs 1

# Watch the mount in the viewer
FORCE_CPU=1 uv run play Mjlab-Tracking-SkateMount-Residual-Caster1-Pupper-v3 \
  --checkpoint-file skateboard/policies/skate_mount_corrected_v1_model_1499.pt \
  --num-envs 1

# Save a ride video and stills, turning left at stick 0.5
FORCE_CPU=1 uv run python skateboard/tools/render_policy.py \
  Mjlab-SkateSplit-Steer-Caster1-Pupper-v3 \
  skateboard/policies/split_caster1_steer_v19_max0.3_policy.json \
  out/v19_left.mp4 --speed 0.3 --yaw-rate 0.5

# Ride audit: 21 rows, each pinning one off-nominal condition (drag, placement, gains)
FORCE_CPU=1 uv run python skateboard/tools/ride_audit.py \
  Mjlab-SkateSplit-Steer-Caster1-Pupper-v3 \
  skateboard/policies/split_caster1_steer_v19_max0.3_policy.json --speed 0.3
```

**Export a policy JSON** for the robot:

```bash
# Ride and steer: speed clipped to 0 to 0.3 m/s, yaw to +-0.6, as v19's export
FORCE_CPU=1 uv run export-pupper-policy Mjlab-SkateSplit-Steer-Caster1-Pupper-v3 \
  --checkpoint-file skateboard/policies/split_caster1_steer_v19_model_34495.pt \
  --clip-vx "(0.0, 0.3)" --clip-wz "(-0.6, 0.6)" \
  --output split_caster1_steer_v19_max0.3_policy.json

# Mount: its own exporter, since the corrected actor has no observation normaliser
FORCE_CPU=1 uv run python skateboard/tools/export_mount_corrected.py \
  skateboard/policies/skate_mount_corrected_v1_model_1499.pt \
  skate_mount_corrected_v1_policy.json
```

Both exporters check that the JSON reproduces the trained actor's actions.
Putting a JSON on the robot uses the course's `pupper_gait_deploy` repo; the
mount steps are in [`MOUNT_RUNBOOK.md`](MOUNT_RUNBOOK.md).

## Repo map

| What | Where |
| --- | --- |
| Ride, steer and balance tasks: scene, rewards, terminations | [`src/mjlab/tasks/pupper_skate/`](../src/mjlab/tasks/pupper_skate/) |
| Mount tasks and the reference motion | [`src/mjlab/tasks/tracking/config/pupper/`](../src/mjlab/tasks/tracking/config/pupper/) (`skate_mount*`, `tricks/skate_mount.*`) |
| Board model | [`src/mjlab/asset_zoo/robots/mini_cruiser/`](../src/mjlab/asset_zoo/robots/mini_cruiser/) |
| Stance joint angles | `SKATE_*` in [`pupper_constants.py`](../src/mjlab/asset_zoo/robots/pupper_v3/pupper_constants.py) |
| Saved policies and their results | [`policies/`](policies/) |
| Sim clips and stills | [`media/`](media/) |
| Evaluation tools: render, gait check, ride audit, stance audit, run summary | [`tools/`](tools/) |
| Colab training notebook (generated by `tools/make_notebook.py`) | [`notebooks/CS123_Pupper_Skate.ipynb`](../notebooks/CS123_Pupper_Skate.ipynb) |
| Tests | `tests/test_pupper_skate*.py`, `tests/test_skate_*.py` |
| Robot procedure for the mount | [`MOUNT_RUNBOOK.md`](MOUNT_RUNBOOK.md) |

## Credits and licence

CS 123 (Stanford), Team 9. The board model follows the structure of HUSKY
(Han et al., [arXiv:2602.03205](https://arxiv.org/abs/2602.03205)); no HUSKY
code is included. Built on the course's `pupper-mjlab`, a fork of
[mjlab](https://github.com/mujocolab/mjlab), under the
[Apache License 2.0](../LICENSE).
