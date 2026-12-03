# Pupper on a skateboard

CS 123 final project, Team 9 (Stanford). A Pupper v3 quadruped walks up to a
skateboard, steps onto it, then rides and steers it. It rides in a "split
stance": the left feet stand on the deck and the right feet push on the floor,
like a person kicking a scooter. Every policy is trained in simulation
(MuJoCo Warp, through this fork of the course's `pupper-mjlab` repo) and runs
on the real robot from its gamepad. We wanted to see how far sim-trained
policies carry a small legged robot through a task with a second moving body
underneath it.

## Demo

| Mount (scripted motion plus learned corrections) | Ride straight (steer v19) | Steer left (steer v19) |
| --- | --- | --- |
| ![Mount, mid-way](media/split_caster1_mount_corrected_v1_300.png) | ![Ride straight at 0.3 m/s](media/split_caster1_v19_straight_0.3ms_300.png) | ![Steer left, stick 0.5](media/split_caster1_v19_left_0.5_300.png) |
| [mp4](media/split_caster1_mount_corrected_v1.mp4) | [mp4](media/split_caster1_v19_straight_0.3ms.mp4) | [mp4](media/split_caster1_v19_left_0.5.mp4), [right turn mp4](media/split_caster1_v19_right_0.5.mp4) |

These are simulation clips. On 2026-12-02 the robot rode and steered both ways
with steer v19 on thin carpet tiles and on a polished hard floor, by gamepad.
Speed, distance and turn rate on the robot have not been measured.

## Progression

Earlier stages, kept as a record of how the project got here (all simulation):

| Stage | Clip |
| --- | --- |
| Balance with all four feet on the stock board | ![balance](media/centred_balance_v2_125.png) [mp4](media/centred_balance_v2.mp4) |
| First split-stance ride policy (v0): it moves the board, with a rough gait | ![ride v0](media/split_ride_v0_0.4ms_250.png) [mp4](media/split_ride_v0_0.4ms.mp4) |
| Ride v7: a steady straight ride on the stock trucks | ![ride v7](media/split_ride_v7_0.3ms_250.png) [mp4](media/split_ride_v7_0.3ms.mp4) |
| Steer v2: carving on the stock trucks, turns too wide to be useful | ![steer v2](media/split_steer_v2_carve_left_0.3ms_250.png) [mp4](media/split_steer_v2_carve_left_0.3ms.mp4) |

The single front caster replaced the front truck after this, and steer v19 and
the mount in the Demo section above run on that board.

## How it works

- **Split stance.** The left feet hold the deck and the right legs push on the
  floor. Pupper never has to step on and off the board to push.
- **One front caster.** The board is a mini cruiser with its front truck
  replaced by one swivel caster at the front centre (on a printed adapter
  block); the stock rear truck stays. The caster swivels freely, so when
  Pupper leans the deck, the rear truck steers and the board turns. The
  model is `running_gear="front_caster_single"` in
  [`skateboard_constants.py`](../src/mjlab/asset_zoo/robots/mini_cruiser/skateboard_constants.py).
- **Ride and steer policy.** One policy takes a speed and a yaw command and
  outputs the 12 joint targets. It was trained with PPO in MuJoCo Warp on a
  Colab GPU. Each simulated board draws its own wheel drag (carpet to hard
  floor), grip, deck height, truck stiffness, motor gains, start placement and
  shoves, so the policy does not depend on one exact board or floor.
- **Mount.** A teammate scripted a 15 s mount motion (751 frames at 50 Hz):
  front left foot onto the deck, then the right feet step in, then the back
  left foot. A tracking policy follows it. Its network starts as exact playback
  of the script, and training adds corrections on top. The randomisation
  (board placement, caster angle, motor gains, deck height, wheel drag, shoves)
  starts where plain playback still mounts and widens only while at least a
  set share of episodes end mounted.
- **Deployment.** Each policy is exported as a `policy.json` that the robot's
  `neural_controller` loads, and each sits on one gamepad button.

## On the robot

| Button | What it does | Policy |
| --- | --- | --- |
| X | Walk up to the board. | The course's provided walking policy (not in this repo). |
| Circle | Mount: from a stand beside the board into the split stance. | `skate_mount_corrected_v1` |
| Square | Ride and steer: left stick for speed and turn. | `split_caster1_steer_v19` |
| Triangle | Ease the legs back to the split stance and hold, after an e-stop. | Same JSON as square, with a fade-in that never ends. |

Board placement, the mount sequence and the e-stop reset are in
[`MOUNT_RUNBOOK.md`](MOUNT_RUNBOOK.md) and [`DEMO_PREP.md`](DEMO_PREP.md).
Every policy file, with its training run and sim results, is listed in
[`policies/README.md`](policies/README.md).

## Install

Needs Python 3.10 to 3.13. Training needs an NVIDIA GPU. A Mac (CPU) is fine
for the tests, the viewer, the evaluation tools and the exports.

**uv (supported).** [uv](https://docs.astral.sh/uv/) reads `pyproject.toml`
and `uv.lock`:

```bash
git clone https://github.com/lai-ethan/cs123_skateboard_pupper.git
cd cs123_skateboard_pupper
uv sync
FORCE_CPU=1 uv run pytest tests/test_pupper_skate*.py -q
```

`FORCE_CPU=1` is for machines without an NVIDIA GPU; drop it on one that has
one. Run repo code through `uv run`.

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

Commands run from the repo root. Training runs log to `logs/rsl_rl/`, and to
Weights & Biases when you are logged in.

**Train a ride and steer policy** (GPU). The Colab notebook
[`notebooks/CS123_Pupper_Skate.ipynb`](../notebooks/CS123_Pupper_Skate.ipynb)
does the same with a pass check at the end: set `TASK` in section 3. From a
shell:

```bash
uv run train Mjlab-SkateSplit-Steer-Caster1-Pupper-v3 \
  --env.scene.num-envs 4096 --agent.max-iterations 1500
```

v19 itself is 2500 iterations resumed from steer v10's run. To resume from a
run of your own, add `--agent.resume True --wandb-run-path <entity>/mjlab/<run-id>`.

**Train the mount corrections** (GPU). The actor starts as exact playback of
[`tricks/skate_mount.npz`](../src/mjlab/tasks/tracking/config/pupper/tricks/skate_mount.npz):

```bash
uv run train Mjlab-Tracking-SkateMount-Residual-Caster1-Pupper-v3 \
  --env.scene.num-envs 4096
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

# Ride audit: 21 rows where the sim is deliberately wrong (drag, placement, gains)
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
```

The mount is exported with its own script, because the corrected mount's actor
has no observation normaliser and the stand-alone `export_trick` script expects
one:

```bash
FORCE_CPU=1 uv run python skateboard/tools/export_mount_corrected.py \
  skateboard/policies/skate_mount_corrected_v1_model_1499.pt \
  skate_mount_corrected_v1_policy.json
```

It checks that the JSON reproduces the trained actor's actions, and it is how
`skateboard/policies/skate_mount_corrected_v1_policy.json` was made (from the
final checkpoint of run `wqb5ga2t`).

The ride export checks that the JSON matches the trained network. Putting a JSON
on the robot uses the course's `pupper_gait_deploy` repo; the mount steps are
in [`MOUNT_RUNBOOK.md`](MOUNT_RUNBOOK.md).

## Repo map

| What | Where |
| --- | --- |
| Ride, steer and balance tasks: scene, rewards, terminations | [`src/mjlab/tasks/pupper_skate/`](../src/mjlab/tasks/pupper_skate/) |
| Mount tasks and the scripted mount motion | [`src/mjlab/tasks/tracking/config/pupper/`](../src/mjlab/tasks/tracking/config/pupper/) (`skate_mount*`, `tricks/skate_mount.*`) |
| Board model | [`src/mjlab/asset_zoo/robots/mini_cruiser/`](../src/mjlab/asset_zoo/robots/mini_cruiser/) |
| Stance joint angles | `SKATE_*` in [`pupper_constants.py`](../src/mjlab/asset_zoo/robots/pupper_v3/pupper_constants.py) |
| Saved policies and their results | [`policies/`](policies/) |
| Sim clips and stills | [`media/`](media/) |
| Evaluation tools: render, gait check, ride audit, stance audit, run summary | [`tools/`](tools/) |
| Colab training notebook (generated by `tools/make_notebook.py`) | [`notebooks/CS123_Pupper_Skate.ipynb`](../notebooks/CS123_Pupper_Skate.ipynb) |
| Tests | `tests/test_pupper_skate*.py`, `tests/test_skate_*.py` |
| Robot runbooks | [`MOUNT_RUNBOOK.md`](MOUNT_RUNBOOK.md), [`DEMO_PREP.md`](DEMO_PREP.md), [`HARDWARE_TEST.md`](HARDWARE_TEST.md) |
| Plans (the history of the work) | [`PLAN.md`](PLAN.md), [`PLAN_COURSE.md`](PLAN_COURSE.md), older ones in [`docs/history/`](docs/history/) |
| Voice control through Gemini Pupper (separate demo) | [`../gemini_pupper/`](../gemini_pupper/) |

The technical details (rewards, observations, randomisation ranges, results)
are in [`TECHNICAL_APPENDIX.md`](TECHNICAL_APPENDIX.md).

The older plans and notes in `docs/history/` mention policies and clips that
have since been removed from the tree. They are still in git history.

## Credits and licence

CS 123 (Stanford), Team 9. The scripted mount motion is by our teammate
Nicholas. The board model follows the structure of HUSKY (Han et al.,
[arXiv:2602.03205](https://arxiv.org/abs/2602.03205)); no HUSKY code is
included. Built on the course's `pupper-mjlab`, a fork of
[mjlab](https://github.com/mujocolab/mjlab), under the
[Apache License 2.0](../LICENSE).
