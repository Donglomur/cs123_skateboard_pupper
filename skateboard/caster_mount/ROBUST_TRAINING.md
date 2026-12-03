# Training the caster-board mount

This workflow refines **mounting**, while the existing v19 riding policy stays
fixed. The intended controller sequence is X/walk → Circle/mount → final-frame
hold → Square/v19. Square remains an operator command; the deployed controller
does not acquire an automatic contact interlock from these training checks.
See [controller operation](CONTROLLER_RUNBOOK.md) and the
[existing nominal evidence](README.md). New checkpoints require their own
continuous controller evaluation. No hardware performance is established here.

## Shared model and reproducible v1 pilot

`robust_actor.py` preserves the qualified `176dd31e…6fbbf2` mount network and its
normalizer. A new zero-output **69→64→64→64→12 ELU** residual receives all ordinary
actor inputs and can correct every joint. It compiles with the frozen base into
one **69→384→256→256→12 ELU** network for the stock JSON interface. Board pose,
contacts and privileged simulator state are used for training/reset/evaluation,
and are not added to the actor. Frozen slices, zero cross-connections, normalizer,
exploration standard deviation and optimizer moments are validated on update and
resume. Freezing base weights alone does not guarantee retention of its behavior.

The first pilot (`paired_v1`, still the CLI default) uses four recorded sources: CPU/GPU nominal seed 44 and CPU/GPU
prepared seed 43, each with entries at mount elapsed time 0 and 3 s. Nominal CPU
and GPU repeats are not independent placement samples. Each entry restores its
paired physical model, state, encoder bias, action history and motor queue.
Solver warmstarts, original RNG and noisy IMU history are absent; this is a fresh
simulation from a recorded boundary, not bitwise continuation of its source run.
The training actor uses ideal IMU signals and a fixed eight-physics-step motor
delay. Increasing parallel environments repeats these sources; it does not
sample a new placement/hardware distribution.

Half the environment IDs start nominal episodes at 0 s; half start prepared
episodes at 3 s, before the recorded support-transfer failures. Prepared starts
move back to 0 s only after each source has at least `ceil(0.5*num_envs/4)`
completed episodes in a window and at least 60% strict successes. The 60% gate is
an internal engineering choice, not a qualification threshold. This two-level
repair curriculum differs from the paper's goal-near, initially fixed-board
balance-first curriculum. See the [paper](https://arxiv.org/html/2505.06561v1)
and [authors' implementation](https://github.com/dancher00/quadruped-skateboard-mounting).

The bounded recipe in `robust_ppo.py` uses RSL-RL 5.4 PPO: 40 critic-only updates,
then at most 160 residual updates; 512 environments × 24 controls/update; five
epochs/four minibatches; actor LR `2e-6`, critic LR `1e-3`, fixed raw-action standard
deviation `0.005`, entropy coefficient 0, gamma `0.995`, clip `0.1`, gradient norm
`0.5`. The actor objective includes `100 * mean((actor(anchor)-base(anchor))**2)`
over raw actions, with 256 replay rows per minibatch. Replay targets are computed
by the qualified base once and checkpointed. A failed pilot is evidence for
revising the initialization or learning mechanism; it does not select an
automatic extension past 200 updates.

That 200-update pilot produced **zero prepared training successes**, so its
curriculum stayed at 3 s. Updates 40/56 retained the nominal controller pass;
update 200 crossed the BL2 upper physical limit by approximately **1.459 mrad**
and failed the strict endpoint. Its frozen-base invariants held: the mean replay
penalty alone did not prevent closed-loop drift. Preserve these negative results
and the original archives; v2 starts from the original qualified base with a new
zero-output residual, not from update 200.

## Selected v2: goal-near starts and physical retention

`--recipe goal_reverse_v2` explicitly selects the revised recipe. Its bank has
**24 entries**: six elapsed-reference levels **15 → 12 → 9 → 6 → 3 → 0 s** for
each of four successful recorded sources. Those sources are the two nominal
CPU/GPU repeats and reduced-variation CPU cases: prepared contraction alpha
`0.0625`, seed 43, and alpha `0.125`, seed 44. Their actual profiles stay labeled
`prepared_contracted`. Nominal rows still start at 0 s; the varied half begins at
15 s, learning the final free-board hold before progressing backward through
the same per-source success gate. Starts retain the correct reference phase.
These four sources are a limited training set; their passes do not establish the
full prepared envelope. This remains a Pupper adaptation of goal-near learning,
with recorded free-board goals rather than the paper's initially fixed board.

V2 replay has **6,720 rows**: the legacy 5,680 plus 1,040 observations reconstructed
from the qualified nominal CPU controller trace. Their recorded raw-action parity
was exact; gyro/orientation inputs remain explicitly labeled reconstructed.
No duplicate alpha-zero observations are added. Each 256-row replay minibatch
draws **96 uniform nominal + 96 critical nominal + 64 legacy** rows, with
replacement. The selected critical stratum contains **22 rows**: predicted
physical margin below 0.02 rad, plus two preceding valid inference rows.
Prediction uses physical pre-action `q`, `qd` and joint limits from trace row
`source_indices-1`, with a 0.06 s outward-velocity lookahead. The coefficient-100
raw-action MSE remains; targets are always the qualified base's means.

An additional training reward penalizes the worst anticipatory joint-margin cost
across all 12 joints and all ten physics substeps. For predicted margin `m`, the
cost is `min(4, max(relu(1-m/0.01)^2))`, weighted by `-5`; the reward manager applies
control duration once. Actual physical-limit termination is unchanged. The
predictor is a learning signal, not a safety guarantee or an actor input.

The selected dose is **400 updates / 512 environments**, including 40 critic-only
updates; other PPO settings above stay fixed. Save updates **0, 40, 80, 160, 280,
400**. Main caps at 1,800 s; GPU preflight caps at 300 s after the earlier cold
preflight nearly exhausted 180 s. The v2 allocation is 45 minutes, one GPU/four
CPUs/24 GiB, with the same wall-time warning and checkpoint handling. Neither this
selection nor integration checks establish robust v2 mounting performance.

With the environment variables below set and the selected v2 inputs supplied,
the CPU integration command is:

```bash
FORCE_CPU=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 \
  "$PYTHON" -m skateboard.caster_mount.robust_train --recipe goal_reverse_v2 \
  --base-checkpoint "$BASE_CHECKPOINT" --anchors "$INPUT_DIR/anchors.npz" \
  --entry-bank "$INPUT_DIR/robust_entry.npz" --run-dir "$RUNS/v2-preflight" \
  --num-envs 4 --total-updates 2 --critic-warmup-updates 1 \
  --seed 42 --device cpu --max-seconds 300
```

The GPU batch runs that 1+1-update preflight with `--device cuda:0`, then a fresh
main child with `--recipe goal_reverse_v2 --num-envs 512 --total-updates 400
--critic-warmup-updates 40 --seed 42 --device cuda:0 --max-seconds 1800` and the
same input flags. Main entails at most 4,915,200 controls/49,152,000 physics
substeps. The input preparation API is
`build_goal_reverse_anchor_bank(legacy_bank, nominal_observations, nominal_trace,
source_math_receipt, output)` in `robust_train.py`; it runs no NN or physics and
pins source bytes, row alignment, critical mask and reconstruction provenance.

| Selected v2 artifact | SHA256 |
| --- | --- |
| 6,720-row `anchors.npz` | `1c72b9ec30a9ad6d473aca6b6eeac2d92bde0783df5181d7e769334f1c6d5815` |
| 24-entry `robust_entry.npz` | `0c9dc6cb5682bf9da12ee8d7ecbb31857a718a5d292dcf9de89c39ca0d845edb` |

The v2 archive additionally requires `training-recipe.json` containing exactly
`{"recipe":"goal_reverse_v2"}` and a separately selected `selected-readouts.json`
with that recipe discriminator. Do not reuse the v1 readout template. Submit and
resume using the commands below with **`--time=00:45:00`** added to `sbatch`; the
script's 30-minute default preserves v1. Keep the original archive bytes on resume.

## Common setup and v1 input preparation

Commands below run from this checkout with its matching dependencies/assets.
Use an existing compatible Python environment (MuJoCo 3.10, MuJoCo-Warp 3.10.0.2,
Warp 1.14, RSL-RL 5.4); see `pyproject.toml`, the lockfile and the nominal README.
Set these variables to local paths. Input creation and run directories must be
fresh; preserve previous artifacts.

```bash
export REPO=/path/to/checkout
export PYTHON=/path/to/environment/bin/python
export INPUT_DIR=/path/to/immutable-pilot-inputs
export RUNS=/path/to/results
cd "$REPO"
export PYTHONPATH="$REPO/src:$REPO"
export BASE_CHECKPOINT="$REPO/skateboard/caster_mount/release_inputs/residual_v2_model_0.pt"
export BASE_POLICY="$REPO/skateboard/policies/skate_mount_caster_residual_v2_policy.json"
```

The trainer accepts the portable native base with SHA256
`aa0fbf5fad6d8c39791bdc4ff4032382786ae98cc76ffd8be8675ebff25b7872`.
Build the 5,680-row replay bank from the three hash-checked recorded datasets:
3,600 original BC observations and two 1,040-row nominal-hardware teacher datasets.
The second teacher passed its mount/hold/ride checks but failed approach parking;
its observations are retained for function preservation, not qualification.
Failed prepared-world observations are excluded from this replay bank.

```bash
"$PYTHON" - "$REPO" "$INPUT_DIR/anchors.npz" <<'PY'
import json, sys
from pathlib import Path
from skateboard.caster_mount.robust_train import build_anchor_bank
archive = Path(sys.argv[1]) / "skateboard/caster_mount/release_inputs/training_inputs_v2.tar.gz"
print(json.dumps(build_anchor_bank(archive, Path(sys.argv[2])), indent=2))
PY
```

The selected paired-bank artifact has SHA256
`762d74e71221ffe2c70cfe8551661a5b4804908905442e1a11b3f09473b7d587`.
Preserve it and its extraction receipt. Rebuilding requires all four original
controller result directories, including their reports, traces, model snapshots
and model-field arrays; these are separate run artifacts. Extraction runs no
policy inference or physics. With the four source-directory variables set:

```bash
"$PYTHON" -m skateboard.caster_mount.robust_entry \
  --source "cpu_nominal_44=$CPU_NOMINAL" \
  --source "gpu_nominal_44=$GPU_NOMINAL" \
  --source "cpu_prepared_43=$CPU_PREPARED" \
  --source "gpu_prepared_43=$GPU_PREPARED" \
  --mount-policy "$BASE_POLICY" --start-seconds 0 3 \
  --output "$INPUT_DIR/robust_entry.npz"
```

Record the resulting file hashes and source receipts before selecting a new
batch. A regenerated artifact is not assumed byte-identical to a frozen bank.

## Timing and integration gates

Training and full controller evaluation use **52 Hz control / 520 Hz physics**.
The reference remains **50 fps**: frame selection is integer `tick*50//52`,
clamped to the final frame through the 3 s hold. A 3 s suffix begins at tick 156,
reference frame 150. The end is absolute mount elapsed time 18 s. Stock controller
initialization interpolates targets every 520 Hz substep; policy inference runs
at 52 Hz. Encoder targets are clipped and have encoder bias subtracted once
before actuator delay. Older raw 50/250 Hz diagnostics do not establish this
controller contract.

The CPU restoration probe checks four worlds, a subset reset that must preserve
live rows, all 69 observation components, paired model/state restoration, clocks
and target transport. It performs 96 world-controls/960 physics substeps, with
zero NN calls or optimizer steps, under a 180 s watchdog. The recorded production
configuration probe passed; a changed reset/model implementation needs a fresh
selected integration check.

```bash
FORCE_CPU=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 \
  "$PYTHON" -m skateboard.caster_mount.robust_restore_probe \
  --bank "$INPUT_DIR/robust_entry.npz" --policy "$BASE_POLICY" \
  --output "$RUNS/restore-probe"
```

The batch then runs this GPU preflight inside its allocated container before main
training. Its separate recipe uses **one critic update and one actor/replay
update**, 192 controls/1,920 physics substeps. Native checkpoints and JSON parity
are checked at updates 0 and 2. The matching CPU training preflight completed
both PPO updates (40 Adam minibatch steps) and export checks; each GPU batch still
runs its own preflight. Do not launch this command on a login node.

```bash
"$PYTHON" -m skateboard.caster_mount.robust_train \
  --base-checkpoint "$BASE_CHECKPOINT" --anchors "$INPUT_DIR/anchors.npz" \
  --entry-bank "$INPUT_DIR/robust_entry.npz" --run-dir "$RUNS/preflight" \
  --num-envs 4 --total-updates 2 --critic-warmup-updates 1 \
  --seed 42 --device cuda:0 --max-seconds 180
```

The main child uses the same input flags with a fresh directory,
`--num-envs 512 --total-updates 200 --critic-warmup-updates 40 --seed 42
--device cuda:0 --max-seconds 1200`. Main training is 2,457,600 controls/24,576,000
physics substeps; including preflight gives 2,457,792/24,577,920 before readouts.
Result counters record actual work, including incomplete attempts. GPU preflight
success is required before this child starts.

## Sherlock batch and resume

`robust_pipeline.sh` requests one GPU, four CPUs, 24 GiB RAM and 30 minutes, with
a wall-time warning 420 s before the deadline. Preemption grace is not guaranteed.
It uses existing
`$SCRATCH/skate/pytorch.sif` and `$SCRATCH/skate/venv_c` read-only, with job-local
caches. No environment installation occurs. Follow the cluster's current agent
and Slurm rules; select a compatible available GPU/partition before submission.
The owners partition is preemptible. This workflow supports checkpointed
preemption and does not automatically requeue.

Freeze a reviewed source/input `.tar.gz` with repository-relative members and
no enclosing directory or symlinks. Include complete required `src` and
`skateboard` source/assets, plus these paths:

| Archive path | Content |
| --- | --- |
| `inputs/base.pt` | Portable native base above |
| `inputs/anchors.npz` | Selected version's replay bank: v1 5,680 / v2 6,720 rows |
| `inputs/robust_entry.npz` | Selected paired bank |
| `inputs/base_policy.json` | Qualified `176dd31e…6fbbf2` JSON |
| `inputs/default_policy.json` | Frozen walking policy `ecf3a4ab…6712` |
| `skateboard/policies/skate_mount_caster_residual_v2_policy.json` | Same qualified JSON; required by environment configuration |
| `skateboard/policies/split_caster1_steer_v19_max0.3_policy.json` | Frozen v19 `d8e0d211…3f85` |
| `src/mjlab/tasks/tracking/config/pupper/tricks/skate_mount.npz` | Corrected motion `77ff9aa2…4855` |
| `selected-readouts.json` | v1 template, or separately selected v2 plan |
| `training-recipe.json` | Required for v2; absent means v1 |

The submitted entry script must match its archived copy byte-for-byte. Set
`SOURCE_ARCHIVE`, its recorded `ARCHIVE_SHA256`, `ENTRY_SCRIPT`, a fresh
`RUN_NAME`, and an existing `LOG_DIR` to the reviewed batch artifacts:

```bash
sbatch --partition=owners --job-name="$RUN_NAME" \
  --output="$LOG_DIR/%x-%j.out" --error="$LOG_DIR/%x-%j.err" \
  "$ENTRY_SCRIPT" "$SOURCE_ARCHIVE" "$ARCHIVE_SHA256" "$RUN_NAME"
```

Results live at `$SCRATCH/pupper_caster_mount/runs/$RUN_NAME`; durable copies live
at `$GROUP_HOME/$USER/pupper_caster_mount/results/$RUN_NAME`. Preserve the whole
tree, including `batch.json`, stage receipts and adjacent checkpoint manifests.
Training writes `model_N.pt`, `policy_N.json`, `candidate_N.json` and latest
aliases at v1 updates **0, 40, 56, 104, 200** (v2 schedule above), plus a completed-update checkpoint when
stopped. Candidate JSON pins native/export/actor hashes, parity, curriculum
per-source attempts/successes/windows and cumulative costs. `result.json`
records invocation costs, interrupted episodes and completion status.

Resume with the **same original archive bytes, SHA and run name**, using an
absolute native path beneath that run's scratch or durable tree, for example
`train/attempt_001/training/latest.pt` with `latest.json` beside it:

```bash
sbatch --partition=owners --job-name="$RUN_NAME" \
  --output="$LOG_DIR/%x-%j.out" --error="$LOG_DIR/%x-%j.err" \
  "$ENTRY_SCRIPT" "$SOURCE_ARCHIVE" "$ARCHIVE_SHA256" "$RUN_NAME" \
  --resume "$CHECKPOINT"
```

A preflight checkpoint resumes only preflight; main then starts fresh. Once main
has started, resume its checkpoint. Optimizer groups/masks, frozen state,
normalizer, fixed std, replay cache/RNG, global RNG, curriculum and completed
updates are validated and restored. Physics episodes restart; partial rollouts
are discarded and interrupted episodes remain counted. A warning stops training
at a completed update, lets a running readout finish within its cap, and prevents
later stages from starting. Completed stages are hash-verified and skipped;
incomplete readouts get new attempts with prior exposure/cost retained. A
completed main checkpoint can resume only the remaining readouts.

## Candidate decisions

The v1 readout plan runs full software-button controller sequences, one CUDA
context at a time: update 40 nominal seed 44; updates 56 and 200 nominal seed 44,
then prepared seed 43 only if that same checkpoint's nominal case passes.
Update 104 is retained without automatic evaluation. Each case has a 360 s cap:
1 s approach at 0.1 m/s, 2 s settle, 0.12730 m initial board offset, 3 s final hold
and 10 s v19 ride. The maximum is five cases / 11,180 controls / 111,800 physics
substeps / 9,620 policy inferences. A failed update-56 case does not select a
training extension or suppress the separately selected update-200 nominal case.

V2 compares **update 40** (the compiled zero-residual comparator) with **update
400**: each selects nominal seed 44 and contracted alpha `0.25` seeds 43/44.
Contracted cases require that checkpoint's nominal pass. Update 400 full-prepared
seed 43 runs only if its nominal and both contracted cases pass. This is at most
seven continuous cases / 15,652 controls / 156,520 physics substeps / 13,468 policy
inferences, with the same approach, 3 s hold, 10 s v19 ride and 360 s case caps.
Intermediate checkpoints are retained without automatic physical readouts.

All seven v2 cases request `--record-joint-margin`. Nominal selection additionally
requires **BL2 and FR2 physical margin ≥0.005 rad at every recorded 520 Hz physics
substep**, with sample-count and joint-order validation. A nominal case can pass
the original criteria while failing this added retention gate; dependent cases
then stay skipped. This is not a 52 Hz trace estimate. Contracted readout argv
uses `--profile prepared --prepared-alpha 0.25`, while its declared and reported
profile stays `prepared_contracted`. The primary development question is whether
update 400 improves at least one matched alpha-0.25 case while retaining nominal
physical margin. It does not establish general placement or hardware reliability.

Use the unchanged [physical criteria](evaluation_protocol.json) and
`metrics.py`: actual loaded foot support and settled hold, valid approach,
measured joint/torque/tilt limits, no shell collision/reset/nonfinite state, and
successful v19 ride. Parking, mounting, holding and riding failures are distinct.
Training reward or a curriculum promotion cannot substitute for this endpoint.

Batch exits: **0** completed selected work with passing selected readouts;
**1** physical readout failure; **2** runtime/configuration failure;
**75** cooperative checkpointed stop. A readout timeout or hard watchdog expiry
returns 2; the parent watchdog allows 30 s beyond the child's cap. Inspect
receipts: a cap or preemption is incompletion, and a zero exit is not broad
placement or hardware qualification.
Protected seeds **101–116 are excluded from this pilot**. Freeze a candidate and
select a separate protected evaluation only after nominal 44 and prepared 43/44
development passes. Prepared 44 is not selected by this pilot's readout plan.
Exposed protected data must be retained and treated as development before further
tuning.
