# Training the caster-board mount

The public workflow below runs an explicitly selected **early-start training
preflight**. It does not supply a newly qualified mounting policy. The intended
controller sequence remains X/walk → Circle/mount → final-frame hold → Square/v19.
Square is an operator command; training checks do not add an automatic contact
interlock to the robot. See [controller operation](CONTROLLER_RUNBOOK.md) and the
[existing nominal evidence](README.md). Each new candidate needs its own
continuous controller evaluation, and no hardware performance is established here.

## Early training and the actor interface

`--recipe exploratory_early_v1` starts from the original qualified mount actor
`176dd31e…6fbbf2`, with a fresh zero-output residual. `robust_actor.py` preserves
its base weights and normalizer and adds a **69→64→64→64→12 ELU** branch that can
correct every joint. The combined actor is **69→384→256→256→12**, exported through
the ordinary stock JSON interface. Frozen slices, zero cross-connections,
normalizer, fixed exploration standard deviation and optimizer moments are
checked during updates and resume.

The actor still receives only the ordinary **69 reference/IMU/encoder/action
inputs**. Board pose and contacts are available to the simulator for resets,
training rewards, the privileged critic and evaluation; they are not policy
inputs. This does not establish reliable mounting from arbitrary placements.
The training actor uses ideal IMU signals and an eight-physics-step motor delay.

The strict early bank contains recorded boundaries at mount elapsed **0 and 3 s**
(ticks **0 and 156**). It has nominal seed 44 and prepared seed 43 captured in
CPU and GPU contexts. CPU43 and GPU43 are **two different backend-specific
physical realizations**, with different paired model parameters. They share the
configured seed label 43; they are neither the same parameter draw nor independent
seed replications. A [saved-array audit](early_training_evidence/backend_realizations.json)
found differences in 15 of 17 model fields, including gains, mass and friction.
Increasing environment count repeats these recorded worlds rather than sampling
a broader physical distribution.

Admission requires a clean recorded prefix through the selected boundary. A
prepared trajectory's later failure is allowed and remains recorded: the task is
to improve that continuation. These entries are not successful full-mount
demonstrations. Half the environments retain nominal starts at 0 s; the other
half begin prepared episodes at 3 s. Prepared starts move back to 0 s only after
every source has enough completed episodes and at least 60% strict successes in
its window. Unfinished episodes do not count as successes. This internal
curriculum gate is not a qualification threshold.

## Strict reset semantics and their limits

The bundled early bank uses the v1 entry layout with explicit **strict restore
metadata**. This is distinct from old unmarked v1/v2 banks. The strict path
restores all 17 paired model fields after recomputing model constants, preserves
live fields and the mean-inertia statistic in non-reset worlds, and checks the pinned
steering equality and model layout. A marked reset-time actuator write reads the
current lag-8 control without appending a fictitious physics step to the queue.
Ordinary physical writes still append normally; the gate does not remove normal
command-resampling behavior.

Nominal mean inertia comes from the pinned compiled source model, converted to
float32. Prepared mean inertia is **recomputed by the selected backend from paired
primary fields at `qpos0`**; its historical runtime value was not recorded. The source
provenance keeps that distinction. Model/state pairing and exact reset checks do
not make these states bitwise continuations: solver warmstarts, original RNG and
noisy IMU history are absent, and missing original mocap information is handled
as declared by the bank.

Legacy unmarked banks remain readable with their original, unverified reset
semantics. They cannot substitute for the strict bank selected by this early
recipe. Historical pilot outcomes below remain tied to their original source
archives and reset behavior; this fix does not retroactively qualify them.

## Public inputs and evidence

The direct workflow uses these files relative to `skateboard/caster_mount/`:

| File | Purpose |
| --- | --- |
| `release_inputs/residual_v2_model_0.pt` | Original portable native base; not a previous PPO pilot |
| `early_training_inputs/strict_early_entry.npz` | Strict recorded 0/3 s bank |
| `early_training_inputs/early_anchors.npz` | 6,720-row nominal-retention replay bank |
| `early_training_inputs/baseline_preflight.json` | Explicit baseline preflight selection |
| `early_training_inputs/fl_acquisition_preflight.json` | Matched front-left acquisition selection |
| `early_training_inputs/manifest.json` | Input hashes and provenance |
| `early_training_evidence/strict_reset.json` | Recorded strict-reset validation scope and result |
| `early_training_evidence/cpu_preflight.json` | Recorded CPU integration evidence, not mounting qualification |
| `early_training_evidence/direct_cli_preflight.json` | One subsequent FL preflight using this public subset and its published native loader |
| `early_training_evidence/source_provenance.json` | Frozen source/input identities and evidence limitations |

The selected input bytes are:

| Input | SHA256 |
| --- | --- |
| Native base | `aa0fbf5fad6d8c39791bdc4ff4032382786ae98cc76ffd8be8675ebff25b7872` |
| Strict early bank | `db755f47329c5b9a270b28a5a9b55aa041c76da484e48d543da05557089e3399` |
| Replay bank | `1c72b9ec30a9ad6d473aca6b6eeac2d92bde0783df5181d7e769334f1c6d5815` |

The replay bank contains the legacy 5,680 observations plus 1,040 observations
reconstructed from the qualified nominal CPU controller trace. Recorded
raw-action parity was exact; reconstructed gyro/orientation inputs remain
labeled as such. Minibatches retain **96 uniform nominal + 96 critical nominal +
64 legacy** rows, sampled with replacement. The critical stratum has 22 rows
selected using a 0.06 s outward-velocity lookahead and preceding inference rows.
No failed prepared-world observations are added to this retention bank.

Read the evidence receipts for the exact tested source, backend and workload.
They do not certify an arbitrary checkout, a new training checkpoint, a full
prepared mount or hardware operation. The longer training comparison has no
success claim in this guide.

One selected FL preflight also ran the direct CLI in this public subset with the
published native loader. It completed two updates in 12.84 s process wall time:
192 world-controls, 1,920 world-physics steps, 40 Adam steps and 13,800 counted
training/export model samples. Its external watchdog allowed 180 s plus a 5 s
termination grace period; no retry or additional rollout ran. The short prepared
episode failure remained a failure, with no curriculum promotion or full-mount
claim. See the [direct-CLI receipt](early_training_evidence/direct_cli_preflight.json).
At updates 0 and 2, all 13 saved actor tensors and the exported policy JSON bytes
matched the earlier FL preflight exactly. This comparison used saved artifacts
and performed no extra inference. The changed loader source and bank path remain
part of the distinct recipe identity; output equality does not permit cross-source
exact resume.

## Run the two CPU preflights

Use a compatible existing Python environment and this checkout's assets; see
`pyproject.toml`, the lockfile and the nominal README. The recorded environment
used MuJoCo 3.10, MuJoCo-Warp 3.10.0.2, Warp 1.14 and RSL-RL 5.4. Set checkout,
interpreter and result paths for your machine:

```bash
export REPO=/path/to/checkout
export PYTHON=/path/to/environment/bin/python
export RUNS=/path/to/new-early-training-results
export INPUT_DIR="$REPO/skateboard/caster_mount/early_training_inputs"
export BASE_CHECKPOINT="$REPO/skateboard/caster_mount/release_inputs/residual_v2_model_0.pt"
export PYTHONPATH="$REPO/src:$REPO"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export VECLIB_MAXIMUM_THREADS=4 NUMEXPR_NUM_THREADS=4
cd "$REPO"
```

Each selection fixes **4 environments × 24 controls × 2 updates**, with one
critic-only update and one residual update, seed 42, replay seed 4401, checkpoints
0/2 and a 180 s configured wall-time budget. Each complete preflight entails 192 world-controls,
1,920 world-physics steps and 40 Adam minibatch steps. It exercises resets, PPO
updates, frozen-base invariants and export consistency; it is not a mount-quality
test. The CLI stops cooperatively at update boundaries, so an in-flight update
can finish after the wall-time limit. Each run must use a fresh output directory;
the trainer rejects nonempty directories.

Run baseline first:

```bash
FORCE_CPU=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 \
  "$PYTHON" -m skateboard.caster_mount.robust_train \
  --recipe exploratory_early_v1 \
  --selection "$INPUT_DIR/baseline_preflight.json" \
  --selection-sha256 de8de07e61d1476467f7d79170a943f98413975635a397e08caa7f04a7357818 \
  --selected-mode preflight \
  --base-checkpoint "$BASE_CHECKPOINT" \
  --anchors "$INPUT_DIR/early_anchors.npz" \
  --entry-bank "$INPUT_DIR/strict_early_entry.npz" \
  --run-dir "$RUNS/baseline-preflight" --device cpu
```

After checking its `result.json`, run the matched front-left variant:

```bash
FORCE_CPU=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 \
  "$PYTHON" -m skateboard.caster_mount.robust_train \
  --recipe exploratory_early_v1 \
  --selection "$INPUT_DIR/fl_acquisition_preflight.json" \
  --selection-sha256 782b85d659dda0c3f162a950224a746ed49c5f4e892624859389be2c2576b116 \
  --selected-mode preflight \
  --base-checkpoint "$BASE_CHECKPOINT" \
  --anchors "$INPUT_DIR/early_anchors.npz" \
  --entry-bank "$INPUT_DIR/strict_early_entry.npz" \
  --run-dir "$RUNS/fl-acquisition-preflight" --device cpu
```

The selections differ only in `reward_variant`. Both retain the same tracking,
physical-margin, reset and replay behavior. `fl_acquisition_v1` adds an early
front-left foot acquisition reward using the actual deck geometry and contact
measurements. It changes neither actor inputs nor hard physical criteria.
Both variants start fresh from the same original native base.

The public selections contain **`"training": null`**. They do not authorize a
longer training dose, and `--selected-mode training` rejects them. A longer
comparison needs new explicit selections specifying the dose, checkpoints and
wall cap while retaining the fixed algorithm and input hashes. Use separate
fresh directories for the two variants; do not continue one variant into the
other. This direct CLI workflow does not depend on a Sherlock batch wrapper,
external observer script or automatic transition from preflight to production.

## Checkpoints, resume and partial-start support

Inspect `recipe.json`, `result.json`, `model_N.pt`, `policy_N.json` and
`candidate_N.json`. A completed preflight should record two completed updates
and export parity at updates 0 and 2. A runtime error or cooperative stop is not
completion. Training rewards and export parity never substitute for the
continuous physical endpoint.

Resume by repeating the same selected command with a new `--run-dir` and
`--resume /path/to/model_N.pt`. Preserve the exact input and selection bytes and
matching source. Resume validates the recipe before constructing an environment,
then checks optimizer groups/masks, frozen weights, normalizer, fixed standard
deviation, replay targets/RNG and completed-update counters. It restores the
curriculum and global RNG before fresh episodes; partial rollouts are discarded.
A preflight checkpoint cannot become a production initialization or switch reward
variants through exact resume. Source changes require a new experiment identity.

`partial_reverse_v1` is a separate supported trainer/reader contract for validated
late reset captures: nominal starts at tick 0, prepared starts at tick 780 alone
or ticks 780/650 (15/12.5 s). Every admitted prepared capture needs its own
successful complete suffix. Only phases available in every prepared source can
enter that curriculum. The early bank and preflight selections above do not
select this feature. No late-capture collector or selected partial-training dose
is supplied by this direct early workflow.

## Historical v1: failure under the original reset semantics

The original `paired_v1` pilot remains the CLI default for compatibility; always
pass the explicit early recipe above for this workflow. Its four recorded
sources were nominal seed 44 and prepared seed 43 in CPU/GPU contexts, with 0/3 s
entries and the same nominal-retention split. Its unmarked bank had SHA256
`762d74e71221ffe2c70cfe8551661a5b4804908905442e1a11b3f09473b7d587`.
It predates the strict model/statistic/zero-time motor-write restoration described
above. Keep its observations and outcomes attached to the original archive.

The dose was 200 updates with 512 environments × 24 controls: 40 critic-only,
then at most 160 residual updates. PPO used five epochs/four minibatches, actor
LR `2e-6`, critic LR `1e-3`, fixed raw-action standard deviation `0.005`, entropy
0, gamma `0.995`, clip `0.1` and gradient norm `0.5`. The actor loss included
`100 * mean((actor(anchor)-base(anchor))**2)` over 256 replay rows per minibatch;
base targets were computed once and checkpointed. Saves were at updates
0, 40, 56, 104 and 200. Main was capped at 1,200 s.

That pilot produced **zero prepared training successes** and stayed at 3 s.
Updates 40/56 historically retained the nominal controller pass. Update 200
exceeded the BL2 upper physical limit by approximately **1.459 mrad** and failed
the strict endpoint. Frozen-base invariants held, demonstrating that replay MSE
alone did not prevent closed-loop drift. These are negative historical results,
not qualification under the corrected reset path. No automatic extension was
selected; subsequent recipes used the original base and a new zero residual.

Its readout plan selected nominal seed 44 at updates 40/56/200, and prepared
seed 43 at updates 56/200 only after each corresponding nominal pass. Update 104
had no automatic readout. Each case had a 360 s cap, a 1 s approach at 0.1 m/s, 2 s settle,
0.12730 m board offset, 3 s final hold and 10 s v19 ride. The maximum was five
cases/11,180 controls/111,800 physics steps/9,620 policy inferences. Prepared seed
44 was not selected by that v1 plan.

## Historical v2: a selected goal-near recipe, not a success claim

`goal_reverse_v2` selected a 24-entry bank at **15 → 12 → 9 → 6 → 3 → 0 s** for
four successful recorded source trajectories: the two nominal CPU/GPU contexts,
contracted prepared alpha `0.0625` seed 43, and alpha `0.125` seed 44. The latter
retain the profile `prepared_contracted`. This limited set does not establish
full prepared-envelope reliability. Its bank SHA256 was
`0c9dc6cb5682bf9da12ee8d7ecbb31857a718a5d292dcf9de89c39ca0d845edb`.
Its original reset/probe results predate the strict reset fixes; they are not
proof of exact model/statistic/motor-history restoration.

V2 introduced the 6,720-row stratified replay described above and a training
penalty on the worst anticipatory joint margin across all 12 joints and ten
physics substeps. For predicted margin `m`, the cost is
`min(4, max(relu(1-m/0.01)^2))`, weighted by `-5`, with control duration applied
once. Physical-limit termination stays unchanged. The predictor is a learning
signal, not a safety guarantee or an actor input.

The selected dose was 400 updates/512 environments with 40 critic-only updates,
saves at 0/40/80/160/280/400 and a 1,800 s main cap. A 300 s GPU preflight cap
replaced 180 s after the earlier cold preflight nearly exhausted that budget.
The selected allocation was 45 minutes, one GPU/four CPUs/24 GiB. These dose and
integration selections do not demonstrate robust mounting.

V2's readout plan compared updates 40 and 400 on nominal seed 44 and contracted
alpha `0.25` seeds 43/44. Update 400 full-prepared seed 43 required all its earlier
nominal/contracted prerequisites. At most seven cases were selected: 15,652
controls/156,520 physics steps/13,468 policy inferences, each with the same
approach/3 s hold/10 s ride and 360 s cap. Intermediate checkpoints had no
automatic physical readouts. Nominal selection additionally required BL2 and FR2
physical margins of at least **0.005 rad at every recorded 520 Hz substep**.
An ordinary nominal pass can fail that additional retention gate.

The early repair curriculum and v2 are Pupper adaptations, distinct from the
paper's initially fixed-board, balance-first reverse curriculum. See the
[paper](https://arxiv.org/html/2505.06561v1) and
[authors' implementation](https://github.com/dancher00/quadruped-skateboard-mounting).
No longer-run outcome is asserted here; preserve original archives when comparing
historical evidence with new strict-reset runs.

## Physical qualification remains separate

Training and controller evaluation use **52 Hz control/520 Hz physics**; reference
rows remain **50 fps**, selected by `tick*50//52` and clamped at the final frame.
The mount/hold endpoint is absolute phase 18 s. Encoder targets are clipped and
have signed encoder bias subtracted once before actuator delay. Old 50/250 Hz
diagnostics do not establish this timing contract.

Use the unchanged [physical criteria](evaluation_protocol.json): loaded foot
support and settled hold, valid approach, measured joint/torque/tilt limits, no
shell collision/reset/nonfinite state, and a successful v19 ride. Parking,
mounting, holding and riding failures are distinct. A curriculum promotion,
finite PPO gradients, or an exported checkpoint does not establish this endpoint.
Freeze a candidate and explicitly select continuous controller readouts before
making a performance claim. Protected seeds 101–116 remain separate from this
development workflow; exposed evaluation data cannot silently remain held out.
