# Floor-mount imitation demo

This small dataset reproduces the input to a behavioral-cloning prototype for
`Mjlab-SkateSplit-Mount-Pupper-v3`: start on the floor beside a manually aligned
board, then place the left feet on the deck while the right feet stay on the
floor. It contains training examples, not a deployable policy.

**Status:** the original learned prototype completed one nominal simulation
trial at 14.14 s and retained the mount through the 15 s deadline. The same
artifact completed none of four randomized development trials. Its critic is
untrained, it received zero PPO updates, and neither automatic handoff nor
hardware operation is qualified.

## What is included

| File | Contents |
| --- | --- |
| [`demo.npz`](demo.npz) | 1,322 supervised observation/action pairs, about 258 KiB compressed. |
| [`provenance.json`](provenance.json) | Source and bundled archive hashes, per-array hashes, data semantics, and recorded outcomes. |

The dataset combines two trajectories, both collected with development seed 10:

- **750 successful scripted-teacher samples.** The nominal teacher starts on
  the floor, satisfies the unchanged 1.5 s stable-goal dwell at 14.02 s, and
  retains it through 15 s.
- **572 states visited by an earlier failed clone.** That clone hit the deck
  with its body at 11.44 s and exceeded a joint limit. Its observations are
  paired with the original scripted teacher's action at the same control time,
  rather than with the failed clone's output. These clock-based labels do not
  demonstrate recovery from the visited states.

All pairs precede a first-episode action. There are no posttermination or reset
samples. Startup and placement parameters were nominal during collection;
actor observation noise and IMU latency remained enabled. The failed trajectory
is deliberately identified as failed, not counted as another demonstration of
successful mounting.

## Array contract

Load with `numpy.load(path, allow_pickle=False)`.

| Array | Shape / dtype | Meaning |
| --- | --- | --- |
| `observations` | `(1322, 1, 960)` / float32 | Pre-action actor observations: 20 frames of 48 values, oldest frame first. |
| `actions` | `(1322, 1, 12)` / float32 | Raw teacher commands in the simulator's action order. |
| `active_mask` | `(1322, 1)` / bool | All true; only active first-episode pairs were retained. |
| `times` | `(1322,)` / float64 | Control time within each source trajectory, in seconds. |
| `trajectory_id` | `(1322,)` / int64 | `0`: 750 teacher pairs; `1`: 572 actor-visited pairs. |
| `expert_actions` | `(750, 12)` / float32 | Complete nominal teacher action sequence used for time-based labeling. |
| `seed` | scalar / int64 | Development seed `10`. |
| `dataset_notes`, `imitation_variant` | scalar / Unicode | Portable description of collection and labeling. |

The `times` array restarts when `trajectory_id` changes. These are two sets of
examples, not a single 1,322-step motion to replay. Commands and the 12 reference
values in each observation frame are zero. Joint defaults remain HOME, with
nominal targets `HOME + 0.75 * action` before encoder-bias handling. Joint order
is front-right, front-left, back-right, back-left, three joints each, as recorded
in `provenance.json`. The exporter handles conversion to newest-first history.

## Fit and evaluate

Run from the repository root with the repository's `uv` environment. Choose a
fresh output directory:

```bash
uv run python skateboard/tools/clone_mount_demo.py \
  --dataset skateboard/mount_demos/demo.npz \
  --output-dir logs/mount_demo/clone_01 \
  --steps 2500 --device cpu
```

This performs supervised actor fitting and writes `model_bc.pt`, `policy.json`,
and `report.json`. The checkpoint includes an untrained critic for later
experiments. The JSON is marked `imitation_diagnostic`; it has no mounting
qualification stamp. The command runs neither PPO nor an automatic simulation
evaluation.

Evaluate the resulting policy on four randomized development starts:

```bash
uv run python skateboard/tools/mount_audit.py \
  --stage mount --policy logs/mount_demo/clone_01/policy.json \
  --output logs/mount_demo/clone_01/randomized_seed10.json \
  --criterion physical --num-envs 4 --seed 10 --device cpu
```

A failed audit exits with status 1 and keeps its measurements. The original
prototype failed this randomized test: three body-ground failures, one timeout,
and three trials with a joint-limit event. Its single nominal success used
nominal startup and placement parameters, so it does not establish robustness
under the registered task's randomization. Guard qualification is reported
separately; no frozen-rider transfer has been demonstrated.

The recorded results identify the original diagnostic artifact. Fitting this
dataset again is not a promise of identical weights or rollout results across
devices and software versions. All examples were used for fitting; there is no
offline held-out split. At packaging, final evaluation seeds 1001, 1002, and
1003 remained unused. No final qualification is claimed.

## Integrity and provenance

Every numeric array is preserved bit-for-bit from `floor_dagger_round1.npz`,
including its dtype and shape. Only the source-location strings inside
`dataset_notes` were made portable; those identifiers describe source records
and are not additional files included here. `provenance.json` records both
archive hashes and hashes of each array's C-order element bytes, with dtype and
shape alongside them. Checkpoints and videos are not bundled.

## Additional warm-entry research dataset

[`warm_entry_demo.npz`](warm_entry_demo.npz) is a separate, approximately
338 KiB dataset containing **2,072 pairs**. The default `demo.npz`, its recipe
and its provenance remain unchanged. The additional archive contains the
original 1,322 pairs plus 750 samples from a successful scripted replay after
a one-second HOME hold. [`warm_entry_provenance.json`](warm_entry_provenance.json)
records source, bundled and per-array hashes, the fitting recipe, and the
successful and failed evaluation results.

**Known collector defect:** the added trajectory's first actor history was
all zero. Resetting the observation manager cleared its history, and the
next observation call did not append a measured frame. This was discovered
after collection; it was not designed as data augmentation. These samples
are preserved as collected, not rewritten or described as corrected-history
demonstrations. The teacher completed that legacy diagnostic at 14.16 s and
retained the mount through 15 s.

The additional archive uses the same observation/action interface. Its
`observations`, `actions` and `active_mask` shapes are `(2072, 1, 960)`,
`(2072, 1, 12)` and `(2072, 1)`. The mask is all true. `times` and
`trajectory_id` each contain 2,072 entries; IDs `0`, `1` and `2` identify the
750 nominal teacher pairs, 572 failed-clone visited states, and 750 legacy
warm teacher pairs. Time restarts for each trajectory. It also contains
scalar `seed` and portable `dataset_notes`; unlike the default archive,
it has no `expert_actions` or `imitation_variant` array. Every numeric array
is bit-for-bit identical to the source combined archive.

Use the existing fitter with this explicit dataset and a fresh output path:

```bash
uv run python skateboard/tools/clone_mount_demo.py \
  --dataset skateboard/mount_demos/warm_entry_demo.npz \
  --output-dir logs/mount_demo/warm_entry_01 \
  --steps 2500 --seed 10 --device cpu --threads 2
```

The recorded experiment used the published defaults: batch size 128 and
learning rate 0.001, one normalization update over all 2,072 examples, then
2,500 supervised actor updates. The critic stayed untrained, exploration
parameters were unchanged, and the PPO optimizer remained fresh and
unstepped. The tool exports a prototype checkpoint and JSON; it does not
run PPO, evaluation, controller startup, or hardware motion.

The recorded candidate had these development results at seed 10:

| Entry or test | Physical outcome |
| --- | --- |
| Nominal floor start | 1/1; completed at 14.12 s, retained through 15 s. |
| Legacy HOME-settled, all-zero history | 1/1; completed at 14.22 s, retained through 15 s. |
| Corrected HOME-settled, measured history | 1/1; completed at 14.26 s, retained through 15 s. |
| Registered randomized starts | 0/4; three body-ground failures and one timeout. |
| Controller startup simulation: 2 s measured-pose hold and 2 s target fade | 0/1; only 0.66 s stable dwell, below the required 1.5 s. |

For the corrected comparison, exactly one
`observation_manager.compute(update_history=True)` call after reset filled
all 20 frames with the same nonzero measured frame, without a physics step.
The original BC actor failed from that same physical state and identical
history: it timed out at 15 s with no stable-goal dwell and one joint-limit
trial. The new candidate passed without limits or saturation. This was a
separate evaluation; corrected-history samples were not added to training.

Reproduce the corrected settled-entry diagnostic with the public audit:

```bash
uv run python skateboard/tools/mount_audit.py \
  --stage mount --policy logs/mount_demo/warm_entry_01/policy.json \
  --output logs/mount_demo/warm_entry_01/settled.json \
  --nominal --home-hold-seconds 1 \
  --criterion physical --num-envs 1 --seed 10 --device cpu
```

The public command reproduced the recorded 14.26 s result, all 45 aggregate
metrics, and the exact initial measured-history hash with the original candidate.
To record that same attempt, pass the same entry options to the renderer:

```bash
uv run python skateboard/tools/render_mount.py \
  --stage mount --policy logs/mount_demo/warm_entry_01/policy.json \
  --output logs/mount_demo/warm_entry_01/settled.mp4 \
  --nominal --home-hold-seconds 1 \
  --num-envs 1 --env-index 0 --seed 10 --device cpu
```

Reports and videos label these options as entry diagnostics. The policy still
has 15 seconds after activation, with the unchanged 1.5-second goal dwell.
A failed HOME hold aborts the attempt without a reset or retry. Omitting both
entry options retains the registered randomized-reset audit. These commands
do not execute the controller's measured-target hold, fade, or rider handoff.

The controller startup diagnostic additionally used a one-second HOME settle
before the measured-pose hold, fed back effective applied actions, and allowed
15 s after inference began. It failed despite deck contacts at the deadline.
It is a simulation approximation, not full ROS or hardware parity. Every
readiness-guard verdict failed; rider handoff and hardware remain unqualified.

The numeric data reproduces the fitting input, not a promise of identical
weights or outcomes across devices and software versions. No checkpoints or
videos are included. Final seeds 1001, 1002 and 1003 remain unused. To measure
the randomized result of a newly fitted artifact, use `mount_audit.py` as above
with the new `logs/mount_demo/warm_entry_01/policy.json` path.
