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
