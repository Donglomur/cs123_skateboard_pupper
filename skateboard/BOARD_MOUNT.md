# Board-aware mounting in simulation

The target is a complete floor-start mount with both left feet supported by the
deck and both right feet supported by the floor, followed by an operator-confirmed
transfer validated separately with both the v6 and v13 riders. The new policy
observes board pose and intended foot support and trains through four explicit
starting stages.

The included learned `floor_free` PPO2000 actor passes all four registered
software-button cases with explicit board-relative yaw feedback: prepared
walking and nominal entry, each with v6 and v13. See [MOUNT_QUICKSTART.md](MOUNT_QUICKSTART.md) and
[the exact evidence](evidence/split_mount_v1/QUALIFICATION.md). The original
zero-command handoffs still fail yaw retention. Simulator results do not
establish camera/contact estimation or physical-robot mounting.

## Historical initial curriculum status

**The initial curriculum had no qualified learned full-floor mounting policy.** The untrained
constant-stance baseline passed the `settle_fixed` audit on **64/64 randomized
near-goal starts plus 1/1 nominal start**, retaining the stance through 15 s with
zero joint-limit trials or torque saturation. The feet start just above their
final supports on a fixed board: this establishes the curriculum's starting
stance, not a floor mount.

Job **54271270** was preempted after those input audits, before PPO. Its initial
checkpoint and all 14 archived artifacts were preserved and verified. We advance
from that exact **zero-update** checkpoint because the stage acceptance condition
is already met. Training is now at `one_foot_fixed`: 500 iterations, 2,048
worlds, 20% easier stance starts and matched before/after one-foot audits. The
first one-foot attempt, job 54273572, was preempted after its smoke test, before
PPO. Current job status is tracked in the draft PR. No one-foot learning result,
full-floor mount or board-aware controller handoff is qualified yet.

Initial job 54270636 stopped before simulation because its Slurm wrapper assumed
`BASH_SOURCE` was populated; the corrected wrapper passed regression checks.
Native CPU initialization/export and exact-checkpoint smoke also pass. Earlier
PPO wiring checks used a different normalization/latency configuration and do not
establish final-recipe learning performance.

See [MOUNT.md](MOUNT.md) for the earlier interfaces and historical results, and
the [companion board-aware guide](deploy/MOUNT_BOARD_AWARE.md) for the controller
contract and its current simulation-only scope.

## Observation and action contract

This is **contract 4**, `mount_skill.schema_version: 3`, with
`board_aware_mount.version: 1`. The actor consumes **four 67-value frames, oldest
first**: 268 inputs and 12 outputs. Native and JSON inputs use the same order.
The required policy period is 20 ms (50 Hz).

| Frame component, in order | Values |
|---|---:|
| Body angular velocity; projected gravity | 3 + 3 |
| Joint position relative to HOME; joint velocity | 12 + 12 |
| Previous issued, physically clipped HOME-relative action | 12 |
| Deck-body position in the robot body frame | 3 |
| First two columns of deck-body rotation in the robot body frame | 6 |
| Foot positions in the robot body frame: FR, FL, BR, BL | 12 |
| Qualified support flags: FL deck, BL deck, FR floor, BR floor | 4 |

Angular velocity is scaled by 0.25 and joint velocity by 0.05; the other listed
components use unit scale. Reset repeats the first measured frame four times.
At each policy step, `q_target = clip(HOME + 0.75 * action, physical joint bounds)`.
Previous-action feedback is the issued clipped target expressed in HOME/0.75
coordinates, before encoder bias and motor delay. There is no trajectory table,
motion phase, gait reference or velocity-command input.

The deck pose, kinematics and geometry-qualified load-bearing support flags
currently come from the simulator. Observation noise and inherited IMU latency
remain active in training and evaluation. The latency distribution `(0.5, 0.5)`
selects zero or one 20 ms policy tick after noise is applied, affecting angular
velocity and projected gravity only. `--nominal` removes physical and placement
randomization only. These inputs do not establish a camera or contact estimator
for the real robot. Exports explicitly record `hardware_qualified: false`.

A fresh actor's output weights are zero and its bias is
`(SKATE_SPLIT_POSE - HOME) / 0.75`. This is an **untrained constant-stance
comparator**, distinct from both a learned mounting policy and the earlier
contract-3 scripted-reference baseline.

## Reverse curriculum and acceptance

| Training stage | Audit `--stage` | Starting condition | Board root |
|---|---|---|---|
| `settle_fixed` | `board-settle-fixed` | Both left feet just above the deck | Fixed |
| `one_foot_fixed` | `board-one-foot-fixed` | Front left above the deck | Fixed |
| `floor_fixed` | `board-floor-fixed` | HOME floor start | Fixed |
| `floor_free` | `board-floor-free` | HOME floor start | Free |

Fixed stages remove the board's six root degrees of freedom at model creation.
The board is positioned once at reset; policy steps do not teleport it. Passive
wheel, truck and deck articulation remains. The final free-board stage restores
the full mounting plant. Initial partial poses are kinematic seeds, not recorded
successful transitions. Success from a partial start or fixed board cannot count
as a complete free-board mount.

Training terminates after 1.5 s of continuous physical-goal dwell. The separate
first-episode audit disables that success termination and requires retention
through the unchanged 15 s deadline. Geometry, support, alignment, motion,
body-contact, hard-limit and torque criteria remain explicit. Training adds a
0.02 rad interior joint-margin cost and alignment reward; measured joints more
than `1e-4` rad outside hard bounds terminate before success with the existing
-10 failure cost. The 50 completion bonus exceeds the discounted upper bound
of positive dense rewards at discount 0.99.

The first selected slice uses 500 PPO iterations, 2,048 worlds × 32 steps,
512/256/128 ELU actor and critic networks, **Identity actor normalization
(`obs_normalization=False`) and empirical critic normalization**, action
standard deviation 0.1, learning rate 3e-4, adaptive KL target 0.01, five epochs,
four minibatches, entropy coefficient 0.005 and GAE lambda 0.95. Its development
gate is at least 58 strict physical acceptances out of 64 first trials at seed
10, no joint-limit trials, no trial above 5% torque saturation, and a nominal
physical pass. This gate is neither an all-trials batch PASS nor policy
qualification. Advancement is reviewed, never automatic. Audits use one declared
starting stage without easier-start mixing. Reserved seeds 1001–1003 remain
untouched.

Checkpoint metadata binds the observation/action providers, HOME and limits.
`board_aware_training_state` records the configured stage separately from the
stage actually trained by the weights, source checkpoint hash and update counts.
Loading into a later stage does not relabel the policy until a PPO update returns.
The companion accepts only `floor_free`; that label alone is not qualification.

## Example commands

Run from the repository root in its configured Python environment, using fresh
output directories. Initialization performs no optimizer or physics steps:

```bash
FORCE_CPU=1 python -m skateboard.tools.train_board_mount \
  --stage settle_fixed --initialize-only --device cpu --seed 10 \
  --output-dir logs/board_mount_baseline
```

This campaign advanced from the audited zero-update baseline without optimizing
an already-passing starting stance. The selected one-foot slice, inside an
allocated CUDA environment, is:

```bash
python -m skateboard.tools.train_board_mount \
  --stage one_foot_fixed --device cuda:0 --seed 10 \
  --checkpoint logs/board_mount_baseline/model_0.pt \
  --iterations 500 --num-envs 2048 --save-interval 50 \
  --easier-start-fraction 0.2 \
  --output-dir logs/board_mount_one_foot

python -m skateboard.tools.mount_audit \
  --stage board-one-foot-fixed --policy logs/board_mount_one_foot/policy.json \
  --num-envs 64 --seed 10 --device cuda:0 --criterion physical \
  --output logs/board_mount_one_foot/audit64.json

python -m skateboard.tools.mount_audit \
  --stage board-one-foot-fixed --policy logs/board_mount_one_foot/policy.json \
  --num-envs 1 --seed 10 --device cuda:0 --nominal --criterion physical \
  --output logs/board_mount_one_foot/nominal.json
```

Run matched input audits before training as well. Later training stages require
an exact native checkpoint unless explicitly starting a new experiment with
`--from-scratch`; use a fresh output directory for every stage or resume. Sherlock's
[sherlock/submit_board_mount.sh](sherlock/submit_board_mount.sh) verifies source
and checkpoint hashes,
requests one A40/L40S GPU with four CPUs and 16 GB for a 60-minute slice, and
archives completed checkpoints atomically outside scratch. It does not requeue
or advance stages automatically. That allocation is not a completion-time claim.

For source packaging, transfer, submission and checkpoint resume, follow
[the Sherlock training guide](sherlock/BOARD_TRAINING.md).

## Controller-button validation still required

The simulation controller maintains the mount's four-frame history and an
independent 20 × 48 rider history throughout the hold and mount. The required
test starts with 1 s HOME settling, then Square captures a 2 s measured-position
hold. Policy activation seeds measured mount history and begins a 2 s fade;
that fade counts toward the 15 s mounting deadline. Readiness requires all four
intended supports plus the existing proprioceptive conditions. A fresh L1 after
readiness triggers the actual C++ 0.5 s target blend; neutral-stick arming follows.
Qualification requires ten seconds of neutral retention after RIDING, tested
separately with the real v6 and v13 actors in the free-board floor-start plant.

The [portable simulator launcher](deploy/BUTTON_HANDOFF_SIM.md) exercises this
software-button sequence with explicit policy and companion paths. Its 900-step
untrained timeout control matches the corrected frozen harness physically; no
mounting or rider-handoff success has passed yet. The host implementation also
checks freshness, cadence and faults. The ROS
launch path currently rejects contract 4 because the board estimator/subscriber
is absent. There is no hardware or ROS qualification, and no robot launch recipe
is implied by the simulation commands above.

The [deployment overview](deploy/README.md) distinguishes all three mounting
interfaces and provides read-only configuration checks.

## Historical evidence and comparison limits

The earlier contract-3 zero-residual scripted baseline passed nominal and HOME-held
mounting at 13.66 s. Its default startup passed at 13.68 s and simulated v6 transfer
reached RIDING at 14.18 s. The registered three-second retention pass remains
valid, but a separate ten-second follow-up breached lateral alignment at 17.56 s.
The scripted teacher completed 0/4 randomized starts.

The old L40S v5 residual pilot improved retained stance/dwell from 0 to 16/64,
reduced hard fall/body-contact failures from 59 to 3 and ended with both left feet
on deck in 57 trials. It also crossed joint limits in 51 trials and failed both
nominal entry tests. Its aggregate retained count omits individual safety
intersections; **16 retained trials is not 16 strict physical passes**.

The new auditor fixes an extra all-world control write during partial reset that
advanced surviving worlds' actuator-delay queues. New reports identify partial
reset protocol 2; surviving histories and delay state are preserved. Historical
single-world evidence is unaffected, but old multiworld trajectories are not
exactly comparable to the corrected auditor. Keep those results as historical
failures and use matched input/final audits under the new protocol for new claims.
