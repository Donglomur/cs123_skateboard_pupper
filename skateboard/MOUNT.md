# Teleoperate beside the board, then mount

**Current simulator entry:** use the included learned PPO2000 actor and explicit
board-relative yaw-hold profile in [MOUNT_QUICKSTART.md](MOUNT_QUICKSTART.md).
All four registered software-button cases pass: prepared walking and nominal
entry, each with v6 and v13. [Qualification evidence](evidence/split_mount_v1/QUALIFICATION.md)
records the scope, exact hashes and original neutral-rider failures. Physical-robot
mounting is not enabled. [Training history](GROUND_LANDING_TRAINING.md) keeps the
later failed research continuations separate from the shipped actor.

## Historical prototype and reference-policy results

The mounting target is **left feet on the deck, right feet on the floor**, with a
separate confirmation before transfer to the existing split rider. At this stage, work
used a [board-aware policy and reverse curriculum](BOARD_MOUNT.md): contract 4
observes simulated board pose/support and issues direct joint targets. Its
untrained fixed-board stance baseline passed 64/64 randomized near-goal starts
and 1/1 nominal start. Job **54273572** was submitted to learn the one-foot
transition from that zero-update checkpoint. Full-floor mounting and transfer
to both v6 and v13 were then unqualified.

This page preserves the earlier legacy and `mount-reference` interfaces. The
reference task was introduced after a learned approximation of the demonstration
drifted before first deck contact; it preserves the motion as a fixed joint
reference with learned residual corrections.

**At this historical stage there were no qualified learned mounting weights.** A zero-residual actor runs
the scripted reference. Its successful simulation replays establish a baseline
for learning. One nominal simulation executes transfer to the learned v6 rider
and retains alignment for three seconds; a longer neutral follow-up fails the
lateral-alignment limit. The first reference-residual GPU pilot improved
stance retention but introduced joint-limit violations and lost both nominal
entry passes. It failed acceptance; randomized robustness and physical robot
operation remain unestablished.

## Verified status

| Candidate and condition | Result | What it establishes |
|---|---|---|
| Board-aware contract 4, current fixed-board settle stage | Untrained constant stance: 64/64 near-goal + 1/1 nominal strict passes | Fixed-board starting stance established; no floor mount or rider-handoff qualification |
| Zero-residual reference, nominal floor start | Physical and guard proxy PASS at 13.66 s; retained through 15 s | Exact replay of the scripted teacher |
| Same baseline, nominal physics after a corrected 1 s HOME hold | Physical and guard proxy PASS at 13.66 s; retained through 15 s | Correct reference activation and measured-history initialization |
| Frozen scripted teacher, four randomized development starts | 0/4 complete | Nominal feasibility does not provide randomized robustness |
| Zero-residual baseline, four-world training mixture | Nominal anchor passes at 13.66 s; three randomized worlds fail | Training-exposure check; **not the registered randomized benchmark** |
| Scripted baseline with simulated controller startup: 2 s measured-position hold, 2 s fade | Physical and guard proxy PASS at 13.68 s; retained through 15 s | One nominal startup/readiness check |
| Same untrained scripted mount, C++ handoff to the learned v6 rider | Fresh simulated L1 at 13.68 s; RIDING at 14.18 s; stable through 17.18 s | One nominal neutral-command handoff; no learned mounting or randomized qualification |
| Same nominal handoff, 10 s neutral retention after RIDING | **FAIL**: lateral offset first exceeds 25 mm at 17.56 s, 3.38 s after RIDING | The registered 3 s pass remains valid; sustained neutral alignment is not established |
| Canonical-stance v6 control, 10 s neutral riding | PASS for all 500 RIDING samples; minimum lateral margin 7.512 mm | A separate settled-stance control, not a floor mount or repaired handoff |
| Reference-residual v5 GPU pilot, 64 development starts | Retained stance/dwell 0 → 16; joint-limit trials 0 → 51; nominal and HOME-held audits fail | Better support/stance behavior, but failed acceptance; **16 is not a strict physical-pass count** |

The reference replays match all 750 issued targets, all 44 aggregate physical and
guard metrics, and recorded physical states of the original teacher exactly.
The nominal and HOME-held runs have no hard joint-limit crossings or torque
saturation. Startup included a 1 s HOME settle before the measured hold; all
startup/handoff times above start at first inference. The separate handoff run
used the actual C++ transition logic and the learned v6 actor. A simulated
operator confirmed only after READY and physical-goal completion. Neutral commands
were armed at 14.52 s, and the stance remained stable for three seconds after
RIDING, through 17.18 s, without limits, saturation or contact loss. The original
15 s physical/guard audit also passed; the extension did not rescue a failed mount.

The three-second endpoint had only 1.708 mm of lateral margin. A separate
10 s neutral-retention follow-up exactly reproduced the first 859 trace rows
through 17.18 s, then **failed lateral alignment**: error first reached
25.041 mm at 17.56 s, peaked at 33.874 mm at 21.94 s, and ended at 32.930 mm at
24.18 s. It stayed outside the 25 mm bound after the first breach. Both left
deck supports, both right floor supports and all other physical predicates
remained satisfied; there were no hard terminations, joint-limit crossings or
torque-saturation samples. The original 15 s physical/guard pass and registered
three-second retention pass are unchanged.

A separate canonical-stance v6 control passed ten seconds of neutral riding in
the same full-shell plant: maximum lateral error 17.488 mm, final error
15.006 mm, and no joint-limit crossings or saturation. It starts from the
established split-stance reset with 14 mm clearance, settles for 2 s under the
constant SKATE target, then uses measured history and a 0.5 s rider blend. It is
not a floor-start mount; its activation, history and random samples differ.
This supports investigating the mounting endpoint and contact layout, but does
not establish that changing foot depth alone repairs retention. An offline
candidate coupling body and joint motion passed its geometry screen but failed
the subsequent command-headroom screen. It has **not been physically simulated**,
and does not replace published reference table v1 or the reference used by the
v5 pilot.

This is an untrained scripted mounting baseline followed by a learned rider.
The longer test establishes a neutral-alignment failure, not a fall or lost foot
support. Full ROS compilation, real sensor/gamepad transport, hardware and
randomized handoff reliability remain untested. A readiness proxy alone still
does not prove a completed or sustained transfer.

## Reference and residual contract

`--stage mount-reference` selects
`Mjlab-SkateSplit-MountReference-Pupper-v3`. It is a separate interface from the
legacy `mount`, `one-foot` and `settle` tasks.

| Field | Reference task |
|---|---|
| Export contract | `contract_version: 3` |
| Mount skill metadata | `mount_skill.schema_version: 2`, `stage: mount` |
| Reference table | `mount_reference.version: 1` |
| Actor | 20 frames × 48 values = 960 inputs; 12 residual outputs |
| Critic | 138 values; includes 25 reference/command/time values beyond the legacy critic |
| Reference clock | One row per 50 Hz policy tick, starting at activation tick zero |
| End behavior | Hold the last row; no looping, interpolation or resampling |

The frozen table contains 751 rows of absolute joint targets in radians. Its
source is the packaged
[`mount_reference_v1_teacher.npz`](../src/mjlab/tasks/pupper_skate/data/mount_reference_v1_teacher.npz),
identified by SHA-256
`dfb0b3ad2d5f08e3f3a98c2a70b508032c4f5cc02b27875734104a671904c419`.
The source waypoints are sampled once into float32 targets; runtime lookup uses
that frozen table. The exported
[`mount_reference_v1.json`](../src/mjlab/tasks/pupper_skate/data/mount_reference_v1.json)
also records a separate digest of its canonical float32 target table. The
packaged training/audit loader verifies the source-file digest; table loading
verifies the target-table digest. Companion JSON validation cannot independently
authenticate the source NPZ. This is an explicit scripted motion,
including its nominal feedforward compensation; it is not a learned trajectory.

At tick `k`, the commanded target is the physical-limit-clipped equivalent of
`q_ref[k] + 0.75 * residual`. The implementation retains the teacher's float32
HOME-offset arithmetic so an exact zero residual reproduces its commands.
Gains remain `kp=5.5`, `kd=0.25`, with a 3 Nm torque cap. The reference advances
once when a command is applied, not when observations or exports are read. A
HOME prehold pauses the reference and activates row zero only after that hold.

The final 12 actor channels now contain `q_ref - HOME` in radians under this
versioned contract. The previous-action channels contain the **previous total
clipped command**, expressed as `(q_command - HOME) / 0.75`, rather than the
residual alone. This feedback is the issued command, not a measurement of the
actuator-delay realization. Existing sensor noise and IMU latency remain active;
board pose, contact truth and geometry remain privileged critic/evaluation data.
The critic adds reference offsets, the previous effective command and remaining
horizon fraction. The action-rate penalty follows changes in the total command.
Legacy exports keep their existing zero-reference semantics.

The 15 s audit issues rows 0–749; holding row 750 does not extend its deadline.
The reference task has a **finite 15 s training horizon** and disables initial
random episode ages, keeping the reference phase aligned with the deadline.
Timeouts are not bootstrapped as continuing locomotion. Physics, collision
geometry, gains and success thresholds are shared with the full-floor mounting
task: a free board, actual left-foot deck support and right-foot floor support,
1.5 s continuous stable-goal dwell, then retention through 15 s. Position, yaw,
motion, body-contact, hard-limit and torque checks are unchanged.

## Reproduce the scripted baseline

Run these commands from the repository root in an environment installed from
this checkout. Use a fresh output directory. The initialization command constructs
and exports an **untrained zero-residual actor and untrained critic**; it performs
no optimizer updates or physics rollout.

```bash
uv sync --frozen --no-dev --extra cpu
FORCE_CPU=1 uv run --no-dev --extra cpu python skateboard/tools/train_mount.py \
  --stage mount-reference --initialize-only --device cpu --seed 10 \
  --action-std 0.03 --output-dir logs/mount_reference_baseline
```

The output contains `model_0.pt`, `policy.json` and `run.json`. Provenance labels
the export `untrained_scripted_reference_baseline`; stochastic exploration is
separate from its exactly zero deterministic residual. Audit the exported JSON
for both entry conditions:

```bash
FORCE_CPU=1 uv run --no-dev --extra cpu python skateboard/tools/mount_audit.py \
  --stage mount-reference --policy logs/mount_reference_baseline/policy.json \
  --output logs/mount_reference_baseline/nominal.json \
  --num-envs 1 --seed 10 --device cpu --nominal --criterion combined

FORCE_CPU=1 uv run --no-dev --extra cpu python skateboard/tools/mount_audit.py \
  --stage mount-reference --policy logs/mount_reference_baseline/policy.json \
  --output logs/mount_reference_baseline/home_held.json \
  --num-envs 1 --seed 10 --device cpu --nominal \
  --home-hold-seconds 1 --criterion combined
```

`--nominal` removes startup physical randomization and placement noise while
retaining sensor noise and IMU latency. The HOME hold keeps continuous physics,
then calls `compute(update_history=True)` to seed twenty repeated, finite,
nonzero measured frames. The hold consumes none of the 15 s policy horizon;
a failed hold is recorded without retry. It is a separate entry diagnostic,
not the controller's measured-position hold/fade procedure.

To inspect the same first episode visually:

```bash
FORCE_CPU=1 uv run --no-dev --extra cpu python skateboard/tools/render_mount.py \
  --stage mount-reference --policy logs/mount_reference_baseline/policy.json \
  --output logs/mount_reference_baseline/home_held.mp4 \
  --num-envs 1 --env-index 0 --seed 10 --device cpu --nominal \
  --home-hold-seconds 1
```

The renderer preserves the initial and terminal pre-reset frames. A successful
zero-residual video must be described as a **scripted demonstration**.

## Completed residual pilot and training-constraint repair

The v5 pilot completed on an L40S in **12 min 03 s**. It used source revision
`81e2f9a`, 32 critic-only calibration updates followed by 160 PPO actor updates,
with 2,048 worlds and 32 steps per update. During calibration,
applied and stored residuals stay exactly zero and all actor parameters,
including exploration variance, stay fixed. Actor and critic normalizers collect
statistics, then freeze. Warmup progress and the calibrated
boundary must survive checkpoint/resume without repeating completed updates.

Training exposure is 25% exact nominal full-floor anchors and 75% randomized
full-floor starts. Anchors retain observation noise and IMU latency. There are
no HOME-held anchors or intermediate-trajectory resets in this pilot. This
mixture applies only to training; ordinary audits retain the registered
randomized distribution. The remaining controls were seed 10, discount 0.997,
GAE lambda 0.95, PPO clipping 0.2, learning rate 3e-4 with adaptive KL target 0.01,
four epochs and four minibatches, action standard deviation 0.03 and zero entropy
coefficient. This pilot added no phase-tracking reward or soft joint-limit cost.

Matched audits of 64 first episodes at development seed 10 gave:

| Metric | Zero-residual input | Learned v5 |
|---|---:|---:|
| Retained stance and goal dwell | 0 | 16 |
| Hard fall/body-contact failures | 59 | 3 |
| Both left feet on deck at the end | 4 | 57 |
| Trials with actual hard joint-limit crossings | 0 | 51 |
| Trials with torque saturation | 0 | 0 |

Both batch physical and guard verdicts failed. Learned nominal and corrected
HOME-held tests also failed: each reached 15 s with four foot supports, zero
stable-goal dwell and a joint-limit violation. **No weights are promoted, and
the failed recipe must not be extended unchanged.**

The historical `retained_successes` metric checks stance/dwell retention but
does not intersect it with individual joint-limit and saturation flags. The
older aggregate report cannot recover that intersection, so the 16 retained
trials must not be reported as 16 strict physical passes. New audit reports add
`strict_physical_accepted_per_trial`, `strict_physical_accepted_trials` and
`strict_physical_acceptance_rate`, alongside per-trial retention and limit flags.
Strict acceptance requires retained first-episode stance, no hard-limit crossing
and a torque-saturated sample fraction at most 5%; readiness remains separate.
These fields add visibility without changing existing metrics, thresholds,
batch verdicts or evaluation dynamics.

The subsequent repair makes **actual joint-limit crossing a training failure**.
The training entry point installs `mount_joint_limit_violation` for all four
mounting stages, with no new CLI switch: measured joint position below the
physical lower bound minus `1e-4` rad, or above the upper bound plus `1e-4` rad,
terminates the episode. It runs immediately before `mount_success`, preserving
the existing success veto and -10 failure cost. Registered audit/play tasks and
`--initialize-only` remain unchanged, as do the reference, command clipping,
physics, reward definitions and export contract versions. Training provenance is
recorded in `mount_training_contract` schema 1; inherited checkpoints are identified
separately so old v5 weights are not credited with the new objective.

Nominal diagnosis found physical overshoot despite in-bounds issued targets;
tightening the target clamp would not address the observed training mismatch.
Its terminal longitudinal error was also 62.47 mm against the 40 mm bound, a
separate reason for zero dwell. There has been no follow-up GPU pilot of this
reference-residual recipe, and the constraint repair does not claim to solve its
endpoint error. Current training uses the separate [board-aware curriculum](BOARD_MOUNT.md).

Any future reference-residual training must preserve both nominal and HOME-held
combined passes and compare strict per-trial physical acceptance on the same 64 development starts,
recording guard results and failure types separately. Input exports must pass
CPU/CUDA replay gates before training. The Slurm entry point remains
[sherlock/submit_mount.sh](sherlock/submit_mount.sh); a new experiment requires a
fresh output directory and explicit input/source provenance. Reserved
qualification seeds 1001, 1002 and 1003 remain untouched; a development result
alone cannot qualify a learned policy or hardware.

## Starting arrangement and controller integration

The robot starts on the board's right, facing the same way. The nominal board
centre is 23 cm to the robot's left and 1 cm behind its body origin; the goal
offset is 14.6 cm left. Registered full-floor randomization covers approximately
1 cm placement error and 0.05 rad relative heading error. The board is the
measured 10.3 cm-high mini cruiser. This is a manually aligned mounting task,
not board detection or approach planning.

The companion workflow provides Square to request mounting, a fresh L1 press
after READY to confirm rider transfer, neutral-stick gating and the existing
e-stop. Its automatic handoff option remains disabled by default. Legacy/reference
proprioceptive readiness does not observe board contact; contract 4 adds intended
support checks. Frozen-but-finite motor feedback still
needs an upstream timestamp/watchdog.

Contract version 3 requires **50 Hz policy inference**. The stock controller
configuration `520/10` gives 52 Hz and is rejected by read-only preflight;
`500/10` gives the required nominal ratio, but does not validate actual ROS
scheduling. Follow [deploy/README.md](deploy/README.md) and the companion
`docs/MOUNT_HANDOFF.md` for explicit configuration and `launch_mount.py --check`.
These checks do not launch the robot. The full ROS build, hardware behavior and
transfer robustness beyond the single nominal v6 simulation remain unverified.
That scripted startup/handoff result does not qualify a future learned residual
actor or a v13 pairing; each must repeat the startup and transfer checks.

## Legacy curriculum and imitation results

The original interfaces remain available, with zero reference channels and the
HOME-relative action contract. Checkpoints transfer within these legacy stages;
they are not interchangeable with the new reference-task actor/critic contract.

| Stage | Task | Initial condition |
|---|---|---|
| `settle` | `Mjlab-SkateSplit-MountSettle-Pupper-v3` | Both left feet just above deck |
| `one-foot` | `Mjlab-SkateSplit-MountOneFoot-Pupper-v3` | Front left above deck, other feet above floor |
| `mount` | `Mjlab-SkateSplit-Mount-Pupper-v3` | Full floor start |

Advance stages only after their audit passes. The optional
`--initialize-split-mean` initializes a fresh settle actor at the known split
target. Earlier-stage exports are labelled and rejected by the mounting
controller as incomplete skills.

The original imitation actor completed one nominal mount at 14.14 s. A
coverage-only clone completed nominal and corrected HOME-held trials at
14.12/14.26 s, but both actors failed all four randomized development trials.
The coverage clone also failed the default 2 s controller fade (maximum dwell
0.66 s); a shorter experimental fade did not establish guard readiness.
A new clone fitted only the deeper teacher's successful nominal/warm samples
still failed nominal (fall at 6.74 s) and warm (yaw outside tolerance at 15 s).
Low offline action error was insufficient for closed-loop reproduction.

The legacy PPO preservation flags are recorded below. The current trainer also
installs the hard-limit failure described above, so rerunning these flags is a
new experiment rather than an exact replay of the historical training objective:

```bash
uv run --no-dev --extra cu128 python skateboard/tools/train_mount.py \
  --stage mount --device cuda:0 --iterations 300 --num-envs 2048 \
  --checkpoint logs/mount_bc/model_bc.pt --output-dir logs/mount_bc_ppo \
  --action-std 0.03 --freeze-actor-normalizer \
  --learning-rate 1e-6 --learning-rate-schedule fixed --learning-epochs 1
```

The explicit learning-rate override follows optimizer loading. These settings
preserved a nominal mount in a two-update check, but the 300-update pilot
completed 0/64 randomized trials both before and after training, lost its nominal
pass, and increased joint-limit trials from 24 to 42. Its actor is not promoted.
Critic normalization remained unfrozen in that legacy experiment. This failed
recipe is separate from the completed reference-residual v5 pilot above.

The original demonstration, cloning recipe and collection provenance are in
[mount_demos/README.md](mount_demos/README.md). Earlier scratch HOME-entry tests
accidentally used zero initial history; those records remain explicitly labelled
and separate from corrected measured-history results. No success thresholds were
relaxed to convert a failed run into a pass. Related simulation research is
summarized in [RESEARCH.md](RESEARCH.md); it does not establish this robot's
hardware or handoff performance.
