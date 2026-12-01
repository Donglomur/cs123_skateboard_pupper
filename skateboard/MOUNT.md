# Teleoperate beside the board, then mount

This adds a separate mounting training task and a companion-controller change.
The objective is **left feet on the deck, right feet on the floor**, followed by
the existing split rider. No completed training run or passing desk test alone
establishes that the physical robot can do this.

## Current evidence

The original imitation prototype completed one nominal floor-start mount at
14.14 seconds. Adding a successful settled-entry demonstration produced a
second prototype that completed the nominal start at 14.12 seconds and a
one-second HOME-settled start at 14.26 seconds. Both retained their stance
through the 15-second audit without joint-limit violations or torque saturation.
The corrected settled-entry comparison used identical physical states and
nonzero measured observation histories: the original actor failed, and the
second actor passed. These are individual development trials, not reliability
estimates. Both actors failed all four randomized development trials.

Earlier settled-entry diagnostics accidentally began with zero observation
history. Those artifacts are retained and explicitly identified in the
demonstration provenance; they are separate from the corrected measured-history
comparison. The collection history was not silently rewritten.

The second actor also failed a simulation of the controller's two-second
measured-position hold and two-second fade: its longest stable-goal dwell was
0.66 seconds, below the required 1.5 seconds. Standalone mounting success does
not establish that the complete button-triggered flow works.

A separate 300-iteration PPO pilot using the original actor completed zero of
64 randomized trials before and after training. Hard failures fell from 51 to
44, but joint-limit trials increased from 24 to 42, and the nominal pass was
lost. The original and coverage-only imitation checkpoints are retained; the
failed PPO candidate is not promoted. No hardware-qualified mounting policy
is included. The PR remains a prototype.

The controller integration supplies the button workflow; it does not make an
unqualified policy reliable. Its proprioceptive readiness guard can be false
even when the joint pose looks correct, so operator confirmation remains the
default. Simulation reports physical contacts and guard results separately.

## Launch once, then use the gamepad

Apply the companion-controller patch and build it once using the instructions
in [deploy/README.md](deploy/README.md). With a mounting candidate
and the chosen v6/v13 rider, the repository entry point is:

```bash
python3 skateboard/deploy/launch_mount.py \
  --deploy-repo /home/pi/pupper_gait_deploy \
  --mount /absolute/path/to/mount_policy.json \
  --rider "$PWD/skateboard/policies/split_steer_v6_max0.3_policy.json" \
  --check
```

`--check` validates the files and launch setup without launching ROS or changing
the installed configuration. After the required policy qualification and
first-run approval, the same command without `--check` launches the controller
stack. It uses a launch-specific configuration and leaves controllers inactive.
Then use X for walking, stop beside the board, and press **Square to mount**.
After READY and visual confirmation of placement, a **fresh L1 press** begins
the transition to the rider. Centre the sticks before driving. Right-stick
press remains the e-stop. The companion guide describes startup, timeout and
fault behavior; the complete ROS build and hardware flow remain unverified.

## What the first version assumes

- The operator walks Pupper to the **right** of the board, facing the same way.
- The board centre starts approximately **23 cm to Pupper's left and 1 cm
  behind its body origin**. The final riding offset is 14.6 cm to its left.
- The full mounting task trains with roughly 1 cm position error and 0.05 rad
  (2.9 degrees) relative heading error. This is a bounded starting arrangement,
  not a board detector. Mark a starting position on the floor for initial tests.
- The simulated board is the measured 10.3 cm-high mini cruiser. Mounting a
  different board requires updating the geometry and checking the poses again.
- The actor uses IMU/joint/action history, with the existing 48 x 20 input and
  12 joint-position actions. Board geometry and contact truth are critic-only.
  The camera is not required for this first, manually aligned version.

## The three training stages

| Stage | Task | Start | What a pass establishes |
|---|---|---|---|
| `settle` | `Mjlab-SkateSplit-MountSettle-Pupper-v3` | Both left feet above the deck | Can settle and hold this stance |
| `one-foot` | `Mjlab-SkateSplit-MountOneFoot-Pupper-v3` | Front left foot above deck, three feet above floor | Can finish this partial mount |
| `mount` | `Mjlab-SkateSplit-Mount-Pupper-v3` | All four feet on the floor side | Can perform the complete simulated mount |

The reset poses are lifted slightly clear of the surfaces to avoid initial
penetration. All three stages use the same actor/critic shapes, rewards, HOME
joint offsets, limits, gains and free-rolling board. Checkpoints transfer between
stages. An audit must pass before advancing. The earlier-stage policy exports
are labelled and rejected by the mounting controller as incomplete skills.

Rewards encourage clearance over the near edge, valid top-surface support,
correct final alignment, low motion, and restrained joint speed/torque. A stable
goal must persist for 1.5 seconds. Initial missing deck contacts are permitted.
The mounting model adds torso/leg collision geometry that the older riding
model omits; those approximate hulls still need comparison with the real robot.

## Train on Sherlock

Use the existing SSH alias `ssh sherlock`. The job reuses the existing
`$SCRATCH/skate/pytorch.sif` container and `$SCRATCH/skate/venv_c` environment
read-only. It does not overwrite the previous skateboard repository or jobs.
The default request is one GPU, four CPUs, 32 GB RAM and two hours on the public
`gpu` partition. All computation runs inside the Slurm allocation.

After staging this source into a new persistent project directory:

```bash
mount_src="$GROUP_HOME/$USER/pupper_mount/source"
bash "$mount_src/skateboard/sherlock/submit_mount.sh" \
  --source "$mount_src" --stage settle --iterations 1500 --num-envs 2048
```

The submission prints a job ID and run directory. Do not submit a duplicate
because it is pending. Check `squeue -j JOB_ID` no more often than once per
minute. The batch performs GPU preflight, available focused tests, a finite-step
smoke check, training, exact-checkpoint export/parity, and the mounting audit.
Checkpoint runs also audit the input policy before training. Both audits use
64 trials at development seed 10 and select the physical criterion; readiness
results remain visible. Owners is opt-in through `--partition owners,gpu` and
requires acceptance of preemption. Checkpoints are saved every 100 iterations;
automatic requeue is disabled. Resume an intact checkpoint into a fresh output
directory, specifying additional iterations.

The run directory contains:

- `slurm-JOB_ID.out`: diagnostic/training output.
- `status.json`: current batch step and eventual result.
- `train/run.json`: training provenance and exact `checkpoint_output` path.
- `train/model_*.pt`: resumable training checkpoints.
- `train/policy.json`: exported network, labelled with its curriculum stage.
- `audit.json`: first-episode success, retention, contact, joint and readiness
  measurements. A failed audit returns a nonzero job exit code.
- `input_audit.json`: matched baseline for a checkpoint-based run.

After a passing settle audit, use the exact checkpoint path recorded in
`train/run.json`:

```bash
bash "$mount_src/skateboard/sherlock/submit_mount.sh" \
  --source "$mount_src" --stage one-foot --iterations 3000 --num-envs 2048 \
  --checkpoint /absolute/path/to/settle/train/model_N.pt
```

Then, after a passing one-foot audit:

```bash
bash "$mount_src/skateboard/sherlock/submit_mount.sh" \
  --source "$mount_src" --stage mount --iterations 5000 --num-envs 2048 \
  --checkpoint /absolute/path/to/one-foot/train/model_N.pt
```

These iteration budgets are starting experiments, not promises of convergence.
If a stage fails, inspect its termination/contact metrics and video before
spending more iterations. Keep the previous passing checkpoint.

The optional `--initialize-split-mean` starts a fresh settle actor at the known
split target while retaining HOME action coordinates. For an imitation warm
start, the measured preservation settings are:

```bash
bash "$mount_src/skateboard/sherlock/submit_mount.sh" \
  --source "$mount_src" --stage mount --iterations 300 --num-envs 2048 \
  --checkpoint /absolute/path/to/model_bc.pt \
  --action-std 0.03 --freeze-actor-normalizer \
  --learning-rate 1e-6 --learning-rate-schedule fixed --learning-epochs 1
```

The explicit learning-rate override is applied after loading the optimizer.
The original 0.001 update erased the demonstrated motion; freezing actor
normalization alone did not fix that. These small-update settings preserved a
nominal mount in a two-iteration check, which does not establish convergence
or randomized robustness. The 300-iteration pilot above still failed the
physical audit. Critic normalization continues to update.

The portable imitation demonstration and its data are documented in
[mount_demos/README.md](mount_demos/README.md). Its critic is initially untrained,
and its JSON is not a qualified mounting policy.

Small policy/report/provenance files are copied to
`$GROUP_HOME/$USER/pupper_mount/results`, including failed-audit results. Full
training logs and checkpoints stay in `$SCRATCH/pupper_mount`. Preserve needed
checkpoints outside SCRATCH before its 90-day purge. The pre-existing scratch
environment can also be purged; it is reused here, not newly installed there.

For another Linux CUDA machine, the same entry point works from the repository:

```bash
uv sync --frozen --no-dev --extra cu128
uv run --no-dev python skateboard/tools/train_mount.py \
  --stage settle --iterations 1500 --num-envs 2048 \
  --output-dir /absolute/path/to/a/new/run
uv run --no-dev python skateboard/tools/mount_audit.py \
  --stage settle --policy /absolute/path/to/a/new/run/policy.json \
  --output /absolute/path/to/a/new/run/audit.json --num-envs 64 \
  --seed 10 --criterion physical
```

Use `skateboard/tools/render_mount.py` with the same stage, policy, seed, batch
size and selected environment index to record the first attempt without resets.
Audit and render also accept `--nominal --home-hold-seconds 1` to reproduce the
separately labeled settled-entry diagnostic. This keeps sensor noise and IMU
latency, holds HOME in continuous physics, then seeds the measured history
without resetting the robot. The 15-second policy horizon is unchanged; a
failed prehold is recorded without a retry. See the explicit commands in
[mount_demos/README.md](mount_demos/README.md#additional-warm-entry-research-dataset).
Final qualification should cover multiple reserved seeds and full floor starts;
a settle-stage pass or a nominal demonstration is not sufficient.

## What the controller change does

The companion `pupper_gait_deploy` patch adds an optional mounting policy inside
the student neural controller. **Square activates the mounting slot** when its
mount policy is configured. Motor control stays within the same controller;
walking commands are suppressed during mounting. It blends from measured joint
angles, runs mounting, and checks stable proprioception.

The initial hardware-testing mode requires a **fresh L1 press after READY** to
confirm placement. It then blends physical joint targets into the selected
v6/v13 rider, transforms observation history for the new default pose/action
scale, and requires neutral sticks before enabling driving commands. The normal
emergency stop remains available. Timeout or invalid/stale input latches a fault
instead of starting a new mounting attempt.

There is an experimental automatic handoff option, disabled by default. IMU and
joint pose can estimate readiness but do not prove that both feet are supported
by the board. The audit explicitly measures false readiness against simulated
contacts. Frozen-but-finite motor feedback also needs an upstream motor watchdog;
the neural controller has no motor-feedback timestamp. Do not label this an
autonomous contact detector.

The companion guide `docs/MOUNT_HANDOFF.md` documents the exact configuration and host
tests. Build the complete ROS controller on a matching ROS/Pupper system before
installation. The Mac tests cover pure C++ state/contract/history logic, not a
full ROS build or hardware operation. The mounting audit currently evaluates
mounting and the readiness proxy; **it does not execute or qualify the full
controller startup/blend/rider handoff**.

## Relation to the mounting paper

[Belov et al.](https://arxiv.org/html/2505.06561v1) trained an A1 in simulation,
starting with balance near the goal, then expanding the starting conditions.
Most learning used a fixed board; the free board was introduced late. Their
policy observed board pose/edge/contact information, and they separated
approaching from mounting after broad starts degraded walking.

Our pilot adapts the curriculum to Pupper's two-foot riding stance and existing
deployable proprioceptive actor. Starting with a free board and omitting board
observations makes this an additional research hypothesis. If contact acquisition
stalls, an explicit fixed-board curriculum or camera-derived board-relative goal
is a better next experiment than blindly extending the same run. The paper's
simulation results are not evidence that our hardware or handoff already works.
