# Mount, confirm, and run v6 or v13 in simulation

The included learned actor mounts from the floor into the split stance: **left feet on the deck, right feet on the floor**. Use explicit `board_relative_yaw_hold_v1` feedback after the handoff to the unchanged v6 or v13 rider. All four registered seed-10 software-button cases pass: prepared walking and nominal entry, each with v6 and v13. These are four specific simulator cases, not an approach-distribution or hardware qualification. See the [qualification evidence](evidence/split_mount_v1/QUALIFICATION.md).

[Watch the qualified v6 replay](evidence/split_mount_v1/walking_v6.mp4): a neutral walking-mode prefix beside the board, software-button Mount, then fresh L1. It does not show directional approach or navigation.

This is simulation only. The current rider phase holds position with automatic yaw correction and centered operator sticks; it does not provide manual riding or forward skateboard travel. The original zero-command rider tests still fail yaw retention.

## Set up once

Walking currently admits **Darwin 24.6.0, arm64, little-endian, Apple clang 17.0.0 (clang-1700.0.13.5)** with exact compiler checks. Other Mac/compiler profiles and Linux/Sherlock/Pupper walking backends are not admitted. Install Git and `uv`; live input also needs a local GLFW/OpenGL display. Run each command successfully before continuing.

Fetch the PR head, verify it contains the tested runtime source, and ensure those runtime files are unchanged:

```sh
set -e
git clone https://github.com/lai-ethan/cs123_skateboard_pupper.git
cd cs123_skateboard_pupper
git fetch origin pull/1/head:mount-pr
git checkout --detach mount-pr
mount_runtime=422afe1fcb77e4d5baddbdd53f7c5e1bf1ae6db5
git merge-base --is-ancestor "$mount_runtime" HEAD
git diff --exit-code "$mount_runtime" -- src skateboard/tools \
  skateboard/deploy/pupper_mount.patch skateboard/deploy/launch_mount.py \
  skateboard/policies/split_steer_v6_max0.3_policy.json \
  skateboard/policies/split_steer_v13_max0.3_policy.json pyproject.toml uv.lock
test "$(shasum -a 256 skateboard/policies/split_mount_v1_floor_free_policy.json | cut -d ' ' -f 1)" = \
  9dd6d0ec1439ad7b8935a11b366545de04769c8ac8d46f6d170015734c9d52cc
uv sync --frozen --no-dev --extra cpu

git clone https://github.com/cs123-stanford/pupper_gait_deploy.git ../pupper_gait_deploy_mount
git -C ../pupper_gait_deploy_mount checkout --detach 70df56dd47e98195b7d51fe7ff7194a2581b0e0d
mount_patch="$PWD/skateboard/deploy/pupper_mount.patch"
git -C ../pupper_gait_deploy_mount apply --check "$mount_patch"
git -C ../pupper_gait_deploy_mount apply "$mount_patch"

mkdir -p ../pupper-sim-runs ../pupper-sim-cache
export PYTHONDONTWRITEBYTECODE=1 FORCE_CPU=1
export PYTHONPATH="$PWD:$PWD/src"
uv run --frozen --no-dev --extra cpu python -m skateboard.tools.legacy_walk.setup_native \
  --policy ../pupper_gait_deploy_mount/policies/legacy_walk_policy.json \
  --output ../pupper-sim-cache/mount-walk-native
```

Use fresh companion/backend directories. Walking setup builds its native backend and writes `admission.json` only after its checks pass. The separate ABI 3 controller bridge can compile into the external cache on first launch. No ROS installer or native training checkpoint is needed. [Backend details](tools/legacy_walk/README.md).

## Choose v6 or v13 and run

From the configured repository root, change `rider_version=v6` to `v13` and use a fresh output name for each attempt:

```sh
rider_version=v6
uv run --frozen --no-dev --extra cpu python skateboard/tools/button_mount.py \
  --deploy-repo ../pupper_gait_deploy_mount \
  --entry-mode walking --startup-profile walking_prepared_measured_q_20ms_sim_v1 \
  --rider-control-profile board_relative_yaw_hold_v1 \
  --mount skateboard/policies/split_mount_v1_floor_free_policy.json \
  --rider "skateboard/policies/split_steer_${rider_version}_max0.3_policy.json" \
  --walk-policy ../pupper_gait_deploy_mount/policies/legacy_walk_policy.json \
  --walk-backend ../pupper-sim-cache/mount-walk-native/admission.json \
  --cache-dir ../pupper-sim-cache/mount-controller \
  --output "../pupper-sim-runs/mount-${rider_version}-001" \
  --seed 10 --buttons auto --record-replay \
  --max-wall-seconds 300 --max-control-steps 1975 --max-physics-steps 9875
```

This runs the automatic software-button walking sequence. To use a controller, replace `--buttons auto` with `--buttons live --device gamepad --gamepad-id 0`. For keyboard input use `--buttons live --device keyboard`.

| Action | Gamepad | Keyboard |
| --- | --- | --- |
| Enable walking | Hold RB | Hold Space |
| Move / turn | Left stick / right stick horizontal | WASD / Q and E |
| Mount | Square / X | M |
| Confirm rider after READY | Fresh L1 / left-bumper press | Fresh C press |
| Stop | Right-stick press | Escape |

Walk beside the board, release enable and center the sticks, then press and release Mount. Wait for READY and the physical-placement check; release any early L1 press and make a **fresh** press. Keep sticks centered during riding. Early or held confirmation cannot become a later accepted press. Moving a stick disables yaw correction; it does not steer the rider. Stop, lost focus, disconnection or stale input ends the attempt without automatic resume.

The post-HOLD placement gate is ±1 cm horizontally and ±0.05 rad yaw around the measured nominal prepared pose; its center is documented in the evidence. Mount does not navigate there. The selected 725-control prefix contains 450 walking controls, 100 HOME alignment, 75 extra HOME settling and 100 measured-position HOLD controls. The 1975-control/9875-physics caps cover that registered prefix, not arbitrary live waiting or walking. Software-button qualification does not establish connected-gamepad operation or every live approach trajectory.

For a nominal stationary run, use `--entry-mode nominal --startup-profile board_mount_fade_20ms_sim_v1`, omit both `--walk-*` arguments and use 1400 controls/7000 physics steps. That mode does not need the walking-backend setup. Keep **both** explicit profile flags: default startup fade is two seconds and default rider control is `nominal_neutral`. Append `--check` for a read-only path/contract check; it does not run physics or inspect a gamepad.

## What the result covers

Mounting, readiness, fresh L1, the 0.5-second rider blend, 0.3-second arming dwell and full 10-second riding-retention checks remain separate and unchanged. Yaw feedback uses measured board orientation only while RIDING, armed and raw-stick-neutral. Required board measurements older than 100 ms or invalid/degenerate measurements fault the profile. Simulation uses sampled noisy pose and ideal timestamps; a real camera/contact provider has not been implemented or qualified.

The [yaw-profile details](BOARD_YAW_HOLD_QUICKSTART.md) describe the fixed filter, cap and slew limit. The shipped actor is PPO2000/BC2000; later near-goal/rehearsal policies failed floor mounting and are not shipped. [Training and research history](GROUND_LANDING_TRAINING.md) explains those experiments and the separate native-checkpoint requirements for reproduction. The JSON's export-time metadata is preserved exactly; subsequent qualification is recorded in the evidence files.
