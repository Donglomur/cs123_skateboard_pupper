# Caster mount on circle, v19 ride on square

**Selected policy: corrected stock-startup nominal simulation PASS on CPU and
GPU; prepared development cases FAIL. Broader robustness and hardware remain
unqualified.**
Use [`skate_mount_caster_residual_v2_policy.json`](../policies/skate_mount_caster_residual_v2_policy.json),
SHA-256 `176dd31ecd9d8c8211b3a9351dc18a3d7deae7c00c31cd690297f3da7e6fbbf2`.
This is a standalone learned 69-input mount policy; it does not need the external
encoder teacher used to generate training examples.

The frozen JSON passed the corrected software-button simulation at **52 Hz
policy inference and 520 Hz initialization targets/physics** in two CPU nominal
development cases: neutral walking prefix
(seed 43), and a nonzero walking approach (seed 44). The approach case commanded
0.1 m/s for 1 s, moved 11.06 cm, settled for 2 s, mounted, held continuously for
3 s, then rode v19 for 10 s and 2.156 m. All strict physical checks passed without
resets or teleports. The v2 harness applies every startup target at 520 Hz and
uses biased encoder positions consistently for activation, actor observations
and target conversion. The separate earlier results used approximate 52 Hz
startup targets and are retained only as historical evidence.

Completed Sherlock job 54501596 repeated the nominal seed 44 approach on GPU and
passed the full 43 s sequence: 3 s hold and 10 s riding, covering 2.155 m. Its
prepared seed 43 case passed entry parking but failed during mounting with shell
contact and tipping, stopping at 16.8269 s before hold or riding. The batch stopped
at this development gate; no protected trials ran. See the
[GPU qualification evidence](release_evidence/gpu_qualification.json).

A prepared-condition CPU development case (seed 43) **failed during mounting**,
despite passing the entry parking check. Its first shell contact occurred at
17.3269 s, reference frame 315; it stopped at 20.9615 s with shell-contact,
joint-limit and tipping failures. It did not reach hold or riding. See the
[prepared failure evidence](release_evidence/prepared_development_failure.json).
The CPU and GPU nominal passes remain valid, but broader robustness is unqualified;
protected-seed and physical-robot qualification have not been performed. These few
development runs are not a measured success rate over placement or hardware
variation. See [corrected nominal evidence](release_evidence/nominal_development.json)
and the [reproduction README](README.md).

The live robot's installed binary, configuration, trims and gamepad stop behavior
have not been inspected by this campaign. No robot was actuated to prepare this
document. Simulation uses transcribed controller logic, not a connected gamepad.

## What the operator will use

| Control | Stock controller slot | File installed from `pupper_gait_deploy/policies/` |
| --- | --- | --- |
| X | `neural_controller_default` | `default_policy.json` — walking |
| Circle | `neural_controller_three_legged` | `three_legged_policy.json` — replace with the selected mount |
| Square | `neural_controller_student` | `test_policy.json` — frozen caster v19 |
| Triangle | `neural_controller` | Stock: legacy walk. A robot-specific split-hold configuration is optional. |
| Right-stick press / R3 | Gamepad e-stop | Relaxes motors when controller deactivation is processed. |

The mount's **69 inputs, history1** are bundled reference joints/velocities,
reference orientation relative to the IMU, gyro, measured joints/velocities and
previous action. It needs no board-pose feed, camera or contact sensor. A person
aligns the robot and decides when it is mounted; circle does not perform visual
navigation, and square has no deck-contact/readiness interlock.

The complete walk → mount → ride sequence requires live IMU orientation
(quaternion) and angular velocity (gyro), plus measured positions and velocities
for all 12 joints through the controller's hardware state interfaces. The mount
actor uses the joint velocities; v19 uses joint positions without that velocity
input. Verify these readings before activation.
The policy JSON's `use_imu` flag does not enable the IMU in the robot description
or hardware driver; the installed URDF/hardware configuration must supply it.

Mounting and riding use separate policies, both loaded before the sequence.
Circle runs the mount and automatically keeps tracking its final reference
frame; Square manually switches to the frozen v19 rider. There is no redeployment
between those buttons and no automatic switch to riding. The older custom
`launch_mount.py`/square-to-mount/L1-confirmation workflow is a different policy
contract and is not used here.

## Prepare files without starting controllers

The commands below are for a future operator session in the robot's existing
`~/pupper_gait_deploy` checkout. If already connected by SSH, use that shell;
this procedure does not need Sherlock. Have the source repository containing the
selected mount and v19 files on the robot, and begin in that repository's root.
The [reproduction README](README.md) describes the pinned public deployment
checkout used for offline validation and the simulated walker; no private sibling
checkout is required.

```bash
CASTER_REPO="$PWD"
CASTER_MOUNT="$CASTER_REPO/skateboard/policies/skate_mount_caster_residual_v2_policy.json"
CASTER_V19="$CASTER_REPO/skateboard/policies/split_caster1_steer_v19_max0.3_policy.json"
(
set -e
cd ~/pupper_gait_deploy

python3 download_policy.py --validate-only "$CASTER_MOUNT"
python3 download_policy.py --validate-only "$CASTER_V19"
printf '%s  %s\n' \
  '176dd31ecd9d8c8211b3a9351dc18a3d7deae7c00c31cd690297f3da7e6fbbf2' "$CASTER_MOUNT" \
  'd8e0d211a744dd1381434c07b41655f0a4525e6dfac7e3065a0da3b7e1d73f85' "$CASTER_V19" \
  | sha256sum --check
sha256sum policies/default_policy.json
git rev-parse HEAD
)
```

Compare the mount hash with the selected hash above and the
[release manifest](release_manifest.json). Frozen v19 must be
`d8e0d211a744dd1381434c07b41655f0a4525e6dfac7e3065a0da3b7e1d73f85`.
The walking JSON used by the simulation is
`ecf3a4ab8ea392dccda64977faa29d813dadc0d6099ae3abff5f84cc57156712`;
a different installed walker changes the approach and entry-state evidence.
The mount validator should report69 inputs, history1, gains5.5/0.25,
action scale0.75, and751 frames at50fps, lasting15s. File validation checks
compatibility, not mounting performance or the installed binary.

Back up the existing policy slots and local configuration, then stage the files:

```bash
(
set -e
cd ~/pupper_gait_deploy
CASTER_BACKUP="$(mktemp -d "$PWD/caster-backup.XXXXXX")"
cp config.yaml "$CASTER_BACKUP/config.yaml"
cp -R policies "$CASTER_BACKUP/policies"
printf 'Backup: %s\n' "$CASTER_BACKUP"

cp "$CASTER_MOUNT" policies/three_legged_policy.json
cp "$CASTER_V19" policies/test_policy.json
cmp "$CASTER_MOUNT" policies/three_legged_policy.json
cmp "$CASTER_V19" policies/test_policy.json
python3 install.py --dry-run --monorepo "$HOME/pupperv3-monorepo"
)
```

`install.py --dry-run` prints the destinations without copying, building or
launching. The stock installer maps these two files into
`ros2_ws/src/neural_controller/launch/` and the installed package share. Square
is spawned only when `test_policy.json` exists in that share.

Review `config.yaml` and any `robot_trims.yaml` before a real install. The
simulation assumes:

| Setting | Expected value |
| --- | --- |
| Controller manager update rate |520Hz |
| Circle and square `repeat_action` |10, giving52Hz inference |
| Circle and square `init_duration` / `fade_in_duration` |2s /2s |
| Circle and square `init_kps` / `init_kds` |All7.5 / all0.25 |
| Circle and square `gain_multiplier` / `kp_scale` |1 / twelve1s |
| Circle and square `max_body_angle` |1.5rad |
| Circle `model_path` |`$(find-pkg-share neural_controller)/launch/three_legged_policy.json` |
| Square `model_path` |`$(find-pkg-share neural_controller)/launch/test_policy.json` |
| Switch indices / names |`[0,1,2,3]` → default, three_legged, neural_controller, student |

Do not overwrite robot-specific trims to force agreement. A difference is an
unqualified hardware/configuration difference to review. Preserve any existing
triangle split-hold setup. The primary flow below does not use triangle.

## Install and launch later, with the operator present

These are **hardware launch commands**, not part of the dry run. Before
activating a controller, get the student's explicit OK while they are at the
robot with a hand near the e-stop. A new trained policy also needs a TA's OK
before its first hardware run.

The stock launcher also starts `camera_ros` on hardware and `foxglove_bridge`,
even though the policies do not consume camera images. The separate
[optional-services v1 overlay](deployment_guard/README.md#optional-camera-and-foxglove-services)
adds explicit disable flags that avoid resolving those packages. Install that
version and regenerate its guard receipt first; the stock launcher and original
guard archive do not support those flags. The original launch command below
keeps both services enabled.

```bash
(
set -e
cd ~/pupper_gait_deploy
printf '%s  %s\n' \
  '176dd31ecd9d8c8211b3a9351dc18a3d7deae7c00c31cd690297f3da7e6fbbf2' 'policies/three_legged_policy.json' \
  'd8e0d211a744dd1381434c07b41655f0a4525e6dfac7e3065a0da3b7e1d73f85' 'policies/test_policy.json' \
  | sha256sum --check
python3 install.py --monorepo "$HOME/pupperv3-monorepo"
source "$HOME/pupperv3-monorepo/ros2_ws/install/local_setup.bash"
CASTER_SHARE="$(python3 -c 'from ament_index_python.packages import get_package_share_directory; print(get_package_share_directory("neural_controller"))')"
cmp policies/three_legged_policy.json "$CASTER_SHARE/launch/three_legged_policy.json"
cmp policies/test_policy.json "$CASTER_SHARE/launch/test_policy.json"
cat "$CASTER_SHARE/launch/config.yaml"
ros2 launch neural_controller launch.py teleop:=True
)
```

Each block uses a fail-fast subshell: a failed check or build stops that block
before launch, without changing the parent SSH shell. Keep the printed backup
path for recovery.

Check that the build succeeded and review the **installed** configuration, which
may contain applied trims. The launch should load the mount's751-frame trick,
the square rider and X walker. Stock launch spawns these controllers inactive;
button presses activate them. Start one robot controller stack; do not run the
separate Gemini/voice stack alongside it.

`./deploy.sh` with **no run argument** is the existing combined install/build/
launch alternative. Supplying a W&B run would overwrite square's
`test_policy.json`, which must remain v19. Direct `install.py` plus launch above
also avoids `deploy.sh`'s optional W&B-package update path.

## Position and press the buttons

Use the actual **single front caster plus rear truck** board. Roll it forward
into position so the front caster trails along the board. Face Pupper and the
board in the same direction, with the board on Pupper's **left**. The mounting
reference starts with the board centre23cm left and3.5mm ahead of the robot's
body centre. These are placement targets, not a proven hardware tolerance.
The simulated approach check permits2cm XY error and0.1rad yaw error; broader
hardware/placement robustness has not been established.

In robot-body coordinates, the target is **x = +0.0035 m forward,
y = +0.2300 m left, relative yaw = 0**. The person sets this alignment; the
mount policy does not require simulation to supply the board's pose and does
not find or realign the board itself.

The launch commands above use the stock button path. The optional
[timing guard](deployment_guard/README.md) must be installed and launched
separately to enforce the wait and fresh Square press described below. Its
[nominal simulation check](GUARDED_SIM_RUNBOOK.md) used a four-second final hold
and Square 23 seconds after Circle.

Use the [manual placement and hardware setup guide](MANUAL_SETUP.md) to establish
repeatable visual reference marks and record the robot/board configuration. It
also distinguishes camera-free policy inputs from the launcher's optional
camera services. No automatic board-alignment check runs on Circle.

1. **X:** teleoperate beside the board, release the sticks, and let Pupper settle.
   Check placement before circle. The runbook does not assume a timed walking
   command will park accurately: the first1s approach diagnostic overshot its
   entry envelope. The calibrated simulation's initial12.73cm forward offset
   accounts for its scripted approach and is **not** the final mounting position.
2. **Circle:** press once with neutral sticks. It eases into the exported stand
   for 2 s, fades the policy in for 2 s, then executes the 15 s reference. About
   19 s after the mount controller activates, it continues tracking the final
   split stance. Neutral sticks do not abort this motion; the mount actor has
   no velocity-command input.
3. **Automatic hold:** after the motion ends, the mount policy keeps holding
   its final reference; it does not switch to riding. Allow at least 3 s of
   stable hold and visually confirm that both left feet are supported by the
   deck and both right feet by the floor. The operator confirms support;
   neither the mount policy nor the optional timing guard detects it.
4. **Square:** once support is confirmed, select the separate v19 rider with
   neutral sticks. **With the optional guard, wait at least 23 s after pressing
   Circle, then make a fresh Square press.** The guard requires 22.02 s after
   confirmed mount-controller activation, so delayed activation can require
   longer. An early guarded Square press is consumed; holding it will not start
   riding later. Release it and press again after the wait and support check.
   Square has its own 2 s initialization and 2 s fade. After those 4 s, use the
   stick for riding. The validated simulation uses 0.2 m/s forward for 10 s.
   v19 clips forward commands to 0.3 m/s, lateral commands to 0, and yaw to
   ±0.6 rad/s; this is not a measured guarantee of real travel speed.
   Return the stick to neutral to command zero
   riding speed while the policy stays active.

Triangle is optional. Only if the robot's existing configuration explicitly
points it to v19 with5s initialization, kp5.5 and a very long fade does it act
as the documented split hold. In stock configuration triangle is a walker.
Do not press X or an unverified triangle configuration while mounted.

## Abort and recover

Use the gamepad **right-stick press/R3 e-stop** for a missed foothold, unstable
board or other abort. Motor relaxation can require supporting Pupper by its
harness. Stock controller deactivation clears targets/stiffness and applies
light damping (`kd=0.1`). End-to-end gamepad stop latency has not been measured.

Do not rely on releasing the sticks, closing SSH, disconnecting the gamepad or
stopping a voice app to abort the mount. Stock `/cmd_vel` retains its last
command without a freshness timeout. Its topic e-stop check is deferred during
initialization; that topic is not a substitute for the reviewed gamepad stop.

**Stock Options requests the last selected controller.** After an aborted mount,
successful reactivation restarts the stand transition and the entire mount.
The reviewed `joy_utils` source implements this behavior; the installed robot's
binary, button mapping and stop latency still require verification.

With the **optional guard**, e-stop invalidates the mounting interval. Options
can restart the mount if it was the last confirmed controller, but riding still
requires a fresh confirmed mounting interval and a fresh Square press after the
wait. Direct ride resumption after e-stop is rejected, including via Options;
releasing e-stop does not restore the old countdown. Support Pupper, remove it
from the board and restore a suitable starting pose before restarting a mount
or selecting a recovery controller.

To restore the previous files later, stop the stack with Pupper supported and
motors inactive, copy the saved `config.yaml` and saved policy files from the
printed backup directory, then run the ordinary install/build flow. File copies
alone do not replace the policy already loaded in a running controller.

## Source and dry-run evidence

The stock deployment contract was inspected at
[`pupper_gait_deploy`70df56dd](https://github.com/cs123-stanford/pupper_gait_deploy/tree/70df56dd47e98195b7d51fe7ff7194a2581b0e0d):
[installer](https://github.com/cs123-stanford/pupper_gait_deploy/blob/70df56dd47e98195b7d51fe7ff7194a2581b0e0d/install.py),
[launch](https://github.com/cs123-stanford/pupper_gait_deploy/blob/70df56dd47e98195b7d51fe7ff7194a2581b0e0d/launch.py),
[configuration](https://github.com/cs123-stanford/pupper_gait_deploy/blob/70df56dd47e98195b7d51fe7ff7194a2581b0e0d/config.yaml),
[motion clock](https://github.com/cs123-stanford/pupper_gait_deploy/blob/70df56dd47e98195b7d51fe7ff7194a2581b0e0d/src/trick_motion.hpp),
and [controller](https://github.com/cs123-stanford/pupper_gait_deploy/blob/70df56dd47e98195b7d51fe7ff7194a2581b0e0d/src/neural_controller.cpp).
The separate stock
[joystick switcher](https://github.com/Nate711/pupperv3-monorepo/blob/6f96c5e79faa05492992c19918f8cd90b9243281/ros2_ws/src/joy_utils/src/estop_controller.cpp)
was reviewed at `pupperv3-monorepo` commit `6f96c5e79faa05492992c19918f8cd90b9243281`;
the [optional guard package](deployment_guard/README.md) pins that source and its patch.
`controller_config` and `spawn_student` launch arguments belong to local custom
branches and are not required or assumed here.

[RUNBOOK_VALIDATION.json](RUNBOOK_VALIDATION.json) records stock validator and
installer dry-run checks with the selected residual-v2 mount and frozen v19.
Those checks performed no neural-network inference, simulation, rebuild, ROS
launch or hardware communication.
They establish file-format/installation-path compatibility only.

The [release manifest](release_manifest.json) inventories the current listed
files. Historical validation and execution receipts retain the hashes of the
document and source versions used for those checks. Refreshing the inventory
does not rerun those checks or qualify the current source on hardware.
