# Start here: walk → mount → hold → v19 ride

**The published mount has passed nominal simulation only. Prepared development
cases failed; physical-robot mounting remains unqualified.** This guide uses the
[published residual-v2 mount](../policies/skate_mount_caster_residual_v2_policy.json)
(SHA-256 `176dd31e…6fbbf2`) and the separate v19 rider. It does not select new
experimental weights. See the [results and limits](README.md).

The robot does **not** need simulation to tell it where the board is. The mount's
69 inputs use its bundled motion reference, IMU, joint measurements and previous
action. A person must position the robot and board and confirm foot support.
There is no camera, board-pose or contact input, automatic alignment, or automatic
switch from mounting to riding.

## Set up once, then launch on the robot

Use the robot's terminal or an existing SSH connection to it; Sherlock is for
training, not this launch. Complete the [policy validation, backup, installation
and installed-file checks](CONTROLLER_RUNBOOK.md#prepare-files-without-starting-controllers)
first. The installed slots must be X = walking, Circle = mount
(`three_legged_policy.json`), Square = v19 (`test_policy.json`).
Verify live IMU quaternion/gyro and all 12 joint positions/velocities; the JSON's
`use_imu` flag does not enable the robot's IMU driver. Follow the runbook's
[operator and first-hardware-run requirements](CONTROLLER_RUNBOOK.md#install-and-launch-later-with-the-operator-present).

Choose one launch path and run only one controller stack:

- **Ordinary:** after the runbook's install/build and workspace-sourcing steps,
  use the command below. It has no mount-to-ride timing guard. The stock launcher
  requires `camera_ros` and `foxglove_bridge`, although these policies use no camera.

  ```bash
  ros2 launch neural_controller launch.py teleop:=True
  ```

- **Guarded:** install the [optional-services v1 overlay](deployment_guard/README.md#optional-camera-and-foxglove-services)
  using its included `docs/MOUNT_SWITCH_GUARD.md`; complete the guard dry run,
  apply, rebuild and installed-receipt checks. From that overlay checkout, with
  the robot workspace sourced, this command validates and prints the launch
  command **without starting ROS**:

  ```bash
  python3 launch_mount_guard.py --no-camera --no-foxglove
  ```

  During the approved operator session, add `--launch` to start the checked stack:

  ```bash
  python3 launch_mount_guard.py --no-camera --no-foxglove --launch
  ```

The disable flags require that versioned overlay; the original guard archive and
stock launcher do not support them. The guard checks timing and controller state,
not board contact. It also blocks direct riding after placing Pupper on the board
by hand, and direct ride resumption after e-stop.

## Position and press the buttons

Use the matching single-front-caster/rear-truck board on Pupper's **left**, facing
the same direction. The nominal target is board center **230 mm left and 3.5 mm
forward** of the robot body center. Roll the board forward so the caster trails
in that direction. These are placement targets, not proven hardware tolerances;
use the [manual setup guide](MANUAL_SETUP.md) to establish reference marks.

1. **X — walk:** teleoperate beside the board, release the sticks, settle and
   inspect the final alignment before mounting.
2. **Circle — mount:** press once with neutral sticks. The controller initializes
   for 2 s, fades in for 2 s, follows the 15 s motion, then keeps tracking its final
   frame. Releasing the sticks does not abort mounting.
3. **Hold:** allow at least 3 s of stable final hold. Visually confirm both left
   feet on the deck and both right feet on the floor. Neither policy nor guard
   confirms those contacts for you.
4. **Fresh Square — ride:** with the guard, allow at least 23 s after Circle;
   delayed activation can require longer. Release and press Square again if an
   early press was rejected. Keep sticks neutral through v19's own 2 s
   initialization and 2 s fade, then use the stick to ride. Mount and rider are
   already loaded; no redeployment is needed between buttons.

**R3/right-stick press is the gamepad e-stop.** Keep Pupper supported for an abort;
do not rely on neutral sticks or closing SSH. Do not select X or an unverified
Triangle setup while mounted. Follow [abort and recovery](CONTROLLER_RUNBOOK.md#abort-and-recover)
before restarting: Options can restart a controller's motion, and the guard
requires a new mount interval after e-stop.
