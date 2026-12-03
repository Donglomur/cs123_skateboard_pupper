# Manual placement and hardware setup for Circle mounting

The intended flow is **X teleop → stop and visually align → Circle mount → hold →
visually confirm support → fresh Square for v19**. The stock 69-input mount does
not locate the board. Its IMU and joints can help it balance, but cannot tell the
operator the board's position, caster direction or which feet are supported.

This guide does not select new weights or establish hardware readiness. Use the
policy hashes, installation procedure and first-hardware-run requirements in the
[controller runbook](CONTROLLER_RUNBOOK.md). New simulation or scripted-reference
results do not replace that selected export or its hardware qualification.

## Establish a repeatable manual starting position

1. Use the matching single-front-caster, rear-truck board. Mark its model center
   and longitudinal centerline; identify the robot's body-frame center and
   forward direction from its mechanical drawing. A caster swivel axis, rear
   axle, foot or arbitrary chassis edge is not the body/board origin.
2. With the board on Pupper's left, use a ruler or removable floor layout to set
   the reference target: board center **230 mm left and 3.5 mm forward** of the
   robot body center, with parallel forward axes. These are nominal targets,
   not demonstrated placement tolerances. Floor marks are visual references,
   not wheel stops or fixtures that change the free-board dynamics.
3. Roll the board forward into place so its caster trails in the forward travel
   direction. Recheck after handling the board; parallel deck centerlines do not
   establish caster alignment. Keep the wheels free as in the selected setup.
4. Teleoperate with X, then release the sticks and let the robot settle. Inspect
   the **final** relative position and heading before Circle. Correct positioning
   while still in walking mode, then settle and inspect again. Releasing the
   sticks does not make the robot aware of the board.
5. Press Circle once only after that manual check. Circle includes its own stand
   transition and fade; it is not a parking controller. It runs the mount and
   holds the final frame. Neutral sticks do not interrupt the mount.
6. Confirm both left feet are supported by the deck and both right feet by the
   floor before selecting v19. Follow the runbook's hold interval and fresh-Square
   rule. The optional timing guard does not confirm those contacts.

The simulation entry check uses ±20 mm XY and ±0.1 rad yaw. That is an evaluation
gate, not a measured safe hardware envelope or an onboard measurement. The
simulation's 127.3 mm initial forward adjustment compensates for one scripted
walking approach; **do not use it as the final board position**. A fixed walking
duration is not a calibration for a different robot, battery, surface or board.
An entry miss and a mount failure after valid entry are separate outcomes: a
mount policy cannot retroactively repair the position at which Circle was pressed.

## Record and verify the hardware configuration

Keep a small setup record with the selected mount/walk/v19 hashes, robot ID,
installed controller/configuration hashes, motor calibration revision and any
`robot_trims.yaml`. Record board layout, mass, deck-top height from the floor,
caster orientation, rear-truck setting, wheel condition and test surface. The
reference board model has a nominal 103 mm deck-top height; measure the actual
board rather than inferring it from the name of the policy.

Separate the following checks:

| Check | Practical method | What it does not establish |
| --- | --- | --- |
| Encoder zero, joint order and direction | Have the robot maintainer verify the existing calibration against its known mechanical pose and joint labels. Preserve the original calibration files. | Matching reported angles alone does not prove the physical pose is correct. |
| Installed policy and gains | Compare installed JSON/configuration with the runbook, including the full 12-joint order and any per-controller trims. Inspect the installed copy after the installer applies trims. | A source `config.yaml` full of ones does not prove installed gains are untrimmed. |
| Quiet stance and sensor stream | During a separately approved robot session, inspect reported joint positions/velocities, IMU orientation/gyro and timestamps while the operator observes the stance. | Quiet sensors do not prove correct board placement or foot support. |
| Board geometry and motion | Measure height and mass; inspect caster direction and free wheel/truck motion on the intended surface. | Sensor observations do not identify wheel drag, deck grip or truck stiffness automatically. |

`kp_scale` is a stiffness multiplier, **not an encoder-zero correction**. In the
pinned controller, active joint gains are
`Kp = policy_kp × gain_multiplier × kp_scale[joint]` and
`Kd = policy_kd × gain_multiplier`; initialization has separate `init_kps/kds`.
The stock mount uses policy gains 5.5/0.25 and the runbook uses initialization
gains 7.5/0.25. Preserve robot-specific settings for review; do not copy the
example trims, increase gains, or change the policy's default pose to hide a
calibration problem. This repository supplies no validated automatic motor-zero
or board-hardware identification procedure.

## Check the launch path before pressing a button

The policy needs no camera stream or simulated board-pose publisher. The pinned
stock launcher and historical guard overlay still start `camera_ros/camera_node`
when `sim=False`, and also start `foxglove_bridge`. A missing enabled package can
prevent launch; failure to open a camera device may stop only that camera node.

The separate [optional-services v1 overlay](deployment_guard/README.md#optional-camera-and-foxglove-services)
adds `enable_camera:=False enable_foxglove:=False` for ordinary launch and
`--no-camera --no-foxglove` for its guarded launcher. Install that complete
version first and regenerate the guard receipt; these flags are not supported
by the historical archive. Disabled services are not constructed or resolved,
so their packages may be absent. Both defaults stay enabled, each flag is
independent, and `sim=False` still selects the real hardware interface. Never
use `sim:=True` as a hardware workaround. The new source passed mocked launch
checks; no ROS build or hardware startup has been performed.

On a future operator session, these commands only inspect package installation:

```bash
ros2 pkg prefix neural_controller
ros2 pkg prefix joy_utils
# Required only when the corresponding optional service is enabled:
ros2 pkg prefix camera_ros
ros2 pkg prefix foxglove_bridge
```

Follow the runbook's validator, installer dry run, build and installed-file checks.
X uses `default_policy.json`, Circle uses `three_legged_policy.json`, and Square
uses `test_policy.json`. Square is not spawned without its installed JSON. The
older custom `launch_mount.py`/L1 flow is a different contract. Check actual file
hashes and installed configuration, not just `git rev-parse HEAD`: a checkout
can have local controller or launcher changes at the same commit.

Once an operator has separately started the stack, `ros2 control list_controllers`
and `ros2 topic list --types` can inspect its state without requesting a switch.
The pinned controller publishes private `~/observation`, `~/position_command`,
`~/policy_output` and `~/imu_latency_seconds` topics. Confirm their resolved names
and message types before recording. These are diagnostics, not alignment or
contact measurements; no command here starts ROS or activates a controller.

## What can be automated onboard

Already available: policy/configuration validation, proprioceptive observations,
the ordinary controller's configured tilt stop, and the optional guard's elapsed
time, controller confirmation and fresh-Square checks. The guard checks neither
neutral sticks nor sensor-based support. Its launch verifier checks the guarded
executable's presence/permissions and pinned source/configuration files; that
alone does not prove the installed binary was built from those sources.

A future read-only readiness display could show command neutrality, joint/gyro
motion, sensor age and active controller. It must label this as **robot still /
sensor status**, not **board aligned / mount succeeded**. Those conditions have
not been implemented as additional Circle gates here. Automatic board alignment
or mount-contact confirmation needs additional sensing or an explicitly separate
perception/contact-estimation system. Manual placement and visual support checks
remain part of this workflow.

The existing [abort and recovery procedure](CONTROLLER_RUNBOOK.md#abort-and-recover)
still applies. Releasing sticks, closing SSH or waiting out the timer is not an
abort, and restarting a controller can restart the motion.

Sources: the [pinned controller and launcher](https://github.com/cs123-stanford/pupper_gait_deploy/tree/70df56dd47e98195b7d51fe7ff7194a2581b0e0d),
[controller contract](controller_contract.json), [guard overlay](deployment_guard/README.md),
and [board geometry](../../src/mjlab/asset_zoo/robots/mini_cruiser/skateboard_constants.py).
This document was checked against source only; no ROS, robot or calibration run
was performed to prepare it.
