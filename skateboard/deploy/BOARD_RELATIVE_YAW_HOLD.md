# Experimental board-relative yaw hold

`board_relative_yaw_hold_v1` is a separate simulator controller profile. It adds a measured yaw correction to the frozen rider after a successful learned mount and controller handoff. It is not a new mount policy, a result for the original zero-command protocol, or a claim of successful physical-robot operation. All four registered seed-10 software-button cases pass the unchanged retention checks: prepared walking and nominal entry, each with v6 and v13. See [launch instructions](../MOUNT_QUICKSTART.md) and
[qualification evidence](../evidence/split_mount_v1/QUALIFICATION.md).

The default `--rider-control-profile nominal_neutral` retains the original zero-command behavior. Select the new profile explicitly:

```sh
--startup-profile board_mount_fade_20ms_sim_v1 \
--rider-control-profile board_relative_yaw_hold_v1
```

The startup setting is separate. Nominal entry uses the 20 ms profile above. The prepared walking entry uses `walking_prepared_measured_q_20ms_sim_v1`, adding 75 HOME-settle controls before measured-position HOLD; yaw control itself does not add manual riding controls or change that preparation. The rider weights, action scaling, joint limits, motor gains, gait-reference channels and mounting actor are unchanged.

## Measured feedback

The shared C++ controller uses the existing measured deck-forward axis and projected gravity. It projects the robot-forward and deck-forward vectors onto the plane perpendicular to measured up, then takes their signed angle:

`e = wrap(board heading − robot heading)`.

This removes body tilt from the heading comparison. In the current skateboard model, deck roll is about its forward axis and does not change that forward heading. No privileged simulator yaw metric, new sensor sample or critic feature enters the controller.

Feedback is enabled only in RIDING, after the existing command-arming dwell, with raw sticks neutral. The first active control validates the measurements and initializes filter and output to zero. Following active controls at 50 Hz use:

- First-order error filter: `filtered += (1 − exp(−0.02 / 0.1)) × (e − filtered)`.
- Proportional yaw request: `clip(filtered, −0.08, +0.08)` rad/s.
- Active output slew: at most `0.004` rad/s per control, equivalent to `0.2` rad/s².
- Forward and lateral commands remain zero; there is no integral or derivative term.

The generated command is placed in the actual newest rider observation. Its history remains intact on subsequent controls. The controller records the measured error, filter state, bounded request, actual float32 command and source validity. Raw requested commands remain zero and are recorded separately.

If the raw sticks become non-neutral, automatic feedback is disabled immediately and the yaw-controller filter/output reset to zero on acknowledgement. The slew bound applies while feedback is active; disabling emits zero immediately. This resets only the added yaw controller, never the robot, board, actuator queues, observation histories or RNG. Nonzero external requested commands remain rejected.

## Existing checks remain required

HOME, Square, measured HOLD, mount startup, readiness, fresh L1, the 0.5-second rider blend and the 0.3-second neutral arming dwell are unchanged. Automatic yaw correction cannot satisfy the neutral arming dwell itself. Targets and filter state commit only after the existing all-joint target acknowledgement; a failed write faults the controller without committing them.

Once feedback is required, an invalid or stale board measurement faults the new profile. It does not silently continue as qualified neutral riding. The original profile retains its existing board-sensing requirements. No physical, contact, joint-limit, torque, yaw, readiness, deadline or retention threshold is relaxed.

The protocols are `board_aware_cpp_board_relative_yaw_hold_v1` for nominal entry and `board_aware_cpp_walking_prepared_measured_q_board_relative_yaw_hold_v1` for the prepared walking profile. The earlier 650-control walking profile retains its separate protocol and historical readiness failure. The actual rider command can be nonzero despite neutral operator input, so this must not be reported as the original zero-command test passing.

## Limits

The riders interpret small yaw inputs as heading corrections, but their existing heading hold normally disengages at zero forward speed. The selected nominal and prepared-walking cases demonstrate bounded correction at standstill under their recorded conditions. Corrections can still disturb contact, translate the robot or rotate the board in other conditions; all outcomes remain subject to the original acceptance criteria.

Use the matching companion patch and ABI 3 native bridge. ABI 1 and the rejected alignment experiment's ABI 2 are not admitted by this profile. No ALIGN phase or joint interpolation is included. Board/contact estimation on a physical robot and connected-gamepad operation remain separate, unqualified work.
