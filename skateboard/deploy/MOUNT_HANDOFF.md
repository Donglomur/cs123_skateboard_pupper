# Optional mount-to-ride handoff

This feature connects a separately trained mounting policy to the rider in the
same `neural_controller_student` instance. It does not include a trained mounting
policy. Mounting stays disabled while `mount_model_path` is empty, and copying a
policy into `policies/mount_policy.json` does not enable it.
The optional [reference plus residual mode](MOUNT_REFERENCE.md) uses a distinct
versioned contract; the existing full-action mounting path remains supported.

The intended sequence is: teleoperate beside the board, stop with the sticks
centred, then press square. With mounting enabled, square activates the mounting
policy rather than immediately using the rider. The controller starts from the
measured joint positions and suppresses velocity commands during mounting. The
initial switch from the walking controller still uses the existing ROS controller
deactivation and activation sequence. Continuous motor control is provided at the
later **mount-to-rider** boundary; walking-to-mount is not claimed to be gapless.

The current robot has no deck-contact sensors. Joint position, IMU tilt and low
velocity can establish **estimated readiness**, but cannot prove that either foot
is on the deck. The default mode therefore requires the operator to inspect
placement and make a fresh L1 press after the readiness dwell. Holding L1 through
activation, or pressing before readiness, does not confirm a later handoff.

`mount_auto_handoff: true` permits the same estimated readiness guard to begin
handoff without that second press. It defaults to `false`; enabling it does not
add contact sensing. Qualify the exact mounting-policy/rider pair in simulation
and controlled hardware tests before using automatic handoff.

## Launch once, then use the gamepad

The runnable entry point is `launch_mount.py`. After this controller patch has
been installed and rebuilt once with `python3 install.py`, use these commands
from the deploy checkout. Substitute the real completed mount-stage export and
the capped rider file:

```bash
# Read-only: validates the files, with no ROS calls or filesystem changes.
python3 launch_mount.py --mount /path/to/mount_policy.json \
  --rider /path/to/split_steer_v6_max0.3_policy.json --check

# Starts one gamepad stack. Policy controllers start inactive.
python3 launch_mount.py --mount /path/to/mount_policy.json \
  --rider /path/to/split_steer_v6_max0.3_policy.json
```

Use the capped v13 file in `--rider` to select v13. The command retains the
installed robot configuration, including motor trims, and overrides only the
student slot in a private temporary copy. Validated policy snapshots are also
private to that launch. Neither `config.yaml`, `test_policy.json`, nor the supplied
policy files are rewritten. The temporary files remain until the launch exits.
`--base-config /path/to/config.yaml` selects a particular configuration; without
it, `--check` uses this checkout's configuration and a real launch uses the
installed robot configuration. Check mode validates contracts, not the ROS build.
For a contract-3 reference mounting policy it also checks nominal cadence. The
current 520 Hz / 10 configuration fails because the reference requires 50 Hz;
see [reference timing](MOUNT_REFERENCE.md#cadence-validation-before-launch).
The launcher neither changes the shared loop rate nor resamples the reference.

The launch checks that the installed launch file and controller library contain
mount support. It refuses an already-running gamepad or Gemini controller stack;
it never stops or replaces one. A local advisory lock also prevents two copies
of this wrapper from launching concurrently. Keep its terminal open; Ctrl+C
shuts down the stack it started and removes its temporary files.

1. Press **X** for the walking policy, approach the marked starting position
   beside the board, and centre the sticks. The mount skill requires manual
   alignment; it does not find or approach the board.
2. Press **Square** once to select the mounting controller. Velocity input is
   suppressed during mounting.
3. When `/neural_controller_student/mount_status` reports readiness, inspect
   placement and make a fresh **L1** press to confirm the rider. Holding L1
   early does not confirm later. Centre the sticks for the post-blend dwell,
   then use the forward and turning sticks to ride.
4. **Right-stick press is the e-stop.** Other face buttons select other
   controllers; do not use them while the robot is on the board.

Adding `--auto-handoff` changes step 3 to automatic handoff after estimated
readiness. This is an explicit experimental option, not contact verification or
hardware qualification. The default command retains L1 confirmation.

The learned prototypes are **not qualified for this walk-up/mount workflow**.
Evaluations so far include nominal success, zero successes in four randomized
trials, and a failed start from a warmed, settled standing state. The wrapper
makes the workflow executable for future qualified
candidates; it does not turn those failed evaluations into a usable behavior.
The separate untrained reference baseline has a
[nominal scripted-mount-to-learned-v6 simulation result](MOUNT_REFERENCE.md#nominal-scripted-baseline-evidence):
the default startup and simulated operator-confirmed handoff passed the original
15 s mount deadline and three seconds of rider retention. Its final lateral
margin was only 1.708 mm. A subsequent ten-second neutral-retention test failed
the 25 mm lateral bound at 17.56 s (3.38 s after RIDING), reaching 33.874 mm at
21.94 s and ending at 32.930 mm at 24.18 s. All four supports and other physical
predicates remained valid, with no joint-limit or torque-saturation events.
The three-second pass remains valid for that window; sustained neutral alignment
failed. Neither result qualifies learned mounting, randomized starts, ROS timing
or hardware use.

## Configuration

The student controller has three additional parameters:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `mount_model_path` | empty | Mounting disabled; nonempty selects the trained mounting JSON. |
| `mount_auto_handoff` | `false` | Require operator confirmation after estimated readiness. |
| `mount_confirm_button` | `4` | L1 on the course gamepad. |

`model_path` continues to select the rider, such as the capped v6 or v13 export
installed as `test_policy.json`. The optional mounting file is installed into the
same launch directory when the deploy checkout contains
`policies/mount_policy.json`. On the standard robot checkout, that input file is
`/home/pi/pupper_gait_deploy/policies/mount_policy.json`; installation copies it to
`/home/pi/pupperv3-monorepo/ros2_ws/src/neural_controller/launch/mount_policy.json`
and makes it available in the installed package share. Its opt-in parameter path is
`$(find-pkg-share neural_controller)/launch/mount_policy.json`. The controller
validates the two policy contracts before activation; an incompatible pair is
rejected. Do not substitute a rider or an untrained network for the mounting
policy.

The accepted version combinations are:

| Policy | Deploy contract | Mount-skill schema | Reference |
| --- | --- | --- | --- |
| Legacy full-action mount | `2` | `1` | Zero-offset `gait_reference`; no `mount_reference`. |
| Reference plus residual mount | `3` | `2` | `mount_reference.version: 1`; no `gait_reference`. |
| v6/v13 rider | `2` | Not a mount skill | Existing rider contract. |

The strict payload, observation, action and timing rules for the new combination
are in [MOUNT_REFERENCE.md](MOUNT_REFERENCE.md). A mount export must carry
`mount_skill.stage: "mount"`. Unstamped checkpoint exports and preliminary
`settle` or one-foot stage artifacts are rejected: they are not the full mounting
skill. The training export stamps this metadata when producing the completed
legacy mount-stage artifact (schema `2` is required for reference mounting):

```json
{
  "mount_skill": {
    "schema_version": 1,
    "stage": "mount",
    "entry": "manually_aligned_floor_stand",
    "hardware_qualified": false,
    "board_center_offset_m": [-0.01, 0.23],
    "deck_top_m": 0.103
  }
}
```

This entry requires the robot to be manually aligned beside the board on the
floor; it is not an autonomous board-detection or approach behavior. The metadata
records the training setup and does not certify behavior or authorize hardware
use. Do not add or change the stage stamp to bypass rejection of a preliminary
policy.

## Readiness and transition

The guard uses these initial thresholds, shared with the simulator handoff
audit. They are engineering thresholds, not evidence that the board was found.

| Check | Threshold |
| --- | --- |
| Minimum mounting time | 1.0 s |
| Continuous stable dwell | 1.0 s |
| Body tilt from upright | at most 0.35 rad |
| IMU angular-velocity norm | at most 0.5 rad/s |
| Maximum absolute joint velocity | at most 1.0 rad/s |
| Maximum joint-position error from rider default | at most 0.25 rad |
| IMU measurement age | at most 0.10 s |
| Joystick input age | at most 0.25 s |
| Mount timeout | 15.0 s |
| Physical-target blend duration | 0.5 s |
| Neutral-stick dwell after the blend | 0.3 s |
| Command-message age while riding | at most 0.10 s; older commands become zero |

Startup holds the measured joint positions for `init_duration` (2 s by default),
then fades from those positions to the mounting policy's target over
`fade_in_duration` (2 s by default). The mounting guard's clock starts after the
initial hold; stability only counts after the fade completes.
The initial hold checks live IMU and joint values on every update. Only the new
joystick subscription gets an initial 0.25 s grace to receive its first sample.

Missing IMU-age or joint-velocity hardware interfaces reject activation. Missing,
stale or nonfinite required inputs prevent transition and latch a fault.
Nonfinite, negative or backwards runtime clock readings fault before startup
motion. An e-stop takes precedence over startup, mounting and handoff. Timeout
also latches a fault; the controller does not retry mounting automatically. A new
attempt requires explicit deactivation and activation after the cause is
resolved. The gamepad e-stop remains available. A stale command message alone
suppresses the rider command to zero rather than continuing an old command.
The exposed joint interfaces have no measurement-age field: finite but frozen
motor feedback cannot be detected by this guard. The hardware motor-feedback
watchdog must be verified separately; the IMU and joystick age checks do not
establish freshness of joint measurements.

The phases are mounting, estimated ready, blending and riding. Before riding is
armed, teleoperation commands remain zero. During the blend, the motor target
changes continuously from the last mounting target to the rider target. Motors
are not released and ROS controllers are not switched at this boundary.
The `~/mount_status` topic reports the phase, whether commands are enabled, and
fault details; for the student controller this resolves to
`/neural_controller_student/mount_status`. Readiness remains an estimate, not a
deck-contact measurement.

Both networks use the compatible 48-component frame and 20-frame newest-first
history. Joint positions in every history frame are re-expressed relative to the
rider's default pose; previous actions are re-expressed from the effective
applied joint targets using the rider's action scales. The blend feeds its
effective target back into the rider's next previous-action observation. The
reference mode also zeroes all 20 frames' reference components at handoff. The
heading hold resets at handoff. Rider input stays suppressed until the blend
finishes and fresh centred sticks have been observed for the neutral dwell.
Only command messages no older than 0.10 s can then drive the rider.

## Validation scope

The host tests exercise contract rejection, guard timing, confirmation edges,
stale inputs, timeout, e-stop precedence, history conversion and target
continuity. Run them with the existing `test/run_host_test.sh` command and its
documented JSON-header dependency. They do not validate a learned mounting
behavior, board placement, the hardware plant or a ROS build.

The launch and Python contract tests run without ROS or a robot:

```bash
python3 -m unittest discover -s test -p 'test_*mount*.py'
```

These tests use fake launch processes to check read-only help/check behavior,
contract rejection, configuration preservation, policy snapshots, concurrent
launch refusal, and cleanup. They require the robot's existing PyYAML package.

A ROS build was not available in the development environment and has not been
verified. Reference-mode software checks do not establish learned mounting,
physical startup parity or hardware success.

No trained mounting policy, successful autonomous mounting result, or hardware
deployment is implied by this integration. Keep the feature disabled until a
trained candidate and the selected rider have passed their handoff audit and the
required first-run hardware checks.
