# Mount runbook: the mount on circle, the ride on square

**This guide selects upstream `skate_mount_corrected_v1`.** For the separate
residual-v2 mount and its optional guarded workflow, use the
[caster controller runbook](caster_mount/CONTROLLER_RUNBOOK.md). These are
different policies with separate evaluation results. The triangle split hold
described below requires robot-specific configuration; in stock configuration
triangle is a walker. Hardware mounting remains unqualified.

The mount is a trick (motion tracking) policy for task
`Mjlab-Tracking-SkateMount-Residual-Caster1-Pupper-v3`, trick name
`skate_mount`. It plays a fixed 15 s motion (751 frames at 50 Hz) from a stand
beside the board into the split stance. On the robot it goes on **circle**
(the three-legged slot). **Square** keeps the ride (steer v19), **triangle**
the split hold and **X** the walk. Both policies are loaded at once; nothing
is redeployed between the mount and the ride.

The steps below follow the robot's deploy code (`pupper_gait_deploy`
`config.yaml`, `install.py`, `deploy.sh`, `src/neural_controller.cpp`,
`src/trick_motion.hpp`, and the `joy_utils` e-stop controller), and the
exported file passes the robot's own validator.

## A. On the workstation

1. Export the checkpoint (from the repo root):

   ```bash
   FORCE_CPU=1 uv run python skateboard/tools/export_mount_corrected.py \
       skateboard/policies/skate_mount_corrected_v1_model_1499.pt \
       skate_mount_policy.json
   ```

   It ends with `wrote skate_mount_policy.json parity <x>`, with x below 1e-3.
   The released file is
   [`policies/skate_mount_corrected_v1_policy.json`](policies/skate_mount_corrected_v1_policy.json).
2. Validate it with the robot's validator (from a copy of `pupper_gait_deploy`):

   ```bash
   python3 -B pupper_gait_deploy/download_policy.py --validate-only skate_mount_policy.json
   ```

   Expect `frame size: 69 (trick: motion tracking)`, `kp / kd: 5.5 / 0.25`,
   `action scale: 0.75`, `trick: 'skate_mount', 751 frames at 50 fps (15.0 s)`
   and `Policy looks consistent with the controller config.`
3. Copy the file to the robot, for example
   `scp skate_mount_policy.json <robot>:~/skate_mount_policy.json`.

## B. On the robot (Pupper off the board, on its stand)

1. Validate the copy in the deploy repo:

   ```bash
   cd ~/pupper_gait_deploy
   python3 download_policy.py --validate-only ~/skate_mount_policy.json
   ```

2. Put the mount on circle. Circle loads `policies/three_legged_policy.json`
   (installed by `install.py` as the circle controller's `model_path`), so the
   only change is that file; `config.yaml` stays as it is. Back up first:

   ```bash
   cp policies/three_legged_policy.json policies/three_legged_policy.json.before_mount
   cp ~/skate_mount_policy.json policies/three_legged_policy.json
   cmp policies/three_legged_policy.json ~/skate_mount_policy.json && echo circle=mount
   ```

3. Check that the circle section has the values this runbook assumes, and
   that square is still the ride:

   ```bash
   sed -n '/^neural_controller_three_legged:/,/model_path/p' config.yaml \
     | grep -E 'init_kps|init_duration|fade_in_duration|max_body_angle|model_path'
   grep -A6 'controller_names' config.yaml
   python3 download_policy.py --validate-only policies/test_policy.json
   ```

   Expect `init_duration: 2.0`, `fade_in_duration: 2.0`, `max_body_angle: 1.5`,
   `model_path ... three_legged_policy.json`, the order default,
   three_legged, neural_controller, student, and the ride's (not a trick's)
   report for `test_policy.json`. If anything differs, stop.
4. Install, rebuild and launch: `./deploy.sh`. In the launch log, look for
   `Trick 'skate_mount': 751 frames at 50 fps (15.0 s)`.
5. To undo: `cp policies/three_legged_policy.json.before_mount policies/three_legged_policy.json && ./deploy.sh`.

## C. At the board

Placement: hard floor preferred. The board is parallel to the dog, on its
**left**, board centre **23 cm** to the left of the dog's centre and **0.35 cm**
ahead (training covers about 2 cm and 6 degrees of error). **Roll the board
forward into its spot** so the caster trails straight; with the caster turned
sideways the front left foot can land outside the board's support triangle.

1. Get a TA's OK before the first run. A second person keeps one hand near the
   board and one near the harness.
2. **X**: walk the dog up beside the board, release the sticks and wait until
   it stands still. Re-place the board if it is off.
3. **Circle** (mount). Sequence:
   - 0 to 2 s: the legs ease in a straight line to the normal stand (the JSON's
     default pose), at kp 7.5. The tilt check is off during this ease.
   - 2 to 4 s: the policy fades in, holding the first frame (the stand).
   - 4 s: the 15 s motion starts. Front left foot onto the deck, then the right
     feet step in, then back left onto the deck. The split stance is reached
     about 17 s after the press.
   - From 19 s: the motion has ended. The policy keeps tracking the last frame,
     the split stance, until another button is pressed.
4. **Square** (ride), within a few seconds of the dog settling in the split
   stance. The legs ease over 2 s to the ride's split pose (up to 0.15 rad per
   joint, kp 7.5, tilt check off), then the ride fades in over 2 s.
5. E-stop (right stick press) if a foot misses the deck, the board rolls or
   turns away, the dog leans past the board edge, or anything collides. The
   legs go limp; the hand by the board catches the dog.
6. After an e-stop during the mount, **do not press options** near the board:
   it re-activates the last controller, which restarts the mount. Lift the dog
   off and reset with the split-stance hold (triangle).

Tilt e-stop: circle's `max_body_angle` is 1.5 rad (86 degrees). The mount's
reference tilts at most 0.32 rad and the stance rolls about 0.08 rad, so it
fires only on a real fall.
