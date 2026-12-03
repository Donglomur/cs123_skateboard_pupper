# Mount runbook: the mount trick on circle, the ride on square

**Superseded for the selected caster mount.** Use the current
[caster controller runbook](caster_mount/CONTROLLER_RUNBOOK.md) for the selected
policy, stock launch, button behavior and qualification limits. The historical
instructions below assume an earlier robot-specific checkout, `skate-voice`
policy location and triangle split-hold configuration. Those assumptions are
not the stock deployment defaults; in stock configuration triangle is a walker.

The mount is a trick (tracking) policy for task
`Mjlab-Tracking-SkateMount-Caster1-Pupper-v3`, trick name `skate_mount`. It plays
a fixed 15 s motion (751 frames at 50 Hz) from a stand beside the board into the
split stance. On the robot it goes on **circle** (the three-legged slot, the
free one). **Square** keeps the ride (steer v19), **triangle** keeps the split
hold, **X** keeps the walk. Both policies are loaded at once; nothing is
redeployed between the mount and the ride.

How this was worked out: from the robot's code (`pupper_gait_deploy`
`config.yaml`, `install.py`, `deploy.sh`, `src/neural_controller.cpp`,
`src/trick_motion.hpp`, and `joy_utils` `estop_controller.cpp` in the monorepo)
and a dry-run export validated with the robot's own validator. Lines marked
**(not verified)** are inferred and have not been seen on the robot.

## A. On the Mac

1. Export the checkpoint (from the repo root). The training run also writes a
   `policy.json` next to its checkpoints: either file works.

   ```bash
   FORCE_CPU=1 uv run python -m mjlab.tasks.tracking.config.pupper.export_trick \
       --checkpoint <path/to/model_N.pt> \
       --motion-file src/mjlab/tasks/tracking/config/pupper/tricks/skate_mount.npz \
       --name skate_mount --out skate_mount_policy.json
   ```

   It should end with `751 frames, 15.0 s; parity with the trained actor` and a
   number below 1e-3.
2. Validate it with the robot's validator (from a copy of `pupper_gait_deploy`):

   ```bash
   python3 -B pupper_gait_deploy/download_policy.py --validate-only skate_mount_policy.json
   ```

   Expect `frame size: 69 (trick: motion tracking)`, `kp / kd: 5.5 / 0.25`,
   `action scale: 0.75`, `trick: 'skate_mount', 751 frames at 50 fps (15.0 s)`
   and `Policy looks consistent with the controller config.`
3. Copy it into the `gemini_pupper` clone as `skate/policies/skate_mount_policy.json`
   on branch `skate-voice`. It is pushed only when Ethan says so.

## B. On the robot (Pupper off the board, on its stand)

1. Fetch the file and put it in the deploy repo:

   ```bash
   cd ~/gemini_pupper && git fetch origin
   git checkout origin/skate-voice -- skate/policies/skate_mount_policy.json
   cd ~/pupper_gait_deploy
   python3 download_policy.py --validate-only ~/gemini_pupper/skate/policies/skate_mount_policy.json
   ```

2. Put the mount on circle. Circle loads `policies/three_legged_policy.json`
   (installed by `install.py` as the circle controller's `model_path`), so the
   only change is that file. No `config.yaml` edit is needed. Back up first:

   ```bash
   cp policies/three_legged_policy.json policies/three_legged_policy.json.before_mount
   cp ~/gemini_pupper/skate/policies/skate_mount_policy.json policies/three_legged_policy.json
   cmp policies/three_legged_policy.json ~/gemini_pupper/skate/policies/skate_mount_policy.json && echo circle=mount
   ```

3. Check that the circle section still has the values this runbook assumes, and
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
   report for `test_policy.json`. Anything different: stop and ask.
4. Install, rebuild and launch: `./deploy.sh`. In the launch log, look for
   `Trick 'skate_mount': 751 frames at 50 fps (15.0 s)`.
5. Undo later: `cp policies/three_legged_policy.json.before_mount policies/three_legged_policy.json && ./deploy.sh`.

## C. At the board

Placement: hard floor preferred. The board is parallel to the dog, on its
**left**, board centre **23 cm** to the left of the dog's centre and **0.35 cm**
ahead (training allows about 2 cm and 6 degrees of error). **Roll the board
forward into its spot** so the caster trails straight; the mount is not safe
with the caster turned sideways.

1. TA's OK before the first run. A second person keeps a hand near the board
   and one near the harness for the first attempts.
2. **X**: walk the dog up beside the board, then let go of the sticks and wait
   until it stands still. Re-place the board if it is off.
3. **Circle** (mount). What happens, from the code:
   - 0 to 2 s: the legs ease in a straight line to the normal stand (the JSON's
     default pose is the stand, so from a standing dog this is a small move),
     at kp 7.5. The tilt check is off during this ease.
   - 2 to 4 s: the policy fades in, holding the first frame (the stand).
   - 4 s: the 15 s motion starts. Front left foot onto the deck, then the right
     feet step in, then back left onto the deck. The split stance is reached
     about 17 s after the press.
   - 19 s on: the motion has ended. The policy keeps tracking the last frame,
     the split stance, until another button is pressed. Nothing returns to the
     stand and nothing e-stops.
4. **Square** (ride), once the dog is still in the split stance, within a few
   seconds (holding longer than the motion's own 1.9 s hold was not trained,
   **not verified**). The legs ease over 2 s from where they are to the ride's
   split pose (up to 0.15 rad per joint, kp 7.5, tilt check off), then the
   ride fades in over 2 s. Then ride as usual.
5. E-stop (right stick press) when: a foot misses the deck, the board rolls or
   turns away, the dog leans past the board edge, or anything collides. The
   legs go limp: the hand by the board catches the dog.
6. After an e-stop during the mount, **do not press options** near the board:
   it re-activates the last controller, which restarts the mount (ease to the
   stand, then the whole motion). Lift the dog off, untangle, reset as in
   `DEMO_PREP.md`.

Tilt e-stop: circle's `max_body_angle` is 1.5 rad (86 degrees). The mount's
reference tilts at most 0.32 rad and the stance rolls about 0.08 rad, so it
should not fire during a normal mount; it only fires on a real fall.

## Not verified

- The robot's current `config.yaml` circle values (the copy read here may be
  out of date): step B3 checks them.
- Holding the last frame for more than about 2 s, and the 2 s ease from the
  mount's end into the ride's pose on a real board: neither was simulated.
- How the real board and floor compare with the sim's; the dry run used an
  old checkpoint that does not mount.
