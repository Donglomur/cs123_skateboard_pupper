# Test and demo prep (Demo Day 2026-12-03)

One page: what is verified, what is not, and the order to do things in. The
step-by-step sheets are [`HARDWARE_TEST.md`](HARDWARE_TEST.md) (robot tests by
gamepad) and [`../gemini_pupper/skate/DEMO.md`](../gemini_pupper/skate/DEMO.md)
(the voice demo runbook). This page does not replace them.

Gemini Pupper lives in this repo, in [`../gemini_pupper/`](../gemini_pupper/).
It is a copy of the `skate-voice` branch of its own repo; run it from that
folder on the robot.

## What is verified, and how

| Thing | Sim | Desk (fake robot) | Real robot |
| --- | --- | --- | --- |
| Steer v6 ride and carve | 16 of 16 audit rows | n/a | 2026-11-26: rolled the board forward on carpet for a whole clip, by gamepad. 2026-11-30: ran by gamepad. Not measured. |
| Steer v10 (carpet drag) | 18 of 21 audit rows; 0.96 of asked speed at 6x wheel drag, 0.58 at 10x | n/a | 2026-11-26: rolled the board forward on carpet for a whole clip, by gamepad. 2026-11-30: ran by gamepad; Ethan judged it the best of the three; on long rides it fell off within 30 s. Not measured. |
| Steer v13 (holds its line better) | 18 of 21 audit rows; 20 of 21 steering runs; 25 s drift 16.8 cm mean, 41.4 cm worst (v10: 29.0, 84.7) | n/a | 2026-11-30: ran by gamepad. Not measured. |
| Voice skate tools (start, forward, turn, stop, end) | n/a | 627 checks pass (2026-11-30, `uv run --no-project --with pyyaml python lab/test.py` in `gemini_pupper/`), including the whole demo scripted for each of the three policies | Never run. |
| Stop, Disconnect, gamepad e-stop, tip-over on the board | n/a | Covered, including tests that fail when each one is deliberately broken | Never run through Gemini Pupper. |

Nothing has been measured on the robot yet: not speed, not drift, not turn
rate, not carpet drag. The distances and angles Pupper says aloud are sim
estimates.

## Known limits to expect

- **Drift.** In sim every policy ends a 25 s ride off to one side (v13 about
  16 cm on average). In the 2026-11-26 clips the board went forward and a bit
  to one side. Keep rides short and re-aim the board between them.
- **Turns are gentle.** Sim estimates are 1 to 2 degrees per second. A 3 s
  "hard" turn is a few degrees, a nudge, not a corner.
- **Carpet.** v6 was trained up to 3x wheel drag, v10 and v13 up to 10x. On a
  thick carpet prefer v10. Hard floor is inside every policy's range.
- **Placement decides everything.** Pupper stands beside the board on the
  board's right, body parallel to it, facing the nose; left feet on the deck's
  middle line (one ahead of the middle, one behind), right feet on the floor.
  The 2026-11-24 failure was placement, not the policy.

## Ride length

By gamepad, ride at most 10 s at a time. Then put the stick back to zero and
check the left feet. If either has moved more than about 2 cm along the deck,
the harness hand holds Pupper first, then press the e-stop (the legs go limp
on the board), lift Pupper and place it again (see "Reset after an e-stop"
below).

Why: the left (deck) feet creep along the deck toward the nose. On 2026-11-30
the robot fell off the board in under 30 s on long rides. Sim shows the same
creep, slower: in a 60 s sim ride with steer v10 no board was lost, but the
worst board's feet had slid 7.19 cm of the 8 cm limit. The policy cannot see
the board, so it cannot re-centre the feet, and a zero command does not
re-centre them either. The real creep rate is not established.

Voice already caps this: one command lasts at most 5 s, and at most 10 s of
riding can be queued (`skate.yaml`).

## Reset after an e-stop

After the gamepad e-stop (right-stick press) the motors go limp with light
damping, so the legs are left tangled. This is the reset for the gamepad
`./deploy.sh` flow, before pressing square again. The voice app has its own
steps (`skate/DEMO.md`).

What the buttons do: options releases the e-stop and re-activates the last
controller. Square starts the skate policy: it moves all the joints together
along one straight line in joint space, from wherever they are to the split
pose, over 2 s, then fades the policy in over 2 s. The tilt check is off
during that 2 s ease. Nothing holds the pose after the fade-in.

### Today, no change

1. Hold Pupper in the air, off the board.
2. Untangle the legs roughly by hand.
3. Press options to release the e-stop, then press square.
4. Keep Pupper in the air while the legs sweep to the split pose (2 s after
   the controller activates). Do not place it during the sweep.
5. Once the legs are still in the split pose, place Pupper on the board
   before the fade-in ends (4 s after the controller activates).

Which press starts the count is not established: options re-activates the
last controller, so the ease may start on options rather than square, and
whether square is still needed after options is not established. Watch the
legs rather than counting: place Pupper only once they have stopped in the
split pose.

### Triangle as a "split hold" (applied on the robot, 2026-12-02)

Applied by Ethan on the robot on 2026-12-02 and reported working ("that's
perfect"); the robot's previous config is kept there as
`config.yaml.before_hold`. Whether options must be pressed before triangle
after an e-stop is still not written down. It changes the robot's own
config, `~/pupper_gait_deploy/config.yaml`, not anything in this repo.

Point triangle's `neural_controller` slot at the same skate policy as square,
with a fade-in so long that the policy never comes on. Triangle then eases the
legs to the split pose over 5 s and holds it there.

```yaml
neural_controller:
  ros__parameters:
    init_kps: [5.5, 5.5, 5.5, 5.5, 5.5, 5.5, 5.5, 5.5, 5.5, 5.5, 5.5, 5.5]   # was 7.5
    init_duration: 5.0                 # was 2.0
    fade_in_duration: 1000000.0        # was 2.0
    model_path: "$(find-pkg-share neural_controller)/launch/test_policy.json"  # same JSON as square
```

The controller reads these when it starts, so relaunch after the edit. The
"was" values come from a copy of the robot's config that may be out of date:
the installed config is not established. Read it on the robot first.

Flow:

1. The harness hand holds Pupper, then press the e-stop.
2. Hold Pupper in the air, off the board.
3. Press triangle: the legs ease to the split pose over 5 s, then hold.
   Triangle is pressed here with the e-stop still engaged. Whether options
   must be pressed first is not established; if it must, options would
   re-activate the last controller, the skate policy, before triangle.
4. Wait 5 s.
5. Place Pupper on the board.
6. Press square: it eases again from almost the same pose, then fades the
   policy in.

Triangle then no longer walks (it is the legacy walk today). Keeping the walk
would need a fifth controller instead: a copy of square's section, listed in
`switch_button_indices` and `controller_names`, with a spawner in `launch.py`.

Risks:

- The ease is a straight line in joint space. Out of a tangle it can sweep a
  leg through another or the body. Do it in the air, off the board.
- The tilt and topic e-stop checks are skipped during the ease. The gamepad
  e-stop still works.
- How stiff the hold is at kp 5.5 under load is not measured.
- The tilt e-stop (`max_body_angle` 1.5) can fire while Pupper is carried.
- The right feet sit 14.5 cm and the left feet 6.4 cm below the body. Held
  too low, the left feet touch first and can push the board away.
- A second copy of the big policy JSON slows launch (the spawner times out
  at 120 s).

Cost: about 0.5 h plus a relaunch.

## Test session (before Demo Day), in this order

Every step that moves the robot needs Ethan's OK right then, and a TA's OK
before the first run of any policy file new to the robot.

1. **Board check, robot off** (`HARDWARE_TEST.md` test 0): confirm which end
   has the castle picture and that it is the nose; note truck tightness; pull
   the board on the demo floor with a luggage scale if one is to hand.
2. **Gamepad, steer v6** (test 5): placement, a straight ride on the tape
   line with a fixed camera, then gentle carves both ways. Write down nose
   travel in cm and seconds: these are the first real measurements.
3. **Gamepad, steer v10**, same ride, same floor. Compare with v6.
4. **Gamepad, steer v13**, only with a TA's OK for the new file. Look for a
   straighter line than v10. A slow steady curve with the stick centred may be
   IMU yaw drift: note the direction and size.
5. **Voice, steer v10** (test 6 and `skate/DEMO.md`), only after step 3 has
   passed. This is the first time the skate tools run on the robot, so treat
   it as a hardware test: a hand on the harness the whole time, the gamepad in
   a second person's hands.
6. The demo policy is decided: `steer_v10`, Ethan's pick after the
   2026-11-30 gamepad runs of steps 2 to 4, set in `skate/skate.yaml`.
   Change it only if another file passes step 2-style riding with a TA's OK.

## Demo Day

- Run `skate/DEMO.md` top to bottom. Its "Before the day" list is the
  checklist; its "Script" is what to say.
- Default policy is `steer_v10`, Ethan's pick after the 2026-11-30 gamepad
  runs. `steer_v6` and `steer_v13` are options in the catalogue.
- Two people: one holds the harness and places Pupper, one holds the gamepad.

## Five things to remember at the robot

1. Only the app's **Disconnect button** stops a ride. If the page closes or
   Wi-Fi drops, queued rides finish (at most 10 s): the **gamepad e-stop** is
   the stop.
2. After the gamepad e-stop the motors relax. Pupper stays "on the board"
   until someone holds it and says "end skating".
3. After changing `skate.yaml`: get Pupper **off the board**, then
   `robot/stop.sh`, then `robot/start.sh`. `start.sh` alone does not load the
   new policy; if it is tried, skate mode switches itself off and says so.
4. Stopping the robot software lets the legs go limp. Hold Pupper first.
5. To get off: "stop", a person holds Pupper, then "end skating".

## Accounting

- Skipped: any robot run; measuring real carpet drag, speed or drift; a
  backward gait.
- Assumed: Demo Day floor is unknown, so both a low-drag (v6) and a
  carpet-trained (v10) policy stay ready; `steer_v10` is the default since
  the 2026-11-30 gamepad runs.
- Issues: the voice tools have never run on the robot; whether
  the castle end is the nose on the real board is not recorded anywhere.
