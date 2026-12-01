# Simulate the mounting buttons and rider handoff

`skateboard/tools/button_mount.py` runs one nominal MuJoCo trial using a
board-aware mount JSON and the actual capped v6 or v13 rider. The companion's
C++ host controller handles Square, readiness, fresh L1, target blending and
history transfer. It does not start ROS or connect to a robot.

You need this repository's CPU simulation environment, a C++17 compiler, the
matching board-aware companion patch, and a **full `floor_free` contract-4
mount export**. The included `split_mount_v1_floor_free_policy.json` has passing
nominal handoffs with the explicit yaw-hold profile. Partial curriculum exports
are rejected. Start with [the mount quickstart](../MOUNT_QUICKSTART.md);
[qualification evidence](../evidence/split_mount_v1/QUALIFICATION.md) records
walking limitations and the original neutral failures.

## Check, then run

Run from the simulator repository. Paths may be relative to your current
directory; the command resolves them before setup.

```bash
python3 skateboard/tools/button_mount.py \
  --deploy-repo ../pupper_gait_deploy_mount \
  --startup-profile board_mount_fade_20ms_sim_v1 \
  --rider-control-profile board_relative_yaw_hold_v1 \
  --mount skateboard/policies/split_mount_v1_floor_free_policy.json \
  --rider skateboard/policies/split_steer_v6_max0.3_policy.json \
  --output outputs/mount-to-v6 \
  --check
```

`--check` validates the source version, policy contract, rider identity and
paths. It does not compile, create a cache or output directory, import the
simulator, or step physics. The companion files must match
`board_handoff/controller_contract.json`; a mismatch means the matching patch
must be applied separately. The command never installs or patches anything.

To run the headless software-button sequence in the repository's CPU environment:

```bash
uv run --frozen --extra cpu python skateboard/tools/button_mount.py \
  --deploy-repo ../pupper_gait_deploy_mount \
  --startup-profile board_mount_fade_20ms_sim_v1 \
  --rider-control-profile board_relative_yaw_hold_v1 \
  --mount skateboard/policies/split_mount_v1_floor_free_policy.json \
  --rider skateboard/policies/split_steer_v6_max0.3_policy.json \
  --output outputs/mount-to-v6 \
  --buttons auto
```

For v13, select `split_steer_v13_max0.3_policy.json` and a different output
directory. Both rider files are checked by their exact content hashes. Use
`--sim-repo /path/to/cs123_skateboard_pupper` when running the command from a
separate package checkout. An existing output directory is never overwritten.
The runtime sets `FORCE_CPU=1` before simulator imports, requests the native
CPU backend, and limits Torch to two threads.

The bridge compiles only on an actual run. Its cache defaults to
`$XDG_CACHE_HOME/pupper-board-handoff` or `~/.cache/pupper-board-handoff`.
`--cache-dir /path/outside/the/source/trees` overrides it. Cache keys include
the selected C++ headers, compiler, flags and platform; cache publication is
locked and atomic. Source directories receive no build products.

## What the buttons do

For the default `nominal` entry mode, the event clock starts with one second of
physical HOME settling. Square then
captures measured joint positions. The controller holds that target for two
seconds at kp7.5/kd.25, starts mount inference, and fades physical targets in
using the selected startup profile at kp5.5/kd.25. The API default is two
seconds; the qualified nominal examples above explicitly select 20 ms. The original fifteen-second mount deadline
starts with inference and continues during fade. Native cadence is 50 Hz over
4 ms physics steps. The optional [walking entry](../tools/teleop_mount/README.md)
uses the last acknowledged HOME command for HOLD and fade, with actual measured
q validated separately; it does not change this nominal startup or API defaults.

Readiness requires fresh board/support data, all four qualified supports and
the unchanged proprioceptive dwell. In `--buttons auto`, a **simulated operator**
also verifies the full physical placement criterion for 1.5 seconds before
issuing one fresh L1 press after READY. This does not enable the C++ automatic
handoff option or relax the physical criterion.

The actual selected rider starts on the accepted L1 tick, with a 0.5-second
blend from the latched physical target. Mount history is 67×4 oldest-first;
the independent measured rider history is 48×20 newest-first. Every retained
rider frame is remapped, all reference slots are cleared, and previous actions
describe the issued clipped/blended target. The rider must finish blending
before the deadline, complete a new 0.3-second neutral dwell, and retain all
physical support/alignment, joint-limit and saturation criteria for ten seconds
after RIDING. The original fifteen-second audit is scored separately.

For explicit reproducible software presses, supply `--buttons events --events
buttons.json`. The JSON format is:

```json
{
  "version": 1,
  "events": [
    {"time_s": 1.0, "button": "square", "pressed": true},
    {"time_s": 1.02, "button": "square", "pressed": false},
    {"time_s": 12.0, "button": "l1", "pressed": true},
    {"time_s": 12.02, "button": "l1", "pressed": false}
  ]
}
```

The L1 times above illustrate the format; they are not a validated timing for
any mount. Set the times for the sequence being tested. Events must be on the
20 ms grid, use exactly one Square rise at 1.0 s, and change the button level.
Held and early L1 presses pass unchanged to C++ and cannot become a later fresh
edge. An accepted press lacking the full physical confirmation evidence fails
the trial. An `estop` press ends the trial; releasing it does not retry.

## Press the buttons locally

Use `--buttons live --device keyboard` for a local window:

```bash
uv run --frozen --extra cpu python skateboard/tools/button_mount.py \
  --deploy-repo ../pupper_gait_deploy_mount \
  --startup-profile board_mount_fade_20ms_sim_v1 \
  --rider-control-profile board_relative_yaw_hold_v1 \
  --mount skateboard/policies/split_mount_v1_floor_free_policy.json \
  --rider skateboard/policies/split_steer_v6_max0.3_policy.json \
  --output outputs/live-mount-to-v6 \
  --buttons live --device keyboard --record-replay
```

Add `--check` to validate this command without opening a window, checking a
connected device, compiling, writing files or constructing the simulator.
For a gamepad, replace `--device keyboard` with `--device gamepad --gamepad-id 0`,
using the GLFW index of the intended controller. The command never selects a
device automatically. It requires an available local GLFW/OpenGL display and
a standard mapped gamepad when gamepad mode is selected.

| Action | Keyboard | Standard gamepad |
| --- | --- | --- |
| Mount | M | Square / X |
| Confirm rider | C | L1 / left bumper |
| Stop | Escape | Right-stick press |

Release the buttons and center the sticks first. The simulation completes its
same 50 HOME steps, then visibly pauses with the physical state unchanged while
waiting for a fresh mount press. Waiting consumes wall time, but no physics,
observations or policy history. The mount press resumes the unchanged measured
hold and fade. Release and press confirmation only when the window prompts you;
early or held confirmation is discarded. The prompt requires both controller
readiness and the full physical placement dwell. External rider requests remain
neutral; the selected yaw-hold profile can generate its bounded correction.

Window closure, lost focus, a disconnected gamepad, stop, or a poll gap longer
than 250 ms ends the attempt. Reconnection does not resume it. This freshness
check measures the local input pump; GLFW supplies no hardware packet timestamp.
Rendering uses a private model and never applies mouse forces or resets to the
simulation. Slow rendering can slow wall-clock playback; it cannot skip control
steps or shorten the mounting deadline. The wall budget includes waiting.

Nominal live reports use `interactive_criteria_met` and an explicit interactive
result; they do not set the automated `passed` result. Input packets and consumed button
samples are preserved in `live_input.jsonl`. A recorded video omits wall time
spent paused and labels its live-control outcome separately. The existing
`auto` and `events` modes remain the reproducible qualification paths.

This default nominal mode starts beside the board in the calibrated pose.
Optional [walking entry modes](../tools/teleop_mount/README.md) provide the walking
and preparation interface. The explicit yaw-hold profile keeps external sticks
neutral while generating small measured yaw corrections. The explicit prepared
walking profile passes full transfer to both riders in the registered cases;
see [the current quickstart](../MOUNT_QUICKSTART.md) for that profile and its setup.
Connected-gamepad operation, arbitrary approaches and hardware remain unqualified.
The earlier 650-control readiness failure is retained in the evidence.

## Outputs and limits

Each attempt writes `manifest.json`, `attempt.json`, `report.json`, a per-step
`trace.jsonl`, and mount/rider `actor_inputs.npz` when runtime setup reaches
those stages. Setup failures still produce a failure report and consume that
output directory. The manifest records policy/source hashes, button sequence,
seed and budgets; the report records the compiled bridge, package versions,
event acceptance, physical predicates, counters and runtime. Changed inputs
cannot produce a PASS. Ctrl-C stops the attempt and preserves available evidence.

`--max-wall-seconds` defaults to 300 seconds including setup. Nominal trials
default to 1,400 control steps and 7,000 physics steps; the explicit prepared
walking profile uses 1,975 controls and 9,875 physics steps. The separate
`walking-preparation` mode is capped at 650 controls, 3250 physics steps and 180
seconds. Its zero exit means the unchanged terminal entry and physical/effort
criteria passed before any mount inference; its report remains false for mounting
qualification. One audited nominal seed-10 preparation case passed with only a
1.219 mm X margin, without the next `prepare(650)` call, a mount action or rider
inference. This does not qualify the full chain or an entry distribution.
No automatic retry or policy selection occurs. Nominal counters include HOME
settling and measured-q HOLD. For mount/rider attempts, the runtime observes
through the later of the original 15-second audit and ten seconds after RIDING;
its plant timeout is one control step later, so an early handoff cannot truncate
the original audit. The command uses simulator-derived board pose and support
measurements, retains the canonical configured IMU latency exactly
once. The default supplies neutral rider commands; explicit yaw hold adds the
separately recorded bounded correction. It establishes neither randomized
robustness, general steering, actual ROS timing, nor hardware readiness.

### Historical untrained-control comparison

A registered native comparison exercised the complete startup and 15-second
attempt with an explicitly untrained constant-stance control. All 900 control
steps and saved actor-input arrays matched the corrected frozen harness exactly.
Both timed out without deck support or a handoff, with no joint-limit violations
or saturation. The original strict comparator reported FAIL because its budget
metadata used integer `300` versus float `300.0`; a separate read-only comparison
found no other shared-report or physical-trace difference. That strict result is
preserved. Coverage is MOUNTING only: READY, L1 transfer, rider inference and
retention were outside that historical comparison. The included learned actor
has separate current nominal and prepared-walking handoff evidence linked above.

Host/interface tests and a successful `--check` do not establish mounting or
handoff success. The initial zero-step harness failure and its termination-buffer
repair are preserved in the experiment record.

## Record poses for an offline video

Add `--record-replay` to the button command for a trial you intend to record.
Recording is off by default. `--record-replay --check` still performs a read-only
preflight; it does not create a recording or run physics.

The recording stores the initial pose and each completed 20 ms step, including
the board's seven articulated joints, a private compiled model, and changes to
the selected world's model fields. It adds memory and file-writing work within
the same wall-time budget. It does not request new observations or change
commands, policy history, or random sampling. A native comparison with the explicitly untrained control preserved all 900
startup/MOUNTING trace rows and all 810,000 actor-input bytes exactly. Its complete
901-frame bundle includes all seven board joints. The first capture attempt
failed before physics on empty mocap arrays; the recorder and live viewer now
avoid unsupported empty-field access while still reading real nonzero fields.
This verifies capture during the failed mounting attempt, not successful transfer
or rider retention.

After a recorded trial finishes, check and render its saved poses:

```bash
uv run --frozen --extra cpu python skateboard/tools/replay_button_mount.py \
  --run outputs/mount-to-v6 --output outputs/mount-to-v6.mp4 --check

uv run --frozen --extra cpu python skateboard/tools/replay_button_mount.py \
  --run outputs/mount-to-v6 --output outputs/mount-to-v6.mp4
```

The offline command verifies saved artifact hashes and the report's recording
and manifest bindings before opening graphics. It requires the recorded MuJoCo version and an available
offscreen graphics/FFmpeg setup. It loads a private model and displays the
recorded poses; it does not create an environment, run an actor, reset a trial,
or step physics. Captions show the recorded controller phase, training metadata,
selected rider and trial result. A recorded failed trial remains labeled failed.
The video is a pose replay, not a continuation checkpoint or new success audit.

Older traces lack full board articulation and cannot be reconstructed by this
command. Incomplete or mismatched recordings are refused. A complete native
startup/MOUNTING bundle was validated against the uncaptured run. The current
[qualified prepared-walking v6 replay](../evidence/split_mount_v1/walking_v6.mp4)
shows the learned actor and fresh-L1 handoff from a saved passing trial. Its neutral
walking-mode prefix does not demonstrate directional navigation or a physical
gamepad. The export-time candidate label is preserved; the current qualification
table records the later result. The earlier scripted-mount video is a different experiment.
