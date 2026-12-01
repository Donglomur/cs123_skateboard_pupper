# Board-aware mounting: contract 4

This separate simulation controller pairs a direct board-aware mount actor
with a contract-2 v6 or v13 rider. It supplies no hardware camera, pose/contact
estimator, or ROS board-data subscriber. The ROS controller and launcher refuse
actual contract-4 activation. Read-only validation establishes interface
compatibility only. For the included actor and explicit simulator yaw profile,
see [MOUNT_QUICKSTART.md](../MOUNT_QUICKSTART.md) and the
[qualification evidence](../evidence/split_mount_v1/QUALIFICATION.md).

## Fixed interface

The mount export declares `contract_version: 4`, `mount_skill.schema_version: 3`
and the exact version-1 `board_aware_mount` block. Four 67-value frames are
stacked **oldest first** for 268 inputs. JSON weights retain native training
history order; initial history repeats the first measured frame. The network
is 512/256/128 ELU followed by twelve linear outputs.

| Indices | Values |
| --- | --- |
| 0–2 | Body angular velocity × 0.25 |
| 3–5 | Projected gravity in robot body coordinates |
| 6–17 | Joint positions relative to HOME |
| 18–29 | Joint velocities × 0.05 |
| 30–41 | Previous effective HOME-relative joint command |
| 42–44 | Deck **body origin** in robot root-link body coordinates |
| 45–50 | Relative deck rotation's first two columns, column major |
| 51–62 | Foot positions in robot body coordinates, FR/FL/BR/BL |
| 63–66 | Qualified supports: LF deck, LB deck, RF floor, RB floor |

There is no phase, reference table, or command input. Top-level
`gait_reference`, `mount_reference`, `command_clip` and `heading_hold` blocks
are forbidden. Direct actions produce
`target = clip(HOME + 0.75 * action, joint_limits)`. Feedback is
`(issued_target - HOME) / 0.75`, after clipping and external target blending,
before encoder-bias compensation and motor delay. An explicit commit confirms
that the prepared target was issued; feedback is not a delayed realized target.

Metadata explicitly names simulator deck-body pose, unbiased joint position,
link kinematics, and load-bearing plus geometry support sources. It does not
imply equivalent hardware measurements exist. Pair validation accepts only
`floor_free`, `full_floor_start: true`, and `fixed_board: false`. Partial-start
and fixed-board curriculum artifacts are rejected. Legacy contract-2/schema-1
and contract-3/schema-2 behavior remains separate.

## Host button workflow

The C++ host controller owns activation, freshness checks, histories, hold/fade,
the existing guard, fresh L1 confirmation and target blending. Python supplies
one already sampled measurement and actual network inference. It does not
reimplement these transitions.

The default startup protocol is one second of physical HOME settling, then
Square captures measured joint positions. A two-second measured-target hold
uses `kp=7.5, kd=0.25`. First inference then starts both the mount's original
fifteen-second deadline and a two-second physical-target fade at
`kp=5.5, kd=0.25`. The passing nominal release recipe explicitly selects
`board_mount_fade_20ms_sim_v1`, changing that fade to20 ms while retaining HOME,
HOLD, gains and deadline. Inference and deadline continue during fade. The first mount
history repeats the current measured frame with held-target feedback. Training
metadata `reset_action_feedback: zero_home_command` does not authorize zeroing
that effective runtime feedback.

Finite, nonfuture pose and support timestamps at most 100 ms old are required
from activation through the rider blend. Invalid data, E-stop, reversed clocks,
incomplete command commits and timeout latch a fault; the caller stops the
trial without automatic retry. IMU and joystick freshness remain required while
riding. The default neutral rider does not consume board features after the blend.
The explicit [board-relative yaw profile](BOARD_RELATIVE_YAW_HOLD.md) uses fresh
board orientation during armed, raw-stick-neutral riding and faults on invalid
required measurements. It uses the matching ABI3 bridge and companion patch.

A separate neutral 20×48 rider history is collected from measured
proprioception throughout hold and mount. It repeats the first measured frame
initially, then retains actual recent samples. Handoff remaps every frame into
the selected rider's default/action coordinates and clears all reference
blocks. Four mount frames are never relabeled as twenty rider frames. The
current target is latched; real rider inference begins on the switch tick,
and a 0.5-second blend starts with exactly that latched target. Command arming
requires a new 0.3-second neutral-stick dwell.

For contract 4, all four geometry-qualified support flags must be true alongside
the existing proprioceptive criteria and completed fade before readiness dwell
can accumulate. Support loss resets that dwell or faults an ongoing blend.
This adds contact evidence without proving full alignment. L1 must be a fresh
press after the preceding tick was READY. Early presses and buttons held through
activation cannot confirm. Simulation additionally uses
unchanged physical placement criteria and uninterrupted 1.5-second dwell as
the simulated operator's evidence. Proprioceptive readiness alone cannot
verify deck contact.

## Timing and evidence

Contract 4 requires 50 Hz inference. Stock 520 Hz / repeat 10 equals 52 Hz and
fails preflight. An explicitly supplied 500/10 base config is numerically
compatible, not proof of ROS cadence or rider timing. Nothing is silently
retimed. The host requires consecutive 20 ms samples; gaps cannot count toward
stability dwell. Its exposed command path is neutral-only, even after the
guard's command-armed state; this does not implement general gamepad steering.

The rider shadow history uses the same already sampled proprioception as the
board-aware actor, preserving raw angular values before the mount's ×0.25
scaling. The sensor tap runs after the canonical provider's configured IMU
latency operation and adds no sampler. Each registered trial pins that final
configuration. This does not establish equivalence to the rider's training
sensor-noise or latency distribution.

Host unit checks do not step a physical simulator. Each physical run needs a
registered frozen actor and budget. The final endpoint preserves the mount
deadline and requires **ten seconds after RIDING**, actual v6 or v13 weights,
all support/alignment predicates, actual joint-limit checks and saturation
checks. Three-second retention and earlier scripted-reference results cannot
qualify this new policy. No board-aware physical or hardware success is claimed.
