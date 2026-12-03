# Technical appendix: Pupper rides a skateboard

Stanford CS 123, Team 9. Demo Day 2026-12-03.

This appendix is the long form of the stage talk. It covers the problem, the
hardware, the simulation model, both learned controllers, the failures and the
numbers. Every number here comes from the code on branch `skateboard` or from
the project records (the lab notebook in `.superpowers/sdd/PLAN_COURSE/progress.md`,
the task reports beside it, the older ledgers, [`policies/README.md`](policies/README.md)
and the audit files). Reward weights and randomisation ranges are quoted from
the current code of the shipped tasks; where a number belongs to an earlier
version, the text says so. "Not measured" means nobody measured it.

## 1. Summary

A Pupper v3 quadruped walks up to a modified 23 inch mini cruiser skateboard,
mounts it, and rides and steers it in a *split stance*: the left feet stand on
the deck, the right feet stand on the floor and push. Three policies run on
the robot's stock `neural_controller`, one per gamepad button:

| Button | What runs | Source |
| --- | --- | --- |
| X | Walk to the board (the course-provided walking policy) | course |
| Circle | Mount: a fixed 15 s motion from a stand beside the board into the split stance | `skate_mount_corrected_v1` (trick slot) |
| Square | Ride and steer: push with the right legs, lean to turn | `split_caster1_steer_v19` |
| Triangle | Split hold: ease the legs to the split pose over 5 s and hold it (the reset after an e-stop) | config only, same JSON as square |
| Right-stick press | E-stop: motors go limp with light damping | robot stack |

The ride (steer v19) is a PPO policy trained in MuJoCo Warp through mjlab on a
model of the board as built: one swivel caster at the front and the stock rear
truck. The mount is a scripted motion from a teammate's pull request, replayed through the course's
trick (motion-tracking) slot, with small learned corrections on top. On
2026-12-02 steer v19 rode and steered both ways on the real board, on thin
carpet tiles and on a polished hard floor.

## 2. Hardware

### 2.1 Robot

| Item | Value | Where it matters |
| --- | --- | --- |
| Joints | 12 (3 per leg), position controlled | action space |
| Control rate | 50 Hz (sim: 4 ms physics step, decimation 5) | policy step |
| PD gains | kp 5.5 N·m/rad, kd 0.25 N·m·s/rad | the sim actuator and the exported JSON |
| Torque limit | 3 N·m per joint (model `forcerange`) | `torque_saturation` |
| Action law | joint target = default pose + 0.75 · action | same in sim and on the robot |
| Command latency | 15.4 ms bus delay on the robot, modelled as 16 ms | see section 6 |
| Sensors used | IMU (angular rate, gravity direction), joint encoders | no board sensor of any kind |
| Mass | 3.17 kg in the model; the real robot was not weighed | stance and tipping margins |

The policy cannot see the board. Everything it knows about the board comes
through its own joints, the IMU and its action history. The robot runs a
command-side heading hold: while the yaw stick is quiet and the robot is
asked to move, it captures the IMU yaw and feeds back a clipped P correction as
the yaw command (section 4.3). On square, the controller eases the joints in a
straight line in joint space to the policy's default pose over 2 s, then fades
the policy in over 2 s; the tilt e-stop is off during the ease.

### 2.2 Board and its modification history

The base board is a 23 inch mini cruiser. Measured on the team's board: deck
length 584 mm, deck top 103 mm above the floor on the stock trucks, 58 mm
wheels, track 104 mm, wheelbase 365 mm (less accurate), mass 1.523 kg
(2026-11-16). The deck outline is a teammate's trace of a top-down photo; its
widest point is 157.1 mm (the caliper read 161 mm).

| Stage | Dates | Running gear | Why it changed |
| --- | --- | --- | --- |
| Stock trucks | to 2026-11-30 | two trucks, lean-to-steer | Turning needs the deck to lean, and under Pupper the lean is tiny. The first steer run (`jl7i4id0`) did not turn. Loosened trucks (trained at 9 to 18 N·m/rad) gave turns of 0.01 to 0.06 rad/s in sim; on the robot on 2026-11-30 the turns were far too wide for a course. |
| Four swivel casters | 2026-12-01, not built | Everbilt 4334024EB plate casters (2 in TPR wheel, 63.5 mm tall, 0.177 kg, trail about 24 mm, estimated) | Bolted under the deck the plates fit only with the swivel axes ±25 mm from the centre line. There the wheels of a pair sweep into each other (each reaches 49 mm from its axis, axes 50 mm apart) and the board tipped with half of Pupper's weight 2 cm off centre. It would not fit. |
| Two front casters + stock rear truck | 2026-12-01 afternoon | casters on a thickened block | Built, then found not to fit at the front. |
| One front caster + stock rear truck (final) | from 2026-12-01 evening | one caster on a printed adapter through the four front-truck holes, on the centre line; stock rear truck, kept loose | What fits. Three wheels. |

Further changes to the final board, all recorded by Ethan on 2026-12-02:
spacers under the shorter end so the deck is level (believed to be under the
rear truck); the deck height after that was not measured. The deck has a
hand-grab slot on the side nearest the dog's body. A probe of steer v19 in sim
showed the front deck foot's contact patch overlapping the slot's edge 7 to
16 % of the time and the front shank crossing it; a 40 mm foot ball over the
23 mm slot would sink about 3.6 mm (snag risk). The sim deck fills the slot
(convex hull), so the team taped over it.

## 3. Simulation model

### 3.1 Bodies and joints

The board is a free-floating, unactuated entity, structured like the HUSKY
skateboard (Han et al., arXiv:2602.03205); no HUSKY code is used. Code:
[`skateboard_constants.py`](../src/mjlab/asset_zoo/robots/mini_cruiser/skateboard_constants.py),
preset `CASTER_SINGLE_PARAMS`.

| Part | Model |
| --- | --- |
| Board root | free joint at axle height, midway between the axles |
| Deck | traced outline as a mesh, convex hull of 64 vertices (within 2 mm of the trace), collision thickness 30 mm (feet sink 1 to 3 cm into soft contacts, so a 12 mm box would let them tunnel), top face at 0.103 m |
| Deck roll | hinge about x, limit ±0.2 rad, stiffness 15 N·m/rad and damping 0.25 (the rear truck's half of the two-truck guess of 30 and 0.5) |
| Rear truck | hinge about z; a joint equality sets truck yaw = 0.577 × deck roll (tan 30°, a guess for the kingpin rake); yaw limit 0.577 × 0.2 + 0.05 rad |
| Rear wheels | spheres of radius 29 mm (one contact each, no edge catching), friction (0.9, 0.005, 1e-4) |
| Front caster | swivel hinge about z at 0.1695 m ahead of the deck centre (the front truck's bolt-pattern centre) on the centre line, hung from the deck so it rolls with it; wheel trails 24 mm behind the axis; wheel sphere radius 25.4 mm, friction (1.0, 0.005, 1e-4); swivel damping 5e-4 N·m·s/rad and friction loss 5e-4 N·m (both assumed) |
| Adapter block | 27.5 mm riser (keeps the deck level at 0.103 m), 0.05 kg, no contacts |
| Wheel drag | each wheel spin joint has damping 2e-4 and friction loss 2e-3 N·m (a guess for bearing drag) |
| Mass | 1.300 kg: 1.523 measured, less one truck and its wheels (0.45, assumed), plus one caster (0.177) and the block (0.05, assumed) |

Two details mattered more than expected. MjSpec defaults to degrees; until
2026-11-16 the joint limits were read as degrees, so the deck could lean only
0.0035 rad, and four early runs (`k4kci0oj`, `14m5rs1f`, `2ace1uqa`,
`29p4j81t`) trained on a deck that could not lean. And the solver matters:
the tasks use Pupper's course settings (explicit Euler, 4 ms, 2 solver
iterations, Euler damping disabled). Under them the bare board blew up with
roll damping scaled up to 0.75 and above (stiffness 45 N·m/rad), and the
board with the robot on it blew up at 90 N·m/rad.

### 3.2 Lean-to-steer and the caster

On the stock board a lean of the deck by $\phi$ yaws the front truck by
$-g\phi$ and the rear by $+g\phi$, $g = 0.577$, so the board carves toward the
low side. A diagnostic on the trucks board confirmed two relations in sim to
within 10 %: the lean is set by the deck feet's load and offset,
$\phi \approx F y / k$ ($F \approx 16$ N on the deck feet, $y$ the feet's offset
from the centre line, $k$ the roll stiffness), and the yaw rate follows the
kinematics $\dot\psi \approx 2 v \tan(g\phi) / L$ with $L = 0.365$ m. At 0.3 m/s
with the feet 4 cm off the centre line that gave 0.07 to 0.09 rad/s at
$k = 12$, 0.04 at 20 and 0.03 at 30 N·m/rad. The real bushings are built for a
rider about 20 times heavier, so stock trucks barely turn under Pupper.

On the single-caster board only the rear truck steers with the lean, and the
caster follows the direction of travel because its wheel rolls freely about the
axle but must slide sideways. In sim the caster and a little lean carry the
steering: with the untrained v10 policy, tightening the rear truck from 6.75 to
30 N·m/rad cut the lean by about two thirds and the board still turned about
60° at a stick of -0.5.

### 3.3 The support triangle

The board stands on a triangle: the caster contact and the two rear wheels
104 mm apart. The front of that triangle is a point that moves up to the trail
(24 mm) to either side as the caster swivels. A static check (15 N down on the
deck at the front left foot's x, swivel trailing) has 1.6 mm of margin at 1 cm
off the centre line. In the tip table the board tipped at 1 cm off centre at
the front foot for every rear-truck stiffness up to 60 N·m/rad; freezing the
swivel helped more than any stiffness. What tips the board is the caster
swinging out from under the load. Tightening the real kingpin was therefore not
expected to cure falls, and the team kept the rear truck loose.

### 3.4 Contacts and floor

| Choice | Value | Reason |
| --- | --- | --- |
| Friction cone | elliptic, impratio 10 | With the pyramidal cone a loaded foot slipped slowly under a steady side load. Steer policy `a9x8z66m`, 30 s, 16 boards: pyramidal 12 `board_slid` resets, creep +0.29 cm/s; 30 solver iterations 12 and +0.27; elliptic 4 and -0.13. |
| Contact budget | nconmax 80, njmax 800 per env (ride) | two bodies in contact with each other and the floor |
| Floor (carpet versus hard) | wheel drag scale on damping and friction loss together | Rolling resistance at x1 is 2e-3 N·m over the wheel radius: 0.069 N per rear wheel and 0.079 N for the caster, 0.22 N for this board. x3, x6, x10 are 0.65, 1.3 and 2.2 N. |
| Leg-leg contact | enabled (knee and foot spheres) | used to check that the two right legs do not knock |

### 3.5 Known gaps

Measured: deck length, width, deck top on the stock trucks, wheel radius,
track, wheelbase, stock board mass. From the retailer's listing: caster
height, wheel size, plate size, caster mass (owner's figure). Estimated or
guessed and never measured: the caster trail, the bushing stiffness and
damping, the steer gain, wheel and swivel drag, the rebuilt board's mass and
deck height, the real carpet's rolling resistance and the motors' speed limit.
The sim deck fills the grab slot. The model of the caster is a sphere, not a
21.8 mm-wide wheel. Each of these is covered by a randomisation range
(section 4.6) instead of a tuned value.

## 4. Riding and steering policy (steer v19)

Task `Mjlab-SkateSplit-Steer-Caster1-Pupper-v3`, built by
`pupper_skate_split_caster_env_cfg(layout="single")` in
[`pupper_skate_split_env_cfg.py`](../src/mjlab/tasks/pupper_skate/pupper_skate_split_env_cfg.py).

### 4.1 Observation

The actor sees the course's deployable 48-dimensional frame, with 20 frames of
history stacked newest first: 960 inputs.

| Term | Dims | Notes |
| --- | --- | --- |
| Base angular velocity | 3 | IMU, noise ±0.1 rad/s, lagged (section 6) |
| Projected gravity | 3 | IMU, noise ±0.05 then renormalised, lagged |
| Command (vx, vy, wz) | 3 | vy is always 0; wz is the carve signal or the hold's correction |
| Desired world z | 3 | constant (0, 0, 1), kept for the deploy layout |
| Joint positions minus default | 12 | noise ±0.05 rad |
| Last action | 12 | noise ±0.01 |
| Gait reference | 12 | zeros (the zero-reference frame) |

The default pose is the split stance (`SKATE_SPLIT_KEYFRAME`). The critic
also gets privileged state: base linear and angular velocity, joint state,
foot heights, air times, contacts and contact forces, the board's pose in the
robot frame, its linear and angular velocity, the deck roll and per-surface
contact flags.

### 4.2 Action

Twelve joint targets, $q^\* = q_\text{default} + 0.75\,a$, tracked by the PD
law $\tau = k_p(q^\* - q) - k_d\dot q$ with $k_p = 5.5$, $k_d = 0.25$ and
$|\tau| \le 3$ N·m, after a 16 ms delay. Network: MLP 960 → 256 → 128 → 128 →
128 → 12, ELU.

### 4.3 Commands, the heading hold and the carve signal

The speed command vx is drawn from 0 to 0.5 m/s in training (10 % of envs
stand); the export clips it to 0 to 0.3 m/s. Commands are resampled every 3 to
8 s.

The yaw channel carries two different things, and the policy must be able to
tell them apart:

- **Heading hold.** While $|w_z^\text{raw}| < 0.1$ rad/s and the speed command
  exceeds 0.05 m/s, the hold captures a target heading at the moment it engages
  and emits $w_z = \mathrm{clip}(1.0 \cdot \mathrm{wrap}(\psi_\text{target} -
  \psi_\text{robot}),\ \pm 0.1)$. In sim the target is the board's heading
  (`BoardHeadingHoldCommand`); on the robot it is the IMU yaw, captured with
  the robot placed parallel to the board. The gains are the robot
  controller's own (the JSON carries `kp 1.0, clip 0.1, yaw_threshold 0.1,
  walk_threshold 0.05`).
- **Carve.** `SteerVelocityCommand` draws a carve magnitude uniformly in 0.1
  to 0.6 rad/s with either sign for every env, then sets yaw to 0 for 40 % of
  envs (straight rides at their sampled speed) and for any env whose speed
  command is under 0.1 m/s (a board that is not rolling cannot carve). On this
  board a carve asks the board for a yaw rate of $0.5\,w_z$ (0.05 to 0.3 rad/s;
  the trucks tasks used $0.1\,w_z$).

The hold's clip (0.1) equals its own engage threshold and the smallest carve,
so $|w_z| \le 0.1$ can only be a correction and $|w_z| > 0.1$ can only be the
stick. The two need different behaviour: a correction asks the robot to rotate
back onto the board's line and the board to answer at only 0.3 times the
correction, while a carve asks the board to turn. Before this design (steer v5)
the hold clip was 0.3 and carves were trained only at 0.4 to 0.6, so the
policy needed the full stick. When a carve ends, the hold recaptures the
board's new heading.

### 4.4 Reward

Weights are the current code's for the shipped task; the Colab notebook's
weight table sets the same values. Positive weights pay, negative weights
charge a non-negative cost. $v_b$ is the board's speed along its own axis,
$\omega_b$ its yaw rate about world z.

| Term | What it measures | Weight | Purpose |
| --- | --- | --- | --- |
| `track_board_velocity` | $\exp(-(v_x^\text{cmd} - v_b)^2 / 0.15^2)$ | 3.0 | ride at the asked speed (the board, not the robot) |
| `track_board_yaw_rate` | in a carve $\exp(-(0.5 w_z - \omega_b)^2/0.05^2)$; rolling straight, target $0.3 w_z$ (the hold's correction) | 2.0 | turn as asked; do not turn by itself |
| `board_turn_progress` | in a carve, $\mathrm{clamp}(\omega_b / (0.5 w_z), 0, 1)$ | 1.0 | pays from the first bit of turn |
| `board_heading_hold` | $\exp(-(\mathrm{wrap}(\psi_b - \psi_\text{target})/0.03)^2)$ while the hold is on and rolling | 1.0 | keep the board on the hold's line |
| `track_yaw_rate` | robot yaw rate, $\exp(-e^2/0.05)$, target the correction or, in a carve, the board's rate | 1.0 | the body follows the hold and the board |
| `board_yaw_rate` | $\omega_b^2$, outside carves | -0.5 | damp unasked board yaw |
| `board_alignment` | $\exp(-\lVert\Delta p\rVert^2/0.06^2 - \Delta\psi^2/0.04^2)$ of the board against the stance offset (-0.01, 0.146) m in the robot's heading frame | 2.0 | stay square on the board; 6 cm width leaves room to lean |
| `board_fore_aft` | $\exp(-(s/0.03)^2)$, $s$ the slide along the deck since the episode start | 1.0 | stay put along the deck |
| `board_creep` | slide rate along the deck through two exponential averages (τ = 1 s each), $\min(\lvert\bar{\dot s}\rvert, 0.02)/0.02$ | -1.0 | charge slow creep as it happens |
| `board_side_creep` | the same, sideways | 0.0 | tried in v8, off |
| `push_stride` | per touchdown of a right foot: $\min(t_\text{stance}/t^\*, 1)$ if the swing lasted 0.2 to 0.5 s; $t^\*$ = time a 10 cm stroke takes at the command, clamped to 0.25 to 0.5 s | 0.5 | slow, planted pushes |
| `short_stride` | stances shorter than $t^\*$ | -0.3 | no taps or shuffles |
| `push_foot_idle` | a right foot in the air longer than 0.5 s | -0.5 | no three-legged riding |
| `swing_height` | swing foot underside above 3 cm | -5.0 | low swings |
| `push_leg_pose` | $\exp(-\overline{\Delta q^2}/0.6^2)$, right legs against the stance | 0.3 | loose posture for the pushing legs |
| `stance_pose` | the same with std 0.3, left legs | 1.0 | firm posture for the deck legs |
| `feet_on_deck` / `feet_on_ground` | count of left feet on the deck / right feet on the floor | 1.0 / 0.1 | stance |
| `deck_feet_on_ground` / `ground_feet_on_deck` / `knees_on_deck` | wrong contacts | -2.0 / -2.0 / -1.0 | stance |
| `tilt` | $\exp(-\lVert g_{xy} - g^\*_{xy}\rVert^2/0.2^2)$ against the stance's 0.083 rad roll | 1.0 | body attitude |
| `base_height` | $\exp(-(h - 0.154)^2/0.03^2)$ | 1.0 | body height |
| `deck_flat` | deck roll² | -5.0 | no needless lean |
| `feet_slide` / `deck_feet_slide` | floor-feet slip / deck-feet slip relative to the deck, in contact | -2.0 / -2.0 | grip |
| `joint_vel_l2`, `joint_speed_limit` | joint speed², and speed above 5 rad/s squared | -0.001, -0.3 | stay inside the motors |
| `torque_saturation` | per joint, 0 below 0.8 of 3 N·m, rising to 1 at the limit | -1.5 | no saturated motors |
| `action_rate_l2`, `action_acc`, `joint_acc` | smoothness | -0.05, -0.02, -1e-6 | no snaps at contact changes |
| `joint_torques_l2` | torque² | -2e-4 | effort |
| `termination` | any non-timeout end | -100 | stay alive |

### 4.5 Terminations

Timeout (20 s episodes in training); body tilt beyond 0.6 rad; a left foot
off the deck for more than 0.5 s; base below 0.08 m; board tilt beyond 0.3
rad; `board_drifted` (sideways offset from the stance more than 6 cm);
`board_slid` (8 cm along the deck from the episode's start, or 12 cm from the
keyframe); NaN.

### 4.6 Domain randomisation

| Parameter | Range | When | Why |
| --- | --- | --- | --- |
| Wheel drag (damping and friction loss) | x0.5 to x10, log-uniform | startup | carpet versus hard floor; half the boards are under about x2.2. v9 trained to x25 and learned to stand still above x10. |
| Caster swivel drag | x0.3 to x10, log-uniform | startup | swivel bearing values are assumed |
| Caster start angle | ±π | reset | a hand-placed board has the caster at any angle |
| Rear truck roll stiffness | x0.3 to x0.6 of 15 (4.5 to 9 N·m/rad) | startup | the truck is loose; above about 30 the sim is unstable |
| Deck height | -3.5 to +1.5 cm (6.8 to 11.8 cm) | startup | unmeasured after the rebuild; TA's advice |
| Deck-foot friction (grip tape) | 0.5 to 1.4 | startup | unmeasured |
| Floor-foot friction | 0.5 to 1.6 | startup | carpets differ (TA's advice) |
| Deck body friction (torso, knees, shins) | 0.3 to 1.2 | startup | TA's advice |
| Wheel friction | 0.6 to 1.1, shared | startup | unmeasured |
| Board mass and inertia | x0.7 to x1.3 | startup | partly assumed |
| Board placement | x ±3 cm, y ±2 cm, yaw ±0.15 rad | reset | hand placement |
| Robot placement | x, y ±1 cm, z 0 to 1 cm, yaw ±0.05 rad | reset | hand placement |
| PD gains | kp x0.6 to x1.1, kd x0.8 to x1.5, per joint | startup | motor spread, battery |
| Robot mass and inertia | x0.9 to x1.3 | startup | course default |
| Base centre of mass | x ±2 cm, y and z ±0.5 cm | startup | course default |
| Encoder bias | ±0.015 rad | startup | calibration |
| Shoves | ±0.35 m/s in x and y every 2 to 4 s | training only | disturbances |
| Observation noise, IMU and command latency | section 4.1 and section 6 | always | sim-to-real |

There is no curriculum on the ride task. The staging comes from resuming each
version from the one before (section 4.8).

### 4.7 PPO and training scale

| Setting | Value |
| --- | --- |
| Actor, critic | MLP 256-128-128-128, ELU, observation normalisation on |
| Exploration | Gaussian, scalar std, initial 1.0 (a resume keeps the checkpoint's) |
| PPO | clip 0.2, entropy 0.01, 5 epochs, 4 minibatches, learning rate 1e-3 adaptive (target KL 0.01), γ 0.97, λ 0.95, value loss 1.0 with clipping, grad norm 1.0 |
| Rollout | 24 steps per env per iteration |
| Envs | 4096 (the notebook default; 98,304 steps per iteration) |
| Hardware | Colab, one GPU per run (T4 in most recorded runs, about 5.5 s per iteration on the steer tasks) |

v19 is run `8tns8hel`: 2500 iterations resumed from v10, 3 h 45 min, ending
at checkpoint 34495. The checkpoint index counts every iteration of its
resume chain (v10, v9, v6, v5 and the earlier runs on the trucks board).

### 4.8 Version history

Sim numbers are 16 boards at 0.3 m/s unless stated. "Audit" is
[`ride_audit.py`](tools/ride_audit.py): 21 rows that each pin one condition
(drag, grip, placement, shoves, gains, deck height).

| Version (run) | What changed | Sim result | Robot |
| --- | --- | --- | --- |
| split balance v3 (`gt60lfo0`) | split stance on a free board | 21 of 21 stance audit rows | held on 2026-11-24 and 2026-11-26 |
| split ride v0 to v4 | push rewards reshaped: `push_stride` replaced paying for air time, speed and torque limits | v0 windmilled a leg at about 31 rad/s; v1 shuffled 5 steps/s; v4 passed the gait check on the old box deck, then reset on `board_drifted` | v4 possibly run on 2026-11-24 (did not roll; placement wrong) |
| steer v1 (`jl7i4id0`) | carve command on stock trucks | did not turn | none |
| steer v2 to v4 | loosened trucks, carve signal, `board_slid` and `board_fore_aft` | turned both ways, deck feet crept off the nose | none |
| steer v5 (`bxke67fj`) | elliptic cone | first to pass all three gait reports with no resets; 14 of 16 audit rows; full stick only | none |
| steer v6 (`hfd3qhwr`) | partial turns (0.1 to 0.6), hold clip 0.1 | 16 of 16 audit rows; 1 board in 48 slides off on left carves | rolled the board on carpet 2026-11-26; ran 2026-11-30 |
| steer v7 (`n5m2zsks`) | deck-foot scuff -20 | no slide, but pulls right and loses hard right carves | none |
| steer v8 | `board_side_creep` -1.0 | failed: 5 resets in 27 gait runs; not exported | none |
| steer v9 (`d63ab512`) | wheel drag to x25 | stood still above x10; not exported | none |
| steer v10 (`74jsd4gb`) | wheel drag x0.5 to x10 | 18 of 21 audit rows; 0.96 of asked speed at x6, 0.58 at x10 | rolled the board 2026-11-26; best of three on 2026-11-30, but fell off within 30 s on long rides |
| steer v11 | v10 plus 2000 iterations | not better (17 of 21); not exported | none |
| steer v13 (`k43t9fqw`) | board answers the hold at 0.3x; yaw alignment std 0.04 | 25 s drift 16.8 cm mean, 41.4 cm worst (v10 29.0, 84.7) | ran 2026-11-30 |
| steer v14 (`rd2np6mb`) | `board_heading_hold` 1.0 on trucks | no drift gain; not exported | none |
| v15 Long, v16 Slope, v17 Grip, v18 Ramp | 40 s episodes; slopes by tilted gravity; unloaded deck-foot charge; slope only | slopes learned, flat endurance lost (section 7) | none |
| two-caster run (`wckra62q`) | front-casters board | stopped when the board changed | none |
| **steer v19** (`8tns8hel`) | single-caster board, carve gain 0.5, board heading hold 1.0, caster angle ±π, swivel drag | 20 s: stick 0 no resets, heading +0.5° (boards -3.5 to +2.5°); +0.5 turns +313°, -0.5 -316° (1 reset); ±0.3 turns +236 / -222°; caster 1 cm off centre either side no resets; 60 s: 2 and 4 resets on two seeds; drag x6: 3 resets; audit 14 of 21 | **2026-12-02: rode and steered both ways on thin carpet tiles and a polished hard floor (12 s and 30 s clips); the right legs did not knock; clean start when the board was placed well. Not measured.** |
| steer v20 (`ama40h8w`) | v19 + 1000 iterations with a wider start (board y -3 to +4 cm, yaw ±0.35 rad, shoves ±0.6 m/s) | audit 18 of 21; but 60 s straight 7 resets (v19 2) and drag x6 5 (v19 3) | **2026-12-02: on square the legs went to bad joint angles and thrashed. Retired after one try; cause not established (the export matches the checkpoint in sim).** |

v19's audit failures are drag x10, x15 and x25 (0.62, 0.38, 0.16 of asked
speed), a 0.5 m/s forward shove, and three start rows (board 2 cm further out,
board 0.15 rad off, kp x0.7) where a board tips in the first 2 s. That is why
v20 was trained. On the robot v20 failed in a way sim did not show, and v19
worked, so v19 ships and the start is handled by careful placement.

Media of v19 in sim: [straight at 0.3 m/s](media/split_caster1_v19_straight_0.3ms.mp4),
[left at stick 0.5](media/split_caster1_v19_left_0.5.mp4),
[right at stick 0.5](media/split_caster1_v19_right_0.5.mp4).

## 5. Mounting

The ride starts from the split stance. Getting there from the floor took
three approaches.

### 5.1 Staged reverse-curriculum RL (2026-12-01 to 2026-12-02)

A teammate's pull request 1 brought a reverse curriculum for the stock board: start
mounted and move the start backward. Its qualified policy needed deck pose
and contact flags as actor inputs, which the robot cannot sense; on the caster
board it mounted 7 of 16. We ported its proprioceptive (contract 3) stages to
the caster board:

| Stage (task id `Mjlab-SkateSplit-Mount*-Caster1-Pupper-v3`) | Start | Result |
| --- | --- | --- |
| Settle | split keyframe 14 mm above the deck | passes after the fix below (`f6zptaxu`: success in about 1.6 s) |
| SettleWide | board 0 to 4 cm further out | about 94 % of episodes succeed |
| SettleWide2 | board 3 to 7 cm further out | about 96 % |
| OneFootMix | half one-foot starts, half 6 cm wide settles | flat at about 47 % (the easy half) |
| OneFoot | only the front left foot on the deck | collapsed: mean episode 12.8 steps |
| Mount | standing on the floor beside the board | not reached |

**Why success never fired.** Success needed a 1.5 s unbroken dwell inside a
window: both left feet loading the deck at least 1 N inside a 2.5 cm inset,
right feet on the floor, yaw within 0.08 rad, board within 3 cm fore-aft and
2.5 cm sideways, joint RMS under 0.3 rad, tilt under 0.15 rad, board and robot
nearly still, angular speeds under 0.3 rad/s. With the learned exploration std
(about 0.2, so about 0.15 rad of fresh joint-target jitter every 20 ms) the
torso's angular speed had a median of 0.76 rad/s. The longest dwell under
sampling was 0.04 s, so 0/16 sampled episodes ever succeeded and PPO never saw
the +50 completion bonus. The same checkpoint run deterministically succeeded in
12/16. The misses were a yaw drift of about -0.15 rad that no reward graded.
The fix was a dense yaw reward (`mount_yaw`, weight 2.0), a training-only
angular-speed bound of 0.8 rad/s, and entropy 0 (later 0.002 with a std floor
of 0.08).

**Why the one-foot stage failed.** Its start had the board 6.9 cm further out
than success allows, and the front left foot alone on the deck stood 2.4 to
2.9 cm outside the support triangle's edge; any weight on it tipped the board
within 0.2 s. The geometric verdict was that a floor mount is possible but
narrow: the front left foot lands 1.4 to 4.4 cm outside the tipping edge and
must carry under about 7 to 19 N. On 2026-12-02 Ethan set the requirement
instead: one fixed, button-triggered motion started with all four feet on the
floor after he drives the dog to the board.

### 5.2 Scripted reference motion through the trick slot

The course's trick pipeline plays a reference motion with a tracking policy
whose observation is 69 numbers (no history): reference joint angles and
velocities (24), reference body orientation relative to the robot (6), IMU
angular velocity (3), joint positions and velocities (24) and the last action
(12). Its action law is the walking policies': target = stand pose + 0.75 ·
action.

Our first motion (9 s, back left foot first) failed open loop 0/32: the loaded
deck foot dragged the free board 9 cm back during the lean. A redesign kept
the board still but fell before reaching it. One measurement from that work
explains most of the difficulty: a deck foot pressing about 0.9 N down and 1 N
sideways drags the free board 5.4 cm and 11° in 0.7 s.

The teammate's scripted mount (from pull request 1) worked. It is 15 s at 50 Hz
(751 frames), and the stance never gets narrower than 19 cm:

| Time (s) | Phase |
| --- | --- |
| 0 to 1.1 | lean back and right, rise, roll the left side up |
| 1.1 to 4.4 | front left foot back, up, out over the deck edge, forward, straight down onto the deck |
| 4.4 to 6.2 | shift 1.6 cm left; front right foot steps 8.6 cm in |
| 6.2 to 9.5 | shift forward 10 cm; back right foot steps in; shift back 1 cm |
| 9.5 to 12.5 | back left foot up and out over the deck edge while the body moves 4.5 cm left; down |
| 12.5 to 13.1 | press both deck feet 4 mm down |
| 13.1 to 15 | hold the split stance |

**Gravity feed-forward.** A position-controlled leg under load sags. The
script's PD targets are the kinematic angles plus the static joint torque
divided by kp: $q^\text{PD} = q^\text{kin} + \tau_\text{static}/5.5$, up to
0.24 rad. Replayed with the kinematic angles alone it fell 0/16 at about
2.5 s; with the feed-forward it mounted. The robot's trick controller adds
nothing to the action, so the feed-forward must be in what the policy commands.
We put it in the reference itself: the motion file's `joint_pos` is
$q^\text{PD}$ (and `joint_vel` its rate), the body arrays stay the designed
pose (which the rewards track), and resets start from the kinematic angles.

Open loop on the caster board, parking spot board centre 23 cm to the dog's
left and 0.35 cm ahead, parallel, nominal robot:

| Caster angle at start | Mounted |
| --- | --- |
| random in ±180° | 24 of 32 (all 8 failures at -35 to -82°) |
| 0 (trailing), +15°, -15° | 16 of 16 each |

With the caster turned to the far side, the front left foot's landing spot (1.4
cm on the dog's side of the centre line) is outside the support triangle and
the board tips in the right-foot steps. Hence the operating rule: roll the
board forward into its spot so the caster trails straight.

**What breaks playback.** One ingredient at a time, everything else nominal,
deterministic playback:

| Ingredient | Mounts | Where it fails |
| --- | --- | --- |
| kp x0.9 / x0.8 / x0.6 | 0/2 each | falls at 9.7 / 6.2 / 2.9 s |
| kp x0.95, x1.05, x1.1; kd x0.8, x1.5 | 2/2 each | |
| deck ±1 cm; +3, -3, -5 mm | 0/2 each | falls or tips at 8 to 12.5 s |
| deck +5 mm, ±1 mm | 2/2 each | (the edge is not monotonic) |
| wheel drag x6 | 0/2 | board tips at 5.9 s |
| wheel drag x2, x3 | 2/2 each | |
| exploration noise std 0.03 / 0.01 | 1/6 / 6/6 | |
| centre of mass ±1 cm | 2/6 | |
| robot mass spread (course range) | 2/6 | |
| encoder bias ±0.01 rad | 5/6 | |
| placement ±1 cm, yaw ±0.05 rad; caster ±0.3 rad | 2/2 each | |
| shoves at a quarter of the course's; reset noise | 6/6 | |
| truck stiffness, swivel drag, frictions, board mass | all mount | |

The driver's set-up errors are not what breaks it. The robot's own state is: gains 10 % low,
a deck 3 mm off, 1 cm of centre of mass, carpet drag x6. The margin in the
back-right step is a few millimetres.

**RL tracking from scratch shoved the board away.** Training the course's
tracking task on the motion (2048 envs) gave policies that tracked the body
but left the board behind: one checkpoint ended with the board 26 cm and 17°
off; after the feed-forward fix and narrowed ranges, run `s2l1g4jy` at
iteration 1400 had no falls and no tips but 0/16 mounted, with the board 13 cm
away. The six tracking rewards read only the robot's body against the
reference, the actor cannot see the board, and the one reward that reads the
board (`mounted`) pays only from 13.1 s. Nothing paid for leaving the board
where it was.

**Playback as a policy.** So we built the open-loop replay as a policy file
(`skate_mount_playback_v1`): weights set by hand so the action is (reference
joint angles − stand pose)/0.75, with the reference carried through the ELU
layers on a +10 bias. Joint targets match the motion file to 1.3e-6 rad, one
frame behind the open-loop replay. It mounts 16/16 at caster 0 and 22/32 with
a random caster (open loop 24/32); mount then ride (v19, drag x1, random caster)
12/16 mounted and all 12 rode.

### 5.3 Final method: playback plus learned corrections

Task `Mjlab-Tracking-SkateMount-Residual-Caster1-Pupper-v3`
([`skate_mount_residual_env_cfg.py`](../src/mjlab/tasks/tracking/config/pupper/skate_mount_residual_env_cfg.py),
[`skate_mount_residual_rl.py`](../src/mjlab/tasks/tracking/config/pupper/skate_mount_residual_rl.py)).

**Exact playback inside a plain MLP.** The actor is the course trick's
69 → 256 → 128 → 128 → 12 ELU network, with its observation normaliser off.
The first 12 inputs are the reference joint angles $\theta$. The first layer's
first 12 units compute $h = 0.25\,\theta + 1$, which is positive for any
$\theta > -4$ rad, so ELU passes it unchanged. Each hidden layer copies those
12 units with an identity block and zero bias. The output layer reads only
them: weights $I/(0.25 \cdot 0.75)$ and bias $(-1/0.25 - q_\text{stand})/0.75$, so
$q_\text{stand} + 0.75\,a = \theta$ for any input. Every other unit keeps its
random weights over the whole observation, but its output weights start at
zero, so corrections grow from zero on live features. The network exports
and loads like any trick.

**Guarding the start.** For the first 40 iterations the actor is frozen and
only the critic learns. After that the actor steps at a fixed learning rate
of 2e-6 and the critic at 1e-3 (two Adam groups). Action std starts at 0.01,
clamped to 0.005 to 0.03; entropy 0, clip 0.1, γ 0.995 (the mount pays at 13
s for what the feet do from 4 s), λ 0.95, grad norm 0.5. A CPU test showed
why: with PPO's adaptive schedule (floor 1e-5), 14 iterations moved the output
layer by 5e-4 per weight and the caster-0 bench fell from 16/16 to 0/16; at
the fixed 2e-6 it stayed 16/16 while still learning (6.6e-5 per weight).

**Rewards** (current code):

| Term | Definition | Weight |
| --- | --- | --- |
| six course tracking terms | root and body position, orientation, velocities against the reference | half the course weights (0.25 to 0.5) |
| `playback_deviation` | $\lVert a - a_\text{playback}\rVert^2$ | -0.5 |
| `deck_feet_on_time` | share of the two left feet that are due on the deck (front from 4.4 s, back from 12.5 s) and load it | 1.0 |
| `board_path` | board planar speed + 0.1 m × \|yaw rate\| (summed, the distance it was pushed and turned) | -10 |
| `mount_settled` | from 12.5 s: share of feet on their surfaces × $\exp(-(\lVert e_p\rVert/0.04)^2 - (e_\psi/0.15)^2 - (e_\text{tilt}/0.2)^2)$ | 5.0 |
| `mounted` | from 13.1 s: the readiness test, with angular speeds under 0.8 rad/s and the board within 3 cm fore-aft | 10 |
| `action_rate_l2`, `joint_limit`, `self_collisions` | course trick terms | -0.1, -10, -10 |

Terminations: the course's (anchor height error 8 cm, anchor orientation
error 0.8, foot height error 8 cm) plus board tilt beyond 0.3 rad; episodes are 14.98 s, ending
just before the reference does.

**Success-gated envelope.** The first residual run (`31n57fr3`) used the
tracking task's full randomisation from the start. The set-up itself broke
playback (mean episode 153 steps at iteration 330), so there were no mounts to
learn from. The fix is `mount_envelope`, a curriculum term holding a level
from 0 to 1 that interpolates every set-up range:

| Range | Level 0 | Level 1 |
| --- | --- | --- |
| board x, y | ±5 mm | ±2 cm |
| board yaw | ±0.02 rad | ±0.1 rad |
| caster angle | ±0.15 rad | ±1 rad |
| deck height | ±1 mm | ±1 cm |
| kp scale | 0.98 to 1.02 | 0.8 to 1.1 |
| kd scale | 0.95 to 1.05 | 0.8 to 1.5 |
| wheel drag | x1 to x1.5 | x1 to x6 |
| shoves | none | a quarter of the course trick's |

An episode counts as mounted if it ran to its end and then passes the
readiness test. After every num_envs/2 finished episodes (those ending within
the first episode length of training are not counted, since training starts
envs at random episode times) the level rises by 0.05 if at least 60 %
mounted and falls by 0.05 under 30 %. Gains, deck height
and drag are redrawn at every reset so a new level applies at once. Not gated,
drawn once per env: centre of mass ±1.5 mm, mass alpha -0.01 to 0.02, encoder
bias ±0.002 rad; joints start within ±0.01 rad of the first frame. At level 0
plain playback mounts 11/16.

The corrected policy is run `wqb5ga2t`, iteration 1499 (2048 envs, 1500
iterations). At 67 minutes the log showed envelope level 0.65, `mounted` 0.67,
`mount_settled` 0.40, mean episode 633 steps and `playback_deviation` -0.007;
the final level was not recorded.

**Acceptance.** Deterministic, nominal robot, no shoves, the board free;
"mounted" is the readiness window held 1.5 s. The caster is random unless
pinned. The baseline is the open-loop reference. The rule set before the run
was: ship only if it keeps 16/16 at caster 0 and beats playback on the rest of
the same table.

| Case | Playback | Corrected v1 |
| --- | --- | --- |
| caster 0 | 16/16 | 16/16 |
| nominal (random caster) | 24/32 | 24/32 |
| board x +1.5 cm / -1.5 cm | 13/16 / 11/16 | 14/16 / 13/16 |
| board y +1.5 cm (away from the dog) / -1.5 cm | 7/16 / 4/16 | 11/16 / 10/16 |
| caster 0, wheel drag x3 | 16/16 | 16/16 |
| caster 0, wheel drag x6 | 0/16 | 16/16 |
| caster 0, kp x0.9 | 0/16 | 16/16 |
| caster 0, kp x0.8 | 0/16 | 0/16 |
| mount then ride (v19), drag x1: mounted / rode | 11 / 11 of 16 | 13 / 13 of 16 |
| mount then ride (v19), drag x6: mounted / rode | 4 / 4 of 16 | 9 / 8 of 16 |

It beats or ties playback on every row. Media: [corrected mount in sim](media/split_caster1_mount_corrected_v1.mp4).

## 6. Sim-to-real and deployment

**Latency.** The robot's bus delays a motor command by 15.4 ms. The sim
delays the actuator by exactly 4 physics steps (16 ms). The course's MJX
pipeline used a per-step coin flip (20 % no lag, 80 % one control step); that
is a discretisation artefact the policy cannot see, so it hedges, and the
deterministic delay replaces it. The IMU channels (angular rate and gravity)
lag 0 or 1 control step with equal probability, resampled every step and per
env, after noise. Encoders and the last action are not lagged. Noise and
latency stay on in play and evaluation.

**Export.** The ride exports to the course's deploy contract v2 JSON: the
observation layout (`obs_spec`), action scale 0.75, kp 5.5, kd 0.25, the
default pose (the split stance), joint limits, the network, the command clip
(vx 0 to 0.3 m/s, wz ±0.6 rad/s) and the `heading_hold` block. The exporter
checks the JSON against the trained actor (v19 parity 1.35e-7). The mount
exports as a trick: the same contract with a 69-wide frame, a `trick` block
(name `skate_mount`, 50 fps, 751 frames) and a `motion` block (per frame the
reference joint angles and velocities and the body orientation), which the
robot steps through while the policy runs. Corrected v1 parity was 3.9e-6,
and both mount JSONs pass the robot's validator (`download_policy.py
--validate-only`).

**Slots.** No robot code changed. The mount replaces the file the circle
controller loads (`three_legged_policy.json`); the ride replaces square's
`test_policy.json`. Circle eases the legs to the stand over 2 s, fades the
policy in over 2 s holding the first frame, starts the motion 4 s after the
press, reaches the split stance about 17 s after the press, and then keeps
tracking the last frame until another button is pressed. Square then eases to
the ride's split pose (up to 0.15 rad per joint) over 2 s and fades the ride in.

**Safety.** The gamepad e-stop (right-stick press) makes the motors limp with
light damping. Options releases it and re-activates the last controller, so
pressing it beside the board after a mount e-stop restarts the mount. The tilt
e-stop fires at 1.5 rad of body tilt; the mount's reference tilts at most 0.32
rad. The reset is triangle: its slot points at the ride's JSON with
`init_kps` 5.5, `init_duration` 5.0 s and a fade-in of 1e6 s, so it eases to
the split pose and holds it without the policy ever coming on. Ethan applied
it on the robot on 2026-12-02 and reported it working. A first run of any new
policy file needed a TA's OK. Two people run the robot: one on the harness,
one on the gamepad.

**What transferred.**

| Date | What ran | Result |
| --- | --- | --- |
| 2026-11-24 | split balance; a ride (policy version not confirmed) on carpet | balance held 17 to 18 s; the board did not roll. Placement was wrong (body over the deck). Does not count. |
| 2026-11-26 | split balance, steer v6, steer v10 on carpet, with a placement guide | balance held; v6 and v10 each rolled the board forward for the whole clip (about 29 s and 28 s), with a sideways drift. Not measured. |
| 2026-11-30 | v6, v10, v13 by gamepad | v10 judged best. Turns far too wide; falls off after long rides as the left feet creep toward the nose and to the left (sim showed the same creep, slower). |
| 2026-12-02 | steer v19 on the single-caster board | rode several metres and steered both ways on thin carpet tiles and a hard floor; right legs did not knock (sim had predicted contact in 4.8 % of steps). Start depends on placement. |
| 2026-12-02 | steer v20 | thrashed on square; retired |
| 2026-12-02 | triangle split hold | works |
| 2026-12-02 | corrected mount pushed to the robot's repo at 19:43 | Ethan reported "our mounting ... it works!" at 20:35. The record does not say how many attempts, on which floor, or whether this was the robot or the sim clip. Not measured. |

## 7. Failures and lessons

| Symptom | Diagnosis | Fix or decision |
| --- | --- | --- |
| First ride run passed its curve check (`29p4j81t`) | Video and gait report: a 3 to 4 Hz front-right leg windmill at about 31 rad/s, motors saturated about 99 % of steps | `push_stride` (pays planted strides, not air time), joint-speed penalty from 5 rad/s, torque saturation, swing height. Lesson: a curve pass is not a gait; always run the gait check and watch the video. |
| Deck could not lean | joint limits read as degrees | `spec.compiler.degree = False`; four runs discarded |
| Board would not turn on stock trucks | lean is set by load × offset / stiffness; the trucks are far too stiff for 3 kg | loosened trucks in sim, then the caster board |
| Deck feet creep toward the nose | a ratchet: when one right foot pushes alone the deck foot on that end drops to 1 to 2 N and scuffs about 5 mm, keeping about 1 mm per stride; part of it was soft-contact slip | elliptic cone; `board_slid` counted from the episode start; `board_creep`. v7's -20 scuff fixed the slide but broke right carves. Creep still limits rides to about 10 s on the robot. |
| Sideways drift over 25 s rides | a 5 s mean over 16 boards hid it; per board the drift reached 85 cm | judge per-board worst case on clip-length rides; v13's board-answers-the-hold term halved it |
| Carpet stalled the ride (2026-11-24) | mostly placement; drag also only reached x3 in training | wheel drag x0.5 to x10, floor grip to 1.6. Training to x25 taught the policy to stand still (v9). On 2026-12-02 v19 rode the demo room's thin carpet. |
| Slopes (v15 to v18, and a caster ramp run) | slope training kept short ramps (6 s at ±3 and ±4°, 0 resets) but cost flat endurance: 60 s flat resets over three seeds v10 3/48, v16 25, v17 6, v18 11. On the caster board v19 itself did about as well as a ramp checkpoint (20 s resets of 16 at +3/+4/-3/-4°: 4/9/1/1 versus 5/5/1/1) | no ramp in the demo; ramp training stopped as marginal; Ethan ordered ramp last |
| Backward riding on the caster board | passively yaw-unstable: rolling backward the rear truck leads and the caster trails off its line (the board alone kept turning at 0.05 to 0.14 rad/s under a 1.5 kg load). A wide heading reward (std 0.5 rad, weight 2) helped, but a quarter of boards still ran away, always left, on envs with weak right-leg gains | exported as back v1 (0.2 m/s cap), then scrapped on 2026-12-02 to focus on the forward ride and the mount |
| Caster board tips at the start | the support triangle has about 1.6 mm of static margin at the front foot; the caster swinging out triggers it | v20 trained wider starts but failed on the robot; v19 ships with careful placement and the board rolled forward so the caster trails |
| Mount success never fired in training | exploration noise, not a bad policy (section 5.1) | judge by deterministic evaluation; dense yaw reward; looser training stillness bound |
| Mount playback breaks under small model errors | millimetre margins in the back-right step | learned corrections from exact playback, success-gated envelope |
| Mount corrections collapsed in a short test | PPO's adaptive learning rate moved the actor enough to break playback | actor frozen 40 iterations, then a fixed 2e-6 |
| Two right legs might knock | in sim the right knee and foot spheres overlap in 4.8 % of steps (min -12 mm) | watched on the robot: they did not knock |

**Evaluation discipline.** Training curves were never the verdict. Every
candidate was judged on a fixed table of deterministic, seeded rollouts of a
downloaded checkpoint (16 boards per row, the same rows for the candidate and
the baseline): the ride audit, timed rides with pinned drag and slope, the
gait report, and for the mount the acceptance table. Runs whose mid-run
checkpoint did not beat the baseline on its own target were stopped and
changed (Long at 66 %, the caster ramp run, two backward relaunches); v11 and
v14 were not exported because they did not beat their parents. A policy shipped only if it beat the
baseline on the same table.

## 8. Limitations and next steps

- Nothing on the robot has been measured: not speed, drift, turn rate, creep
  rate or mount success rate. The robot results above are video and the
  driver's judgement.
- The board's numbers that matter most are still guesses: deck height after
  the spacers, rolling resistance on the demo floor, bushing stiffness,
  caster trail and swivel drag, the rebuilt board's mass.
- The deck feet still creep; keep rides to about 10 s and re-place the dog.
- v19 is placement-sensitive at the start (3 of 16 boards tip with the board 2
  cm further out). Why v20 thrashed on the robot is not known.
- The mount is open loop in its structure: one parking spot, caster trailing,
  hard floor preferred. Gains 20 % low still break it (kp x0.8: 0/16), and
  holding the last frame for more than about 2 s before square was never
  simulated.
- Next: measure the board (deck height, a luggage-scale pull test for rolling
  resistance) and narrow the ranges; shift the mount's body 1 to 1.5 cm toward the support triangle
  before the back-right step; find the v20 failure by replaying its JSON
  against the robot's own controller code.

## 9. Reproduction

All commands run from the repo root. Training needs an NVIDIA GPU; we trained
through the Colab notebook `notebooks/CS123_Pupper_Skate.ipynb`, whose weight
table equals the code's defaults for these tasks. The raw entry point is
`uv run train`.

| What | Where |
| --- | --- |
| Board model | [`skateboard_constants.py`](../src/mjlab/asset_zoo/robots/mini_cruiser/skateboard_constants.py) |
| Ride task and constants | [`pupper_skate_split_env_cfg.py`](../src/mjlab/tasks/pupper_skate/pupper_skate_split_env_cfg.py), [`mdp/`](../src/mjlab/tasks/pupper_skate/mdp/) |
| Task registrations | [`pupper_skate/config/__init__.py`](../src/mjlab/tasks/pupper_skate/config/__init__.py), [`tracking/config/pupper/__init__.py`](../src/mjlab/tasks/tracking/config/pupper/__init__.py) |
| Mount motion | [`tricks/skate_mount.py`](../src/mjlab/tasks/tracking/config/pupper/tricks/skate_mount.py) and `skate_mount.npz` beside it |
| Mount tasks | [`skate_mount_env_cfg.py`](../src/mjlab/tasks/tracking/config/pupper/skate_mount_env_cfg.py), [`skate_mount_residual_env_cfg.py`](../src/mjlab/tasks/tracking/config/pupper/skate_mount_residual_env_cfg.py), [`skate_mount_residual_rl.py`](../src/mjlab/tasks/tracking/config/pupper/skate_mount_residual_rl.py) |
| Ride policy | [`split_caster1_steer_v19_max0.3_policy.json`](policies/split_caster1_steer_v19_max0.3_policy.json), [`split_caster1_steer_v19_model_34495.pt`](policies/split_caster1_steer_v19_model_34495.pt), [audit](policies/split_caster1_steer_v19_audit.txt) |
| Mount policies | [`skate_mount_corrected_v1_policy.json`](policies/skate_mount_corrected_v1_policy.json), [`skate_mount_corrected_v1_model_1499.pt`](policies/skate_mount_corrected_v1_model_1499.pt), [`skate_mount_playback_v1_policy.json`](policies/skate_mount_playback_v1_policy.json), [`skate_mount_playback_v1.pt`](policies/skate_mount_playback_v1.pt) |
| Every policy version and its run | [`policies/README.md`](policies/README.md) |
| Deploy steps for the mount | [`MOUNT_RUNBOOK.md`](MOUNT_RUNBOOK.md) |

```bash
# Train the ride (resume from a W&B run with --agent.resume True --wandb-run-path ...)
uv run train Mjlab-SkateSplit-Steer-Caster1-Pupper-v3 --env.scene.num-envs 4096

# Train the mount corrections from exact playback (2048 envs, 1500 iterations used)
uv run train Mjlab-Tracking-SkateMount-Residual-Caster1-Pupper-v3 --env.scene.num-envs 2048

# Watch the ride in the viewer (CPU is fine for evaluation)
FORCE_CPU=1 uv run play Mjlab-SkateSplit-Steer-Caster1-Pupper-v3 \
  --checkpoint-file skateboard/policies/split_caster1_steer_v19_model_34495.pt --num-envs 1

# Evaluate the ride: the 21-row audit, and a timed ride (20 s, stick +0.5, drag x3)
FORCE_CPU=1 uv run python skateboard/tools/ride_audit.py \
  Mjlab-SkateSplit-Steer-Caster1-Pupper-v3 \
  skateboard/policies/split_caster1_steer_v19_max0.3_policy.json --speed 0.3
FORCE_CPU=1 uv run python skateboard/tools/timed_ride.py \
  skateboard/policies/split_caster1_steer_v19_model_34495.pt \
  --task Mjlab-SkateSplit-Steer-Caster1-Pupper-v3 --speed 0.3 --yaw-rate 0.5 \
  --ride-s 20 --wheel-drag 3

# Export the ride (speed clipped to 0 to 0.3 m/s)
FORCE_CPU=1 uv run export-pupper-policy Mjlab-SkateSplit-Steer-Caster1-Pupper-v3 \
  --checkpoint-file skateboard/policies/split_caster1_steer_v19_model_34495.pt \
  --output v19_policy.json --clip-vx "(0.0, 0.3)"

# Export a mount checkpoint as a trick
FORCE_CPU=1 uv run python -m mjlab.tasks.tracking.config.pupper.export_trick \
  --checkpoint <model_N.pt> \
  --motion-file src/mjlab/tasks/tracking/config/pupper/tricks/skate_mount.npz \
  --name skate_mount --out skate_mount_policy.json

# Regenerate the mount motion files from the path design
uv run python -m mjlab.tasks.tracking.config.pupper.tricks.skate_mount
```

The shipped `skate_mount_corrected_v1_policy.json` was exported with a scratch
script that loads the residual task's own runner; that `export_trick`
reproduces it from the checkpoint has not been checked. The mount acceptance
bench and the probes behind sections 3.3 and 5 are scratch scripts under
`.superpowers/sdd/PLAN_COURSE/eval/`, not part of the package.
