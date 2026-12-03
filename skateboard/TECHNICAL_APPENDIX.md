# Technical appendix: Pupper rides a skateboard

CS 123 (Stanford), Team 9.

## 1. Overview

A Pupper v3 quadruped walks up to a modified 23 inch mini cruiser skateboard,
mounts it, and rides and steers it in a *split stance*: the left feet stand on
the deck and the right feet push on the floor. Two learned controllers do the
work, both trained with PPO in MuJoCo Warp through mjlab on a model of the
board as built: a ride and steer policy, and a mount policy that starts as an
exact copy of a scripted reference motion and learns small corrections. Both
run on the robot's stock `neural_controller`, one per gamepad button:

| Button | Controller | Policy |
| --- | --- | --- |
| X | Walk to the board | course walking policy |
| Circle | Mount: a 15 s motion from a stand beside the board into the split stance | `skate_mount_corrected_v1` |
| Square | Ride and steer: push with the right legs, lean to turn | `split_caster1_steer_v19` |
| Triangle | Split hold: ease the legs to the split pose over 5 s and hold | ride JSON, policy never faded in |
| Right-stick press | E-stop: motors limp with light damping | robot stack |

## 2. Hardware

### 2.1 Robot

| Item | Value |
| --- | --- |
| Joints | 12 (3 per leg), position controlled |
| Control rate | 50 Hz (sim: 4 ms physics step, decimation 5) |
| PD gains | $k_p = 5.5$ N·m/rad, $k_d = 0.25$ N·m·s/rad |
| Torque limit | 3 N·m per joint |
| Action law | joint target = default pose + 0.75 · action |
| Command latency | 15.4 ms bus delay, modelled as 16 ms |
| Sensors used | IMU (angular rate, gravity direction), joint encoders |
| Mass (model) | 3.17 kg |

There is no sensor on the board.

### 2.2 Board

The base board is a 23 inch mini cruiser. Measured on our board: deck length
584 mm, deck top 103 mm above the floor on the stock trucks, 58 mm wheels,
track 104 mm, wheelbase 365 mm, mass 1.523 kg. The deck outline is traced from
a top-down photo; its widest point is 157.1 mm.

Stock trucks turn when the deck leans, and a 3 kg rider leans the deck very
little (section 3.2): with loosened trucks the simulated board turned at only
0.01 to 0.06 rad/s. We therefore replaced the
front truck with a single swivel caster (2 in wheel, 63.5 mm tall, 0.177 kg)
on a printed adapter through the four front-truck holes, on the centre line.
Two casters side by side do not fit the deck's front mounting pattern. The
stock rear truck stays and is kept loose. The deck's hand-grab slot is taped
over, since the simulated deck (a convex hull) fills it.

## 3. Simulation model

### 3.1 Bodies and joints

The board is a free-floating, unactuated entity, structured like the HUSKY
skateboard (Han et al., arXiv:2602.03205); no HUSKY code is used. Code:
[`skateboard_constants.py`](../src/mjlab/asset_zoo/robots/mini_cruiser/skateboard_constants.py),
preset `CASTER_SINGLE_PARAMS`.

| Part | Model |
| --- | --- |
| Board root | free joint at axle height, midway between the axles |
| Deck | traced outline, convex hull of 64 vertices (within 2 mm of the trace), collision thickness 30 mm so soft-contact feet cannot tunnel, top face at 0.103 m |
| Deck roll | hinge about x, limit ±0.2 rad, stiffness 15 N·m/rad, damping 0.25 |
| Rear truck | hinge about z, coupled by a joint equality: truck yaw = 0.577 × deck roll (tan 30°); yaw limit 0.577 × 0.2 + 0.05 rad |
| Rear wheels | spheres of radius 29 mm, friction (0.9, 0.005, 1e-4) |
| Front caster | swivel hinge about z, 0.1695 m ahead of the deck centre on the centre line, hung from the deck so it rolls with it; trail 24 mm; wheel sphere radius 25.4 mm, friction (1.0, 0.005, 1e-4); swivel damping 5e-4 N·m·s/rad, friction loss 5e-4 N·m |
| Adapter block | 27.5 mm riser (deck level at 0.103 m), 0.05 kg, no contacts |
| Wheel drag | each spin joint: damping 2e-4, friction loss 2e-3 N·m |
| Mass | 1.300 kg (stock board, less one truck and its wheels, plus caster and block) |

All tasks use the course's solver settings (explicit Euler, 4 ms step, 2
solver iterations, Euler damping disabled), under which high roll stiffness
is unstable; this bounds the trained stiffness range.

### 3.2 Lean-to-steer

On a two-truck board a deck lean $\phi$ yaws the front truck by $-g\phi$ and
the rear by $+g\phi$, $g = 0.577$, and the board carves toward the low side.
The lean is set by the load on the deck feet and their offset from the centre
line, and the yaw rate follows the kinematics:

$$\phi \approx \frac{F y}{k}, \qquad \dot\psi \approx \frac{2 v \tan(g\phi)}{L},$$

with $F \approx 16$ N on the deck feet, $y$ their offset, $k$ the roll
stiffness and $L = 0.365$ m; in simulation both held to within 10 %. At
0.3 m/s with the feet 4 cm off centre the yaw rate was 0.07 to 0.09 rad/s at
$k = 12$ and 0.03 rad/s at $k = 30$ N·m/rad. Stock bushings are built for a
rider about 20 times heavier.

On the single-caster board only the rear truck steers with the lean, and the
caster follows the direction of travel. In simulation, tightening the rear
truck from 6.75 to 30 N·m/rad cut the lean by about two thirds, yet the board
still turned about 60° at a stick of -0.5.

### 3.3 Support triangle

The board stands on a triangle: the caster contact and the two rear wheels
104 mm apart. The front vertex moves up to the trail (24 mm) to either side as
the caster swivels. With 15 N on the deck at the front left foot and the
swivel trailing, the static margin is 1.6 mm at 1 cm off the centre line.
The board tipped at 1 cm off centre for every rear-truck stiffness up to 60
N·m/rad; freezing the swivel helped more. Tipping comes from the caster
swinging out from under the load, so we keep the truck loose and roll the
board forward into place so the caster trails straight.

### 3.4 Contacts and floor

| Choice | Value | Reason |
| --- | --- | --- |
| Friction cone | elliptic, impratio 10 | With the pyramidal cone a loaded foot slipped slowly under a steady side load. Over 30 s on 16 boards: pyramidal 12 `board_slid` resets and +0.29 cm/s creep; elliptic 4 resets and -0.13 cm/s. |
| Contact budget | nconmax 80, njmax 800 per env | two bodies in contact with each other and the floor |
| Floor type | one scale on wheel damping and friction loss together | At x1, rolling resistance is 0.22 N for the board; x3, x6 and x10 give 0.65, 1.3 and 2.2 N. |
| Leg-leg contact | enabled (knee and foot spheres) | the two right legs work close together |

## 4. Riding and steering policy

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
| Command $(v_x, v_y, w_z)$ | 3 | $v_y = 0$; $w_z$ is the carve signal or the heading-hold correction |
| Desired world z | 3 | constant (0, 0, 1), kept for the deploy layout |
| Joint positions minus default | 12 | noise ±0.05 rad |
| Last action | 12 | noise ±0.01 |
| Gait reference | 12 | zeros |

The default pose is the split stance (`SKATE_SPLIT_KEYFRAME`). The critic
also receives privileged state: base velocities, joint state, foot heights,
air times, contacts and forces, the board's pose and velocity in the robot
frame, the deck roll and per-surface contact flags.

### 4.2 Action

Twelve joint targets, $q^\* = q_\text{default} + 0.75\,a$, tracked by
$\tau = k_p(q^\* - q) - k_d\dot q$ with $k_p = 5.5$, $k_d = 0.25$,
$|\tau| \le 3$ N·m, after a 16 ms delay. Network: MLP 960 → 256 → 128 → 128 →
128 → 12, ELU.

### 4.3 Commands, heading hold and carve signal

The speed command $v_x$ is drawn from 0 to 0.5 m/s in training (10 % of envs
stand) and clipped to 0 to 0.3 m/s at export. Commands are resampled every 3
to 8 s. The yaw channel carries two signals that the policy must tell apart.

- **Heading hold.** While $|w_z^\text{raw}| < 0.1$ rad/s and the speed command
  exceeds 0.05 m/s, the hold captures a target heading when it engages and
  emits $w_z = \mathrm{clip}(1.0 \cdot \mathrm{wrap}(\psi_\text{target} -
  \psi_\text{robot}),\ \pm 0.1)$. In simulation the target is the board's
  heading (`BoardHeadingHoldCommand`); on the robot it is the IMU yaw,
  captured with the robot placed parallel to the board. The exported JSON
  carries the robot controller's gains (`kp 1.0, clip 0.1, yaw_threshold 0.1,
  walk_threshold 0.05`). When a carve ends, the hold recaptures the new
  heading.
- **Carve.** `SteerVelocityCommand` draws a carve magnitude uniformly in 0.1
  to 0.6 rad/s with either sign, then sets yaw to 0 for 40 % of envs and for
  any env whose speed command is under 0.1 m/s (a board that is not rolling
  cannot carve). A carve asks the board for a yaw rate of $0.5\,w_z$.

The hold's clip equals its engage threshold and the smallest carve, so
$|w_z| \le 0.1$ is always a correction (the robot rotates back onto the
board's line, the board answering at 0.3 times it) and $|w_z| > 0.1$ is
always a carve.

The policy rides forward only. Rolling backward, the rear truck leads and the
caster trails off its line, so the board is passively yaw-unstable: alone
under a 1.5 kg load it kept turning at 0.05 to 0.14 rad/s.

### 4.4 Reward

Negative weights charge a non-negative cost. $v_b$ is the board's speed along
its own axis, $\omega_b$ its yaw rate.

| Term | Definition | Weight |
| --- | --- | --- |
| `track_board_velocity` | $\exp(-(v_x^\text{cmd} - v_b)^2 / 0.15^2)$ | 3.0 |
| `track_board_yaw_rate` | in a carve $\exp(-(0.5 w_z - \omega_b)^2/0.05^2)$; rolling straight, target $0.3 w_z$ | 2.0 |
| `board_turn_progress` | in a carve, $\mathrm{clamp}(\omega_b / (0.5 w_z), 0, 1)$ | 1.0 |
| `board_heading_hold` | $\exp(-(\mathrm{wrap}(\psi_b - \psi_\text{target})/0.03)^2)$ while the hold is on and rolling | 1.0 |
| `track_yaw_rate` | robot yaw rate, $\exp(-e^2/0.05)$; target the correction or, in a carve, the board's rate | 1.0 |
| `board_yaw_rate` | $\omega_b^2$ outside carves | -0.5 |
| `board_alignment` | $\exp(-\lVert\Delta p\rVert^2/0.06^2 - \Delta\psi^2/0.04^2)$, board against the stance offset (-0.01, 0.146) m in the robot's heading frame | 2.0 |
| `board_fore_aft` | $\exp(-(s/0.03)^2)$, $s$ the slide along the deck since episode start | 1.0 |
| `board_creep` | slide rate along the deck through two exponential averages ($\tau$ = 1 s each), $\min(\lvert\bar{\dot s}\rvert, 0.02)/0.02$ | -1.0 |
| `push_stride` | per right-foot touchdown after a 0.2 to 0.5 s swing: $\min(t_\text{stance}/t^\*, 1)$, $t^\*$ the time of a 10 cm stroke at the command, clamped to 0.25 to 0.5 s | 0.5 |
| `short_stride` | stances shorter than $t^\*$ | -0.3 |
| `push_foot_idle` | a right foot in the air longer than 0.5 s | -0.5 |
| `swing_height` | swing foot underside above 3 cm | -5.0 |
| `push_leg_pose` | $\exp(-\overline{\Delta q^2}/0.6^2)$, right legs against the stance | 0.3 |
| `stance_pose` | the same with std 0.3, left legs | 1.0 |
| `feet_on_deck` / `feet_on_ground` | left feet on the deck / right feet on the floor | 1.0 / 0.1 |
| `deck_feet_on_ground` / `ground_feet_on_deck` / `knees_on_deck` | wrong contacts | -2.0 / -2.0 / -1.0 |
| `tilt` | $\exp(-\lVert g_{xy} - g^\*_{xy}\rVert^2/0.2^2)$ against the stance's 0.083 rad roll | 1.0 |
| `base_height` | $\exp(-(h - 0.154)^2/0.03^2)$ | 1.0 |
| `deck_flat` | deck roll² | -5.0 |
| `feet_slide` / `deck_feet_slide` | floor-foot slip / deck-foot slip relative to the deck, in contact | -2.0 / -2.0 |
| `joint_vel_l2`, `joint_speed_limit` | joint speed²; speed above 5 rad/s, squared | -0.001, -0.3 |
| `torque_saturation` | per joint, 0 below 0.8 of 3 N·m, rising to 1 at the limit | -1.5 |
| `action_rate_l2`, `action_acc`, `joint_acc` | smoothness | -0.05, -0.02, -1e-6 |
| `joint_torques_l2` | torque² | -2e-4 |
| `termination` | any non-timeout end | -100 |

`push_stride` pays planted strides rather than air time: rewarding air time
produced a fast leg windmill that saturated the motors.

### 4.5 Terminations

Timeout (20 s episodes); body tilt beyond 0.6 rad; a left foot off the deck
for more than 0.5 s; base below 0.08 m; board tilt beyond 0.3 rad;
`board_drifted` (sideways offset from the stance above 6 cm); `board_slid`
(8 cm along the deck from the episode start, or 12 cm from the keyframe); NaN.

### 4.6 Domain randomisation

| Parameter | Range | When | Purpose |
| --- | --- | --- | --- |
| Wheel drag (damping and friction loss) | x0.5 to x10, log-uniform | startup | carpet to hard floor |
| Caster swivel drag | x0.3 to x10, log-uniform | startup | swivel bearing |
| Caster start angle | ±π | reset | a hand-placed caster sits at any angle |
| Rear truck roll stiffness | x0.3 to x0.6 of 15 (4.5 to 9 N·m/rad) | startup | loose truck |
| Deck height | -3.5 to +1.5 cm (6.8 to 11.8 cm) | startup | adapter and spacers |
| Deck-foot friction | 0.5 to 1.4 | startup | grip tape |
| Floor-foot friction | 0.5 to 1.6 | startup | carpets differ |
| Deck body friction (torso, knees, shins) | 0.3 to 1.2 | startup | incidental contacts |
| Wheel friction | 0.6 to 1.1, shared | startup | floor surface |
| Board mass and inertia | x0.7 to x1.3 | startup | rebuilt board |
| Board placement | x ±3 cm, y ±2 cm, yaw ±0.15 rad | reset | hand placement |
| Robot placement | x, y ±1 cm, z 0 to 1 cm, yaw ±0.05 rad | reset | hand placement |
| PD gains | kp x0.6 to x1.1, kd x0.8 to x1.5, per joint | startup | motor spread, battery |
| Robot mass and inertia | x0.9 to x1.3 | startup | course default |
| Base centre of mass | x ±2 cm, y and z ±0.5 cm | startup | course default |
| Encoder bias | ±0.015 rad | startup | calibration |
| Shoves | ±0.35 m/s in x and y every 2 to 4 s | training | disturbances |
| Observation noise, IMU and command latency | sections 4.1 and 6 | always | sim-to-real |

Training with wheel drag up to x25 taught the policy to stand still on
high-drag boards, so the range stops at x10.

### 4.7 Training setup

| Setting | Value |
| --- | --- |
| Actor, critic | MLP 256-128-128-128, ELU, observation normalisation |
| Exploration | Gaussian, scalar std, initial 1.0 |
| PPO | clip 0.2, entropy 0.01, 5 epochs, 4 minibatches, learning rate 1e-3 adaptive (target KL 0.01), $\gamma$ 0.97, $\lambda$ 0.95, value loss coefficient 1.0 with clipping, grad norm 1.0 |
| Rollout | 24 steps per env per iteration, 4096 envs (98,304 steps per iteration) |
| Compute | one Colab GPU per run, about 5.5 s per iteration |

There is no curriculum on the ride task. Each stage resumes from the previous
one. The final policy (steer v19) is 2500 iterations on the single-caster
board, resumed from the stock-truck steer policy; its checkpoint index (34495)
counts every iteration of that resume chain.

### 4.8 Development stages

| Stage | Board | What changed | Sim result |
| --- | --- | --- | --- |
| Split-stance ride (v7) | stock trucks | push rewards (`push_stride`, joint-speed and torque limits), straight only | steady straight ride at 0.3 m/s |
| Split-stance steer (v10) | stock trucks, loosened in sim | carve command, elliptic cone, wheel drag x0.5 to x10 | 18 of 21 audit rows; loosened trucks turn 0.01 to 0.06 rad/s |
| **Split-stance steer (v19, final)** | single front caster | carve gain 0.5, `board_heading_hold`, caster angle ±π, swivel drag | section 7.1 |

## 5. Mounting

The mount brings the robot from a stand beside the board into the split
stance as one fixed, button-triggered motion.

### 5.1 Reference motion

The course's trick pipeline plays a reference motion with a tracking policy
whose observation has 69 entries and no history: reference joint angles and
velocities (24), reference body orientation relative to the robot (6), IMU
angular velocity (3), joint positions and velocities (24) and the last action
(12). Its action law is target = stand pose + 0.75 · action.

The reference is a scripted 15 s motion at 50 Hz (751 frames); the stance
never narrows below 19 cm.

| Time (s) | Phase |
| --- | --- |
| 0 to 1.1 | lean back and right, rise, roll the left side up |
| 1.1 to 4.4 | front left foot back, up, out over the deck edge, forward, down onto the deck |
| 4.4 to 6.2 | shift 1.6 cm left; front right foot steps 8.6 cm in |
| 6.2 to 9.5 | shift forward 10 cm; back right foot steps in; shift back 1 cm |
| 9.5 to 12.5 | back left foot up and over the deck edge while the body moves 4.5 cm left; down |
| 12.5 to 13.1 | press both deck feet 4 mm down |
| 13.1 to 15 | hold the split stance |

The board is free: a deck foot pressing about 0.9 N down and 1 N sideways
drags it 5.4 cm and 11° in 0.7 s.

**Gravity feed-forward.** A position-controlled leg under load sags. The PD
targets are the kinematic angles plus the static joint torque divided by
$k_p$:

$$q^\text{PD} = q^\text{kin} + \tau_\text{static} / 5.5,$$

up to 0.24 rad. With the kinematic angles alone, playback mounted 0 of 16,
falling at about 2.5 s; with the feed-forward it mounted. The robot's trick
controller adds nothing to the action, so the feed-forward is folded into the
reference: the motion file's `joint_pos` is $q^\text{PD}$ and `joint_vel` its
rate, the body arrays keep the designed pose, and resets start from the
kinematic angles.

**Sensitivity of open-loop playback.** With the board centre 23 cm to the
robot's left and 0.35 cm ahead, parallel, playback mounted 16 of 16 with the
caster at 0 or ±15° and 24 of 32 with a random caster angle (failures at -35°
to -82°, where the front left foot lands outside the support triangle).
Varying one ingredient at a time
(deterministic, two trials each):

| Ingredient | Mounts |
| --- | --- |
| kp x0.95, x1.05, x1.1; kd x0.8, x1.5 | 2/2 each |
| kp x0.9, x0.8, x0.6 | 0/2 each |
| deck height ±1 mm, +5 mm | 2/2 each |
| deck height +3, -3, -5 mm, ±1 cm | 0/2 each |
| wheel drag x2, x3 | 2/2 each |
| wheel drag x6 | 0/2 |
| placement ±1 cm, yaw ±0.05 rad; caster ±0.3 rad | 2/2 each |

Placement errors of a driver's size are tolerated; small errors in the robot
and board (gains 10 % low, a deck 3 mm off, drag x6) are not.

### 5.2 Playback plus learned corrections

Task `Mjlab-Tracking-SkateMount-Residual-Caster1-Pupper-v3`
([`skate_mount_residual_env_cfg.py`](../src/mjlab/tasks/tracking/config/pupper/skate_mount_residual_env_cfg.py),
[`skate_mount_residual_rl.py`](../src/mjlab/tasks/tracking/config/pupper/skate_mount_residual_rl.py)).

Training the course's tracking task on this motion from a random
initialisation produced policies that tracked the body but displaced the
board: after 1400 iterations the policy had no falls or tips but mounted 0 of
16, with the board 13 cm away: the tracking rewards read only the robot's body and the
actor cannot see the board. We therefore initialise the actor at the
reference and learn corrections.

**Exact playback inside a plain MLP.** The actor is the course trick's
69 → 256 → 128 → 128 → 12 ELU network with the observation normaliser off.
The first layer's first 12 units compute $h = 0.25\,\theta + 1$ from the
reference joint angles $\theta$ (the first 12 inputs); this is positive for
$\theta > -4$ rad, so ELU passes it unchanged, and each hidden layer copies
those units with an identity block. The output layer reads only
them, with weights $I/(0.25 \cdot 0.75)$ and bias
$(-1/0.25 - q_\text{stand})/0.75$, so that $q_\text{stand} + 0.75\,a = \theta$
for any input. Every other unit keeps random weights over the whole
observation, but its output weights start at zero, so corrections grow from
zero on live features.

**Optimisation.** For the first 40 iterations the actor is frozen and only
the critic learns. After that the actor uses a fixed learning rate of 2e-6
and the critic 1e-3. Action std starts at 0.01, clamped to 0.005 to 0.03;
entropy 0, clip 0.1, $\gamma$ 0.995 (the mount pays at 13 s for foot
placements from 4 s), $\lambda$ 0.95, grad norm 0.5. In a short test, PPO's adaptive learning rate (floor 1e-5) moved the output layer by
5e-4 per weight in 14 iterations and the trailing-caster mount rate fell from
16/16 to 0/16; at the fixed 2e-6 it stayed at 16/16 while the weights still
moved (6.6e-5 per weight).

**Rewards.**

| Term | Definition | Weight |
| --- | --- | --- |
| six course tracking terms | root and body position, orientation and velocities against the reference | half the course weights (0.25 to 0.5) |
| `playback_deviation` | $\lVert a - a_\text{playback}\rVert^2$ | -0.5 |
| `deck_feet_on_time` | share of the two left feet that are due on the deck (front from 4.4 s, back from 12.5 s) and load it | 1.0 |
| `board_path` | board planar speed + 0.1 m × \|yaw rate\| | -10 |
| `mount_settled` | from 12.5 s: share of feet on their surfaces × $\exp(-(\lVert e_p\rVert/0.04)^2 - (e_\psi/0.15)^2 - (e_\text{tilt}/0.2)^2)$ | 5.0 |
| `mounted` | from 13.1 s: the readiness test, with angular speeds under 0.8 rad/s and the board within 3 cm fore-aft | 10 |
| `action_rate_l2`, `joint_limit`, `self_collisions` | course trick terms | -0.1, -10, -10 |

Terminations are the course's (anchor height error 8 cm, anchor orientation
error 0.8, foot height error 8 cm) plus board tilt beyond 0.3 rad. Episodes
last 14.98 s, ending just before the reference does.

**Success-gated randomisation envelope.** With full randomisation from the
start, set-up variation broke playback and there were no mounts to learn
from. A curriculum term, `mount_envelope`,
holds a level from 0 to 1 that interpolates every set-up range:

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

An episode counts as mounted if it runs to its end and then passes the
readiness test. After every num_envs/2 finished episodes the level rises by
0.05 if at least 60 % mounted and falls by 0.05 if under 30 % mounted.
Episodes ending within the first episode length are not counted, since
envs start at random episode times. Gated ranges are redrawn at every reset.
Drawn once per env and not gated: centre of mass ±1.5 mm, mass alpha -0.01 to
0.02, encoder bias ±0.002 rad; joints start within ±0.01 rad of the first
frame. At level 0, plain playback mounts 11 of 16.

The released policy (`skate_mount_corrected_v1`) is the checkpoint after
1500 iterations with 2048 envs.

## 6. Deployment

**Latency.** The robot's bus delays a motor command by 15.4 ms; the
simulation delays the actuator by exactly 4 physics steps (16 ms), replacing
the course pipeline's per-step random lag. The IMU channels lag 0 or 1
control step with equal probability, resampled per step and per env.
Encoders and the last action are not lagged.

**Export.** The ride exports to the course's deploy contract v2 JSON: the
observation layout (`obs_spec`), action scale 0.75, $k_p$ 5.5, $k_d$ 0.25, the
default pose (the split stance), joint limits, the network, the command clip
($v_x$ 0 to 0.3 m/s, $w_z$ ±0.6 rad/s) and the `heading_hold` block. The
exporter checks the JSON against the trained actor (parity 1.35e-7 for v19).
The mount exports as a trick: the same contract with a 69-wide frame, a
`trick` block (name `skate_mount`, 50 fps, 751 frames) and a `motion` block
(per-frame reference joint angles, velocities and body orientation). Parity for the corrected mount is 3.9e-6; both mount JSONs pass
the robot's validator (`download_policy.py --validate-only`).

**Controller slots.** The mount replaces the file that
the circle controller loads (`three_legged_policy.json`); the ride replaces
square's `test_policy.json`. Circle eases the legs to the stand over 2 s,
fades the policy in over 2 s holding the first frame, starts the motion 4 s
after the press, reaches the split stance about 17 s after the press, and
then tracks the last frame. Square eases in joint space to the ride's split
pose over 2 s (up to 0.15 rad per joint from the mount's end pose), then fades
the ride in over 2 s.

**Safety.** The gamepad e-stop makes the motors limp with light damping. The
tilt e-stop fires at 1.5 rad of body tilt; the mount's reference tilts at
most 0.32 rad. The reset after an e-stop is triangle: its slot points at the
ride's JSON with `init_kps` 5.5, `init_duration` 5.0 s and a fade-in of 1e6 s,
so it eases to the split pose and holds it.

## 7. Results

**Evaluation protocol.** Candidates are evaluated with the deterministic
policy on a fixed table of seeded rollouts (16 or 32 per row, the same rows
as the baseline), with noise and latency on. The ride audit ([`ride_audit.py`](tools/ride_audit.py)) has 21 rows that each
pin one condition (wheel drag, grip, placement, shoves, gains, deck height).
A mount counts when the readiness window holds for 1.5 s (board free,
nominal robot, no shoves, caster random unless pinned). The acceptance criterion, fixed before training, was to keep 16/16
with the caster trailing and to beat playback on the rest of the table.

### 7.1 Riding and steering (simulation)

Steer v19, 16 boards, 20 s at 0.3 m/s, wheel drag x3 unless stated:

| Condition | Result |
| --- | --- |
| stick 0 | no resets; heading +0.5° (boards -3.5° to +2.5°) |
| stick +0.5 / -0.5 | turns +313° (no resets) / -316° (1 reset) |
| stick +0.3 / -0.3 | turns +236° / -222° |
| caster 1 cm off centre, either side | no resets |
| 0.15 m/s; wheel drag x1 | no resets |
| wheel drag x6 | 3 resets |
| 60 s ride, two seeds | 2 and 4 resets |
| ride audit (JSON) | 14 of 21 rows |

The audit rows outside the envelope are wheel drag x10, x15 and x25 (0.62,
0.38 and 0.16 of the asked speed), a 0.5 m/s forward shove, and three start
rows (board 2 cm further out, board yawed 0.15 rad, kp x0.7) in which a board
tips in the first 2 s.
Media: [straight at 0.3 m/s](media/split_caster1_v19_straight_0.3ms.mp4),
[left at stick 0.5](media/split_caster1_v19_left_0.5.mp4),
[right at stick 0.5](media/split_caster1_v19_right_0.5.mp4).

### 7.2 Mounting (simulation)

Deterministic evaluation, reference playback against playback plus learned
corrections:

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

The corrected policy matches or beats playback on every row. Media:
[corrected mount in simulation](media/split_caster1_mount_corrected_v1.mp4).

| Mount stage | What changed | Sim result |
| --- | --- | --- |
| Reference playback | scripted motion with gravity feed-forward, played open loop | column "Playback" above |
| **Playback + learned corrections (final)** | actor initialised at the reference, deviation penalty, board and placement rewards, success-gated envelope | column "Corrected v1" above |

### 7.3 Hardware

Steer v19 rode and steered the real board in both directions under gamepad
control, on thin carpet tiles and on a polished hard floor. The two right
legs, whose collision spheres overlap in 4.8 % of simulated steps, stayed
clear of each other on the robot.

## 8. Reproduction

Commands run from the repo root. Training needs an NVIDIA GPU; evaluation and
export run on CPU.

```bash
# Install (or: pip install -r requirements.txt && pip install --no-deps -e .)
uv sync

# Train the ride and steer policy
uv run train Mjlab-SkateSplit-Steer-Caster1-Pupper-v3 --env.scene.num-envs 4096

# Train the mount corrections from exact playback
uv run train Mjlab-Tracking-SkateMount-Residual-Caster1-Pupper-v3 \
  --env.scene.num-envs 2048 --agent.max-iterations 1500

# Evaluate the ride: the 21-row audit and a timed ride (20 s, stick +0.5, drag x3)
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

# Export the corrected mount as a trick
FORCE_CPU=1 uv run python skateboard/tools/export_mount_corrected.py \
  skateboard/policies/skate_mount_corrected_v1_model_1499.pt \
  skate_mount_corrected_v1_policy.json
```

| What | Where |
| --- | --- |
| Board model | [`skateboard_constants.py`](../src/mjlab/asset_zoo/robots/mini_cruiser/skateboard_constants.py) |
| Ride task | [`pupper_skate_split_env_cfg.py`](../src/mjlab/tasks/pupper_skate/pupper_skate_split_env_cfg.py), [`mdp/`](../src/mjlab/tasks/pupper_skate/mdp/) |
| Mount motion | [`tricks/skate_mount.py`](../src/mjlab/tasks/tracking/config/pupper/tricks/skate_mount.py) and `skate_mount.npz` |
| Mount tasks | [`skate_mount_env_cfg.py`](../src/mjlab/tasks/tracking/config/pupper/skate_mount_env_cfg.py), [`skate_mount_residual_env_cfg.py`](../src/mjlab/tasks/tracking/config/pupper/skate_mount_residual_env_cfg.py), [`skate_mount_residual_rl.py`](../src/mjlab/tasks/tracking/config/pupper/skate_mount_residual_rl.py) |
| Policies | [`policies/README.md`](policies/README.md) |
| Robot procedure for the mount | [`MOUNT_RUNBOOK.md`](MOUNT_RUNBOOK.md) |
