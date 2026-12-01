# Mount reference and residual contract

Deploy contract 3 adds a finite mounting reference to the paired mount-to-rider
controller. The network predicts a residual around that reference. It must be
loaded as the mounting member of `launch_mount.py`; it is not a standalone
full-action rider. `download_policy.py` and the standalone student-policy path
reject contract 3. The existing contract-2/schema-1 mounting path is unchanged.
See [MOUNT_HANDOFF.md](MOUNT_HANDOFF.md) for the operator confirmation, readiness
guard, e-stop and rider transition.

## Version combinations

| Policy | `contract_version` | `mount_skill.schema_version` | Reference |
| --- | --- | --- | --- |
| Legacy full-action mount | `2` | `1` | Existing zero-offset `gait_reference`; no `mount_reference`. |
| Reference plus residual mount | `3` | `2` | `mount_reference.version: 1`; no `gait_reference` block. |
| v6/v13 rider | `2` | Not a mount skill | Existing rider contract; no `mount_reference`. |

The mounting policy still declares `mount_skill.stage: "mount"` and
`entry: "manually_aligned_floor_stand"`. A preliminary settle or one-foot
checkpoint is not a mounting skill, and the version stamp is not evidence of
learned success or hardware qualification. The reference and residual mode does
not add board sensing or autonomous alignment.

## Reference payload

The `mount_reference` JSON block declares all of the following:

| Field | Required value or representation |
| --- | --- |
| `version` | Integer `1`. |
| `clock` | `"policy_inference_ticks_from_activation"`. |
| `sample_period_s` | `0.02`, requiring 50 Hz policy inference. |
| `activation_tick` | Integer `0`. |
| `end_behavior` | `"hold_last"`. |
| `interpolation` | `"none"`. |
| `target_units` | `"radians"`. |
| `target_frame` | `"absolute_joint_position"`. |
| `joint_names` | The canonical 12-joint order below. |
| `joint_targets` | Exactly 751 rows of 12 finite absolute joint angles, within the policy's joint limits. |
| `source_trajectory_sha256` | SHA-256 of the source NPZ file, written as 64 lowercase hexadecimal digits. |
| `target_table_sha256` | SHA-256 of the canonical target-table bytes described below, also 64 lowercase hexadecimal digits. |

The canonical joint order is front right joints 1–3, front left joints 1–3,
back right joints 1–3, then back left joints 1–3:

```text
leg_front_r_1 leg_front_r_2 leg_front_r_3
leg_front_l_1 leg_front_l_2 leg_front_l_3
leg_back_r_1  leg_back_r_2  leg_back_r_3
leg_back_l_1  leg_back_l_2  leg_back_l_3
```

Each JSON target is converted to IEEE-754 float32. The table hash is computed
over all 751 × 12 values in sample-major, joint-minor order, with each float32
encoded as four little-endian bytes. The parser verifies this table hash; editing
the table without recomputing the matching export fails validation. The original
NPZ is not available to the robot parser, so the source hash is checked for its
format only. The source hash records provenance; the parser cannot establish
that the supplied table was actually generated from that source file.

## Phase and startup

The reference has no periodic phase or gait table. Its table-selection rule maps
tick `n` to row `min(n, 750)` without interpolation and supports holding row 750
for later ticks. That rule does not override the deployed handoff guard: the
unchanged 15.0 s deadline faults before inference whenever the handoff has not
already reached riding. At exactly 50 Hz, row 750 would occur at 15.0 s and is
normally unreachable while still mounting. Readiness, operator confirmation
when required, and the 0.5 s blend must finish before the deadline; the controller
does not extend the timeout to hold the final reference row.

The clock advances only after the effective mounting target has been applied to
the controller's command interfaces. A failed or stopped update does not consume
the next reference row.

Tick 0 begins at the first mounting-policy inference after the existing measured
position hold, `init_duration` (2 s by default). The clock string refers to this
policy-inference activation, not the earlier ROS controller activation. The
existing `fade_in_duration` (2 s by default) remains in place: the target fades
from the measured starting angles while reference ticks continue advancing.
There is no implicit pause or replay of tick 0 during the fade, and this change
does not remove or shorten startup fading.

## Observation and action semantics

The actor retains 20 newest-first frames of 48 values. The last 12 values of
each frame are a `mount_reference` component, replacing the legacy
`gait_reference` component. They contain `q_ref - HOME` in radians, where `HOME`
is the mounting policy's default joint pose. Velocity commands stay zero during
mounting under the existing handoff guard.

The network output is a 12-joint residual with action scale `0.75`. Before
startup fading, each desired joint target is composed as:

```text
reference_action = (q_ref - HOME) / 0.75
q_target = clip(HOME + 0.75 * (reference_action + residual), lower, upper)
```

The implementation preserves the separate float32 subtraction, division,
addition and multiplication used by the exported reference. Replacing this with
an algebraically simplified expression can change rounding. After clipping and
the startup fade, the previous-action observation is the **total effective
target**, `(q_effective - HOME) / 0.75`, rather than the residual alone. Here
effective means the target sent to the controller's command interfaces, before
any downstream motor-bus or hardware clamping; it is not measured joint motion.

At rider handoff, all 20 frames' relative joint positions and previous actions
are remapped to the rider's default pose and action scale. All 20 reference
components are then set to zero, so no mounting reference survives in rider
history. The existing physical-target blend, heading reset, operator-confirmation
default and neutral-stick dwell continue to apply. Mount-to-rider retains one
controller; the earlier walking-to-mount ROS switch is not claimed to be gapless.

## Cadence validation before launch

The paired launcher's `--check` is read-only: it makes no ROS calls and changes no
files. It validates the reference contract and the selected configuration's
nominal inference rate. With the repository's current `update_rate: 520` and
`repeat_action: 10`, a contract-3 pair **fails** this check: 52 Hz does not match
the required 50 Hz. It will also refuse a real launch with that mismatch.

```bash
python3 launch_mount.py --mount /path/to/reference_mount.json \
  --rider /path/to/split_steer_v6_max0.3_policy.json --check
```

The launcher never changes the rate or resamples the reference automatically.
An explicitly reviewed `--base-config /path/to/config.yaml` can select a different
configuration. For example, 500 Hz divided by 10 is mathematically compatible
with the table, but it is only a candidate configuration: changing the shared
controller-manager loop also affects the other controllers, including the v6
rider. Actual ROS cadence, shared-loop behavior, rider performance and physical
startup must be validated before use. A matching number in `--check` is not that
validation.

## Nominal scripted baseline evidence

One nominal simulation exercised the untrained zero-residual mounting reference
through a 1 s HOME settle, 2 s measured-position hold and the unchanged 2 s
target fade. It met the physical mounting and readiness criteria at 13.68 s of
policy time and retained the physical goal through the 15 s mounting deadline.
This is a scripted mounting baseline, not evidence of learned improvement.

A separate trial used the same entry and actual learned v6 rider inference.
A simulated operator made one fresh L1 confirmation at 13.68 s, after both
physical placement dwell and preceding-tick estimated readiness. The existing
0.5 s target blend reached RIDING at 14.18 s, before the 15 s deadline; neutral
commands armed at 14.52 s. All physical predicates and four support contacts
remained satisfied through 17.18 s, three seconds after RIDING, with no joint-limit
or torque-saturation events. At transfer, the target was continuous and all 20
rider-history reference blocks were zero. The minimum lateral-offset margin was
only **1.708 mm**, at the final observation. Three seconds of retention does not
establish indefinite neutral stability or robustness. In the final second,
lateral error still increased from 18.310 mm to 23.292 mm, chiefly from robot
translation relative to the board; this neutral rider had not settled.

An otherwise identical run extended neutral observation to ten seconds after
RIDING. It failed only the lateral-offset criterion: the first 25 mm breach was
at 17.56 s (3.38 s after RIDING), the maximum was 33.874 mm at 21.94 s, and the
final error was 32.930 mm at 24.18 s. All four support contacts and other physical
predicates stayed valid, with no joint-limit or torque-saturation events. The
original 15 s mounting audit and three-second retention pass remain valid; this
longer test establishes a sustained neutral-alignment gap.

These were single nominal seed-10 CPU simulations using 50 Hz policy updates
and 4 ms physics, with the actual C++ reference/guard/transfer helpers. Confirmation
used privileged simulated placement information; it was not an autonomous deck
contact detector. No ROS build, actual controller cadence or hardware behavior
was tested, and no qualified mounting weights are included.

## Verification limits

Contract, hashing, phase, residual composition and handoff tests can verify
software behavior. They do not establish that a mounting policy learned the
skill, that the robot found the board, or that startup in simulation matches the
hardware. This integration makes no learned-behavior, hardware-success or
startup-parity claim. No ROS build has been verified in this development
environment. Keep hardware qualification separate from the version and hash
checks.
