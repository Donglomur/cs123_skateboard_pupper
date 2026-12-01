# Install the mounting controller integration

The simulator and training tools live in this repository. The real-time ROS
controller lives in [pupper_gait_deploy](https://github.com/cs123-stanford/pupper_gait_deploy).
`pupper_mount.patch` supplies the companion changes, including the launch helper.
It is based on companion commit `70df56dd47e98195b7d51fe7ff7194a2581b0e0d`.

**No qualified learned mounting weights ship with this integration.** The current
[board-aware contract-4 policy](../BOARD_MOUNT.md) receives simulated board pose
and foot support, with four 67-value frames and direct joint targets. The
untrained fixed-board stance baseline passed 64/64 near-goal starts and 1/1 nominal
start; it is not a floor mount. Job **54273572** is submitted to learn the one-foot
transition. No learned full-floor mounting or board-aware rider handoff is
qualified. The companion
accepts only `floor_free` exports for pairing, and its **ROS launcher refuses
contract-4 activation** because the board estimator/subscriber is absent.
Read-only validation does not bypass that restriction. See
[MOUNT_BOARD_AWARE.md](MOUNT_BOARD_AWARE.md) for the separate simulation controller,
independent rider history and required ten-second v6 and v13 retention tests.

The prior contract-3 reference/residual path can run an **untrained scripted mounting
baseline**. In one nominal simulation, that baseline passed mounting and the
actual C++ transition to the **learned v6 rider**: physical completion and fresh
simulated L1 at 13.68 s, RIDING at 14.18 s, neutral commands armed at 14.52 s, and
stable support through 17.18 s, three seconds after RIDING. The original 15 s
physical/guard audit and registered three-second retention check passed.

A separate 10 s neutral-retention follow-up **failed lateral alignment**:
error first exceeded the 25 mm limit at 17.56 s (3.38 s after RIDING), peaked at
33.874 mm at 21.94 s, and ended at 32.930 mm at 24.18 s. The first 859 trace
rows through 17.18 s matched exactly, preserving the earlier short-window pass.
All four foot supports and every other physical predicate remained satisfied;
there were no hard terminations, joint-limit crossings or torque saturation.

This used a 1 s HOME settle, 2 s measured-position hold and 2 s fade; times start
at first inference. It is not learned mounting improvement, sustained neutral
alignment, ROS/hardware validation or randomized robustness. A separate
canonical-stance v6 control passed ten neutral seconds with a minimum lateral
margin of 7.512 mm and no limits or saturation. That control starts from a settled
split stance, not a floor mount, and does not overturn the failed post-mount
retention test. An offline coupled body/joint endpoint candidate has not been
physically simulated and does not replace published reference v1.

The scripted teacher still fails all four randomized development starts. The
completed reference-residual v5 pilot used an L40S for 12 min 03 s, with 32
critic-only updates followed by 160 PPO updates. Across 64 development starts,
retained stance/dwell increased from 0 to 16 and hard fall/body-contact failures
fell from 59 to 3; both left feet finished on deck in 57 trials, up from 4.
However, 51 trials crossed hard joint limits, and both nominal and HOME-held
learned audits failed. The historical retained count omits the individual safety
intersection: **16 retained trials is not 16 strict physical passes**. No weights
are qualified, and an unchanged repeat is not selected.

The training-constraint repair adds measured-joint-limit failure at `1e-4` rad
outside physical bounds, before success evaluation, using the existing -10
failure cost during training. Physical criteria remain unchanged; new audit fields
report strict per-trial acceptance explicitly. The reference-residual recipe has
not had a follow-up GPU pilot, and its published reference v1 is unchanged.
The corrected partial-reset auditor preserves surviving worlds' actuator-delay
state, so old multiworld trajectories are not exactly comparable to new audits.
Historical single-world results are unaffected. See
[MOUNT.md](../MOUNT.md) and the companion
[nominal handoff evidence](MOUNT_REFERENCE.md#nominal-scripted-baseline-evidence)
for the measured scope and remaining limits.

For the headless simulator command and recorded software-button events, see
[BUTTON_HANDOFF_SIM.md](BUTTON_HANDOFF_SIM.md). It does not start ROS or a robot.

## One-time setup

Review the patch and apply it to your companion checkout. Resolve any local
changes or a different upstream version before applying; do not force it.

```bash
# Run from the skateboard repository; these commands do not activate motors.
mount_patch="$PWD/skateboard/deploy/pupper_mount.patch"
deploy_repo="$HOME/pupper_gait_deploy"
git -C "$deploy_repo" apply --check "$mount_patch"
git -C "$deploy_repo" apply "$mount_patch"
```

On the matching ROS/Pupper system, inspect the installer and rebuild:

```bash
cd "$deploy_repo"
python3 install.py --dry-run
python3 install.py
```

The installer copies controller source/configuration into the monorepo and
builds it; it does not start a mounting attempt. It applies the checkout's
existing robot trims. The mount feature remains disabled in the default config.
The complete ROS build has not been validated by the laptop host tests.

## Contracts and timing preflight

The companion distinguishes three mounting interfaces:

| Mounting mode | `contract_version` | `mount_skill.schema_version` | Input and reference |
| --- | --- | --- | --- |
| Legacy | `2` | `1` | Existing zero-offset gait reference |
| Reference plus residual | `3` | `2` | `mount_reference.version: 1` |
| Board-aware simulation | `4` | `3` | 67 × 4 oldest-first; `board_aware_mount.version: 1`; no reference |

The paired v6/v13 rider retains its existing contract. Mount contracts occupy
the paired mounting slot, not the standalone rider slot. Contract 4 accepts only
free-board floor-stage artifacts and remains simulation-only. Contracts 3 and 4
require 50 Hz policy inference. The stock `update_rate: 520` with `repeat_action: 10`
means 52 Hz and **fails** read-only preflight. The launcher does not change the
shared controller rate or resample the reference automatically.

An explicitly reviewed `--base-config` selects the configuration to check.
For example, 500/10 is numerically compatible, but changing the shared loop also
affects other controllers; the matching ratio does not verify actual ROS cadence
or hardware behavior. See the companion
[reference contract and timing guide](MOUNT_REFERENCE.md#cadence-validation-before-launch)
for exact payload, phase, feedback and cadence requirements.

From the skateboard checkout, inspect the pair and selected configuration
without launching:

```bash
python3 skateboard/deploy/launch_mount.py \
  --deploy-repo "$HOME/pupper_gait_deploy" \
  --mount /absolute/path/to/mount_policy.json \
  --rider "$PWD/skateboard/policies/split_steer_v6_max0.3_policy.json" \
  --base-config /path/to/reviewed_controller.yaml \
  --check
```

`--check` makes no ROS calls and changes no files. Omitting `--base-config`
checks the companion checkout's configuration; its stock 52 Hz setting is
expected to reject contract-3 and contract-4 pairs. A successful check validates
files and numeric configuration only; actual contract-4 ROS launch remains
refused without its estimator. No mounting candidate is ready for robot operation
on the evidence above. The companion guide describes launch behavior for later
qualified pairs; the helper uses a temporary session configuration and refuses
an existing controller stack instead of stopping it.

The intended workflow after qualification is:

1. Use **X** to walk and align Pupper beside the board, then centre the sticks.
2. Press **Square** to activate mounting.
3. At READY, inspect the feet and make a **fresh L1 press** to transition to
   the rider. READY does not establish the full physical goal; contract 4 adds
   intended-support checks to the older proprioceptive readiness criteria.
4. Centre the sticks before driving. **Right-stick press** remains the e-stop.

See [MOUNT_HANDOFF.md](MOUNT_HANDOFF.md) for policy contracts, startup timing,
fault behavior and the validation limits. No automatic handoff is enabled by
default. A mounting timeout or input fault requires explicit reactivation
after resolving the cause; it does not retry the motion.
