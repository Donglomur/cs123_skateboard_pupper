# Install the mounting controller integration

The simulator and training tools live in this repository. The real-time ROS
controller lives in [pupper_gait_deploy](https://github.com/cs123-stanford/pupper_gait_deploy).
`pupper_mount.patch` supplies the companion changes, including the launch helper.
It is based on companion commit `70df56dd47e98195b7d51fe7ff7194a2581b0e0d`.

No qualified mounting weights ship with this integration. A revised prototype
passes one nominal and one measured-history settled-entry trial, but fails
randomized starts and the complete controller-startup simulation. Keep ordinary
riding setup separate until a mounting candidate is qualified.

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

## Each session

From the skateboard checkout, inspect the candidate pair without launching:

```bash
python3 skateboard/deploy/launch_mount.py \
  --deploy-repo "$HOME/pupper_gait_deploy" \
  --mount /absolute/path/to/mount_policy.json \
  --rider "$PWD/skateboard/policies/split_steer_v6_max0.3_policy.json" \
  --check
```

After simulation qualification and the required first-run approval, run the
same command without `--check`. The helper starts one gamepad stack with
policy controllers inactive, using a temporary session configuration. It
does not replace the installed v6/v13 files or persistently enable mounting.
It refuses an existing controller stack instead of stopping it automatically.

1. Use **X** to walk and align Pupper beside the board, then centre the sticks.
2. Press **Square** to activate mounting.
3. At READY, inspect the feet and make a **fresh L1 press** to transition to
   the rider. READY is a proprioceptive estimate, not proof of deck contact.
4. Centre the sticks before driving. **Right-stick press** remains the e-stop.

See [MOUNT_HANDOFF.md](MOUNT_HANDOFF.md) for policy contracts, startup timing,
fault behavior and the validation limits. No automatic handoff is enabled by
default. A mounting timeout or input fault requires explicit reactivation
after resolving the cause; it does not retry the motion.
