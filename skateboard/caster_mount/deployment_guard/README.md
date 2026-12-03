# Optional mount-to-ride button guard

Mounting and riding remain separate policies. Circle runs the mount and holds
its final reference pose; Square selects v19. This optional deployment overlay
rejects an early Square press and requires a new press after a confirmed mounting
interval. The operator still checks that Pupper is supported on the board.
There is no camera, simulated board pose, or contact detector in this guard.

The archive applies to `cs123-stanford/pupper_gait_deploy` commit
`70df56dd47e98195b7d51fe7ff7194a2581b0e0d`. Its installer checks the separate
joystick source against a pinned `Nate711/pupperv3-monorepo` revision, preserves
the ordinary controller executable, and adds a distinct guarded executable.
Unknown source versions are rejected. Source provenance and the upstream
GPL-3.0 license are included in the archive.

- Archive: [caster_mount_button_guard_overlay.tar.gz](caster_mount_button_guard_overlay.tar.gz)
- SHA-256: `ccf8759e49ee8ce745bf7c0159517486ea6286718cf59e0dd34719cd7b5e941d`
- Validation: [validation.json](validation.json)
- Existing alignment and policy setup: [controller runbook](../CONTROLLER_RUNBOOK.md)

Extract the overlay into an isolated checkout of the pinned deployment
repository, then follow its `docs/MOUNT_SWITCH_GUARD.md`. The package supplies
an installer dry run and a launcher dry run. It contains no policy weights;
install and validate the separately selected mount and v19 JSON files first.
Changing either policy or the controller configuration requires regenerating
the guard receipt.

With the current 751-frame, 50 Hz reference, two-second initialization and
two-second fade, the minimum is **22.02 seconds after confirmed Circle
activation**, including a three-second hold. Allow at least 23 seconds after
pressing Circle, inspect support, then press Square with neutral sticks. Delayed
activation can require longer. Holding an early Square press will not launch
riding later. E-stop takes priority and invalidates the countdown.

Guarded mode requires a fresh Circle interval. It therefore also blocks direct
walk-to-ride selection when Pupper was placed on the board by hand, and direct
ride resumption after E-stop. The ordinary unguarded launch remains available
for those separately managed workflows.

The package passed 41 pure timing checks, 97 adapter checks using simulated
services, 18 installer tests and 10 launch tests. It has **not** been built in
the robot's ROS workspace or deployed to hardware. The earlier simulation's
Square press at 22 seconds does not qualify this guarded sequence. These checks
establish neither successful mounting nor stable board contact.

## Optional camera and Foxglove services

A complete versioned overlay adds optional launch services while retaining the
original guard, policies, gains and default launch behavior:

- [Optional-services v1 overlay](caster_mount_button_guard_optional_services_v1.tar.gz)
- SHA-256: `2eb5ca98b0672a3c34595ffb92969d1ddd5cb82d00b01e30f1d2e02bacf19045`
- [Source-only validation receipt](optional_services_v1_validation.json)
- [Reviewable source diff](optional_services_v1.patch)

Select this archive directly in a fresh checkout of the same pinned deployment
commit, instead of the historical archive above. Follow the included
`docs/MOUNT_SWITCH_GUARD.md` for the existing installer and guard receipt flow.
Do not combine overlays or reuse the old installed receipt after changing the
launcher. The original archive and its simulation evidence remain unchanged.

After installing this version, ordinary hardware launch accepts
`enable_camera:=False enable_foxglove:=False`. The guarded wrapper accepts
`--no-camera --no-foxglove`; without `--launch` it only validates and prints the
command. With either disable flag, it additionally rejects an older installed
launcher even if that launcher's old guard receipt is self-consistent.

Each service defaults to enabled. Disabling it avoids node construction and
package lookup completely; `sim=False`, controller bindings, and the full guard
remain unchanged. Both packages are still required when enabled. Use the
existing operator/TA authorization and hardware checks before any real launch.

Twenty-five focused host tests passed, with an independent source review. Tests
used mocked ROS APIs and process boundaries; no ROS build, robot connection,
model inference, physics, or new hardware qualification was performed.
