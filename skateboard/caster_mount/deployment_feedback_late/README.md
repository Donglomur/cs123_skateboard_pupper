# Late mount runtime: policy formats v1 and v2

This optional code update adds a separate network for the final mounting segment
and hold. **No trained late policy or replacement weights are released here.**
The published mount and v19 riding policies remain unchanged. Hardware is untested.

The controller accepts both `exact_mount_feedback_v1` and
`exact_mount_feedback_v2`, plus the existing ordinary-policy formats. The matching
versioned orientation alias is required; unsupported or incomplete envelopes
are rejected before network loading. V2 requires this controller update: copying
a v2 JSON onto an older controller is insufficient.

| Reference frames | v1 exact-feedback policy | v2 late-mount policy |
| --- | --- | --- |
| 0–229 | Frozen base | Frozen base |
| 230–380 | Combined early network | Frozen early network |
| 381–750 and repeated final-frame hold | Frozen base | Separate late network |

Each inference evaluates one selected network, then applies the existing exact
feedback and action-history/fade path. All branches use the same 69 reference,
IMU, joint and history values. No board pose, camera, contact detector or simulator
feed is added. The separate v19 rider uses its ordinary policy path.

## Package and source review

Use the [complete source overlay](caster_late_mount_feedback_v2.tar.gz) in a fresh
checkout of `cs123-stanford/pupper_gait_deploy` at
`70df56dd47e98195b7d51fe7ff7194a2581b0e0d`. It includes the existing fault-aware
button guard. Review the [full patch against that baseline](late_mount_feedback_and_fault_guard.patch),
[complete manifest](overlay_manifest.json), and [validation receipt](validation.json).
Do not extract an older guard archive over the combined installer.

For review of only the runtime change, the unchanged
[eight-file incremental patch](late_mount_controller_v2.patch) applies to the
[previous fault-aware overlay](../deployment_feedback/README.md), whose archive
SHA256 is `da58e6dd16f1e59aa56610916839de13eee8e204c908f3f5460b62f21a3411d8`.
The [header adaptation patch](runtime_header_adaptation.patch) identifies the
installed include path and stricter reserved-alias checks relative to the
private numerical-test header. Neither patch contains policy weights.

Inside the checkout, read `LATE_MOUNT_RUNTIME.md` before the existing installer
and guard instructions. Validate the separately selected policy before any
installation. Rebuild the controller and regenerate the guard receipt when
changing installed sources or policies. The required joystick executable remains
`estop_controller_mount_guard_fault_v1`; ordinary and older timing-only binaries
cannot substitute for it.

## Intended operator sequence

Teleoperate into the documented manual alignment, then press Circle. Let the
mount complete and hold for four seconds; check that the intended feet are
supported. Release any early Square press, then press Square again to select v19
with neutral sticks. The final reference holds automatically until switching.

The guard's minimum is still 22.02 seconds after confirmed Circle activation for
the current 751-frame/50 Hz motion and two-second initialization plus two-second
fade. That minimum includes three seconds of hold; it does not enforce the
requested four-second hold or detect successful mounting.
Service delays can make the wait longer. Mounting and riding remain separate.

R3 stops the sequence. Covered exact-policy input, state, tilt and feedback faults
also invalidate the guard countdown. Recovery requires an acknowledged stop,
released selection buttons and Options, a new Circle press and fresh mount-mode
confirmation. Late or retained fault messages remain stop requests. These fault
semantics are preserved from the previous package; ordinary legacy policies,
including v19, retain their prior behavior.

## Evidence and limits

The portable source tests pass 44 cases covering metadata validation, real loader
and installer dispatch, unchanged fault paths, and controller source ordering.
They use synthetic policy dictionaries and perform no network inference.

A separate private-header numerical harness completed 49,596 total neural forward
samples: four paths over the same 12,396 saved observations, plus 12 v1 compatibility
samples. The initial late residual had zero output. Its C++ outputs matched the
frozen early-trained comparator exactly; maximum raw-action differences were
`3.337860107421875e-6` for the native path and `2.384185791015625e-6` for Python.
All three branches, boundary/hold selection, v1 compatibility and old-loader
rejection passed. This was numerical validation, with no optimizer or physics.

That harness did not compile the deploy-adapted header or ROS controller. No ROS
workspace build, live IMU/extrinsic check, robot execution, trained-late full-route
qualification or broad placement qualification is claimed. Runtime provenance
labels are not cryptographic authentication of embedded weights or the installed
controller binary; external artifact admission remains necessary.

To rerun the packaged source tests with existing Python dependencies:

```bash
python3 -m pytest -q test/late_runtime/test_late_validator.py \
  test/late_runtime/test_robot_overlay.py test/test_exact_controller_fault_source.py
```
