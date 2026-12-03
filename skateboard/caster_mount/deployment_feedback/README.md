# Exact onboard mount-feedback controller prototype

A newer [late-mount runtime code package](../deployment_feedback_late/README.md)
supports both v1 and v2 policy formats while retaining this fault guard. It adds
no replacement policy weights or hardware qualification; this package and its
historical evidence remain unchanged.

This opt-in controller extension applies a deterministic attitude correction to
the mount policy's output. **It requires an updated controller and matching policy
format. Copying an exact-feedback JSON onto the stock controller is insufficient.**
The new format deliberately fails the old loader instead of silently omitting
the correction. Ordinary policies, including the separate v19 rider, retain
their existing inference path.

No new policy weights are included here. The published residual-v2 policy and
its nominal simulation evidence remain separate; these prototype results do not
upgrade its qualification or select replacement weights.

## Inputs and operator flow

The extension uses the same 69 onboard values: bundled reference joints and
velocities, reference orientation relative to the IMU, gyro, measured joints and
velocities, and previous action. The six orientation values receive a versioned
provider name; their numerical definition is unchanged. There is no camera,
board-pose, contact or simulator feed. The controller selects one network per
inference and applies the correction before the existing action-history, fade
and joint-target conversion.

Manual board alignment and visual support checks remain necessary. The intended
flow stays **X walk → Circle mount → automatic final-frame hold → fresh Square
for the separate v19 rider**. The timing guard requires a newly confirmed mount
interval; elapsed time does not establish foot support. R3 is the gamepad e-stop.
The [existing quick guide](../START_HERE.md) describes the published policy's
setup and buttons; it is not an installation procedure for this new format.

## What has been checked

| Check | Result and limit |
| --- | --- |
| Compiled C++ prototype, 12,396 saved fixture observations | Outputs matched the expected float32 bytes for every row. The Python path also matched; maximum native-path absolute error was `2.384185791015625e-7`. This is numerical agreement, not 12,396 mounting attempts. |
| Two saved local simulation starts, nominal44 and fresh43 | Both passed the early segment from control tick 156 to 240: 84 controls per world. These starts were restored from recorded state; no new walking approach or complete mount was tested. |
| Longer nominal44 segment | Passed through tick 397, totaling 241 controls from tick 156. |
| Longer fresh43 segment | Failed the shell-contact check at completed tick 295, after 139 controls. It did not reach the longer endpoint. |
| Controller source and host checks | Header, parser, validator and synthetic guard/installer tests passed in the recorded versions. No ROS workspace build or robot execution was performed. |

The local runs used the compiled C++ path to control simulation and compared a
separate Python diagnostic output on the same observations. Their raw-action
bytes agreed. Total local work was 380 controls and 3,800 physics steps, with
380 C++ and 380 diagnostic Python neural evaluations; no optimizer updates were
performed. See [the compact validation summary](validation_summary.json).

Full walk → mount → hold → v19 qualification, placement robustness, live IMU
configuration and hardware execution remain unqualified. The saved-state
restoration also does not establish bitwise continuation of the original run.

## Controller package and fault recovery

Use the [complete fault-aware v2 overlay](caster_exact_feedback_fault_guard_v2.tar.gz)
on deployment baseline `70df56dd47e98195b7d51fe7ff7194a2581b0e0d`. Review the
[full patch against that baseline](controller_feedback_and_fault_guard_v2.patch),
[overlay manifest](overlay_manifest.json), [source validation](source_validation.json)
and [patch validation](patch_validation.json). The archive contains no policy
weights. Follow its `FEEDBACK_GUARD_INTEGRATION.md` and
`docs/MOUNT_SWITCH_GUARD.md` for validation, installation, rebuilding and receipt
regeneration; do not layer an older guard archive over the combined installer.

The exact-feedback controller now signals a stop for the covered invalid-input,
missing-state, tilt and feedback-error paths. On receiving that event the guard
invalidates its timer and requests deactivation. Recovery requires a successful
controller-manager stop acknowledgment, a subsequent packet with selection
buttons and Options released, a fresh Circle press, and a newly confirmed mount
before another full interval begins. R3 revokes prior recovery evidence. Delayed
or retained fault messages remain stop requests; they cannot clear a fault.
The operator must still keep the sticks neutral and check physical support.

The final source passed 27 fault-publisher helper checks, 146 actual-adapter
checks with fake services/topic delivery, and 58 Python installer/launch/source
checks plus 24 subtests. Four Python checks bind fault checks to the real
controller's pre-clipping and pre-tf2 locations. The feedback arithmetic headers
are unchanged from the numerical prototype. This does not constitute a ROS build
or an actual fault-transport test.

These fault signals apply to exact-feedback policies. Ordinary legacy policies,
including the published residual-v2 mount and v19, retain their earlier behavior.
Sensor validity checks occur in the inference path after initialization; they do
not certify sensor health during initialization, process crashes or transport
outages. The historical timing-only integration and its limitation remain
identified in the validation summary.

Runtime SHA fields are provenance labels, not cryptographic verification of the
artifact or installed controller binary. Host tests and guard receipts do not
prove that a robot's installed library was rebuilt from the reviewed source.
