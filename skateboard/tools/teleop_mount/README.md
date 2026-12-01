# Walking entry for the simulator Mount button

The existing `skateboard/tools/button_mount.py` command has three entry modes.
`nominal` is the unchanged one-second HOME startup and C++ mount/rider diagnostic.
`walking` starts the pinned native walking actor and accepts one Mount request.
`walking-preparation` exercises the same preparation with a real C++ HOLD-only
port; it has no mount policy and cannot infer mounting or riding.

The walking flow uses one live environment: walking startup, zero-command physical
stability, 100 measured-q-to-HOME targets, 100 actual C++ HOLD controls, then the
measured policy-entry gate. The gate runs before the first mount inference. It
uses native root poses and the literal source placement support: board offset
(-0.01, 0.23) m, ±0.01 m XY and ±0.05 rad relative yaw. These dimensions describe
initial placement support, not learned coverage or a successful mounting skill.
The selected 650-control reference ends outside this gate and must stop there.

All walking modes require the pinned `--walk-policy` and an admitted
`--walk-backend` receipt from [explicit native setup](../legacy_walk/README.md).
The receipt locates the library and its build/golden proofs using relative paths.
The older explicit `--walk-library` and `--walk-manifest` flags remain accepted
only when the latter is this admission receipt. The runtime has no alternate
walking evaluator or automatic native walking build. Full `walking` mode also requires the usual genuine floor-free
`--mount` export and actual v6/v13 `--rider`; normal pair validation remains in
force. Preparation requires only the actual rider mapping and walking artifacts.
Use `--check` to validate sources and policy contracts without constructing a
model, controller, window or simulator.

The default automatic walking request occurs at control 450. Preparation defaults
to 650 controls, 3250 physics calls and 180 seconds including setup. Its exit zero
means the explicitly named preparation criteria were met and the known geometry
gate rejected before inference; `report.passed` remains false for mounting
qualification. Full walking uses explicit total control/physics/wall budgets.
Its bounded preparation observation horizon is recorded separately; the original
15-second C++ mount deadline and physical predicates are unchanged.

For opt-in live walking, hold Space on the keyboard or RB on a gamepad to enable
motion. WASD commands forward/lateral motion and Q/E yaw; gamepad axes map to
(-leftY, -leftX, -rightX). Mount is M/X, rider confirmation is C/LB, and Stop is
Escape/right-thumb. Releasing enable sends zero walking commands while the actor
continues stabilizing. Mount held during startup must be released and pressed
again. A fresh neutral L1 after READY and the independent physical dwell is still
required for rider transfer.

The explicit development caps are ±0.10 m/s forward, ±0.05 m/s lateral and
±0.25 rad/s yaw, with a 0.05 stick deadzone and 250 ms wall-clock input deadline.
Stale input, focus loss, disconnect or Stop latches a fault without auto-resume.
Directional tracking, learned mounting from walking entry, successful live
transfer and hardware operation are not established by the software integration.

Walking 20×36, mount 4×67 and rider 20×48 histories remain separate. The driver
reuses one already sampled native frame per control. Every physical target is
acknowledged through `ExactTargetTransport`; no transition resets physical state,
actuator queues or sensor history. Logs distinguish global control time, the
committed-control C++ clock and the first-mount-inference audit clock. Saved replay
files are evidence, not complete simulator continuation checkpoints.
