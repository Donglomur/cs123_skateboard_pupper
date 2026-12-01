# Run the optional board-relative yaw hold in simulation

**The explicit profile passes all four registered seed-10 software-button cases: prepared walking and nominal entry, each with v6 and v13.** This optional controller profile uses the learned PPO2000 mounting actor and unchanged v6/v13 rider weights. It adds measured heading feedback after handoff. The original zero-command riders failed yaw retention; their results remain failures. See the exact scope and retained failures in the [qualification evidence](evidence/split_mount_v1/QUALIFICATION.md).

The included mount asset is `skateboard/policies/split_mount_v1_floor_free_policy.json`, exact SHA-256 `9dd6d0ec1439ad7b8935a11b366545de04769c8ac8d46f6d170015734c9d52cc`. This is a simulator flow, with left feet on deck/right feet on the floor. No physical-robot motion or connected-gamepad qualification is established.

## Launch and buttons

Follow [MOUNT_QUICKSTART.md](MOUNT_QUICKSTART.md) for the verified PR checkout, matching ABI 3 companion, walking-backend setup, one launch command choosing v6 or v13, and gamepad/keyboard buttons. For nominal entry, use:

```sh
--startup-profile board_mount_fade_20ms_sim_v1 \
--rider-control-profile board_relative_yaw_hold_v1
```

Walking entry instead uses `--startup-profile walking_prepared_measured_q_20ms_sim_v1` with the same yaw-control profile. It adds 75 HOME-settle controls and captures measured joint position for HOLD. The full 725-control entry and placement reference are documented in the main quickstart.

Keep the sticks centered after fresh L1. Default `nominal_neutral` retains the original zero-command protocol and its failed results. Nominal and walking software-button outcomes are recorded in [QUALIFICATION.md](evidence/split_mount_v1/QUALIFICATION.md); connected-gamepad and physical operation are separate.

## What the yaw profile changes

The controller computes board heading minus robot heading from measured gravity and deck orientation. At 50 Hz it filters that signed error with a 0.1-second time constant, uses proportional gain 1, clips yaw request to ±0.08 rad/s and limits active output changes to 0.004 rad/s per control (0.2 rad/s²). Forward/lateral commands stay zero; there is no integral or derivative term. The first active control validates its inputs and emits zero.

Feedback acts only in **RIDING**, after arming, while the external raw requests are neutral and board measurements are valid/fresh. Automatic correction cannot satisfy the neutral arming dwell. Non-neutral raw sticks immediately disable correction and request zero; the yaw filter/output reset when the target write is acknowledged. Failed writes fault instead of committing the proposed state. This does not reset the plant, board, queues or rider history. After recentering an already armed rider, the first active control again emits zero before filtering resumes.

All physical, contact, yaw, joint, torque, readiness, deadline and full 10-second retention checks remain unchanged. The four passes establish feedback-assisted riding under the recorded conditions; the earlier zero-command results remain failures. This profile has no ALIGN phase, forced joint interpolation, new foot-position gate or added L1 delay.

## Board sensing must continue during riding

Simulation supplies the existing sampled, noisy board-pose measurements and ideal fresh simulator timestamps; it does not require a camera or test real camera latency/visibility. On a physical Pupper, a board-pose provider would have to keep supplying valid, fresh orientation while automatic riding correction is active, as well as during mounting. A camera-based provider must support that continued tracking; detecting the board once before Mount is insufficient. An onboard camera can be the source, but this profile does not implement or qualify its calibration, synchronized pose/contact estimation or visibility coverage. The physical contract-4 launcher remains check-only.

While RIDING, armed and raw-stick-neutral, board data older than 100 ms, invalid data or a degenerate heading faults the new profile. It does not fall back to an unqualified neutral ride. Moving a stick inhibits this yaw check along with the correction; recentering with invalid or stale data faults when correction becomes eligible again. Camera/provider integration, real-gamepad operation and physical deployment remain separate work.

This profile adds no policy training. The parallel floor-rehearsal study is documented separately in [GROUND_LANDING_TRAINING.md](GROUND_LANDING_TRAINING.md); its candidate and results must not be substituted for this exact PPO2000 actor without new qualification.
