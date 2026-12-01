# Mount and rider qualification

**All four declared simulator flows passed on source `422afe1fcb77e4d5baddbdd53f7c5e1bf1ae6db5`: walking → mount → v6/v13 and nominal mount → v6/v13.** These are four completed nominal, software-button cases with the explicit startup and yaw-control profiles below.

The learned PPO2000 mounting actor and frozen v6/v13 riders are unchanged. The runtime uses ABI 3 and explicit `board_relative_yaw_hold_v1`. The previous source's nominal successes and 650-control walking failure are historical evidence, not results for this new walking profile.

## Selected cases on source 422afe1f

| Flow | Result | Controls / physics steps | RIDING retention | Peak absolute yaw in RIDING |
| --- | --- | --- | --- | --- |
| Walking → mount → v6 | PASS | 1475 / 7375 | 11.92 s | 0.020003 rad |
| Walking → mount → v13 | PASS | 1475 / 7375 | 11.92 s | 0.045080 rad |
| Nominal mount → v6 | PASS | 900 / 4500 | 11.98 s | 0.020070 rad |
| Nominal mount → v13 | PASS | 900 / 4500 | 11.98 s | 0.043955 rad |

Both walking cases accepted fresh L1 at 2.58 s after first Mount inference, entered RIDING at 3.08 s and armed commands at 3.42 s. Each retained the stance for 11.92 s in RIDING through the 15 s horizon. Physical and readiness checks passed, with no contact/stability loss, joint-limit crossings or saturated samples. Each saved case contains 1475 controls, 7375 physics steps, 350 walking/129 mount/621 rider inferences and 1476 complete replay frames.

Both nominal cases accepted L1 at 2.52 s, entered RIDING at 3.02 s and armed at 3.36 s, retaining through the same 15 s horizon. Each used 126 mount/624 rider inferences and saved 901 complete replay frames. All four passed strict physical and readiness checks with zero joint-limit crossings, saturated samples or post-goal contact/stability losses. Each was one execution, without retries. Total direct-child CPU was 240.629057 s; wall/CPU details and overlapping supervisor costs are recorded separately in the JSON.

[Watch the saved v6 walking-mode replay](walking_v6.mp4) (29.52 s, 854×720, 50 fps). It shows the neutral walking-mode prefix near the board and software-button events, not directional navigation or a connected gamepad. The export-time candidate/unaudited caption remains unchanged; the current qualification table is authoritative. The 926294-byte video has SHA-256 `7c0e974afaa34443b892512bd4e4160156a06cbb937614afff21c8b6dd57919f`; it was rendered from saved states without new model inference or physics steps.

All four use `--rider-control-profile board_relative_yaw_hold_v1`. Walking uses `--startup-profile walking_prepared_measured_q_20ms_sim_v1`; nominal entry uses `--startup-profile board_mount_fade_20ms_sim_v1`. Walking retains 450 walking controls and 100 HOME-alignment controls, adds 75 HOME-settling controls, then captures the actual measured joint position for 100 HOLD controls. The prefix is 725 controls; first mount inference is control 726. The selected walking cap is 1975 controls/9875 physics steps/300 seconds. Nominal caps remain 1400/7000/300 seconds.

The post-HOLD placement window is centered on the identical measured entry of both previously passing nominal cases: board-minus-robot XY in board-heading axes `(0.003510808515625344, 0.2299980625780352)` m and robot-minus-board yaw `4.116325672127224e-7` rad. Widths remain ±0.01 m and ±0.05 rad. The passing walking cases used this preparation and reference center together; they do not establish robustness throughout that neighborhood or isolate which change caused the improvement.

The board stays free and the plant/history continue through preparation, mounting and handoff. Physical/readiness criteria, gains and 20 ms mount fade are unchanged. This is pre-mount settling and measured HOLD, not the rejected post-mount ALIGN experiment. Fresh L1, the 0.5-second rider blend, 0.3-second neutral arming and full 10-second riding-retention requirement remain.

## Preserved earlier evidence

On source `26c032b37e3112d6793a0992af1e09b2053c1730`, both nominal yaw-hold flows passed: v6/v13 peak post-goal absolute yaw was 0.02007/0.04396 rad, with 11.98 seconds observed in RIDING and no contact, stability, joint-limit or torque-saturation failures. Both original neutral riders reproduced yaw failures, first at 8.32/5.72 seconds after mount inference. The matched trajectories and input histories were exact through control 319; first nonzero correction was control 320.

The previous 650-control walking preparation passed its checks and the actor physically mounted, but readiness never passed: 750 mount inferences, no accepted L1 and no rider inference before the 15-second episode ended. Joint-limit and saturation counts were zero. Walking v13 was skipped after that shared pre-rider failure. This remains a readiness/handoff failure, not an acquisition or yaw-feedback riding failure.

Separate raw actor audits passed all 128 randomized physical mounts and both nominals; readiness passed 124/128 plus both nominals (seed 10: 63/64, seed 11: 61/64). Protected evaluation remains locked. Later PPO2500 and PPO2750 training variants failed all 128 randomized floor mounts plus both nominals; their trained weights are not the selected actor. The PPO2750 paired near-goal result fell from 326 to 88 compatible trials out of 1647. Completed training used 23901 heterogeneous GPU allocation seconds, including failures; this is not hardware-equivalent compute.

## Exact artifacts, criteria and limits

Selected actor: `skateboard/policies/split_mount_v1_floor_free_policy.json`, SHA-256 `9dd6d0ec1439ad7b8935a11b366545de04769c8ac8d46f6d170015734c9d52cc`. Its verified native contains 2000 PPO updates and 2000 inherited BC steps, with all 303500 exported scalars exact. Export-time metadata is preserved; qualification is recorded externally. Companion source remains `be588b1b9a3d521ff7845fc9099fc7c3268d84b0` with ABI 3; these cases reused the admitted backend.

Physical acceptance still requires four qualified supports, relative yaw below 0.08 rad, horizontal errors below 0.04/0.025 m, joint-pose RMS below 0.3 rad, relative roll/pitch below 0.15 rad, low robot/board motion and no shell contact for 1.5 seconds. Readiness independently requires max joint-pose error ≤0.25 rad, max joint speed ≤1 rad/s, body tilt ≤0.35 rad, angular speed ≤0.5 rad/s and four supports for one second. Joint-limit tolerance is 0.0001 rad; samples at ≥95% motor torque may occupy at most 5% of the scored samples. No threshold is relaxed, no runtime foot-position gate is added, and no extra L1 delay is used.

Evidence is limited to software-button simulation and the registered approach. It does not establish arbitrary live teleoperation, connected-gamepad operation or physical-robot behavior. Walking backend admission is limited to the pinned Darwin 24.6.0/arm64/little-endian Apple clang 17 platform. Canonical noisy board observations use ideal fresh simulation timestamps; camera estimation, transport latency and ROS timing remain unqualified. Manual rider steering is unsupported.

[qualification.json](qualification.json) contains exact source, actor/rider, criterion and archived-record hashes. Full traces, native checkpoints and binary caches are omitted from this compact packet. Running a published actor needs no training checkpoint; exact retraining requires separately supplied full native state and proof.
