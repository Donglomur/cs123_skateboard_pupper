# Policies

Files here and in [`../media/`](../media/) are named
`<stance>_<skill>_v<N>[_<detail>]`. The stance is `centred` or `split`, the skill
is `balance`, `ride` or `steer`, and N counts that stance and skill's runs in the
order they were trained. `caster1` in a name means the board with one swivel
caster at the front. Suffixes say what the file is: `_policy.json` (export),
`_max0.3_policy.json` (export that clips the speed command at 0.3 m/s),
`_model_<iteration>.pt` (checkpoint), `_audit.txt` (audit log), `_gait.txt`
(gait check log), `_0.3ms` (video at that speed) and `_150.png` (the still at
that frame).

## On the robot (Demo Day)

| Name | W&B run | Task id | What it is |
| --- | --- | --- | --- |
| `split_caster1_steer_v19` | `8tns8hel` (resumes `74jsd4gb`) | `Mjlab-SkateSplit-Steer-Caster1-Pupper-v3` | The rebuilt board: one swivel caster at the front, the stock rear truck. 2500 iterations from v10, code at `a8ea707`. Sim, 16 boards, 20 s at 0.3 m/s, drag x3: stick 0 no resets, heading +0.5 deg (boards -3.5 to +2.5); stick +0.5 no resets, +313 deg; stick -0.5 1 reset, -316 deg; +0.3 turns +236 deg, -0.3 -222 deg. No resets with the caster 1 cm off centre either side, at 0.15 m/s or at drag x1. Weak spots: 3 resets at drag x6, and on 60 s rides 2 resets (seed 0) and 4 (seed 1). Ride audit on the caster task (JSON, 0.3 m/s): passes 14 of 21 rows. It fails drag x10, x15 and x25 (0.62, 0.38 and 0.16 of asked speed), `shove_fwd_0.5` (2 boards tip), and `board_y_+2cm`, `board_yaw_0.15` and `kp_x0.7`, where boards tip in the first 2 s (3, 1 and 1); v10 on the trucks board passed those four (evidence `split_caster1_steer_v19_audit.txt`). Gait check not run. The export rides the same as the checkpoint (stick 0, ±0.5: 0 resets, +1.0, +314 and -314 deg). Export clips speed 0 to 0.3 m/s and yaw at ±0.6, as v10's; on this board a stick of 0.6 asks the board for 0.3 rad/s. Media: `split_caster1_v19_straight_0.3ms.mp4`, `split_caster1_v19_left_0.5.mp4`, `split_caster1_v19_right_0.5.mp4` and their stills. **Robot, 2026-12-02 (gamepad): rode and steered both ways on thin carpet tiles and on a polished hard floor (12 s and 30 s clips); the driver stopped each run; the right legs did not knock; the start was clean when the board was placed well. Not measured.** |
| `skate_mount_corrected_v1` | `wqb5ga2t` iteration 1499 | `Mjlab-Tracking-SkateMount-Residual-Caster1-Pupper-v3` (trick `skate_mount`, circle slot) | The scripted mount plus trained corrections: the actor starts as exact playback and is trained with a success-gated randomisation envelope. Sim bench, deterministic: caster straight 16/16; motors at 0.9 strength 16/16 (playback 0/16); board 1.5 cm nearer / farther 11/16 and 10/16 (playback 7 and 4). Media: `media/split_caster1_mount_corrected_v1.mp4`. |
| `skate_mount_playback_v1` | none (built by hand, no training) | `Mjlab-Tracking-SkateMount-Caster1-Pupper-v3` (trick `skate_mount`, circle slot) | The teammate's scripted mount played back through the trick slot, with no learned corrections. The weights are set by hand so that the action is (the observation's reference joint angles - default pose) / 0.75: identity normaliser, the 12 reference angles carried through the ELU layers on a +10 bias, the rest of the observation ignored. So the joint targets are the `skate_mount.npz` angles (feed-forward included) to 1.3e-6 rad on every frame, one frame behind the open-loop replay (the policy sees the current frame). The checkpoint keeps `mount3_model_1400.pt`'s critic and optimizer. Sim, hard floor, nominal robot: caster straight 16 of 16 mount; random caster 22 of 32 (open loop 24 of 32); mount then ride (steer v19, drag x1, random caster) 12 of 16 mounted at the hand-off and all 12 survive the ease, fade-in and ride (open loop 11 and 11). Export parity 1.1e-6; the JSON's reference equals the npz; the robot's validator passes. Operating conditions: board centre 23 cm to the dog's left and 0.35 cm ahead, parallel, caster rolled straight, hard floor (see [`../MOUNT_RUNBOOK.md`](../MOUNT_RUNBOOK.md)). Open loop: it does not react to a board that moves or a foot that slips. |

The walk on X is the course's provided walking policy; it is not in this repo.

## Kept for tests or training

| File | Why it is kept |
| --- | --- |
| `split_steer_v10_model_31996.pt` | v19 is 2500 iterations resumed from this checkpoint (`74jsd4gb`). |
| `split_steer_v5_max0.3_policy.json`, `split_steer_v5_model_23999.pt` | Fixtures for `tests/test_skate_policy_loader.py`. |
| `split_balance_v3_policy.json` | Fixture for `tests/test_skate_policy_loader.py`; default policy of `tools/stance_audit.py`. |
| `split_ride_v4_policy.json` | Fixture for `tests/test_skate_policy_loader.py` and `tests/test_skate_ride_audit.py`. |
| `*_audit.txt`, `*_gait.txt` | Sim audit and gait check logs that the history docs cite. |

## Retired

These are the runs that led to v19 and the corrected mount. Their checkpoints,
exports and clips were removed from the tree on 2026-12-03 and stay in git
history (`git log --all -- skateboard/policies/<file>` finds them). The older
plans in [`../docs/history/`](../docs/history/) describe each one in detail.

| Name | W&B run | What it was | Why retired |
| --- | --- | --- | --- |
| `centred_balance_v1`, `v2` | `k4kci0oj`, `zdctdcyf` | Centred stance: all four feet on the deck. | v1 held its legs on the joint stops; v2 passed 14 of 21 stance rows. The project moved to the split stance. |
| `centred_ride_v1` to `v9` | `14m5rs1f`, `cy8f55bg`, `vrn7pp8n`, `xtbenpi4`, `2kmu10gl`, `9c33unfu`, `zvx4xc24`, `7fyt12i1` (v2 has none) | Centred ride: step a foot off to push, later a tripod ride. | None passed the gait check (v9 failed push foot duty only). |
| `split_balance_v1` to `v3` | `2zxd46yi`, `2ace1uqa`, `gt60lfo0` | Split stance balance, no pushing. | Superseded by the ride and steer policies. v3 passed 21 of 21 stance rows. |
| `split_ride_v0` to `v7` | `29p4j81t`, `vzs88cci`, `ffcxbwup`, `3qmtsv4o`, `iznjwbka`, `cfcrepfu`, `wk1xldv1`, `gkk9a6bj` | Split ride, straight only, on the stock trucks. | v4 passed the gait check on the old box deck, then reset on `board_drifted` on the current task. Superseded by steering. |
| `split_steer_v1` to `v14` (no run ids recorded here for v8 and v12) | `jl7i4id0`, `188eygof`, `a9x8z66m`, `8tklg4k7`, `bxke67fj`, `hfd3qhwr`, `n5m2zsks`, `d63ab512`, `74jsd4gb`, `ioqfatdr`, `k43t9fqw`, `rd2np6mb` | Lean steering on loosened trucks: partial turns (v6), deck slide fix (v7), carpet drag (v9 to v11), heading hold (v13, v14). | The trucks board turned only 1 to 2 degrees per second in sim. The team rebuilt the board with a front caster, and v19 trained on it from v10. |
| `split_grip_v17`, `split_ramp_v18` | | Grip and 4 degree ramp experiments on the trucks board. | Not carried onto the caster board. |
| `split_caster1_steer_v20` | `ama40h8w` (resumes `8tns8hel`) | v19 retrained for 1000 iterations with wider starting placements and harder shoves (`Mjlab-SkateSplit-Steer-Caster1-Robust-Pupper-v3`). 18 of 21 ride audit rows in sim (v19 14). | Do not use. On the robot, 2026-12-02, the legs went to bad joint angles and thrashed on pressing square. Cause not established (the export matches the checkpoint in sim). Audit log kept: `split_caster1_steer_v20_audit.txt`. |
| `split_caster1_back_v1` | `a7p7kgrd` | Backward ride on the caster board at -0.2 m/s (`Mjlab-SkateSplit-Steer-Back-Carve-Caster1-Pupper-v3`). | About one board in four drifted left over 20 s; at -0.3 m/s 11 of 16 ran away. Never on the robot; not part of the demo. |
| Two and four caster boards | | Steer tasks `...-Caster4-...` and `...-CasterFront-...`. | The built board has one caster at the front. |
| Staged mount RL | | `Mjlab-SkateSplit-MountSettle-...`, `-MountOneFoot-...`, `-Mount-Caster1-...` and the wide bridges: learn the mount from scratch in stages. | Never mounted reliably. Replaced by the scripted reference plus learned corrections. |
