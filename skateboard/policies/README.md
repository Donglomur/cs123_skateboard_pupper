# Policies

Files here and in [`../media/`](../media/) are named
`<stance>_<skill>_v<N>[_<detail>]`. The stance is `centred` or `split`, the
skill is `balance`, `ride` or `steer`, and N counts that stance and skill's
training runs in order. `caster1` marks the board with one swivel caster at
the front; names without it refer to the stock-truck board. Suffixes:
`_policy.json` (robot export), `_max0.3_policy.json` (export with the speed
command clipped at 0.3 m/s), `_model_<iteration>.pt` (checkpoint),
`_audit.txt` (audit log), `_gait.txt` (gait check log).

All results are in simulation, with the deterministic policy, 16 boards per
row unless stated. The ride audit ([`../tools/ride_audit.py`](../tools/ride_audit.py))
has 21 rows that each pin one condition (wheel drag, grip, placement, shoves,
gains, deck height); older logs used a 16-row version. The protocol is in
[`../TECHNICAL_APPENDIX.md`](../TECHNICAL_APPENDIX.md), section 7.

## Robot policies

| Files | Task id | What it is | Sim evaluation |
| --- | --- | --- | --- |
| `split_caster1_steer_v19_max0.3_policy.json`, `split_caster1_steer_v19_model_34495.pt`, `split_caster1_steer_v19_audit.txt` | `Mjlab-SkateSplit-Steer-Caster1-Pupper-v3` | Ride and steer on the single-caster board (square button). 2500 iterations resumed from steer v10. Export clips speed to 0 to 0.3 m/s and yaw to ±0.6 rad/s. | 20 s at 0.3 m/s, drag x3: stick 0 no resets, heading +0.5° (boards -3.5° to +2.5°); stick +0.5 turns +313°, -0.5 turns -316° (1 reset); ±0.3 turns +236° / -222°. No resets with the caster 1 cm off centre, at 0.15 m/s or at drag x1. Drag x6: 3 resets. 60 s rides: 2 and 4 resets on two seeds. Ride audit 14 of 21. The export rides the same as the checkpoint. |
| `skate_mount_corrected_v1_policy.json`, `skate_mount_corrected_v1_model_1499.pt` | `Mjlab-Tracking-SkateMount-Residual-Caster1-Pupper-v3` (trick `skate_mount`) | Mount (circle button): the scripted reference motion plus learned corrections. The actor starts as exact playback and is trained with a success-gated randomisation envelope; 1500 iterations, 2048 envs. | Caster 0: 16/16. Random caster: 24/32. Board y +1.5 / -1.5 cm: 11/16 / 10/16 (playback 7/16 / 4/16). Drag x6 and kp x0.9: 16/16 each (playback 0/16). Mount then ride with v19 at drag x1: 13 of 16 mounted and rode. Full table in the appendix, section 7.2. |
| `skate_mount_playback_v1_policy.json`, `skate_mount_playback_v1.pt` | `Mjlab-Tracking-SkateMount-Caster1-Pupper-v3` (trick `skate_mount`) | The reference motion as a policy, no training. Weights are set by hand so that the action is (reference joint angles - default pose) / 0.75; joint targets match `skate_mount.npz` to 1.3e-6 rad, one frame behind open-loop replay. | Hard floor, nominal robot: caster 0 16/16; random caster 22/32. Mount then ride with v19 (drag x1, random caster): 12 of 16 mounted and all 12 rode. Export parity 1.1e-6. |

The walk on X is the course's walking policy and is not in this repo.

## Earlier stages, test fixtures and logs

| Files | Task id | What it is | Sim evaluation |
| --- | --- | --- | --- |
| `split_steer_v10_model_31996.pt`, `split_steer_v10_audit.txt`, `split_steer_v10_gait.txt` | `Mjlab-SkateSplit-Steer-Pupper-v3` | Ride and steer on the stock trucks; the checkpoint v19 resumes from. | Ride audit 18 of 21; 0.96 of the asked speed at drag x6, 0.58 at x10. Gait check: 22 of 23 runs pass. |
| `split_steer_v5_max0.3_policy.json`, `split_steer_v5_model_23999.pt`, `split_steer_v5_audit.txt` | `Mjlab-SkateSplit-Steer-Pupper-v3` | Ride and steer on the stock trucks, full-stick carves; fixture for `tests/test_skate_policy_loader.py`. | Ride audit 14 of 16. |
| `split_balance_v3_policy.json`, `split_balance_v3_audit.txt` | `Mjlab-SkateSplit-Balance-Pupper-v3` | Split-stance balance on a free board, no pushing; fixture for `tests/test_skate_policy_loader.py` and default of `tools/stance_audit.py`. | Stance audit 21 of 21. |
| `split_ride_v4_policy.json` | `Mjlab-SkateSplit-Ride-Pupper-v3` | Straight split-stance ride on the stock trucks; fixture for `tests/test_skate_policy_loader.py` and `tests/test_skate_ride_audit.py`. | |
| `split_steer_v6_audit.txt`, `split_steer_v7_audit.txt` | stock-truck steer | Partial carves (v6); stronger deck-foot slip penalty (v7). | Ride audit 16 of 16 each. |
| `split_steer_v13_audit.txt`, `split_steer_v13_gait.txt` | stock-truck steer | Board answers the heading hold at 0.3 times the correction. | Ride audit 18 of 21. Gait check: 20 of 21 runs pass. |
| `split_caster1_steer_v20_audit.txt` | `Mjlab-SkateSplit-Steer-Caster1-Robust-Pupper-v3` | v19 trained for 1000 more iterations with wider start placements and stronger shoves. | Ride audit 18 of 21. |
| `centred_balance_v2_audit.txt` | `Mjlab-Skate-Balance-Pupper-v3` | Balance with all four feet on the deck (stock trucks). | Stance audit 14 of 21. |
