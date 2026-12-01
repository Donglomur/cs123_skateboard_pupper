# Train the floor-rehearsal continuation on Sherlock

**Research history and reproduction instructions. This continuation is not the shipped mounting actor.** The completed PPO2750 candidate failed all 128 randomized floor audits and both nominal floor audits; paired near-goal compatibility fell from 326/1647 to 88/1647. The experiment is closed without extension. Runtime uses the earlier PPO2000 actor with the explicit yaw-feedback controller; see [MOUNT_QUICKSTART.md](MOUNT_QUICKSTART.md). The selected experiment resumes the verified PPO2500 checkpoint for **250 additional PPO updates** with **20% near-goal / 10% intermediate / 70% floor starts**, keeping the board free. Both diagnostic probes retain the original **80/10/10** mixture so before/after results stay comparable.

The PPO2500 parent achieved 337/1647 compatible near-goal stage-0 probe trials but failed all 128 randomized floor mounts and both floor nominals. This study asks whether more floor practice can recover mounting while retaining terminal geometry; the selected mixture is not a proven optimum. The v14 attempt was canceled before PPO because its final validator incorrectly required an adaptive learning rate to remain equal to the input rate. Its evidence is preserved. Corrected source is frozen at `1313ce381a1e52884c8929ceba0118abad7e3077`, archive SHA-256 `bc25842bdcf9101a31287f5496b2e2c17e162207b82c8a7b9520b7509ae827b5`; the corrected selection SHA is `cb0958211c22c50d15fb7a5c4ab71c4bbecff2e975b8e532bba1962f01c34f42`.

## Required inputs

Exact retraining needs the **full native PPO2500 / BC2000 checkpoint**, SHA-256 `c9790c5c724545c5d025cda315e4c1258014727493d66c500cbb28f3ace191cd`, and its independent verification JSON, SHA-256 `99f6a5875c05e185e2ce5cdf3d72829b470ecfd54fe0f28cf8578d9d93846dfe`. The checkpoint restores actor, critic, optimizer, normalizers, distribution and training ancestry. The runtime actor JSON is insufficient for this continuation; running a qualified published actor does not require the training checkpoint.

The current checkpoint is campaign-local at `$GROUP_HOME/$USER/pupper_board_mount/results/20261201T173618Z-near_goal_acquisition_v1-interactive-54322834/checkpoints/model_2492.pt`. Other contributors do not obtain it by cloning the runtime repository. Public distribution of the source bundle, native input and proof remains pending.

The rehearsal launcher requires a concrete selection JSON plus its SHA. That selection binds the source archive/inventory, exact entry files, native/proof, profile, 250-update count, environment, allocation resources, storage paths and prior-cost evidence. There is no default update count. For another account or paths, supply a newly checked concrete selection; copying the campaign selection unchanged does not make its inputs available.

Prepare the corrected immutable archive/receipt, all **14** files under `skateboard/sherlock/studies/floor_rehearsal_v1/`, and the separately pinned selection, independent proof and cost-evidence JSON at their selected locations. Preserve their bytes. Use the archive named by the selection; repackaging changes its hash. Large archive/image validation and extraction occur inside the allocation. The existing image/environment are read only; nothing is installed.

## Validate and launch the attended study

The selected resources are **one A30 MIG 1g.6gb GPU, four CPUs, 16 GiB and 90 minutes on `dev`**, with no retry or requeue. The commands below reproduce the existing campaign's admitted paths; they are not a portable input bundle or evidence that the corrected run completed.

On the Sherlock login shell, validate the selection and entry bytes without allocating or running science:

```bash
MOUNT_STUDY="$GROUP_HOME/$USER/pupper_board_mount/code/source-board-aware-v15/skateboard/sherlock/studies/floor_rehearsal_v1"
MOUNT_SELECTION="$GROUP_HOME/$USER/pupper_board_mount/inputs/floor_rehearsal_v1_2750_20_10_70_v15/root_selection.json"
MOUNT_SELECTION_SHA=cb0958211c22c50d15fb7a5c4ab71c4bbecff2e975b8e532bba1962f01c34f42
python3 "$MOUNT_STUDY/launch.py" validate \
  --selection "$MOUNT_SELECTION" --selection-sha256 "$MOUNT_SELECTION_SHA"
```

This checks the selection structure/SHA and local entry bytes. It does not inspect the external archive, checkpoint, proof, image or cost-file bytes; those still require the pipeline's allocated input admission.

After validation and when no duplicate campaign allocation is active, request the selected attended allocation:

```bash
sh_dev -c4 -m16G -g1 -t01:30:00
```

In the allocation shell itself, keep the terminal attached and replace that shell with the foreground launcher:

```bash
MOUNT_STUDY="$GROUP_HOME/$USER/pupper_board_mount/code/source-board-aware-v15/skateboard/sherlock/studies/floor_rehearsal_v1"
MOUNT_SELECTION="$GROUP_HOME/$USER/pupper_board_mount/inputs/floor_rehearsal_v1_2750_20_10_70_v15/root_selection.json"
MOUNT_SELECTION_SHA=cb0958211c22c50d15fb7a5c4ab71c4bbecff2e975b8e532bba1962f01c34f42
exec bash "$MOUNT_STUDY/launch_foreground.sh" \
  --selection "$MOUNT_SELECTION" --selection-sha256 "$MOUNT_SELECTION_SHA"
```

The **outer `exec` matters**: it ends the allocation shell when the foreground pipeline exits. Do not run this as a background job. The launcher checks the actual owned allocation, turns off requeue, and checks the observed GPU against the selected pattern. `--dry-run` belongs only to the separate batch submission path; the batch launcher rejects `dev`. Generic mount launchers do not run this selected rehearsal pipeline.

## What runs

1. Host compatibility check, two-world/ten-control smoke, unchanged parent export, and fresh original 64 randomized plus one nominal seed-10 floor audits.
2. A frozen parent probe in a fresh process: 2048 worlds, seed 10, **80/10/10 diagnostic starts**, original termination rules, first-episode scoring, at most 750 global controls and a 900-second phase cap. All batch work still counts.
3. A fresh full-native continuation from actual PPO2500 for **250 PPO updates** with `floor_rehearsal_20_10_70_v1`, 2048 environments, rollout length 32, seed 10 and saves every 10 updates. No new BC or teacher actions. The v2 foot objective and controller stay unchanged. Input LR state is restored; normal adaptive PPO may change its value during learning.
4. Candidate export/native checks, the same frozen **80/10/10** probe, then original 64+1 floor audits for each seed 10 and 11. Both probes require intact source/configuration/numerical/accounting/frozen-state evidence; **neither requires a positive compatibility count**.

Independent terminal verification confirmed **PPO2750 / BC2000**, including 250 genuine rehearsal updates. Actual counters and lineage determine completion, not checkpoint filenames. The parent probe uses the independently verified input. The candidate probe checks trainer-sidecar consistency against the full frozen native state; independent candidate tensor/export verification follows terminal collection. These are separate evidence stages.

Read the floor acquisition/contact/stability results alongside near-goal retention and per-stage training exposure. Better near-goal return alone is not floor recovery. The unchanged v2 training objective terminates at first original physical/readiness eligibility and awards the existing completion bonus only with the required ground-foot dwell. It adds no deployment foot-position gate, ALIGN or delayed confirmation.

This research selection retained the original ABI1/direct neutral-handoff endpoint. Its floor-regressed candidate was not promoted to controller qualification. The released PPO2000 actor and optional ABI3 yaw-feedback controller have separate [qualification evidence](evidence/split_mount_v1/QUALIFICATION.md). Preserve exported JSON bytes exactly; keep later qualification evidence separate.

## If interrupted

This initial-study launcher accepts **only the verified near-goal PPO2500 input** and performs one explicitly authorized profile transition. It does not accept an intermediate rehearsal checkpoint. Subsequent recovery needs independently checked saved native state, separately selected remaining updates and the trainer's **exact saved rehearsal profile** resume path, without repeating the initial transition flags.

Checkpoint saves retain native, matching proof and exposure files plus a last-written receipt naming their hashes. Each file is atomic; the group is not one atomic transaction. A missing receipt requires inspection of the saved files. There is no automatic retry, requeue, stage advancement or profile sweep.
