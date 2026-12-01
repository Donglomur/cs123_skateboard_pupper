# Initial floor rehearsal study

This isolated launcher prepares one explicitly selected continuation from a verified actual2500 near-goal native checkpoint. It does not choose a profile, update count, checkpoint or allocation. Existing studies remain unchanged.

A concrete root selection and SHA are required. Choose exactly one supported profile (`floor_rehearsal_10_10_80_v1` or `floor_rehearsal_20_10_70_v1`) and an explicit positive number N of additional PPO updates. There is no default N. Selection binds immutable source/entry bytes, input native and independent proof, actual counters/ancestry, resources, report limits and cumulative costs. `selection.py` is the executable validation contract; `selection.schema.json` documents the JSON structure.

The pipeline is: host compatibility check → two-world ten-control installation smoke → original input export and fresh64+nominal seed10 floor audits → frozen before probe → fresh full-native N-update continuation → native/export/sidecar checks → frozen after probe → original64+nominal floor audits on each seed10/11. Both probes use fixed80/10/10 diagnostic starts, originalv1 termination,2048 worlds, seed10 and at most750 controls. Their900-second caps and integrity-only gates remain fixed. The input export retains the parent's near-goal profile; smoke transition metadata never changes its policy JSON.

This launcher is **initial-only**: input actualPPO2500/BC2000,17Adam states at50000, common80000, and verified near-goal ancestry. It does not admit an intermediate rehearsal checkpoint. A later preemption recovery requires a separate root selection and independently checked native through the trainer's exact-profile resume path; this launcher does not retry, resume or requeue itself. Do not repeat the initial transition flags on that separate resume.

## Launch paths

Batch submission and attended dev execution are separate entry points. In the following examples, paths and SHA refer to a fully populated, independently admitted selection, not a supplied example or template:

```bash
bash submit_batch.sh --selection /absolute/root_selection.json --selection-sha256 SHA --dry-run
bash submit_batch.sh --selection /absolute/root_selection.json --selection-sha256 SHA
```

The batch path rejects `dev`, renders selected resources explicitly and submits once with no requeue. Slurm may spool its batch script; the wrapper retains the original entry directory and verifies the actual submitted script bytes against the pinned entry hash. A pending submission creates only scratch preparation. Durable run storage is created inside the admitted allocation.

For attended dev, first obtain the allocation through the currently documented Sherlock interactive mechanism and keep its terminal attached. This script does not allocate, attach, detach, background or submit a dev job. **Invoke it with `exec` in the allocation shell itself**:

```bash
exec bash /absolute/floor_rehearsal_v1/launch_foreground.sh \
  --selection /absolute/root_selection.json --selection-sha256 SHA
```

An ordinary child `bash launch_foreground.sh` followed by an internal exec does not replace the outer allocation shell. The documented outer exec lets the allocation end when the foreground pipeline exits. `#SBATCH` comments are ignored when a script is run with Bash; they do not configure an interactive allocation.

Foreground admission verifies the environment names the current owned job, updates only that allocation to `Requeue=0`, and makes one startup scheduler query to verify ownership, selected partition/resources, `BatchFlag=0`, restart count0 and no requeue. Batch admission verifies its batch mode. The same observation is passed to the pipeline; it does not make another startup scheduler query. Query failure or mismatched admission stops before scientific phases.

Requested constraint and observed scheduler features are recorded separately. A `sh_dev` allocation may report `Features=(null)`; the launcher does not invent a matching feature constraint. The selected actual-GPU name pattern is checked against the observed CUDA device during the allocated container preflight. Requested and observed CPU/host-memory/GPU/time values, launch mode, job and actual step IDs are retained; an interactive `.batch` step is never assumed.

## Native proof and durable artifacts

Initial transition requires the pinned independent formal verification of the actual2500 input. Same-v2 training uses the explicit reset-profile transition flags and preserves the actor, critic, optimizer, distribution, normalizers, LR, BC and objective ancestry. The final actual count is2500+N; checkpoint filenames are not update counts.

The after probe uses the exact trainer sidecar path/SHA in `train/run.json.native_proof`, compares it with the actual full native frozen load, and labels this **trainer-sidecar consistency only**. Independent candidate tensor verification occurs after terminal collection. It is not a prerequisite that the running job could satisfy circularly with its own receipt. Probe validity, foot compatibility, physical audits and actual controller qualification are separate results.

Native checkpoints are archived every10 updates and at final save. Rehearsal saves additionally preserve matching proof and exposure JSON; the last-written metadata receipt names their hashes. Individual files are atomically replaced, not one atomic multi-file transaction. A missing metadata receipt means incomplete companion metadata; the native remains recoverable for later independently selected inspection. Exit traps preserve reports and actual completed work. Interrupted or unproved cache owners are retained until root verifies the old allocation is terminal; no automatic stale-lock removal or retry occurs.

Reports include selection, observed allocation admission, source inventory, phase timings, smoke, input/final exports, before/after probe reports/process/gate records, training exposure, final proof references, audits and artifact hashes. Success never marks hardware or controller handoff qualified. Protected evaluation and controller execution are outside this study.

## Resource identities and bounds

The host helpers use Python3.6 standard library only. Existing container/environment paths are read-only and installation is never attempted. The environment identity is SHA256 of UTF-8 canonical JSON (`sort_keys=True`, separators `(',', ':')`) containing `versions`, `python_version` and `distribution_records` from the runtime identity. GPU architecture and driver are recorded separately. An existing v13 `runtime.json.cache_identity` supplies those three fields for a later root selection without introducing a new benchmark.

For N selected updates, the upper bound is `65536*N + 3218270` actor **control** rows and `327680*N + 16091350` physics substeps, including two maximum probes, two-world ten-control smoke and three65-trial audit pairs. PPO optimization separately performs `20*N` minibatch optimizer steps. Actual phase, CPU, allocation, inference and physics counts must be recorded, including failed attempts; no measured performance claim follows from preparation tests.

The selected allocation wall cap is observed from Slurm, rather than inferred from a template. Probe JSON/log limits are32/8MiB and the durable report bundle limit is128MiB; native checkpoint storage is accounted separately. No automatic stage advancement, resource fallback, retry or autorequeue is implemented.
