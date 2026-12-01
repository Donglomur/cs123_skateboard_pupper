# Selected first-event ground-foot study

This isolated profile resumes the pinned actual PPO2000/BC2000 native checkpoint.
The generic `skateboard/sherlock` product launchers retain their original behavior.
`selection.json` records the root-selected experiment; `recipe.json` freezes the
exact pure-source v1 and v2 objective dictionaries for calibration validation.

The job requests one GPU, four CPUs, 16 GiB, and 60 minutes on `owners,gpu`, with
the seven discovered GPU SKUs in the submit script. Checkpointed preemption is
accepted. There is no exclusion list, automatic requeue, retry, or parallel copy.
The existing container and Python environment are mounted read only. All source
extraction and simulator work occur within the Slurm allocation.

The host supervisor and shell-embedded Python support Sherlock's Python 3.6.
After source verification, a safe supervisor `--help` check compiles/imports it
before acquiring a cache or launching GPU work. Training and calibration still
use the unchanged container Python. The help output is archived as
`host-runtime-help.txt`; this check performs no model or subprocess execution.

The pipeline is:

1. Load the full native input for a two-world, ten-control v2 smoke. This checks
   finite runtime wiring and migration; it does not establish landing feasibility.
2. Export the input actor and run the original 64 randomized plus one nominal
   seed10 physical/readiness audits, with additional foot telemetry.
3. Run a **separate process** for the frozen stochastic calibration: 2048 worlds,
   seed10, the existing 0.2 easier-start mixture, and at most 750 global controls.
   Score only each world's first physical episode; count all batch work, including
   postreset rows that do not contribute to calibration results.
4. Independently validate the calibration report, exact recipes, frozen-state
   digests, complete work counts, and nonempty initial reset labels 0, 1, and 2.
   Zero protocol/configuration/numerical errors and at least one compatible stage0
   first event are required. A clean negative is archived and stops before PPO.
5. Only after PASS, start a fresh process from the original native input for 500
   additional PPO updates. Explicit v1-to-v2 migration, save10, 2048 worlds,
   seed10, easier0.2, full optimizer/normalizer state, and unchanged BC2000 apply.
6. Verify the final native checkpoint's durable copy, then run the unchanged
   final64+1 seed10 and separate informative64+1 seed11 audits. Foot telemetry
   does not change their verdicts or the existing diagnostic stage gate.

The calibration wrapper reserves five seconds of its 900-second phase cap for
termination: an unfinished subprocess receives TERM at 895 seconds, then KILL if
necessary. Timeout, nonzero subprocess exit, malformed proof, or remaining child
processes forbid training. The log is bounded to 8 MiB; the report to 16 MiB.
The whole job remains limited to 60 minutes, including smoke, compilation,
calibration, learning, and audits. The request is a maximum, not a completion ETA.

Calibration artifacts are `calibration/calibration.json`, `calibration.log`,
`calibration_process.json`, and `calibration_gate.json`. They are included in the
durable artifact manifest along with input/final audits and completed native
checkpoints. A clean negative has status `calibration_negative`, step
`calibration_complete_no_training`, exit0, and no train/final-audit outputs.
Errors or interruptions preserve the existing cache owner lock. Only a verified
clean negative or completed training/audits release this job's exact cache owner.

No durable RUN directory is created while the job is pending. Source and native
hashes are checked before staging and again at their relevant phase boundaries.
The submitted batch must match the same file inside the fully manifested source
archive. Dry run validates inputs and prints one command without creating files.

This initial-study launcher accepts only the selected v1 input. A preempted v2
checkpoint requires a separately selected fresh continuation with the exact v2
recipe; the trainer supports full-native continuation, but this launcher never
silently changes its input or iteration budget. No rider handoff, walking,
protected evaluation, or physical robot motion is part of this profile. Improved
foot geometry is a diagnostic; the functional endpoint still requires the actual
controller flow with both v6 and v13.
