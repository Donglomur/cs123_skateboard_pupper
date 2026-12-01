# Near-goal acquisition study

This is a separately selected acquisition experiment. The earlier
`ground_landing_v2` profile and its negative calibration result remain unchanged.
The new question is whether 500 PPO updates with more near-goal starts can learn
the existing first-event foot objective while retaining floor mounting.

The profile `near_goal_80_10_10_v1` selects the existing free-board reset labels
0, 1, and 2 with probabilities 0.8, 0.1, and 0.1. Reset poses, board physics,
objective targets, 10 mm/1 s foot condition, physical/readiness conditions,
observations, actions, and controller behavior are unchanged. Reset-profile
provenance records legacy2000 plus new500 updates; inherited BC remains2000.

One job requests one GPU, four CPUs, 16 GiB, and 60 minutes on `owners,gpu`, with
the seven discovered GPU features. There is no automatic retry, requeue, duplicate
job, excluded-node list, dependency installation, or pending durable RUN folder.
The existing image/environment are read only. Host supervision supports Python
3.6 and passes a safe `--help` check before acquiring a cache or launching GPU work.

The fixed pipeline is:

1. Two-world, ten-control native smoke with explicit objective/profile migration.
2. Input actor export and the original64 randomized +1 nominal seed10 audits.
3. A separate frozen stochastic **parent probe**: 2048 worlds, seed10, the new
   80/10/10 profile, and at most750 global controls. Original v1 termination makes
   the before/after probes comparable. Score first episodes only; count all batch
   inference and physics, including unscored work after a world's first reset.
4. A valid parent probe permits a **fresh process** from the pinned original
   actual2000 native input for500 additional PPO updates with the exact v2
   objective and explicit reset profile. Save every10 updates; preserve full
   optimizer, critic, normalizer, distribution, LR, and native update ancestry.
5. Verify final actual2500/BC2000/17Adam50000/common80000 native proof, durable
   checkpoint copy, reset-profile ancestry, and exported actor.
6. Run the same frozen **candidate probe** in another fresh process, then original
   final64+1 seed10 and separate informative64+1 seed11 floor audits.

Both probes require complete source, checkpoint, configuration, numerical,
first-episode accounting, nonempty reset-label, and frozen-state proofs.
**Neither probe requires a positive compatible-event count.** Compatibility rates
and exposure diagnostics measure learning; they do not open a deployment gate.
The previous study's positivity gate is not edited or reinterpreted.

Each probe has a900-second phase cap, including startup and a5-second termination
reserve. Unfinished subprocesses receive TERM at895 seconds, then KILL if needed.
Each report is bounded to32 MiB and each log to8 MiB; the durable report bundle is
bounded to128 MiB. The whole job remains capped at3600 seconds across every phase.
Timeout, incomplete proof, or a protocol/numerical/configuration error stops the
pipeline and archives available evidence. No thresholds or reset mixture change
automatically after a failure.

Probe artifacts are `parent_probe/probe.json`, `parent_probe_process.json`,
`parent_probe_gate.json`, and `parent_probe.log`, with corresponding `candidate`
names. `train/training_exposure.json` records reset/control exposure and100-update
windows. Completed native checkpoints are atomically copied to durable storage;
reports and proof sidecars are archived on completion, failure, or interruption.
Only completed training and all requested audits release this job's verified
cache owner. Interrupted or unproved failures retain it for terminal-state review.

The stage0 target of50% compatible first events and improvement over the parent,
plus physical≥58/64 and readiness≥61/64 on each floor audit seed, are development
milestones. Actual unchanged first-eligible controller handoffs to both v6/v13,
then both walking-entry chains, remain the functional endpoint. Protected tests
and physical robot motion are outside this job.

This launcher accepts the pinned initial native input only. A preempted training
checkpoint requires separately selected remaining work and the exact saved v2
objective/reset profile; the full-native trainer rejects omitted or changed
profiles. Native filename labels do not substitute for verified actual counts.
