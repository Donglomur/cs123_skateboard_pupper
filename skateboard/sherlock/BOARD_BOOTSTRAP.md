# Fixed-floor demonstration and BC bootstrap

This opt-in study runs inside one allocation. The ordinary 12-argument batch path
remains available. Bootstrap adds four explicit arguments: configuration path and
SHA-256, then canonical policy path and SHA-256. Supplying only some is an error.
No work starts merely because a dataset or policy is present in the environment.

The original `board_bootstrap.study.json` retains the 32-world seed-20 study.
The selected follow-up is `board_bootstrap_expanded.study.json`: 256 worlds at
seed 21, with train IDs 0–191 and held-out IDs 192–255 assigned before collection.
It does not pool the earlier 32 trajectories. Only these two explicit profiles
are accepted. Both request one GPU, four CPUs, 16 GB RAM and 60 minutes on the
declared 24 GB-or-larger Ampere/Lovelace/Hopper
GPU classes. The earlier 45-minute proposal was increased because new phase caps
sum to 20 minutes, prior 500-update PPO took about 23 minutes, and audit pairs and
startup need additional time. No padding or automatic retries are performed.

The source archive must include the collector, its portable template, unchanged
teacher NPZ, native/export verification document, BC initializer/data adapter and
provenance validator. The exhaustive package manifest binds their exact bytes.
The teacher asset contributes only its first 328 control targets; it never runs
inside PPO or the BC-only/final learned-policy audits.

## Execution and gates

1. Copy the canonical actual-500 native checkpoint and canonical one-foot JSON
   without re-exporting or changing their bytes. Native SHA is
   `3abd1220d12755bb9755fd1b00e905b1548ed34a40355b3788ababee37e4a174`;
   JSON SHA is `6e4a87cfe0db24d0beaaeb1da6125bd3ab1762a85b1bd17606c23903d39a37a6`.
   A target-context floor export is not this input. BC validates the legitimate
   native saved-451/since-49 versus canonical re-export source-500/since-0 fields.
2. Run one nominal GPU hybrid trajectory, seed 10, under a 300-second complete-child
   cap. It must pass strict physical retention and the readiness guard. Failure
   stops the study before randomized collection. This positive control replaces
   the baseline wrapper's extra smoke episode in bootstrap mode.
3. Collect the configured fixed-floor cohort under a 600-second cap: original
   32/seed-20 with IDs 0–23 training and 24–31 held out, or expanded 256/seed-21
   with IDs 0–191 training and 192–255 held out. These splits precede outcomes. Each first
   episode has at most 750 controls / 3750 physics steps. Only entire eligible
   trajectories enter BC; all rejected trajectories remain recorded. Require at
   least eight eligible training and two eligible held-out trajectories.
4. Run actor-mean-only BC for exactly 2000 updates, 512 samples **per group**,
   equal prefix/suffix loss, learning rate `1e-4`, seed 30, four threads on
   `cuda:0`, under a 300-second cap. That is 2,048,000 training sample presentations;
   offline reconstruction sample counts and export error are reported separately.
   The critic, actor standard deviation, normalizers, native iteration label and
   full PPO optimizer are preserved. Its moments may be stale after BC; that is
   the explicit selected initialization, not an optimizer reset.
5. Audit the BC JSON alone in the native fixed-floor environment: 64 randomized
   seed-10 trials plus one nominal seed-10 trial. A complete physical FAIL is a
   scientific result and permits the registered PPO phase. Missing reports,
   nonfinite data, failed hashes, export/admission errors or state-preservation
   failures stop dependent work.
   The BC report's `dataset_sha256` is the canonical full-manifest JSON digest;
   it is distinct from the raw manifest-file digest and each NPZ file digest.
   All three identities are checked, including both eligible and rejected NPZs.
6. Train 500 **additional actual PPO updates**, with 2048 environments, 32-step
   rollouts, seed 10, 20% easier starts, and durable checkpoints every 10 updates.
   Validate native counters and unchanged BC ancestry before final 64+1 audits.
   BC steps do not count as PPO or promote the policy out of its one-foot stage;
   actual fixed-floor PPO performs that stage transition. Never infer counts from
   `model_N.pt` filenames. Audits/PPO share the overall 60-minute allocation cap.

Physical success, readiness, dataset eligibility, BC reconstruction and PPO
performance remain separate results. No automatic floor-free advance or robot
qualification follows. Protected seeds 1001/1002/1003 remain unopened.

## Explicit invocation

After the owner has selected and frozen the complete source package, use the
matching launchers and configuration. These commands are a dry-run example;
the package name and source/config hashes must come from that exact package:

```bash
: "${SCRATCH:?}" "${GROUP_HOME:?}" "${USER:?}"
MOUNT_SOURCE_NAME=source-board-bootstrap-EXPLICIT
MOUNT_INPUT="$GROUP_HOME/$USER/pupper_board_mount/code/$MOUNT_SOURCE_NAME"
MOUNT_SOURCE_ARCHIVE="$SCRATCH/pupper_board_mount/sources/$MOUNT_SOURCE_NAME.tar.gz"
MOUNT_SOURCE_SHA=EXACT_ARCHIVE_SHA256
MOUNT_CONFIG="$MOUNT_INPUT/board_bootstrap_expanded.study.json"
MOUNT_CONFIG_SHA=$(python3 -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$MOUNT_CONFIG")
MOUNT_CANONICAL="$GROUP_HOME/$USER/pupper_board_mount/results/20261201T070848Z-one_foot_public_resume-93909"
bash "$MOUNT_INPUT/submit_board_mount.sh" \
  --source-archive "$MOUNT_SOURCE_ARCHIVE" --source-sha256 "$MOUNT_SOURCE_SHA" \
  --stage floor_fixed --iterations 500 --num-envs 2048 --seed 10 \
  --save-interval 10 --easier-start-fraction 0.2 --partition owners,gpu \
  --checkpoint "$MOUNT_CANONICAL/checkpoints/model_498.pt" \
  --checkpoint-sha256 3abd1220d12755bb9755fd1b00e905b1548ed34a40355b3788ababee37e4a174 \
  --bootstrap-config "$MOUNT_CONFIG" --bootstrap-config-sha256 "$MOUNT_CONFIG_SHA" \
  --canonical-policy "$MOUNT_CANONICAL/train/policy.json" \
  --canonical-policy-sha256 6e4a87cfe0db24d0beaaeb1da6125bd3ab1762a85b1bd17606c23903d39a37a6 \
  --dry-run
```

The owner checks predecessor termination, exclusive Warp-cache ownership and the
native checkpoint before removing `--dry-run`. Submission does not clear locks.
The future allocated container uses the existing read-only image/environment;
host-side validation uses Python 3.6-compatible stdlib APIs. No installation is
part of this workflow.

## Retention and preemption

Collection and BC write to SCRATCH. At every phase boundary, including handled
failures, completed artifacts are copied atomically to the durable run's
`bootstrap/` directory and hashed. The explicit bulk cap is 256 MiB, separate
from the existing 64 MiB small-report cap. It includes canonical inputs, both
eligible/rejected NPZ archives, registrations, manifests, BC native/JSON outputs,
and supervisor receipts. Missing space or an exceeded cap stops dependent work.

Raw child logs stay on SCRATCH while a child runs. After its process group has
stopped, one immutable snapshot of at most 4 MiB is retained durably per phase.
Large logs retain a byte head and tail; truncation, original size/hash and snapshot
hash are explicit. Original complete logs remain on SCRATCH. The supervisor
records whole-child wall time, reaped-child CPU time and exit/cleanup status.
Its process-group cleanup does not claim containment of deliberately escaped
sessions. Slurm remains the allocation-wide resource boundary.

There is no automatic requeue, stage advance or partial-BC resume. Handled TERM
or child failure preserves completed phase outputs and bounded logs; SIGKILL or
node loss can prevent the current phase's final copy. Earlier durable phases and
completed PPO checkpoints remain. The owner reviews terminal state, hashes and
native counters before deciding on a fresh run. A manually selected ordinary PPO
resume uses the existing 12-argument path and does not silently recollect or refit.
The closed-loop trajectory and simulator RNG state are not resumed exactly.

A completed scientific eligibility failure remains a failed study and starts no
BC/PPO. It can release its own exact cache-owner token only when typed terminal
status and every expected collection supervisor receipt prove all owned process
groups stopped, no BC/PPO started, and phase archival succeeded. Missing or
malformed receipts, runtime failures and interruptions retain the lock for owner
review. This does not clear a previous job's lock or release other owners.
