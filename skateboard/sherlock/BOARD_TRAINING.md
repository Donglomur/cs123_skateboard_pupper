# Board-aware mount training on Sherlock

Each submission runs one curriculum stage on one A40/L40S GPU, with 4 CPUs,
16 GB RAM and a 60-minute cap. It performs a smoke test, matched input/output
audits and checkpointed training. The cap does not guarantee completion.
No stage advances or requeues automatically. These are simulation jobs;
their results do not authorize robot motion or establish rider handoff.

## Package locally

Use Python 3.10+ and Git; packaging imports no simulator dependencies. Set the
checkout path and choose a new simple name containing letters, digits or dashes:

```bash
MOUNT_REPO=/absolute/path/to/cs123_skateboard_pupper
MOUNT_NAME=board-aware-20261201-example
MOUNT_SNAPSHOT="$(dirname "$MOUNT_REPO")/$MOUNT_NAME"
python3 "$MOUNT_REPO/skateboard/tools/package_mount_source.py" \
  --source "$MOUNT_REPO" --destination "$MOUNT_SNAPSHOT"
```

This creates the snapshot directory, `$MOUNT_SNAPSHOT.tar.gz`, and a
`$MOUNT_SNAPSHOT.tar.gz.json` receipt containing `archive_sha256`. Existing outputs
are refused. The default includes tracked **working-tree contents**, including
tracked edits; Git revision/status and every file hash are recorded. Add
`--include-untracked` deliberately when new nonignored files must be included.
Ignored untracked environments/caches remain excluded. Internal file symlinks are
materialized; external links, non-files, changing sources and output paths inside
the checkout are rejected. Keep the completed package unchanged.

## Transfer the package and its matching launchers

These commands assume the SSH alias `sherlock` already works. Source inputs live
in persistent HOME storage; runtime I/O goes to SCRATCH. Copy both shell scripts
from the **snapshot**, since the job checks the submitted batch file against the
archive byte for byte:

```bash
ssh sherlock 'mkdir -p "$HOME/pupper-board-inputs"'
ssh sherlock "mkdir 'pupper-board-inputs/$MOUNT_NAME'"
scp "$MOUNT_SNAPSHOT.tar.gz" "$MOUNT_SNAPSHOT.tar.gz.json" \
  "$MOUNT_SNAPSHOT/skateboard/sherlock/submit_board_mount.sh" \
  "$MOUNT_SNAPSHOT/skateboard/sherlock/board_mount.sbatch" \
  "sherlock:pupper-board-inputs/$MOUNT_NAME/"
ssh sherlock
```

The second command refuses an existing input directory. Use a fresh name for
every changed source package; preserve previous evidence.

## Submit one stage

On Sherlock, set the same package name and use the existing container/environment.
No software installation is performed. `SCRATCH`, `GROUP_HOME` and `USER` must
already be defined by Sherlock:

```bash
MOUNT_NAME=board-aware-20261201-example
MOUNT_INPUT="$HOME/pupper-board-inputs/$MOUNT_NAME"
: "${SCRATCH:?}" "${GROUP_HOME:?}" "${USER:?}"
export MOUNT_IMAGE="$SCRATCH/skate/pytorch.sif"
export MOUNT_ENVIRONMENT="$SCRATCH/skate/venv_c"
MOUNT_SOURCE_ARCHIVE="$MOUNT_INPUT/$MOUNT_NAME.tar.gz"
MOUNT_SOURCE_SHA=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["archive_sha256"])' \
  "$MOUNT_INPUT/$MOUNT_NAME.tar.gz.json")
bash "$MOUNT_INPUT/submit_board_mount.sh" \
  --source-archive "$MOUNT_SOURCE_ARCHIVE" --source-sha256 "$MOUNT_SOURCE_SHA" \
  --stage settle_fixed --iterations 500 --num-envs 2048 --seed 10 --save-interval 50 \
  --partition gpu \
  --output-root "$SCRATCH/pupper_board_mount" \
  --archive-root "$GROUP_HOME/$USER/pupper_board_mount/results" \
  --dry-run
```

Remove `--dry-run` to submit once. To opt into checkpointed preemption, change
`--partition gpu` to `--partition owners,gpu`; this campaign uses that option.
Do not duplicate a pending job. Inspect `squeue -j JOB_ID` no more often than once
per minute. Large logs stay in the printed scratch run directory; completed
checkpoints, reports and status are retained under the printed durable directory.
SCRATCH, including the reused environment, is subject to the cluster's purge policy.

Fresh `settle_fixed` jobs initialize and audit a constant-SKATE comparator.
Later stages require a board-aware checkpoint. Stages are `settle_fixed`,
`one_foot_fixed`, `floor_fixed`, then `floor_free`; only the last tests full-floor
mounting with a free board. An optional `--easier-start-fraction 0.2` mixes earlier
starts during later-stage training; audits always evaluate the declared stage.

## Review or resume

`status.json` distinguishes completed training from successful audits.
A completed physical audit FAIL returns exit code 1 while preserving the result.
`stage_gate.json` records a development diagnostic: at least 58/64 strict retained
trials, zero joint-limit trials, no trial above 5% torque saturation, and nominal
physical PASS. Review those reports before selecting another stage; this gate
does not qualify full mounting, rider handoff or hardware deployment.

After preemption or a time limit, choose an exact completed checkpoint from the
**durable** run's `checkpoints/` directory. Submit a fresh run with the desired
**additional** iterations, rather than repeating the original workload:

```bash
MOUNT_RESUME=/absolute/path/to/previous/durable/run/checkpoints/model_450.pt
MOUNT_RESUME_SHA=$(python3 -c 'import hashlib,pathlib,sys; print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())' "$MOUNT_RESUME")
bash "$MOUNT_INPUT/submit_board_mount.sh" \
  --source-archive "$MOUNT_SOURCE_ARCHIVE" --source-sha256 "$MOUNT_SOURCE_SHA" \
  --stage settle_fixed --iterations 50 --num-envs 2048 --seed 10 --save-interval 50 \
  --checkpoint "$MOUNT_RESUME" --checkpoint-sha256 "$MOUNT_RESUME_SHA" \
  --partition owners,gpu
```

Use the same explicit source package for a same-code resume. Changed code needs
a new package. Checkpoint loaders validate the board-aware observation/action
contract; legacy mount/reference policies are not interchangeable inputs.
