# Caster-board mounting: candidate and reproducible evidence

The included learned mount completes **walk → circle mount → final-frame hold →
square v19 ride** in the corrected nominal controller simulation. Two CPU
development cases passed with stock-cadence 520 Hz initialization and 52 Hz policy inference:
seed 43 with a neutral walking prefix, and seed 44 with a measured 0.110571 m
walking approach. Only seed 44 establishes the nonzero approach. Both held the
final stance for 3 s and rode for 10 s, travelling about 2.156 m.
No measured joint-limit crossing, shell collision, tipping, reset or
nonfinite state occurred in either complete case.

Sherlock job 54501596 also passed the full nominal seed-44 sequence on an NVIDIA
A40: a 0.110562 m approach, 3 s final hold and 10 s v19 ride covering 2.155070 m.
It used the same policy and frozen controller source. This is a GPU repeat of the
nominal seed-44 case, not a new seed or a robustness success-rate estimate. See
the [completed GPU evidence](release_evidence/gpu_qualification.json).

**Scope:** two CPU nominal passes plus one GPU nominal repeat using
source-transcribed software buttons, with independent startup-target and
encoder-coordinate checks. The model uses ideal IMU readings and a fixed motor
delay rounded to 8/520 s. Prepared seed 43 passed the parking envelope but failed
during mounting on both CPU and GPU, stopping at 20.962 s and 16.827 s respectively,
before hold or ride. CPU and CUDA produce different randomized worlds for the
same seed number; these are separate development draws. The GPU batch stopped
at that failure, so prepared seed 44 and all 16 protected cases were not run.
Prepared-placement robustness and physical gamepad/ROS/robot execution remain
unqualified. See the [CPU failure](release_evidence/prepared_development_failure.json)
and [GPU results](release_evidence/gpu_qualification.json). No robustness success
rate is claimed, and no real robot was actuated.
Earlier tests used a coarser initialization transcription; their unchanged
[historical evidence](release_evidence/historical_approximate_init.json) remains
separate. The corrected tests used the same selected policy bytes.
See [compact evidence](release_evidence/nominal_development.json), the
[release manifest](release_manifest.json), and the
[controller installation/operator runbook](CONTROLLER_RUNBOOK.md).
For the physical setup procedure and the limits of onboard sensing, see
[manual placement and hardware setup](MANUAL_SETUP.md).

The experimental [onboard feedback controller extension](deployment_feedback/README.md)
adds attitude correction and blocks riding after covered controller faults. It
requires updated controller software and a matching policy format. Its local simulation
results are documented separately; the selected policy below is unchanged.

The physical receipts retain their executed source hashes: controller sequence
`71915695…55da` and runtime `6ba115fd…7b43`, on upstream base `d2cb7d7`. The
reviewable source integrates upstream `c492fb3` and later formatting, typing and
loader-compatibility fixes. The formatting step preserved both controller ASTs;
the later typing edits are recorded separately and are not claimed to preserve
literal AST equality. The runtime file itself remains byte-identical. See the
[source revision chain](release_evidence/source_revision_provenance.json),
[format receipt](release_evidence/format_provenance.json) and
[typing receipt](release_evidence/introduced_type_fixes.json). These source-only
checks do not constitute another physical rollout.

## Included policy and interface

- Selected JSON: [`../policies/skate_mount_caster_residual_v2_policy.json`](../policies/skate_mount_caster_residual_v2_policy.json)
  — SHA256 `176dd31ecd9d8c8211b3a9351dc18a3d7deae7c00c31cd690297f3da7e6fbbf2`.
- Native checkpoint: [`release_inputs/residual_v2_model_0.pt`](release_inputs/residual_v2_model_0.pt)
  — SHA256 `aa0fbf5fad6d8c39791bdc4ff4032382786ae98cc76ffd8be8675ebff25b7872` (portable metadata copy).
- Riding: existing `skateboard/policies/split_caster1_steer_v19_max0.3_policy.json`
  — SHA256 `d8e0d211a744dd1381434c07b41655f0a4525e6dfac7e3065a0da3b7e1d73f85`.
- Motion: existing `src/mjlab/tasks/tracking/config/pupper/tricks/skate_mount.npz`
  — SHA256 `77ff9aa2d128295c94914167ab014f9cb0a18bd92b2d11a7d0e2f42ab7d74855`.

The mount is one **69→320→192→192→12 dense ELU network**, history 1. Inputs are
reference joints/velocities, reference orientation relative to the IMU, gyro,
measured joints/velocities and previous action. There are no camera, board-pose
or contact inputs. The board model has one front caster and the rear truck.

Circle runs the 15 s reference after the ordinary 2 s initialization and 2 s fade,
then continues its final frame. Square selects v19 when the operator judges the
mount ready; the robot has no board-contact interlock or automatic ride switch.
X selects walking. Actual configuration, installation and stop controls are
documented in the [runbook](CONTROLLER_RUNBOOK.md).

## Environment and public controller dependency

Run the following from this repository root. Use this revision's source and
lockfile, including `native_actor.py` and the updated native exporter. The tested
CPU environment was Python 3.12.13, Torch 2.9.0, NumPy 2.3.4, MuJoCo 3.10.0,
MuJoCo-Warp 3.10.0.2, Warp 1.14.0 and RSL-RL 5.4.0. `uv` resolves platform-specific
packages; the Linux `cpu` extra currently selects Torch 2.10.0+cpu. Retraining
across platforms is not a promise of identical weights or physics.

```bash
uv sync --locked --python 3.12
export CASTER_ROOT="$PWD"
export CASTER_RUNS="$(mktemp -d "${TMPDIR:-/tmp}/caster-reproduce.XXXXXX")"
export CASTER_STOCK="$(mktemp -d "${TMPDIR:-/tmp}/pupper-caster-stock.XXXXXX")"
git clone https://github.com/cs123-stanford/pupper_gait_deploy.git "$CASTER_STOCK"
git -C "$CASTER_STOCK" checkout --detach 70df56dd47e98195b7d51fe7ff7194a2581b0e0d
export PYTHONPATH="$CASTER_ROOT/src:$CASTER_ROOT"
export FORCE_CPU=1 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
```

The external walking policy and stock validator are **not redistributed** here.
Both are available at that exact public commit. Check them before using the
commands below:

```bash
uv run --locked python - <<'PY'
import hashlib, os
from pathlib import Path
stock = Path(os.environ["CASTER_STOCK"])
expected = {
    "policies/default_policy.json": "ecf3a4ab8ea392dccda64977faa29d813dadc0d6099ae3abff5f84cc57156712",
    "download_policy.py": "f69f3f82a93bb672282fc7012165b188fad188cc730ab4fe4f9741c5a9fce164",
}
for name, digest in expected.items():
    assert hashlib.sha256((stock / name).read_bytes()).hexdigest() == digest, name
print("Pinned public walking policy and validator verified")
PY
uv run --locked python "$CASTER_STOCK/download_policy.py" --validate-only \
  skateboard/policies/skate_mount_caster_residual_v2_policy.json
```

Stock validation and a temporary installer dry run passed for this exact JSON;
see [RUNBOOK_VALIDATION.json](RUNBOOK_VALIDATION.json). These checks do not launch
controllers or establish hardware readiness.

## Run the two nominal controller cases

These commands run the checked-out controller harness with the exported learned
network, without the encoder-teacher wrapper. Output directories must be new. The neutral case has
2184 controls; the approach case has 2236 controls. The latter uses a fixed
initial board offset of 0.12730 m, a 1 s command at 0.1 m/s, then 2 s settling. That
initial offset was calibrated in an earlier approximate-harness teacher
diagnostic; it is not an online board-position input or the desired final
parking offset.

```bash
uv run --locked python -m skateboard.caster_mount.controller_sequence \
  --mount-policy skateboard/policies/skate_mount_caster_residual_v2_policy.json \
  --walk-policy "$CASTER_STOCK/policies/default_policy.json" \
  --ride-policy skateboard/policies/split_caster1_steer_v19_max0.3_policy.json \
  --profile nominal --seed 43 --device cpu --control-hz 52 \
  --max-control-steps 2184 --output "$CASTER_RUNS/neutral_s43"

uv run --locked python -m skateboard.caster_mount.controller_sequence \
  --mount-policy skateboard/policies/skate_mount_caster_residual_v2_policy.json \
  --walk-policy "$CASTER_STOCK/policies/default_policy.json" \
  --ride-policy skateboard/policies/split_caster1_steer_v19_max0.3_policy.json \
  --profile nominal --seed 44 --device cpu --control-hz 52 \
  --walk-motion-seconds 1 --walk-speed 0.1 --walk-settle-seconds 2 \
  --board-start-x-offset 0.12730 --max-control-steps 2236 \
  --output "$CASTER_RUNS/approach_s44"
```

These commands use the corrected nominal-case arguments with the current
reviewable source. Review each new `report.json`,
including `pass`, `failure_reasons`, `approach_pass`
and `learned_goal_pass`. The neutral case intentionally has
`learned_goal_pass=false`, because it does not test a nonzero approach.
[evaluation_protocol.json](evaluation_protocol.json) retains the physical
criteria. The independent
[neutral](release_evidence/stock520_neutral_startup_audit.json) and
[approach](release_evidence/stock520_approach_startup_audit.json) audits check all
3120 initialization target updates per case and the command/physical coordinate
mapping. Nominal encoder bias was zero; nonzero-bias physical robustness is not
established by these two cases. Full traces/videos remain separate artifacts;
their hashes are recorded in the compact evidence.

The integrated source suite passed 160 tests after formatting and typing fixes.
A final teacher-source pin correction then passed its five targeted tests,
including acceptance of the actual teacher file and rejection of a changed gain.
Ruff, Pyright and ty checks passed on the changed source. Sherlock job 54500189
failed in the shell before ML execution because Bash rejected an empty array
under `set -u`; its [failure receipt](release_evidence/qualification_launcher_failure.json)
is retained. The corrected job 54501596 completed the nominal case and stopped
after the prepared-case failure. Its Slurm `FAILED` / exit 1 reflects that physical
development gate, with no runtime traceback. All 21 durable artifacts were
downloaded and SHA256-verified. The [GPU receipt](release_evidence/gpu_qualification.json)
records case costs and separate enclosing allocation accounting (203 s); the
batch did no training updates and establishes no broader qualification.

## How this policy was trained

This release uses **supervised behavioral cloning plus a learned encoder
residual**. It does not establish reverse-curriculum PPO success. The tested
PPO refinements at 50/100/250/367 updates failed their nominal raw evaluations
and were not selected. The original BC mount crossed a joint limit in the
continuous controller; whole-network distillation fixed that crossing but lost
balance later. Those negative results are retained in
[negative_results.json](release_evidence/negative_results.json).

1. `bootstrap.py` collected four nominal reference-following trajectories
   (3600 observations) and fit a 69→256→128→128→12 BC actor. Its normalizer
   was frozen at 2700 training observations; update 1700 was selected from 2000.
2. `limit_teacher.py` collected two 1040-row controller trajectories with the
   frozen BC plus an explicit measured-joint correction. Its fixed law uses
   margin 0.01 rad, lookahead 0.06 s, gain 2 and correction cap 0.05 rad.
3. `residual_distill.py` trained a 24→64→64→64→12 encoder-only correction on
   those 2080 rows, the original 3600 anchors and labelled mathematical q/qd
   perturbations. The perturbations are function samples, not physical
   trajectories or held-out physical tests. The BC, normalizer and std remained
   frozen. The two branches were compiled into the single dense release network;
   no external correction function runs at inference.

For each measured joint angle `q`, velocity `qd`, lower limit `lo` and upper
limit `hi`, the training teacher uses the following fixed correction in radians:

```text
d_lo = q - lo + 0.06 * min(qd, 0)
d_hi = hi - q - 0.06 * max(qd, 0)
delta_q = clip(2 * (max(0.01 - d_lo, 0) - max(0.01 - d_hi, 0)), -0.05, 0.05)
```

The learned residual fits `delta_q / 0.05`; compilation scales its output by
`0.05 / 0.75` before adding it to the frozen BC action. The model uses its
network weights at runtime, with the ordinary controller fades and clamps.

The second teacher trajectory physically mounted, held and rode, but **failed
the approach parking criterion**: X error −0.02729749018 m. Its failed result is preserved beside its data in a public report with portable
paths; the original report remains in the local provenance archive. It was admitted as function-training data,
not as a passed full sequence. The calibrated third teacher trajectory was not
used in this fit.

Residual training executed 20000 updates with 1024 samples each and selected
update 10600. Its proxy target was **not met**: maximum raw-action fit error
0.0225805 versus 0.002, with initial-reference/fade leakage 0.0028900. The later
corrected controller trials establish the nominal simulation result only.
Ten residual output channels remain exactly zero; only the front-right and back-left middle
joints receive learned corrections. See [residual_training.json](release_evidence/residual_training.json).

### Regenerate the original BC experiment

This executes four simulated reference trajectories and supervised fitting. It
is a new experiment requiring its own evaluation; use the archived original
checkpoint for the pinned residual recipe below.

```bash
uv run --locked python -m skateboard.caster_mount.bootstrap \
  --output "$CASTER_RUNS/bc_nominal_s44" --num-envs 2 --episodes 2 \
  --seed 44 --profile nominal --hold-s 3 --bc-steps 2000 \
  --batch-size 1024 --eval-every 100 --learning-rate 0.001 \
  --exploration-std 0.15 --target-max-action-error 0.01 \
  --validation-fraction 0.2 --minimum-teacher-passes 1 \
  --device cpu --max-seconds 600
```

### Refit the selected residual from exact archived inputs

The archive preserves five ML input files byte-for-byte: the original BC native
checkpoint, JSON, anchors and both actual teacher datasets. Its three adjacent
reports replace machine-specific paths with portable artifact names; numeric
results and qualification flags, including the failed parking result, are
unchanged. The [member manifest](release_inputs/training_inputs_v2.manifest.json)
records original and public hashes. [Metadata provenance](release_inputs/portability.json)
links the public copies to the retained local originals. The five ML input pins
are unchanged. The teacher-source gate accepts only explicitly reviewed source
hashes and records the original data-generating source separately from the
current source used in a new fit; see the source revision chain above.

```bash
export CASTER_INPUTS="$CASTER_RUNS/training_inputs"
uv run --locked python - <<'PY'
import hashlib, json, os, tarfile
from pathlib import Path
package = Path("skateboard/caster_mount/release_inputs")
archive = package / "training_inputs_v2.tar.gz"
assert hashlib.sha256(archive.read_bytes()).hexdigest() == "2f54b88a77a68a644c3bd1816547d02df9522bc722d1f610d9c815a45c214987"
out = Path(os.environ["CASTER_INPUTS"])
out.mkdir(parents=True, exist_ok=False)
with tarfile.open(archive, "r:gz") as bundle:
    bundle.extractall(out, filter="data")
manifest = json.loads((out / "input_manifest.json").read_text())
for item in manifest["files"]:
    data = (out / item["path"]).read_bytes()
    assert len(data) == item["bytes"]
    assert hashlib.sha256(data).hexdigest() == item["sha256"], item["path"]
print("Exact training inputs verified")
PY

uv run --locked python -m skateboard.caster_mount.residual_distill \
  --checkpoint "$CASTER_INPUTS/bc_cpu_nominal_fixed_s44/model_0.pt" \
  --template "$CASTER_INPUTS/bc_cpu_nominal_fixed_s44/policy.json" \
  --teacher-data "$CASTER_INPUTS/bc_limit_teacher_cpu_s43/teacher_data.npz" \
    "$CASTER_INPUTS/bc_limit_teacher_approach_cpu_s44/teacher_data.npz" \
  --anchor-data "$CASTER_INPUTS/bc_cpu_nominal_fixed_s44/teacher_data.npz" \
  --validator "$CASTER_STOCK/download_policy.py" \
  --max-updates 20000 --batch-size 1024 --max-cpu-seconds 600 \
  --learning-rate 0.001 --seed 4401 --augmentation-seed 4402 \
  --validation-seed 4403 --output "$CASTER_RUNS/residual_refit"
```

This fitter performs no physics and verifies the pinned input hashes before
training. It freezes the base only during residual fitting. **Vanilla
`train.py --bootstrap` PPO fine-tuning does not freeze the compiled base or its
cross-connections.** It is a separate intervention, not a continuation that
preserves this release's guarantees.

## Re-export the included native checkpoint

```bash
uv run --locked python -m mjlab.tasks.tracking.config.pupper.export_trick \
  --checkpoint skateboard/caster_mount/release_inputs/residual_v2_model_0.pt \
  --motion-file src/mjlab/tasks/tracking/config/pupper/tricks/skate_mount.npz \
  --name skate_mount --out "$CASTER_RUNS/reexported_policy.json"
uv run --locked python "$CASTER_STOCK/download_policy.py" \
  --validate-only "$CASTER_RUNS/reexported_policy.json"
```

The real native CLI, using original native checkpoint SHA256
`7fd6ff02b67d4170fef3309b0146b51bb2f07fb4fb56c63d8c63a57a7cea11fa`, passed
100 control steps / 500 physics steps of export parity
at maximum error 1.77×10⁻⁷. Its parsed JSON, network coefficients and metadata
matched the selected release exactly. Byte hashes differ because the CLI writes
compact JSON and the selected release is indented; use parsed-JSON equality for
that comparison. The public native checkpoint normalizes two metadata paths;
all 25 stored tensors and every non-path value match the tested original exactly,
including normalization and exploration std. The deployed JSON and motion bytes
are unchanged. This metadata-only comparison used no inference or physics; the
original CLI receipt remains the execution evidence. See
[portability verification](release_inputs/portability.json). This export check is
distinct from mounting performance. See
[native_export_cli.json](release_evidence/native_export_cli.json).

Release files contain no external walking/validator copies, full physical
traces, videos, internal PLAN, ledger or archived plans. Source and artifact
hashes are listed in [release_manifest.json](release_manifest.json).
