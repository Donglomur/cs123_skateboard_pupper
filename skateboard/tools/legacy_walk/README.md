# Native walking evaluator setup

Walking entry uses the exact legacy 720-input actor with a persistent RTNeural
float32/Eigen model. Its numeric behavior differs from the NumPy and Torch
comparators; their earlier parity failures remain failures. There is no evaluator
fallback. The history, targets, gains and 50 Hz control cadence are unchanged.

From the repository root, with the simulator Python environment active and the
original `legacy_walk_policy.json` already available, run one explicit setup:

```sh
python -m skateboard.tools.legacy_walk.setup_native \
  --policy /path/to/legacy_walk_policy.json \
  --output /path/to/new-walking-backend
```

The output's parent directory must exist and the final directory must be new.
Setup performs no downloads or installation. It verifies the staged source
archive, uses the pinned compiler profile, builds once (120-second complete-child
limit), and parses one model for exactly 18 per-vector golden checks (30-second
complete-child limit). All 864 output bytes must match the saved reference.
Only success publishes `admission.json`. A failed attempt retains its diagnostics
and is never retried automatically. The output includes complete child CPU/wall
records. Setup requires NumPy already installed; ordinary preflight is stdlib-only.

Use the receipt for the separate simulator launch or read-only preflight:

```sh
PYTHONPATH="$PWD:$PWD/src" python skateboard/tools/button_mount.py \
  --entry-mode walking-preparation \
  --deploy-repo /path/to/companion \
  --rider /path/to/v6-or-v13.json \
  --walk-policy /path/to/legacy_walk_policy.json \
  --walk-backend /path/to/new-walking-backend/admission.json \
  --output /path/to/new-run --check
```

Replacing `--check` with `--buttons auto` runs the bounded preparation case.
Full `--entry-mode walking` additionally requires the genuine floor-free
`--mount` export; see [walking entry](../teleop_mount/README.md) for controller
and qualification limits. Successful evaluator setup does not establish a
successful mount, directional tracking or hardware operation. Walking entry
retains the last acknowledged HOME target through C++ HOLD, with actual measured
q validated separately. Preparation exit zero means terminal placement and
physical/effort compatibility before inference, not mount success. One audited
seed-10, 650-control case passed with only a 1.219 mm X margin; it stopped before
the next `prepare(650)`, first mount action or rider inference. The earlier
measured-q geometry failures, including the case with 75 extra HOME controls
before capture, remain preserved.
Direct adapter APIs and the nominal button flow keep measured-q startup defaults.

The initial supported reference profile is **Darwin 24.6.0, arm64, little-endian,
Apple clang 17.0.0 (clang-1700.0.13.5)** with the compiler and driver bytes pinned
in `native_sources/source_manifest.json`. Other compiler builds, OS versions,
architectures and Linux are unqualified and fail closed. Supporting another
profile requires an explicit reference review and numeric validation; editing a
receipt cannot grant that support. The selected upstream source revision is not
the deployed robot revision, which remains unknown.

The library hash is recorded for each local build rather than hardcoded from one
machine. Before loading, launch verifies source, setup/runtime code, local build,
host profile, exact ABI/arithmetic metadata, golden result and artifact hashes.
No compilation or native loading occurs with `--check`. Moving the checkout and
whole backend directory preserves relative proof references, provided all pinned
bytes and the host profile remain unchanged. Historical absolute paths inside
build logs are provenance only. To test actual relocation during setup, add
`--relocate-to /path/to/new-relocated-directory`; the built package, policy and
library are copied and verified there before the sole 18-call check. Paths with
spaces are supported. This receipt is reproducibility evidence, not an adversarial
attestation or a promise of cross-platform numeric equivalence.

The bundled archive contains 455 unchanged RTNeural/dependency files and the
matching xsimd license. Four unused ROS acquisition-context files are excluded;
their hashes and URLs remain in provenance. See
[`THIRD_PARTY_NOTICES.md`](native_sources/THIRD_PARTY_NOTICES.md) and the source
inventory for dependency pins, retained notices and fixture provenance. The
policy itself is not bundled or fetched. This command is a checkout tool; the
`mjlab` wheel does not install the `skateboard` tooling directory.
