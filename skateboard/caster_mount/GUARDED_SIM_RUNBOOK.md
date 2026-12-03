# C++ guard plan and continuous mount-to-v19 simulation

This experiment connects the published button guard's actual C++ decisions to
the existing continuous simulation. It leaves `controller_sequence.py` and the
published deployment archive unchanged. The wrapper replaces only the router
class in its own Python process and restores the original binding afterward.

## Measured nominal result

The selected seed-44 CPU run **passed the complete guarded 44-second sequence**
with the original learned mount (`176dd31e…`) and frozen v19. The robot walked
0.110571 m, mounted, remained continuously ready for the four-second terminal
hold, and rode for ten seconds covering 2.156169 m. Left-foot deck-contact
fractions during riding were 100% and 98.08%. No measured joint-limit violation,
shell collision, tipping, reset or nonfinite state occurred.
The mount target is the project's split stance: left feet on the deck and right
feet on the floor.

The actual C++ plan rejected all 26 early Square levels from 29 to 29.5 seconds,
including after eligibility began at 29.153846 seconds. The simulator stayed in
mount mode until the fresh Square edge at 30 seconds. All 2,289 guard updates
matched the actual simulated controller mode, including the final stop. An
independent saved-trace audit recomputed the physical criteria and checked the
guard decisions against the full mode and phase trace.

The run used 2,288 controls, 22,880 physics steps and 1,976 policy inferences,
taking 130.13 seconds externally and 128.84 child CPU seconds. The optional
520 Hz joint-margin diagnostic measured minimum clearances of **11.24 mrad at
back-left joint 2** and **12.25 mrad at front-right joint 2**. See the compact
[validation record](guarded_sim_evidence/nominal44_cpu.json) for exact source,
policy, plan, report and audit hashes.

This is one nominal development case with simulated clock/services and
source-transcribed robot controllers. It is not a placement-tolerance or
success-rate estimate. Full prepared-condition robustness remains unqualified;
earlier full prepared cases failed during mounting. ROS execution, real gamepad
input and robot hardware remain untested. The guard checks elapsed time and
controller mode, not board contact or successful mounting.

The C++ driver verifies the archived adapter, header and fake-service sources.
It changes exactly one clock-function body in a temporary test copy, replacing
the steady clock with the simulation clock. Original and transformed hashes,
the exact replacement, compiler information and binary hash are recorded.
All joystick edges, eligibility decisions, service callbacks and e-stop logic
remain the shipped C++ code. Python does not implement a second guard.

## Selected schedule

| Event | Time | 52 Hz tick |
| --- | ---: | ---: |
| X activates walking | 0 s | 0 |
| Circle activates mounting | 7 s | 364 |
| First fake controller-manager confirmation of Circle | 7.115384615 s | 370 |
| Mount reaches its final reference frame | 26 s | 1352 |
| Early Square goes high | 29 s | 1508 |
| Early Square released after being held across eligibility | 29.5 s | 1534 |
| Fresh Square selects v19 | 30 s | 1560 |
| v19 initialization and fade finish | 34 s | 1768 |
| Stop after ten seconds of riding | 44 s | 2288 |

Controller-manager polling occurs on the first control tick at or after each
100 ms boundary. The first mount confirmation therefore occurs at tick 370,
rather than exactly 7.1 seconds. The required 22.02 seconds begins then. The
Square level held from tick 1508 through 1533 must remain consumed, even after
eligibility begins. Only the new edge at tick 1560 may request riding.

This uses four seconds of final mount hold and requires **2,288 controls,
22,880 physics steps and 1,976 policy inferences**. The final stop has no physics
step or policy inference. The older 2,236-control route is not this experiment.

## Build the plan without inference or physics

Complete the [environment and public controller setup](README.md#environment-and-public-controller-dependency)
first. It creates the repository environment and defines `CASTER_RUNS` and
`CASTER_STOCK`; the latter supplies the frozen walking JSON. Run from the
repository root with a C++14 host compiler available:

```bash
PYTHONPATH=src:. .venv/bin/python \
  -m skateboard.caster_mount.guard_plan \
  --archive skateboard/caster_mount/deployment_guard/caster_mount_button_guard_overlay.tar.gz \
  --output "$CASTER_RUNS/guard_plan/plan.json"
```

This compiles one host-only C++ driver and runs its fake-clock/service transcript.
It creates no environment and loads no neural network. Existing plan files are
preserved; use a new output path for a new plan.

Freeze its hash in a separate receipt before selecting the physical run:

```bash
.venv/bin/python - <<'PY'
import hashlib, json, os
from pathlib import Path
plan = Path(os.environ["CASTER_RUNS"]) / "guard_plan/plan.json"
selected = hashlib.sha256(plan.read_bytes()).hexdigest()
with plan.with_name("selection.json").open("x") as receipt:
    json.dump({"plan_sha256": selected, "experiment": "nominal44_44s_hold4"}, receipt)
    receipt.write("\n")
print(selected)
PY
```

## Separately selected physical experiment

The following is the full simulation command, not part of plan construction or
unit tests. Select its workload and candidate separately before executing it.
The initial example retains the original nominal mount and frozen v19:

Freeze the generated plan's SHA-256 in that experiment's recipe. Supply that
recorded value below; do not derive the expected hash from the input file at
launch time. Current driver, generator, archive and clock-binding identities are
also checked, so editing those sources requires a newly selected plan.
Compiler and temporary-build provenance can change a regenerated plan's digest;
use its newly frozen receipt rather than the recorded experiment's hash.

```bash
FORCE_CPU=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
PYTHONPATH=src:. .venv/bin/python \
  -m skateboard.caster_mount.guarded_sequence \
  --guard-plan "$CASTER_RUNS/guard_plan/plan.json" \
  --guard-plan-sha256 'REPLACE_WITH_SELECTED_PLAN_SHA256' \
  --mount-policy skateboard/policies/skate_mount_caster_residual_v2_policy.json \
  --walk-policy "$CASTER_STOCK/policies/default_policy.json" \
  --ride-policy skateboard/policies/split_caster1_steer_v19_max0.3_policy.json \
  --profile nominal --seed 44 --device cpu --control-hz 52 \
  --walk-motion-seconds 1 --walk-speed 0.1 --walk-settle-seconds 2 \
  --board-start-x-offset 0.12730 --mount-final-hold-seconds 4 \
  --ride-seconds 10 --ride-speed 0.2 --skip-triangle \
  --max-control-steps 2288 --record-joint-margin \
  --output "$CASTER_RUNS/guarded_nominal44"
```

The wrapper checks the actual router mode before and after every control against
the mode used in the precomputed C++ plan. Only C++-accepted requests reach the
underlying router. Missing, early, late, failed or unexpected switches invalidate
the run. This explicitly checks the plan's immediate successful service-response
assumption against actual simulator transitions; it does not measure ROS latency.

`report.json` retains the independent physical criteria. `guard_trace.json`
records actual mode correspondence and requested/accepted button levels.
`guarded_report.json` passes only when the complete guarded route, exact event
sequence, workload counters and independent physical qualification all pass.
No failed physical outcome is converted into a guard pass.

The guard verifies time and controller mode. It does not detect deck contact or
mount success. These tests do not establish a ROS build, real gamepad behavior,
installed robot configuration, actual service timing, or hardware reliability.
