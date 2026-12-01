# Optional readiness training objective

This optional objective trains the finishing pose needed by the rider guard.
Source checks do not qualify a policy or establish controller handoff success.
The historical training recipe remains the default. Registered task and audit
configurations, physical acceptance, and controller guards are unchanged.

The local `skateboard/tools/train_board_mount.py` entrypoint accepts the paired
options `--readiness-objective --readiness-pose-lambda <explicit coefficient>`.
No coefficient is supplied by default. Finite values in `[0,11)`
are accepted; explicit zero enables the stronger termination without shaping.
The Sherlock launcher forwards both options to training and its same-batch
ten-control smoke check of the exact input checkpoint. That check validates the
live dual-dwell term and records zero PPO updates. Exports and audits receive no
objective flags. Launcher readiness mode requires `floor_free`, an exact
checkpoint, and no BC bootstrap. Without these flags, the original curriculum
stages, fresh smoke, resource defaults and BC bootstrap behavior remain intact.
The local training entrypoint also requires the pair explicitly.

The recorded v9 development study selected lambda 2.0 and 500 additional PPO
updates from its verified PPO1500 checkpoint, retaining BC2000 without new BC.
Its separate immutable registration binds source, inputs, resources and audits;
these study settings are not defaults or a qualification claim. The generic
launcher keeps its input and final 64+1 audit pairs at the chosen seed; additional
development replication is a separately registered evaluation.

The training-only success term retains the `mount_success` key and runs after
the existing measured hard-limit failures. It requires both uninterrupted
physical stability for 1.5 seconds and rider readiness for 1 second. Current
failure vetoes both timers and the existing +50 completion bonus. Readiness
uses true simulation buffers: absolute upright tilt ≤0.35, angular speed ≤0.5,
maximum joint speed ≤1, maximum error from the canonical rider pose ≤0.25, and
all four geometry-qualified supports. v6 and v13 share that pose. Timers reset
only for selected environments. Operator freshness and L1 are controller checks.

Optional shaping is `lambda * stable * exp(-(max_abs_q_error / 0.25)^2)`.
It is bounded and applies only within the existing physical goal. The current
dense upper bound remains below +50 because `0.02*(14+lambda)/(1-0.99)<50`.
This reward bound does not prove learning or eliminate local optima. The new
maximum-error term can trade pose correction against support stability.

`run.json` records the explicitly configured objective. Native checkpoints and
both export paths carry separate `board_mount_readiness` metadata with the
versioned recipe, coefficient, exact thresholds, source checkpoint, and last
objective actually applied by PPO. Existing PPO and BC counts remain owned by
the original runner. Selecting a recipe does not relabel old actor updates.
Legacy checkpoints may transfer into this explicitly selected objective. Full
resume of a readiness checkpoint requires the same explicit recipe and lambda;
changing that recipe is intentionally unsupported until separately designed.
Actor-only export preserves the saved recipe without installing training terms.

No observation refresh, random draw, forward, or physics step is added. Derived
transforms at the training termination point can be one physics substep old;
unchanged free-board physical/readiness audits and both actual controller chains
remain necessary. Source and tensor-only tests establish wiring, not performance.
