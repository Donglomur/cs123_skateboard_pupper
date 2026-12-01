# Board-aware supervised initialization

This tool prepares a **candidate**, not a qualified mounting policy. It starts
from the complete actual500 PPO checkpoint, fits only its deterministic actor
mean to recorded closed-loop actions, and leaves the original reward, reset,
physics, success, failure and handoff criteria intact. Collection, fitting and
further PPO each require their own selected budgets. Implementing or inspecting
this tool does not perform any of them.

The actor remains 268 inputs (four oldest-first 67-value frames) and 12 outputs,
with Identity normalization and hidden widths 512/256/128, ELU activations and a
linear output. Neither phase nor elapsed time is added to its observations.
Targets are the **total actually issued, clipped HOME-relative actions**,
`a = (q_target - HOME) / 0.75`; a scripted residual or a legacy 960-value input
is not a valid label or observation.

## Source and dataset admission

The native source is the original `model_498.pt`, whose cumulative PPO counter
is 500; the filename/iteration label is not that counter. Its SHA256 is
`3abd1220d12755bb9755fd1b00e905b1548ed34a40355b3788ababee37e4a174`.
Use the unchanged canonical stage1 `train/policy.json`, SHA256
`6e4a87cfe0db24d0beaaeb1da6125bd3ab1762a85b1bd17606c23903d39a37a6`.
A floor-context re-export has a different hash and is not this input.

The source JSON was exported after loading native500: its per-load count is zero
and its source hash points to native500. Native500's saved per-load fields refer
to its earlier continuation. Admission checks this explicit mapping, cumulative
500, one-foot stage, exact native/JSON arrays and native contracts. It also checks
dataset limits against the pinned JSON action clamp.

The data loader accepts complete first-episode bridge trajectories with hash-bound
artifacts and the current 268-value observation cache. It verifies finite arrays,
history continuity, previous issued-action feedback, target mapping and the
original physical/guard/limit/saturation eligibility. Failed trajectories remain
recorded separately; eligible rows cannot be cherry-picked from failed trials.
Training and validation are assigned by entire trajectories before eligibility.
Seeds 1001, 1002 and 1003 remain reserved. A single passing case establishes only
feasibility, and a training-only manifest explicitly has no validation cohort.

Default invocation checks data and native state without constructing a model,
running a forward pass, stepping an optimizer or constructing a simulator:

```bash
uv run python -m skateboard.tools.initialize_board_mount_bc \
  --checkpoint /absolute/source/model_498.pt \
  --checkpoint-sha256 3abd1220d12755bb9755fd1b00e905b1548ed34a40355b3788ababee37e4a174 \
  --policy /absolute/source/policy.json \
  --policy-sha256 6e4a87cfe0db24d0beaaeb1da6125bd3ab1762a85b1bd17606c23903d39a37a6 \
  --dataset-manifest /absolute/dataset/manifest.json \
  --dataset-manifest-sha256 SELECTED_MANIFEST_SHA256
```

Only an explicitly selected fit adds `--fit --output-dir NEW_DIRECTORY --steps N
--batch-size N --learning-rate RATE --seed DEVELOPMENT_SEED`. `--device` defaults
to CPU. Each supervised step samples one batch from the prefix and one from the
actual500 suffix, with equal MSE weight; `--batch-size` is **per group**. The report
counts all `2 × batch_size × steps` training presentations. This fixed final
checkpoint is not chosen by validation loss. The tool does not resume a partially
completed BC fit or support a second BC initialization in the same lineage.

## Native state and provenance

The fitting model is an independent copy of the mean MLP. A separate Adam owns
only those parameters. After fitting, precisely eight mean-weight/bias tensors
are replaced in a deep copy of the **full** native source. Critic weights and
normalizer, actor distribution parameters, every PPO Adam moment/group/counter,
adaptive learning rate, native iteration and environment metadata are retained
exactly, verified by a deterministic tensor/content digest and serialization
round trip. Identity actor normalization has no fitted state.

Preserving PPO Adam is the chosen minimal intervention. Its actor moments may
be stale after BC; that is explicitly recorded. Resetting those moments would be
a different intervention with different optimizer counters and is not performed.

Training-state schema2 adds a supervised ancestry record, separate BC optimizer
counts, and `last_update_method`. It retains PPO500 and zero PPO updates since
load, `policy_stage=one_foot_fixed`, contract4, and mount-skill schema3. It records
source checkpoint, dataset, manifest, fitting configuration and initializer-source
hashes. Status is `behavior_cloned_candidate_unaudited`; hardware qualification
is false. Loading old schema1 checkpoints remains supported. A subsequent real
PPO update advances the PPO count/stage in the native runner and retains BC
ancestry. Loading into a floor environment alone does not promote the policy.

Outputs are `model_bc.pt`, `policy.json` and `report.json` in a fresh directory.
The report includes fixed-budget supervised steps, sample exposure, source hashes,
frozen-state digest, offline reconstruction error and native/JSON forward parity.
The standalone JSON keeps the pinned physical and observation/action metadata.
It remains a partial-stage policy until actual subsequent learning and audits
justify the later stage; low reconstruction error does not provide that evidence.

## Immutable Sherlock integration proposal

1. Combine the reviewed collector, this initializer and schema2 runner changes
   with the current repository base. Create a new source archive, listing every
   file and SHA256 in `source-manifest.json`; freeze its archive hash. Use the
   existing container/environment read-only. Keep original500 and final1000
   baseline artifacts unchanged.
2. After a separately selected collection budget, put the frozen collector's
   complete NPZ/manifest, including rejected trials and preassigned split, in a
   new durable dataset directory. Copy the exact canonical500 JSON alongside its
   native checkpoint. Bind all input hashes in the job registration before fit.
3. Run the initializer's default inspection against those files. With an explicit
   fitting-budget selection, run exactly that budget in a fresh phase directory;
   atomically archive all output files and hashes even if fitting fails. This
   supervised phase constructs no physics environment and reports zero PPO.
4. Audit the BC actor alone using unchanged first-episode floor criteria. Record
   failures and stopped/aliased prefix transitions. A later PPO phase uses the
   new immutable source archive,
   `--checkpoint model_bc.pt` and its hash, selected stage/budget/seeds. The native
   loader restores the complete preserved PPO state and supervised ancestry.
   Existing input/output stage audits and their original criteria remain in force.
5. Retain the already completed unchanged500→1000 floor continuation as the
   control from the same starting checkpoint. BC plus any further500 PPO also
   consumed demonstrations and supervised exposures; it is not a fewer-update
   or faster-training comparison. Full free-board floor mounting and both actual
   rider handoffs are still required before claiming the original goal.

The unchanged submission interface remains the ordinary PPO path. An explicitly
opted-in combined pipeline may preregister collection, minimum eligible train and
validation counts, supervised budget, actor audits and further PPO in one bounded
allocation. Each phase still needs its own immutable inputs, fresh outputs,
accounting and durable archive. Advancement then follows the preregistered gates;
an unspecified next phase remains a separate research decision. The standalone
initializer itself never submits or starts PPO.

## Limitation that needs a closed-loop discriminator

Four frames cover only 60 ms from oldest to newest. Near a stationary scripted
alignment hold, nearly identical observations can precede a clock-triggered
change in the teacher action. A deterministic phase-free actor may average those
labels or remain in the hold. Whole-trajectory validation MSE cannot establish
that it will leave the hold under its own feedback. The discriminating experiment
is an actor-only rollout from the original floor reset distribution, with the
original horizon and criteria, examining the transition and retained mount
separately. It must use current issued-action feedback and no scripted prefix,
clock input, substituted easier start or discarded failed states. No outcome of
that experiment is assumed by the initializer.

## Preparation checks

Focused tests use pure schema and CLI mocks plus small tensor serialization
fixtures. They do not construct networks, run forwards, fit parameters or step
physics. Run these with `--noconftest` to avoid the repository's simulator fixture:

```bash
uv run pytest --noconftest tests/test_board_aware_bc_provenance.py \
  tests/test_board_mount_bc_initializer.py tests/test_board_mount_bc_data.py
```

Those checks establish admission/provenance behavior only. Real fitting, export
parity, full runner restoration and closed-loop performance require their own
selected execution and evidence.
