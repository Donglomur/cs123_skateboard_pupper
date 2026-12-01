"""Initial-only rehearsal admission; Python 3.6 stdlib, no native imports.

This validates a concrete root selection and portable proof metadata. The
trainer/probe must still compare that proof with the actual loaded native.
"""
import hashlib
import json
import math
from pathlib import Path
import re

STUDY = "floor_rehearsal_v1"
NEAR_PROFILE = "near_goal_80_10_10_v1"
PROFILES = ("floor_rehearsal_10_10_80_v1", "floor_rehearsal_20_10_70_v1")
ENTRY_FILES = frozenset((
    "pipeline.sh", "pipeline_helpers.py", "study_runtime.py", "selection.py",
    "launch.py", "submit_batch.sh", "launch_foreground.sh", "batch.sbatch",
    "recipe.json", "diagnostic_recipe.json", "profiles.json", "source_bindings.json",
))
DIAGNOSTIC = dict(
    protocol="frozen_native_floor_rehearsal_probe_v1", reset_profile=NEAR_PROFILE,
    roles=["parent", "candidate"], worlds=2048, seed=10, max_global_controls=750,
    phase_cap_seconds_each=900, positive_event_requirement=False,
    parent_proof_kind="independent", candidate_proof_kind="trainer_sidecar",
    independent_candidate_verification_after_terminal=True,
)
AUDITS = dict(
    input=dict(seeds=[10], random_trials_each=64, nominal_trials_each=1,
               fresh_on_allocated_gpu=True),
    candidate=dict(seeds=[10, 11], random_trials_each=64, nominal_trials_each=1),
    protocol="original_full_floor_free_board", criteria_changed=False,
    protected_seeds_authorized=False, controller_qualification_in_this_job=False,
)
ANCESTRY = dict(
    checkpoint_sha256="78436047dff1296db83db8a09003ecbd3e6ab7fbb46314ed70f40629bcf847fd",
    proof_sha256="0fc5a1525e89a0c1698df94b3dec61bd06567aab7fa97b07fd24594dccbd9bd1",
)


def need(condition, message):
    if not condition:
        raise ValueError(message)


def exact(value, expected):
    if type(value) is not type(expected):
        return False
    if isinstance(expected, dict):
        return set(value) == set(expected) and all(exact(value[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        return len(value) == len(expected) and all(exact(a, b) for a, b in zip(value, expected))
    return value == expected


def keys(value, expected, name):
    need(type(value) is dict and set(value) == set(expected), "Wrong fields in " + name)


def sha(value, name):
    need(type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value), "Invalid SHA256: " + name)
    return value


def integer(value, name, minimum=0):
    need(type(value) is int and value >= minimum, "Invalid integer: " + name)
    return value


def path(value, name):
    need(type(value) is str and value.startswith("/")
         and not any(c in value for c in (":", ",", "\n", "\r", "\0")), "Unsafe absolute path: " + name)
    return value


def digest(filename):
    result = hashlib.sha256()
    with Path(filename).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def canonical_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def _pairs(items):
    value = {}
    for key, item in items:
        need(key not in value, "Duplicate JSON key: " + key)
        value[key] = item
    return value


def _constant(value):
    raise ValueError("Nonfinite JSON value: " + value)


def read_json(filename):
    return json.loads(Path(filename).read_text(), object_pairs_hook=_pairs, parse_constant=_constant)


def file_ref(value, name):
    keys(value, ("path", "sha256"), name)
    path(value["path"], name)
    sha(value["sha256"], name)


def profile(name):
    probabilities = {NEAR_PROFILE: [0.8, 0.1, 0.1], PROFILES[0]: [0.1, 0.1, 0.8],
                     PROFILES[1]: [0.2, 0.1, 0.7]}
    need(name in probabilities, "Unsupported reset profile")
    return dict(schema_version=1, name=name, reset_labels=[0, 1, 2],
                probabilities=probabilities[name], stage="floor_free", free_board=True,
                legacy_default_unchanged=True, explicit_profile_native_provenance=True,
                preempt_resume_requires_exact_profile=True,
                export_preserves_training_profile_without_modifying_evaluation_reset=True)


def validate_selection(value):
    keys(value, ("schema_version", "study", "status", "selection_id", "source", "input",
                 "training", "diagnostic", "audits", "execution", "storage", "budget",
                 "terminal_next_action"), "selection")
    need(exact(value["schema_version"], 1) and value["study"] == STUDY
         and value["status"] == "root_selected", "A concrete root-selected initial study is required")
    for field in ("selection_id", "terminal_next_action"):
        need(type(value[field]) is str and bool(value[field].strip()), "Missing " + field)
    source = value["source"]
    keys(source, ("archive", "manifest_sha256", "trainer_fingerprint", "probe_sha256",
                  "recipe_sha256", "profile_sha256", "entry_sha256"), "source")
    file_ref(source["archive"], "source archive")
    for field in ("manifest_sha256", "trainer_fingerprint", "probe_sha256", "recipe_sha256", "profile_sha256"):
        sha(source[field], field)
    pins = source["entry_sha256"]
    need(type(pins) is dict and ENTRY_FILES <= set(pins), "All source entry/helper bytes must be pinned")
    for filename, expected in pins.items():
        need(type(filename) is str and re.fullmatch(r"[A-Za-z0-9_.-]+", filename), "Unsafe entry pin name")
        sha(expected, filename)
    source_input = value["input"]
    keys(source_input, ("checkpoint", "independent_proof", "actual_ppo", "bc_steps", "adam_states",
                        "adam_steps_each", "common_controls", "training_profile", "native_iteration"), "input")
    for field in ("checkpoint", "independent_proof"):
        file_ref(source_input[field], field)
    need(source_input["checkpoint"]["path"].endswith(".pt"), "Input must be a native .pt checkpoint")
    for field, expected in dict(actual_ppo=2500, bc_steps=2000, adam_states=17,
                                adam_steps_each=50000, common_controls=80000,
                                training_profile=NEAR_PROFILE).items():
        need(exact(source_input[field], expected), "Initial-only input differs: " + field)
    integer(source_input["native_iteration"], "native iteration")
    train = value["training"]
    keys(train, ("profile", "additional_ppo_updates", "target_actual_ppo", "num_envs", "rollout_controls",
                 "seed", "save_interval", "easier_start_fraction", "bc_updates", "transition_authorized"), "training")
    need(train["profile"] in PROFILES, "One supported rehearsal profile must be selected")
    updates = integer(train["additional_ppo_updates"], "additional PPO updates", 1)
    for field, expected in dict(target_actual_ppo=2500 + updates, num_envs=2048,
                                rollout_controls=32, seed=10, save_interval=10,
                                easier_start_fraction=0, bc_updates=0, transition_authorized=True).items():
        need(exact(train[field], expected), "Training selection differs: " + field)
    need(source["profile_sha256"] == canonical_digest(profile(train["profile"])), "Selected profile hash differs")
    need(exact(value["diagnostic"], DIAGNOSTIC), "Fixed before/after diagnostic protocol changed")
    need(exact(value["audits"], AUDITS), "Fixed original audit protocol changed")
    execution = value["execution"]
    keys(execution, ("mode", "partition", "constraint", "actual_gpu_name_pattern", "gpus", "cpus",
                     "memory_mib", "wall_seconds", "requeue", "phase_limits", "image",
                     "environment_identity_sha256"), "execution")
    need(execution["mode"] in ("batch", "attended_dev"), "Unknown launch mode")
    need(type(execution["partition"]) is str and re.fullmatch(r"[A-Za-z0-9_,.-]+", execution["partition"]), "Invalid partition")
    if execution["mode"] == "attended_dev":
        need(execution["partition"] == "dev", "Attended mode requires dev")
    else:
        need("dev" not in execution["partition"].split(","), "dev is interactive only; batch submission is forbidden")
    constraint = execution["constraint"]
    need(constraint is None or type(constraint) is str and bool(re.fullmatch(r"[A-Za-z0-9_:|&().-]+", constraint)),
         "Invalid requested constraint")
    pattern = execution["actual_gpu_name_pattern"]
    need(type(pattern) is str and 0 < len(pattern) <= 256, "Actual GPU name pattern is required")
    re.compile(pattern)
    need(exact(execution["gpus"], 1) and execution["requeue"] is False, "Exactly one GPU and no requeue required")
    for field in ("cpus", "memory_mib", "wall_seconds"):
        integer(execution[field], field, 1)
    limits = execution["phase_limits"]
    keys(limits, ("probe_seconds_each",), "phase limits")
    need(exact(limits["probe_seconds_each"], 900), "Probe wall caps must remain 900 seconds")
    file_ref(execution["image"], "existing image")
    sha(execution["environment_identity_sha256"], "environment identity")
    storage = value["storage"]
    keys(storage, ("scratch_root", "durable_root", "environment_path", "cache_root", "report_limits"), "storage")
    for field in ("scratch_root", "durable_root", "environment_path", "cache_root"):
        path(storage[field], field)
    durable = Path(storage["durable_root"]).resolve()
    scratch = Path(storage["scratch_root"]).resolve()
    need(durable != scratch and scratch not in durable.parents, "Durable root must be outside scratch storage")
    limits = storage["report_limits"]
    keys(limits, ("probe_json_bytes", "probe_log_bytes", "durable_report_bytes"), "report limits")
    need(exact(limits, dict(probe_json_bytes=32 * 1024 ** 2, probe_log_bytes=8 * 1024 ** 2,
                           durable_report_bytes=128 * 1024 ** 2)), "Report limits differ from reviewed bounds")
    budget = value["budget"]
    keys(budget, ("prior_cost_evidence", "maximum_actor_control_rows", "maximum_physics_substeps",
                  "ppo_minibatch_optimizer_steps", "allocation_wall_seconds"), "budget")
    file_ref(budget["prior_cost_evidence"], "prior cost evidence")
    for field, expected in dict(maximum_actor_control_rows=65536 * updates + 3218270,
                                maximum_physics_substeps=327680 * updates + 16091350,
                                ppo_minibatch_optimizer_steps=20 * updates,
                                allocation_wall_seconds=execution["wall_seconds"]).items():
        need(exact(budget[field], expected), "Derived budget differs: " + field)
    return value


def verify_entry_bytes(value, directory=None):
    directory = Path(directory) if directory is not None else Path(__file__).resolve().parent
    for filename, expected in value["source"]["entry_sha256"].items():
        candidate = directory / filename
        need(candidate.is_file() and not candidate.is_symlink(), "Missing or symlinked entry file: " + filename)
        need(digest(candidate) == expected, "Source entry bytes differ: " + filename)
    need(digest(directory / "recipe.json") == value["source"]["recipe_sha256"], "Recipe bytes differ")
    profiles = read_json(directory / "profiles.json")
    for name in (NEAR_PROFILE,) + PROFILES:
        need(exact(profiles.get(name), profile(name)), "Frozen profile definition differs: " + name)
    bindings = read_json(directory / "source_bindings.json")
    need(bindings.get("final_source") is True
         and bindings.get("trainer_source_fingerprint") == value["source"]["trainer_fingerprint"]
         and bindings.get("probe_source_sha256") == value["source"]["probe_sha256"], "Source bindings are not final or differ")


def validate_input_proof(value, proof, recipe):
    """Fail early on portable proof metadata; never claim a fresh native load."""
    source_input = value["input"]
    checkpoint_sha = source_input["checkpoint"]["sha256"]
    need(type(proof) is dict and proof.get("verification") == "PASS"
         and proof.get("checkpoint_sha256") == checkpoint_sha
         and proof.get("proof_kind", "independent_native_inspection") == "independent_native_inspection",
         "Input needs an independent PASS proof for the selected checkpoint")
    for field, expected in dict(native_iteration=source_input["native_iteration"], final_common_step_counter=80000,
                                optimizer_parameter_states=17, critic_and_optimizer_all_finite=True,
                                trainer_sidecar_independently_matched=True).items():
        need(exact(proof.get(field), expected), "Independent input proof differs: " + field)
    steps = proof.get("optimizer_steps_after")
    need(type(steps) is list and len(steps) == 17
         and all(type(v) is float and math.isfinite(v) and v == 50000 for v in steps), "Independent Adam census differs")
    state = proof.get("native_training_state")
    need(type(state) is dict, "Missing native training state")
    for field, expected in dict(actor_updates_completed=2500, bc_optimizer_steps_completed=2000,
                                bc_optimizer_steps_since_load=0, curriculum_stage="floor_free",
                                policy_stage="floor_free", last_update_method="ppo").items():
        need(exact(state.get(field), expected), "Input training lineage differs: " + field)
    rates = proof.get("optimizer_learning_rates")
    need(type(rates) is list and rates and all(type(v) is float and math.isfinite(v) and v > 0
         and v == state.get("scheduler_learning_rate") for v in rates), "Optimizer/scheduler rate mismatch")
    readiness = proof.get("native_ground_landing_state")
    need(type(readiness) is dict and exact(readiness.get("schema_version"), 2)
         and exact(readiness.get("configured_objective"), recipe)
         and exact(readiness.get("last_ppo_objective"), recipe)
         and exact(readiness.get("objective_ppo_updates"), {
             "physical_legacy": 1500, "physical_and_rider_readiness_v1": 500,
             "physical_readiness_first_ground_landing_v2": 500})
         and exact(readiness.get("objective_ancestry"), ANCESTRY), "Input v2 objective ancestry differs")
    profiles = proof.get("reset_profile_verification")
    objective = proof.get("ground_landing_objective_verification")
    for item in (profiles, objective):
        need(type(item) is dict and item.get("verification") == "PASS"
             and item.get("checkpoint_sha256") == checkpoint_sha, "Independent component proof mismatch")
    need(exact(objective.get("native"), readiness), "Objective proof does not bind the same native metadata")
    native_profile = profiles.get("native")
    need(type(native_profile) is dict and exact(native_profile.get("schema_version"), 1)
         and exact(native_profile.get("configured_profile"), profile(NEAR_PROFILE))
         and exact(native_profile.get("last_ppo_profile"), profile(NEAR_PROFILE))
         and exact(native_profile.get("profile_ppo_updates"), {"legacy_reset": 2000, NEAR_PROFILE: 500})
         and exact(native_profile.get("profile_ancestry"), ANCESTRY), "Input near-goal profile ancestry differs")


def load_selection(filename, expected_sha, verify_files=False):
    sha(expected_sha, "selection")
    need(digest(filename) == expected_sha, "Root selection SHA mismatch")
    value = validate_selection(read_json(filename))
    if verify_files:
        references = (value["source"]["archive"], value["input"]["checkpoint"],
                      value["input"]["independent_proof"], value["execution"]["image"],
                      value["budget"]["prior_cost_evidence"])
        for ref in references:
            need(digest(ref["path"]) == ref["sha256"], "Selected input bytes differ: " + ref["path"])
        validate_input_proof(value, read_json(value["input"]["independent_proof"]["path"]),
                             read_json(Path(__file__).resolve().parent / "recipe.json"))
    return value
