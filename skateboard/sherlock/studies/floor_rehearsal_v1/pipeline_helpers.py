"""Host Python 3.6, metadata-only helpers for the allocated rehearsal pipeline."""

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import tarfile
from pathlib import Path, PurePosixPath

from selection import load_selection, verify_entry_bytes

STUDY = "skateboard/sherlock/studies/floor_rehearsal_v1"


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def read(path):
    def unique(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError("Duplicate JSON key: " + key)
            value[key] = item
        return value
    def invalid(value):
        raise ValueError("Nonfinite JSON value: " + value)
    return json.loads(Path(path).read_text(), object_pairs_hook=unique, parse_constant=invalid)


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def environment(selection, args):
    """Emit only fixed-name, shell-quoted assignments after admission checks."""
    verify_entry_bytes(selection, Path(__file__).resolve().parent)
    admission = read(args.admission)
    if (admission.get("selection_sha256") != args.selection_sha256
            or str(admission.get("slurm_job_id")) != os.environ.get("SLURM_JOB_ID")
            or admission.get("mode") != selection["execution"]["mode"]
            or admission.get("admitted") is not True
            or admission.get("requeue_verified_false") is not True
            or admission.get("query_count") != 1
            or admission.get("run_dir") != str(args.run_dir)
            or admission.get("durable_dir") != str(args.durable_dir)):
        raise ValueError("Missing or mismatched observed allocation admission")
    run, durable = args.run_dir.resolve(), args.durable_dir.resolve()
    if run.parent != Path(selection["storage"]["scratch_root"]).resolve():
        raise ValueError("Run directory must be a fresh child of selected scratch root")
    if durable.parent != Path(selection["storage"]["durable_root"]).resolve():
        raise ValueError("Durable directory must be a fresh child of selected durable root")
    for item in (run, durable):
        if item.is_symlink():
            raise ValueError("Run directories must not be symlinks")
    for root in (run, Path(os.environ["L_SCRATCH_JOB"]).resolve(),
                 Path(os.environ["SCRATCH"]).resolve()):
        if durable == root or root in durable.parents:
            raise ValueError("Durable results must be outside scratch storage")
    if durable.exists() or (run / "status.json").exists() or (run / "train").exists():
        raise ValueError("Refusing to reuse a run or durable directory")
    values = {
        "board_archive": selection["source"]["archive"]["path"],
        "board_sha": selection["source"]["archive"]["sha256"],
        "board_checkpoint": selection["input"]["checkpoint"]["path"],
        "board_checkpoint_sha": selection["input"]["checkpoint"]["sha256"],
        "board_input_proof": selection["input"]["independent_proof"]["path"],
        "board_input_proof_sha": selection["input"]["independent_proof"]["sha256"],
        "board_iterations": selection["training"]["additional_ppo_updates"],
        "board_profile": selection["training"]["profile"],
        "board_final_total": selection["training"]["target_actual_ppo"],
        "board_image": selection["execution"]["image"]["path"],
        "board_environment": selection["storage"]["environment_path"],
        "board_cache_root": selection["storage"]["cache_root"],
        "board_cpus": selection["execution"]["cpus"],
    }
    for key, value in sorted(values.items()):
        print(key + "=" + shlex.quote(str(value)))


def stage_source(selection, source, run):
    archive = selection["source"]["archive"]
    if digest(archive["path"]) != archive["sha256"]:
        raise ValueError("Source archive SHA mismatch before extraction")
    source, run = Path(source), Path(run)
    seen = set()
    with tarfile.open(archive["path"], "r:gz") as tar:
        for member in tar.getmembers():
            name = member.name
            while name.startswith("./"):
                name = name[2:]
            if not name and member.isdir():
                continue
            relative = PurePosixPath(name)
            if (not relative.parts or relative.is_absolute() or ".." in relative.parts
                    or "\\" in name or relative.as_posix() != name.rstrip("/")
                    or name in seen or not (member.isfile() or member.isdir())):
                raise ValueError("Unsafe or duplicate archive member: " + member.name)
            seen.add(name)
            destination = source / relative
            if member.isdir():
                destination.mkdir(parents=True, exist_ok=True)
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as reader, destination.open("xb") as writer:
                    shutil.copyfileobj(reader, writer)
    manifest = source / "source-manifest.json"
    if digest(manifest) != selection["source"]["manifest_sha256"]:
        raise ValueError("Wrong source inventory")
    hashes = read(manifest).get("sha256")
    actual = {str(p.relative_to(source)) for p in source.rglob("*") if p.is_file()}
    if not isinstance(hashes, dict) or actual - {"source-manifest.json"} != set(hashes):
        raise ValueError("Source inventory must cover every extracted file exactly")
    for name, expected in hashes.items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts or relative.as_posix() != name:
            raise ValueError("Invalid source inventory path")
        if digest(source / relative) != expected:
            raise ValueError("Source file SHA mismatch: " + name)
    verify_entry_bytes(selection, source / STUDY)
    # Both the external launching bytes and their immutable archive copies must match.
    verify_entry_bytes(selection, Path(__file__).resolve().parent)
    required = ["skateboard/tools/train_board_mount.py", "skateboard/tools/mount_audit.py",
                "skateboard/tools/probe_neargoal_acquisition.py",
                "skateboard/policies/split_steer_v6_max0.3_policy.json"]
    if not set(required) <= actual:
        raise ValueError("Missing training, audit, probe or rider source")
    fingerprint = hashlib.sha256()
    training = [source / required[0], source / "src/mjlab/scripts/export_pupper_policy.py"]
    training += list((source / "src/mjlab/tasks/pupper_skate").rglob("*.py"))
    for path in sorted(training):
        fingerprint.update(path.relative_to(source).as_posix().encode() + b"\0")
        fingerprint.update(path.read_bytes())
    if fingerprint.hexdigest() != selection["source"]["trainer_fingerprint"]:
        raise ValueError("Selected trainer fingerprint differs from archive")
    if digest(source / required[2]) != selection["source"]["probe_sha256"]:
        raise ValueError("Selected probe source differs from archive")
    bindings = read(source / STUDY / "source_bindings.json")
    if bindings != {"final_source": True,
                    "trainer_source_fingerprint": fingerprint.hexdigest(),
                    "probe_source_sha256": selection["source"]["probe_sha256"]}:
        raise ValueError("Provisional or mismatched final source bindings")
    shutil.copyfile(manifest, run / "source-manifest.json")
    shutil.copyfile(source / STUDY / "source_bindings.json", run / "source_bindings.json")
    write(run / "bootstrap.json", {"source_archive": archive["path"],
        "source_archive_sha256": archive["sha256"], "verified_source_files": len(hashes),
        "source_manifest_sha256": digest(manifest), "staging": "allocated node-local scratch"})


def final_checkpoint(selection, run, durable):
    from study_runtime import validate_exposure, validate_final_native
    run, durable = Path(run), Path(durable)
    training = run / "train"
    record = read(training / "run.json")
    checkpoint = Path(record["checkpoint_output"])
    if (not checkpoint.is_absolute() or checkpoint.resolve().parent != training.resolve()
            or not re.fullmatch(r"model_[0-9]+\.pt", checkpoint.name)):
        raise ValueError("Final checkpoint must be the actual train/model_N.pt output")
    checkpoint_sha = digest(checkpoint)
    proof = record["final_native_state"]
    validate_final_native(proof, checkpoint_sha, selection)
    descriptor = record["native_proof"]
    proof_path = Path(descriptor["path"])
    if (proof_path.resolve() != checkpoint.with_suffix(".proof.json").resolve()
            or digest(proof_path) != descriptor["sha256"] or read(proof_path) != proof):
        raise ValueError("Final native sidecar identity differs from trainer receipt")
    profile = read(Path(__file__).with_name("profiles.json"))[selection["training"]["profile"]]
    if record.get("reset_profile") != profile:
        raise ValueError("Trainer omitted the exact selected reset profile")
    exposure = training / "training_exposure.json"
    declared = record["training_exposure"]
    if Path(declared["path"]).resolve() != exposure.resolve() or digest(exposure) != declared["sha256"]:
        raise ValueError("Training exposure identity mismatch")
    validate_exposure(read(exposure), selection, profile)
    saved = durable / "checkpoints" / checkpoint.name
    if digest(saved) != checkpoint_sha:
        raise ValueError("Durable checkpoint differs from actual final native")
    companions = {saved.with_suffix(".proof.json").name: digest(proof_path),
                  saved.with_suffix(".exposure.json").name: digest(exposure)}
    receipt_path = saved.with_suffix(".metadata.json")
    receipt = read(receipt_path)
    expected_receipt = dict(schema_version=1, status="complete",
        scope="atomic_individual_files_not_a_multi_file_transaction",
        checkpoint=dict(name=saved.name, sha256=checkpoint_sha),
        actor_updates_completed=proof["actor_updates_completed"],
        common_step_counter=proof["common_step_counter"], artifacts=companions)
    if receipt != expected_receipt or any(digest(saved.parent / name) != sha for name, sha in companions.items()):
        raise ValueError("Durable final proof/exposure completion receipt differs from actual output")
    write(run / "checkpoint_provenance.json", {"checkpoint": str(checkpoint),
        "durable_checkpoint": str(saved), "sha256": checkpoint_sha,
        "native_proof": descriptor, "durable_metadata_receipt_sha256": digest(receipt_path),
        "proof_scope": "trainer_sidecar_consistency_only",
        "independent_verification_required_after_terminal": True})


def input_export(selection, run):
    """Validate metadata without rewriting the original exporter JSON bytes."""
    run = Path(run)
    checkpoint = selection["input"]["checkpoint"]
    if digest(checkpoint["path"]) != checkpoint["sha256"]:
        raise ValueError("Input native changed during export")
    policy = run / "input_policy.json"
    value = read(policy)
    state = value["board_aware_training_state"]
    profile = value["board_mount_reset_profile"]
    readiness = value["board_mount_readiness"]
    near = read(Path(__file__).with_name("profiles.json"))["near_goal_80_10_10_v1"]
    recipe = read(Path(__file__).with_name("recipe.json"))
    if (type(state.get("actor_updates_completed")) is not int
            or state["actor_updates_completed"] != 2500
            or state.get("bc_optimizer_steps_completed") != 2000
            or profile.get("configured_profile") != near or profile.get("last_ppo_profile") != near
            or profile.get("profile_ppo_updates") != {"legacy_reset": 2000, "near_goal_80_10_10_v1": 500}
            or readiness.get("configured_objective") != recipe
            or readiness.get("last_ppo_objective") != recipe):
        raise ValueError("Input export changed the actual2500 near-goal lineage or v2 objective")
    write(run / "input_policy_provenance.json", {
        "checkpoint": checkpoint["path"], "checkpoint_sha256": checkpoint["sha256"],
        "policy": str(policy), "policy_sha256": digest(policy), "audit_backend": "exported_json",
        "actual_ppo": 2500, "training_profile": "near_goal_80_10_10_v1"})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["environment", "stage", "input", "final"])
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--selection-sha256", required=True)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--durable-dir", required=True, type=Path)
    parser.add_argument("--admission", type=Path)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args(argv)
    selected = load_selection(args.selection, args.selection_sha256,
                              verify_files=args.mode == "environment")
    if args.mode == "environment":
        environment(selected, args)
    elif args.mode == "stage":
        stage_source(selected, args.source, args.run_dir)
    elif args.mode == "input":
        input_export(selected, args.run_dir)
    else:
        final_checkpoint(selected, args.run_dir, args.durable_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
