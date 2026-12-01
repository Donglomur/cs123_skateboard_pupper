"""Metadata/file-boundary tests; no native, model, NN or simulator imports."""

import ast
import importlib.util
import io
import json
import sys
import tarfile
from pathlib import Path
from types import ModuleType

import pytest

STUDY = Path(__file__).parents[1] / "skateboard/sherlock/studies/floor_rehearsal_v1"
sys.path.insert(0, str(STUDY))
spec = importlib.util.spec_from_file_location("rehearsal_pipeline_helpers_test", STUDY / "pipeline_helpers.py")
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


def write(path, value):
    path.write_text(json.dumps(value))
    return helper.digest(path)


def test_input_export_preserves_original_bytes_and_near_profile(tmp_path):
    native = tmp_path / "synthetic.pt"
    native.write_bytes(b"not a native model; file identity fixture only")
    selection = {"input": {"checkpoint": {"path": str(native), "sha256": helper.digest(native)}}}
    near = helper.read(STUDY / "profiles.json")["near_goal_80_10_10_v1"]
    recipe = helper.read(STUDY / "recipe.json")
    policy = {"board_aware_training_state": {"actor_updates_completed": 2500, "bc_optimizer_steps_completed": 2000},
              "board_mount_reset_profile": {"configured_profile": near, "last_ppo_profile": near,
                    "profile_ppo_updates": {"legacy_reset": 2000, "near_goal_80_10_10_v1": 500}},
              "board_mount_readiness": {"configured_objective": recipe, "last_ppo_objective": recipe}}
    path = tmp_path / "input_policy.json"
    before = write(path, policy)
    helper.input_export(selection, tmp_path)
    assert helper.digest(path) == before
    assert helper.read(tmp_path / "input_policy_provenance.json")["policy_sha256"] == before
    policy["board_mount_reset_profile"]["configured_profile"] = helper.read(STUDY / "profiles.json")["floor_rehearsal_10_10_80_v1"]
    write(path, policy)
    with pytest.raises(ValueError, match="lineage"):
        helper.input_export(selection, tmp_path)


@pytest.mark.parametrize("mutation", ["parent", "symlink", "duplicate"])
def test_source_staging_rejects_unsafe_archive_members(tmp_path, mutation):
    archive = tmp_path / "synthetic.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        item = tarfile.TarInfo("../escaped" if mutation == "parent" else "entry")
        if mutation == "symlink":
            item.type = tarfile.SYMTYPE
            item.linkname = "/outside"
            tar.addfile(item)
        else:
            item.size = 1
            tar.addfile(item, io.BytesIO(b"x"))
            if mutation == "duplicate":
                tar.addfile(item, io.BytesIO(b"y"))
    selection = {"source": {"archive": {"path": str(archive), "sha256": helper.digest(archive)}}}
    source = tmp_path / "source"
    source.mkdir()
    with pytest.raises(ValueError, match="Unsafe or duplicate"):
        helper.stage_source(selection, source, tmp_path)
    assert not (tmp_path / "escaped").exists()


def test_source_archive_hash_is_checked_before_extraction(tmp_path):
    archive = tmp_path / "synthetic.tar.gz"
    archive.write_bytes(b"changed bytes")
    selected = {"source": {"archive": {"path": str(archive), "sha256": "0" * 64}}}
    with pytest.raises(ValueError, match="SHA mismatch"):
        helper.stage_source(selected, tmp_path / "source", tmp_path)
    assert not (tmp_path / "source").exists()


def test_final_sidecar_and_durable_identity_are_not_self_asserted(tmp_path, monkeypatch):
    # Replace only pure semantic validators; exercise actual file/hash/path boundaries.
    runtime = ModuleType("study_runtime")
    calls = []
    runtime.validate_final_native = lambda proof, sha, selection: calls.append((proof, sha))
    runtime.validate_exposure = lambda report, selection, profile: None
    monkeypatch.setitem(sys.modules, "study_runtime", runtime)
    training = tmp_path / "train"
    training.mkdir()
    durable = tmp_path / "durable"
    (durable / "checkpoints").mkdir(parents=True)
    checkpoint = training / "model_9999.pt"
    checkpoint.write_bytes(b"synthetic, never loaded")
    saved = durable / "checkpoints" / checkpoint.name
    saved.write_bytes(checkpoint.read_bytes())
    proof = {"checkpoint_sha256": helper.digest(checkpoint), "actor_updates_completed": 2537,
             "common_step_counter": 81184}
    proof_path = checkpoint.with_suffix(".proof.json")
    proof_sha = write(proof_path, proof)
    exposure = training / "training_exposure.json"
    exposure_sha = write(exposure, {"fixture": True})
    selected = {"training": {"profile": "floor_rehearsal_20_10_70_v1"}}
    profile = helper.read(STUDY / "profiles.json")[selected["training"]["profile"]]
    record = {"checkpoint_output": str(checkpoint), "final_native_state": proof,
              "native_proof": {"path": str(proof_path), "sha256": proof_sha}, "reset_profile": profile,
              "training_exposure": {"path": str(exposure), "sha256": exposure_sha}}
    write(training / "run.json", record)
    saved.with_suffix(".proof.json").write_bytes(proof_path.read_bytes())
    saved.with_suffix(".exposure.json").write_bytes(exposure.read_bytes())
    receipt = dict(schema_version=1, status="complete",
                   scope="atomic_individual_files_not_a_multi_file_transaction",
                   checkpoint=dict(name=saved.name, sha256=helper.digest(saved)),
                   actor_updates_completed=2537, common_step_counter=81184,
                   artifacts={saved.with_suffix(".proof.json").name: proof_sha,
                              saved.with_suffix(".exposure.json").name: exposure_sha})
    write(saved.with_suffix(".metadata.json"), receipt)
    helper.final_checkpoint(selected, tmp_path, durable)
    assert calls and helper.read(tmp_path / "checkpoint_provenance.json")["independent_verification_required_after_terminal"] is True
    saved.write_bytes(b"wrong durable bytes")
    with pytest.raises(ValueError, match="Durable checkpoint"):
        helper.final_checkpoint(selected, tmp_path, durable)
    saved.write_bytes(checkpoint.read_bytes())
    write(proof_path, {"checkpoint_sha256": "0" * 64})
    with pytest.raises(ValueError, match="sidecar identity"):
        helper.final_checkpoint(selected, tmp_path, durable)


def test_all_host_helpers_use_python36_grammar():
    for name in ("selection.py", "launch.py", "study_runtime.py", "pipeline_helpers.py"):
        source = (STUDY / name).read_text()
        ast.parse(source, filename=name, feature_version=(3, 6))
        assert "from __future__ import annotations" not in source
