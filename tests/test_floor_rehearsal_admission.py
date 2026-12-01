"""Host-only mock tests: no scheduler allocation, native imports or model loads."""
import argparse
import ast
import copy
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

STUDY = Path(__file__).resolve().parents[1] / "skateboard/sherlock/studies/floor_rehearsal_v1"
sys.path.insert(0, str(STUDY))
import selection
import launch


def file_ref(path):
    path.write_bytes(b"Mock bytes, never parsed as a native checkpoint.\n")
    return dict(path=str(path), sha256=selection.digest(path))


def selected(root, mode="attended_dev", n=137):
    source = root / "entries"
    source.mkdir(exist_ok=True)
    for name in selection.ENTRY_FILES:
        (source / name).write_text("mock entry " + name)
    recipe = dict(version="physical_readiness_first_ground_landing_v2", pose_lambda=2.0)
    (source / "recipe.json").write_text(json.dumps(recipe))
    (source / "profiles.json").write_text(json.dumps({name: selection.profile(name)
                                                     for name in (selection.NEAR_PROFILE,) + selection.PROFILES}))
    (source / "source_bindings.json").write_text(json.dumps(dict(final_source=True,
        trainer_source_fingerprint="b" * 64, probe_source_sha256="c" * 64)))
    training = dict(profile=selection.PROFILES[0], additional_ppo_updates=n,
                    target_actual_ppo=2500+n, num_envs=2048, rollout_controls=32,
                    seed=10, save_interval=10, easier_start_fraction=0,
                    bc_updates=0, transition_authorized=True)
    value = dict(schema_version=1, study=selection.STUDY, status="root_selected",
        selection_id="mock-only-no-experiment", terminal_next_action="postterminal independent proof",
        source=dict(archive=file_ref(root / "source.tar.gz"), manifest_sha256="a" * 64,
                    trainer_fingerprint="b" * 64, probe_sha256="c" * 64,
                    recipe_sha256=selection.digest(source / "recipe.json"),
                    profile_sha256=selection.canonical_digest(selection.profile(training["profile"])),
                    entry_sha256={name: selection.digest(source / name) for name in selection.ENTRY_FILES}),
        input=dict(checkpoint=file_ref(root / "mock.pt"), independent_proof=file_ref(root / "proof.json"),
                   actual_ppo=2500, bc_steps=2000, adam_states=17, adam_steps_each=50000,
                   common_controls=80000, training_profile=selection.NEAR_PROFILE, native_iteration=2492),
        training=training, diagnostic=copy.deepcopy(selection.DIAGNOSTIC), audits=copy.deepcopy(selection.AUDITS),
        execution=dict(mode=mode, partition="dev" if mode == "attended_dev" else "owners,gpu",
                       constraint=None, actual_gpu_name_pattern=r"NVIDIA A30.*",
                       gpus=1, cpus=4, memory_mib=16384, wall_seconds=7200, requeue=False,
                       phase_limits=dict(probe_seconds_each=900), image=file_ref(root / "image.sif"),
                       environment_identity_sha256="d" * 64),
        storage=dict(scratch_root=str(root / "scratch"), durable_root=str(root / "durable"),
                     environment_path=str(root / "existing-environment"), cache_root=str(root / "cache"),
                     report_limits=dict(probe_json_bytes=33554432, probe_log_bytes=8388608,
                                        durable_report_bytes=134217728)),
        budget=dict(prior_cost_evidence=file_ref(root / "costs.json"),
                    maximum_actor_control_rows=65536*n+3218270,
                    maximum_physics_substeps=327680*n+16091350,
                    ppo_minibatch_optimizer_steps=20*n, allocation_wall_seconds=7200))
    return value, source, recipe


def scheduler(mode="foreground", **changes):
    values = dict(JobId="12345", UserId="tester(123)", JobState="RUNNING", Requeue="0", Restarts="0",
                  BatchFlag="0" if mode == "foreground" else "1", Partition="dev" if mode == "foreground" else "gpu",
                  NumCPUs="4", NumNodes="1", MinMemoryNode="16G", TimeLimit="02:00:00",
                  AllocTRES="cpu=4,mem=16G,node=1,billing=4,gres/gpu=1", Features="(null)", NodeList="example-node")
    values.update(changes)
    return " ".join(k + "=" + v for k, v in values.items()) + "\n"


def environment():
    return dict(SLURM_JOB_ID="12345", SLURM_JOB_USER="tester", USER="tester",
                CUDA_VISIBLE_DEVICES="MIG-example", SLURM_RESTART_COUNT="0", SLURM_STEP_ID="0")


def result(stdout="", returncode=0, stderr=""):
    return subprocess.CompletedProcess([], returncode, stdout=stdout, stderr=stderr)


def independent_proof(value, recipe):
    checkpoint_sha = value["input"]["checkpoint"]["sha256"]
    readiness = dict(schema_version=2, configured_objective=recipe, last_ppo_objective=recipe,
        objective_ppo_updates={"physical_legacy": 1500, "physical_and_rider_readiness_v1": 500,
                               "physical_readiness_first_ground_landing_v2": 500},
        objective_ancestry=copy.deepcopy(selection.ANCESTRY))
    native_profile = dict(schema_version=1, configured_profile=selection.profile(selection.NEAR_PROFILE),
        last_ppo_profile=selection.profile(selection.NEAR_PROFILE),
        profile_ppo_updates={"legacy_reset": 2000, selection.NEAR_PROFILE: 500},
        profile_ancestry=copy.deepcopy(selection.ANCESTRY))
    return dict(verification="PASS", checkpoint_sha256=checkpoint_sha, native_iteration=2492,
        native_training_state=dict(actor_updates_completed=2500, bc_optimizer_steps_completed=2000,
            bc_optimizer_steps_since_load=0, curriculum_stage="floor_free", policy_stage="floor_free",
            last_update_method="ppo", scheduler_learning_rate=0.001),
        native_ground_landing_state=readiness,
        reset_profile_verification=dict(verification="PASS", checkpoint_sha256=checkpoint_sha, native=native_profile),
        ground_landing_objective_verification=dict(verification="PASS", checkpoint_sha256=checkpoint_sha, native=copy.deepcopy(readiness)),
        final_common_step_counter=80000, optimizer_parameter_states=17,
        optimizer_steps_after=[50000.0]*17, optimizer_learning_rates=[0.001],
        critic_and_optimizer_all_finite=True, trainer_sidecar_independently_matched=True)


class RehearsalAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="rehearsal-admission-mock-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.value, self.entries, self.recipe = selected(self.root)

    def test_required_initial_only_selection_and_arbitrary_n(self):
        self.assertIs(selection.validate_selection(self.value), self.value)
        for parent, name, replacement in (("training", "additional_ppo_updates", None),
                                          ("training", "additional_ppo_updates", True),
                                          ("training", "target_actual_ppo", 2750),
                                          ("training", "profile", selection.NEAR_PROFILE),
                                          ("input", "actual_ppo", 2510)):
            changed = copy.deepcopy(self.value)
            if replacement is None:
                del changed[parent][name]
            else:
                changed[parent][name] = replacement
            with self.subTest(name=name, value=replacement), self.assertRaises(ValueError):
                selection.validate_selection(changed)

    def test_recipe_profile_budget_and_fixed_protocol_binding(self):
        for parent, key, replacement in (("source", "profile_sha256", "e" * 64),
                                          ("budget", "maximum_actor_control_rows", 1),
                                          ("diagnostic", "positive_event_requirement", True),
                                          ("audits", "criteria_changed", True)):
            changed = copy.deepcopy(self.value)
            changed[parent][key] = replacement
            with self.subTest(key=key), self.assertRaises(ValueError):
                selection.validate_selection(changed)

    def test_null_requested_features_allowed_actual_gpu_policy_required(self):
        self.assertIsNone(selection.validate_selection(self.value)["execution"]["constraint"])
        del self.value["execution"]["actual_gpu_name_pattern"]
        with self.assertRaises(ValueError):
            selection.validate_selection(self.value)

    def test_dev_batch_rejected_and_entry_pins_checked(self):
        self.value["execution"]["mode"] = "batch"
        with self.assertRaises(ValueError):
            selection.validate_selection(self.value)
        self.value["execution"]["mode"] = "attended_dev"
        selection.verify_entry_bytes(self.value, self.entries)
        (self.entries / "batch.sbatch").write_text("changed")
        with self.assertRaises(ValueError):
            selection.verify_entry_bytes(self.value, self.entries)

    def test_selection_hash_and_duplicate_json_keys(self):
        filename = self.root / "selection.json"
        filename.write_text(json.dumps(self.value))
        selection.load_selection(filename, selection.digest(filename))
        with self.assertRaises(ValueError):
            selection.load_selection(filename, "f" * 64)
        filename.write_text('{"a": 1, "a": 2}')
        with self.assertRaises(ValueError):
            selection.read_json(filename)
        filename.write_text('{"a": NaN}')
        with self.assertRaises(ValueError):
            selection.read_json(filename)

    def test_independent_input_proof_and_changed_ancestry_rejection(self):
        proof = independent_proof(self.value, self.recipe)
        selection.validate_input_proof(self.value, proof, self.recipe)
        for field, replacement in (("verification", "FAIL"), ("checkpoint_sha256", "e"*64),
                                    ("native_iteration", 2493), ("optimizer_steps_after", [50000]*17),
                                    ("trainer_sidecar_independently_matched", False),
                                    ("proof_kind", "trainer_sidecar")):
            changed = copy.deepcopy(proof)
            changed[field] = replacement
            with self.subTest(field=field), self.assertRaises(ValueError):
                selection.validate_input_proof(self.value, changed, self.recipe)
        proof["reset_profile_verification"]["native"]["profile_ppo_updates"][selection.NEAR_PROFILE] = 499
        with self.assertRaises(ValueError):
            selection.validate_input_proof(self.value, proof, self.recipe)

    def test_file_verification_hashes_native_bytes_without_loading(self):
        proof_file = Path(self.value["input"]["independent_proof"]["path"])
        proof_file.write_text(json.dumps(independent_proof(self.value, self.recipe)))
        self.value["input"]["independent_proof"]["sha256"] = selection.digest(proof_file)
        selection_file = self.root / "selection.json"
        selection_file.write_text(json.dumps(self.value))
        # Redirect only __file__ for the pinned recipe sidecar; all references
        # are the actual temporary byte files, never a serialized native model.
        with mock.patch.object(selection, "__file__", str(self.entries / "selection.py")):
            selection.load_selection(selection_file, selection.digest(selection_file), verify_files=True)
            Path(self.value["input"]["checkpoint"]["path"]).write_bytes(b"changed mock bytes")
            with self.assertRaises(ValueError):
                selection.load_selection(selection_file, selection.digest(selection_file), verify_files=True)

    def test_foreground_update_then_exactly_one_query(self):
        calls = []
        def run(command, **kwargs):
            calls.append(command)
            return result(scheduler() if "show" in command else "")
        record = launch.admit(self.value, self.root / "selection.json", "f" * 64, "foreground",
                              self.root / "scratch/run", self.root / "durable/run", environment(), run)
        self.assertEqual(calls, [["scontrol", "update", "JobId=12345", "Requeue=0"],
                                 ["scontrol", "--oneliner", "show", "job", "12345"]])
        self.assertEqual(record["query_count"], 1)
        self.assertEqual(record["actual_step_id"], "0")
        self.assertEqual(record["observed_resources"]["features"], "(null)")
        self.assertIsNone(record["requested_resources"]["constraint"])
        self.assertFalse(record["gpu_name_verified"])
        self.assertFalse((self.root / "durable").exists())

    def test_no_owner_mutation_before_env_owner_admission(self):
        env = environment()
        env["SLURM_JOB_USER"] = "someone_else"
        with self.assertRaises(ValueError):
            launch.admit(self.value, "selection", "f"*64, "foreground", "run", "durable", env,
                         lambda *args, **kwargs: self.fail("Must not call scheduler"))

    def test_query_failure_is_not_retried(self):
        calls = []
        def run(command, **kwargs):
            calls.append(command)
            return result(returncode=1 if "show" in command else 0)
        with self.assertRaises(ValueError):
            launch.admit(self.value, "selection", "f"*64, "foreground", "run", "durable", environment(), run)
        self.assertEqual(len(calls), 2)

    def test_actual_allocation_mismatch_fails_closed(self):
        for field, replacement in (("JobId", "12346"), ("UserId", "other(12)"), ("BatchFlag", "1"),
                                    ("Requeue", "1"), ("Restarts", "1"), ("JobState", "PENDING"),
                                    ("NumCPUs", "8"), ("MinMemoryNode", "32G"),
                                    ("TimeLimit", "01:00:00"), ("Partition", "gpu"),
                                    ("AllocTRES", "cpu=4,gres/gpu=2")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                launch.validate_scheduler(scheduler(**{field: replacement}), self.value, environment(), "foreground")

    def test_tres_fallback_and_duplicate_scheduler_fields(self):
        text = scheduler(AllocTRES="cpu=4,mem=16G", TresPerNode="gres/gpu:a30_mig:1")
        self.assertEqual(launch.validate_scheduler(text, self.value, environment(), "foreground")["gpus"], 1)
        with self.assertRaises(ValueError):
            launch.validate_scheduler(scheduler().strip() + " JobId=12345", self.value, environment(), "foreground")

    def test_batch_query_has_no_update_and_never_invents_step(self):
        self.value["execution"].update(mode="batch", partition="owners,gpu")
        env = environment()
        del env["SLURM_STEP_ID"]
        calls = []
        def run(command, **kwargs):
            calls.append(command)
            return result(scheduler("batch"))
        record = launch.admit(self.value, "selection", "f"*64, "batch", "run", "durable", env, run)
        self.assertEqual(len(calls), 1)
        self.assertIsNone(record["actual_step_id"])
        self.assertEqual(record["observed_resources"]["batch_flag"], 1)

    def test_batch_dryrun_never_creates_run_or_calls_scheduler(self):
        self.value["execution"].update(mode="batch", partition="owners,gpu", constraint="GPU_SKU:A40|GPU_SKU:L40S")
        with redirect_stdout(io.StringIO()) as output:
            launch.submit(self.value, self.root / "selection.json", "f"*64, dry_run=True,
                          run=lambda *args, **kwargs: self.fail("Dry run must not submit"))
        self.assertIn("--no-requeue", output.getvalue())
        self.assertIn("--time=02:00:00", output.getvalue())
        self.assertIn("--constraint=", output.getvalue())
        self.assertFalse((self.root / "scratch").exists())
        self.assertFalse((self.root / "durable").exists())

    def test_submission_failures_preserve_one_attempt_without_durable_run(self):
        self.value["execution"].update(mode="batch", partition="owners,gpu")
        calls = []
        def run(command, **kwargs):
            calls.append(command)
            return result(returncode=1, stderr="mock rejection")
        with self.assertRaises(ValueError):
            launch.submit(self.value, "selection", "f"*64, run=run)
        self.assertEqual(len(calls), 1)
        records = list((self.root / "scratch").glob("*/submission.json"))
        self.assertEqual(len(records), 1)
        self.assertEqual(json.loads(records[0].read_text())["status"], "submission_failed_no_retry")
        self.assertFalse((self.root / "durable").exists())

    def test_unknown_submission_result_is_saved_without_retry(self):
        self.value["execution"].update(mode="batch", partition="owners,gpu")
        with self.assertRaises(ValueError):
            launch.submit(self.value, "selection", "f"*64, run=lambda *args, **kwargs: result("unexpected output"))
        record = next((self.root / "scratch").glob("*/submission.json"))
        self.assertEqual(json.loads(record.read_text())["status"], "submission_unknown_no_retry")

    def test_foreground_exec_preserves_process_and_admission(self):
        args = argparse.Namespace(mode="foreground", selection=str(self.root / "selection.json"),
                                  selection_sha256="f"*64, run_dir=None, durable_dir=None)
        calls = []
        def execve(executable, command, env):
            calls.append((executable, command, env))
        launch.execute_pipeline(args, self.value, environment(),
            run=lambda command, **kwargs: result(scheduler() if "show" in command else ""), execve=execve)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], "/bin/bash")
        self.assertIn("--admission", calls[0][1])
        self.assertFalse((self.root / "durable").exists())
        record = next((self.root / "scratch").glob("*/allocation-admission.json"))
        self.assertTrue(json.loads(record.read_text())["admitted"])

    def test_spooled_batch_keeps_explicit_original_entry_directory(self):
        self.value["execution"].update(mode="batch", partition="gpu")
        cmd = launch.batch_command(self.value, "selection", "f"*64, self.root / "run", self.root / "result", self.entries)
        index = cmd.index(str(self.entries / "batch.sbatch"))
        self.assertEqual(cmd[index + 1], str(self.entries))
        text = (STUDY / "batch.sbatch").read_text()
        self.assertIn("study_dir=$1", text)
        self.assertIn('--entry-script "${BASH_SOURCE[0]}"', text)

    def test_python36_grammar_and_no_native_imports(self):
        for filename in ("selection.py", "launch.py"):
            tree = ast.parse((STUDY / filename).read_text(), feature_version=(3, 6))
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [item.name for item in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                self.assertFalse(any(name.split(".")[0] in ("torch", "mjlab", "mujoco", "warp") for name in names))
        self.assertIn("exec python3", (STUDY / "launch_foreground.sh").read_text())


if __name__ == "__main__":
    unittest.main()
