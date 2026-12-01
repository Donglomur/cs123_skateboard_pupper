"""Pure rehearsal admission and native-boundary wiring; no model/checkpoint load."""

import hashlib
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from test_board_mount_readiness_objective import _bare_runner
from test_neargoal_runner_integration import cli, native_fixture

from mjlab.tasks.pupper_skate.board_aware_objective import (
  READINESS_KEY,
  ReadinessObjectiveProvenance,
)
from mjlab.tasks.pupper_skate.board_ground_landing import ground_landing_objective
from mjlab.tasks.pupper_skate.board_reset_profile import (
  REHEARSAL_PROFILE_NAMES,
  reset_profile,
)
from mjlab.tasks.pupper_skate.board_reset_provenance import (
  PROFILE_KEY,
  ResetProfileProvenance,
)
from mjlab.tasks.pupper_skate.rl import MountOnPolicyRunner


def independent_report(checkpoint, sha):
  info = checkpoint["infos"]
  return {
    "verification": "PASS",
    "checkpoint_sha256": sha,
    "native_iteration": checkpoint["iter"],
    "native_training_state": deepcopy(info["board_aware_training_state"]),
    "native_ground_landing_state": deepcopy(info[READINESS_KEY]),
    "reset_profile_verification": {
      "verification": "PASS",
      "checkpoint_sha256": sha,
      "native": deepcopy(info[PROFILE_KEY]),
    },
    "ground_landing_objective_verification": {
      "verification": "PASS",
      "checkpoint_sha256": sha,
      "native": deepcopy(info[READINESS_KEY]),
    },
    "final_common_step_counter": 80000,
    "optimizer_parameter_states": 17,
    "optimizer_steps_after": [50000.0] * 17,
    "optimizer_learning_rates": [
      info["board_aware_training_state"]["scheduler_learning_rate"]
    ],
    "critic_and_optimizer_all_finite": True,
    "trainer_sidecar_independently_matched": True,
  }


def inputs(tmp_path):
  checkpoint = native_fixture("candidate")
  path = tmp_path / "plain-sentinel.pt"
  path.write_bytes(b"synthetic sentinel; torch.load must be replaced")
  sha = hashlib.sha256(path.read_bytes()).hexdigest()
  proof = tmp_path / "independent.json"
  proof.write_text(json.dumps(independent_report(checkpoint, sha)))
  proof_sha = hashlib.sha256(proof.read_bytes()).hexdigest()
  return checkpoint, path, sha, proof, proof_sha


def flags(tmp_path, path, sha, proof, proof_sha):
  return [
    "--stage=floor_free",
    "--output-dir",
    str(tmp_path / "out"),
    "--checkpoint",
    str(path),
    "--checkpoint-sha256",
    sha,
    "--ground-landing-objective",
    "--readiness-objective",
    "--readiness-pose-lambda=2",
    "--reset-profile=" + REHEARSAL_PROFILE_NAMES[0],
    "--allow-reset-profile-transition",
    "--reset-profile-transition-proof",
    str(proof),
    "--reset-profile-transition-proof-sha256",
    proof_sha,
  ]


def test_rehearsal_requires_declared_update_budget_and_both_real_pins(tmp_path):
  _, path, sha, proof, proof_sha = inputs(tmp_path)
  args = flags(tmp_path, path, sha, proof, proof_sha)
  with pytest.raises(SystemExit):
    cli.parse_args(args)
  assert cli.parse_args(args + ["--iterations=17"]).iterations == 17
  assert cli.parse_args(args + ["--smoke-test"]).smoke_test
  for extra in (
    ["--allow-reset-profile-migration"],
    ["--allow-readiness-v1-migration"],
    ["--reset-profile-transition-proof-sha256", "a" * 64],
    ["--action-std=.1"],
  ):
    with pytest.raises(SystemExit):
      cli.parse_args(args + ["--iterations=17"] + extra)
  assert (
    cli.parse_args(
      ["--stage=settle_fixed", "--output-dir", str(tmp_path / "legacy")]
    ).iterations
    == 500
  )


@pytest.mark.parametrize("target", REHEARSAL_PROFILE_NAMES)
def test_full_native_transition_preserves_state_and_zero_update_history(
  tmp_path, monkeypatch, target
):
  from mjlab.tasks.pupper_skate.board_profile_source_proof import (
    load_independent_profile_proof,
  )

  checkpoint, path, sha, proof_path, proof_sha = inputs(tmp_path)
  proof = load_independent_profile_proof(proof_path, proof_sha)
  before = deepcopy(checkpoint)
  runner = _bare_runner()
  runner._board_readiness = ReadinessObjectiveProvenance(
    ground_landing_objective(), checkpoint_sha256=sha
  )
  runner._board_reset_profile = ResetProfileProvenance(
    reset_profile(target),
    checkpoint_sha256=sha,
    allow_profile_transition=True,
    transition_proof=proof,
    transition_proof_sha256=proof_sha,
  )
  calls = []
  monkeypatch.setattr(torch, "load", lambda *args, **kwargs: deepcopy(checkpoint))

  def inherited(self, path, cfg, *args):
    calls.append(cfg)
    self.alg.loaded_native = deepcopy(checkpoint)
    self.env.unwrapped.common_step_counter = 80000
    self.current_learning_iteration = 2492
    return deepcopy(checkpoint["infos"])

  monkeypatch.setattr(MountOnPolicyRunner, "load", inherited)
  runner.load(str(path))
  assert calls == [None] and runner.alg.loaded_native == before == checkpoint
  metadata = runner.board_aware_training_infos()
  profile = metadata[PROFILE_KEY]
  assert profile["configured_profile"] == reset_profile(target)
  assert (
    profile["last_ppo_profile"] == profile["source_last_ppo_profile"] == reset_profile()
  )
  assert profile["profile_ppo_updates"] == {
    "legacy_reset": 2000,
    "near_goal_80_10_10_v1": 500,
    target: 0,
  }
  assert (
    metadata[READINESS_KEY]["objective_ppo_updates"]
    == before["infos"][READINESS_KEY]["objective_ppo_updates"]
  )
  assert (
    runner.alg.learning_rate
    == before["infos"]["board_aware_training_state"]["scheduler_learning_rate"]
  )
  assert runner.env.unwrapped.common_step_counter == 80000


def test_actual_native_optimizer_disagreement_rejects_before_inherited_load(
  tmp_path, monkeypatch
):
  from mjlab.tasks.pupper_skate.board_profile_source_proof import (
    load_independent_profile_proof,
  )

  checkpoint, path, sha, proof_path, proof_sha = inputs(tmp_path)
  proof = load_independent_profile_proof(proof_path, proof_sha)
  runner = _bare_runner()
  runner._board_readiness = ReadinessObjectiveProvenance(
    ground_landing_objective(), checkpoint_sha256=sha
  )
  runner._board_reset_profile = ResetProfileProvenance(
    reset_profile(REHEARSAL_PROFILE_NAMES[0]),
    checkpoint_sha256=sha,
    allow_profile_transition=True,
    transition_proof=proof,
    transition_proof_sha256=proof_sha,
  )
  checkpoint["optimizer_state_dict"]["state"][0]["step"] = 50001.0
  monkeypatch.setattr(torch, "load", lambda *args, **kwargs: deepcopy(checkpoint))
  monkeypatch.setattr(
    MountOnPolicyRunner,
    "load",
    lambda *args: pytest.fail("invalid state reached actual load"),
  )
  with pytest.raises(ValueError, match="Adam"):
    runner.load(str(path))


@pytest.mark.parametrize("target", REHEARSAL_PROFILE_NAMES)
def test_exposure_keeps_arbitrary_budget_remainder_and_actual_profile(tmp_path, target):
  from test_board_training_exposure import _controls, _raw

  from mjlab.tasks.pupper_skate.board_training_exposure import TrainingExposureObserver

  raw, _, _ = _raw(start=2500, labels=(0, 1, 2))
  raw.cfg.events["reset_mount"].params["reset_profile"] = reset_profile(target)
  observer = TrainingExposureObserver(raw, 2500, tmp_path / "exposure.json").install()
  for total in range(2501, 2608):
    _controls(raw, 32)
    observer.completed_update(total)
  report = observer.close()
  assert report["protocol"] == "floor_rehearsal_training_exposure_v1"
  assert report["reset_profile"] == reset_profile(target)
  assert report["completed_updates"] == 107
  assert report["global_controls"] == 107 * 32
  assert report["completed_windows"][0]["completed_updates"] == 100
  assert report["current_window"]["completed_updates"] == 7
  assert report["current_window"]["global_controls"] == 7 * 32
  assert report["unmeasured_control_rows"] == 0


@pytest.mark.parametrize("mode", ["success", "stale", "interrupted", "near"])
def test_mock_save_publishes_matching_metadata_after_recoverable_native(
  tmp_path, monkeypatch, mode
):
  from mjlab.rl.runner import MjlabOnPolicyRunner
  from mjlab.tasks.pupper_skate import (
    board_ground_native_proof,
    board_rehearsal_archive,
  )

  runner = _bare_runner()
  path = tmp_path / "model_2629.pt"
  durable = tmp_path / "durable"
  durable.mkdir()
  other = durable / "other-checkpoint.proof.json"
  other.write_bytes(b"must remain untouched")
  selected = (
    reset_profile() if mode == "near" else reset_profile(REHEARSAL_PROFILE_NAMES[0])
  )
  info = {
    "board_aware_training_state": {},
    READINESS_KEY: {"schema_version": 2},
    PROFILE_KEY: {"configured_profile": selected},
  }
  proof = {
    "actor_updates_completed": 2637,
    "common_step_counter": 84384,
    "reset_profile_state": {"configured_profile": selected},
  }
  snapshot = {
    "protocol": "floor_rehearsal_training_exposure_v1",
    "end_actual_ppo": 2637,
    "common_counter_after_observation": 84384,
    "common_counter_after_environment": 84384,
    "reset_profile": selected,
  }
  if mode == "stale":
    snapshot["end_actual_ppo"] -= 1
  runner._board_archive_dir = str(durable)
  runner._board_partial_load = False
  runner.current_learning_iteration = 2629
  runner.env.unwrapped.common_step_counter = 84384
  runner.alg.optimizer = SimpleNamespace(state_dict=lambda: {})
  runner._board_exposure = SimpleNamespace(flush=lambda: deepcopy(snapshot))
  runner.mount_training_contract_infos = lambda: {}
  runner.board_aware_training_infos = lambda: deepcopy(info)
  runner._try_export = lambda: None
  monkeypatch.setattr(
    MjlabOnPolicyRunner,
    "save",
    lambda *args: path.write_bytes(b"synthetic native sentinel"),
  )

  def measured_proof(**kwargs):
    if mode != "near":
      assert (durable / path.name).read_bytes() == path.read_bytes()
    return dict(proof, checkpoint_sha256=kwargs["checkpoint_sha256"])

  monkeypatch.setattr(board_ground_native_proof, "native_state_proof", measured_proof)
  if mode == "interrupted":
    publish = board_rehearsal_archive._publish

    def interrupt_exposure(target, data):
      if target.name.endswith(".exposure.json"):
        raise OSError("synthetic interrupted copy")
      return publish(target, data)

    monkeypatch.setattr(board_rehearsal_archive, "_publish", interrupt_exposure)
  if mode in ("stale", "interrupted"):
    with pytest.raises((ValueError, OSError)):
      runner.save(str(path))
  else:
    runner.save(str(path))
  assert (durable / path.name).read_bytes() == path.read_bytes()
  assert other.read_bytes() == b"must remain untouched"
  receipt_path = (durable / path.name).with_suffix(".metadata.json")
  if mode == "success":
    receipt = json.loads(receipt_path.read_text())
    assert receipt["actor_updates_completed"] == 2637
    assert receipt["common_step_counter"] == 84384
    for name, sha in receipt["artifacts"].items():
      assert hashlib.sha256((durable / name).read_bytes()).hexdigest() == sha
    assert (
      json.loads((durable / path.name).with_suffix(".exposure.json").read_text())
      == snapshot
    )
  else:
    assert not receipt_path.exists()
    assert not (durable / path.name).with_suffix(".exposure.json").exists()
  if mode == "near":
    assert not (durable / path.name).with_suffix(".proof.json").exists()
