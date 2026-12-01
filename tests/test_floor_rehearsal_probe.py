"""Explicit proof-backed probe protocol; synthetic metadata only, no native loads."""

import json
from copy import deepcopy
from hashlib import sha256

import pytest
from skateboard.tools import probe_neargoal_acquisition as probe
from skateboard.tools.train_board_mount import STAGES, configure_training_constraints
from test_neargoal_runner_integration import native_fixture

from mjlab.tasks.pupper_skate.board_ground_native_proof import native_state_proof
from mjlab.tasks.pupper_skate.board_reset_profile import reset_profile
from mjlab.tasks.pupper_skate.mdp.mount_readiness import (
  configure_readiness_objective,
  mount_readiness_success,
)
from mjlab.tasks.registry import load_env_cfg


def base_args():
  return [
    "--checkpoint",
    "synthetic-never-loaded.pt",
    "--checkpoint-sha256",
    "f" * 64,
    "--output-dir",
    "unused",
    "--role",
    "parent",
  ]


def new_args(kind="trainer_sidecar", total=2500, profile="near_goal_80_10_10_v1"):
  return base_args() + [
    "--protocol",
    probe.REHEARSAL_PROTOCOL_VERSION,
    "--expected-ppo-updates",
    str(total),
    "--expected-bc-steps",
    "2000",
    "--expected-adam-steps",
    str(20 * total),
    "--expected-common-controls",
    str(32 * total),
    "--expected-training-profile",
    profile,
    "--native-proof-kind",
    kind,
    "--native-proof",
    "synthetic-proof.json",
    "--native-proof-sha256",
    "e" * 64,
  ]


def proofs():
  checkpoint = native_fixture("candidate")
  infos = checkpoint["infos"]
  sidecar = native_state_proof(
    training_state=infos["board_aware_training_state"],
    readiness_state=infos["board_mount_readiness"],
    reset_profile_state=infos["board_mount_reset_profile"],
    optimizer_state=checkpoint["optimizer_state_dict"],
    common_step_counter=80000,
    native_iteration=2492,
    checkpoint_sha256="f" * 64,
  )
  independent = {
    "verification": "PASS",
    "checkpoint_sha256": "f" * 64,
    "native_iteration": 2492,
    "native_training_state": infos["board_aware_training_state"],
    "native_ground_landing_state": infos["board_mount_readiness"],
    "reset_profile_verification": {
      "verification": "PASS",
      "checkpoint_sha256": "f" * 64,
      "native": infos["board_mount_reset_profile"],
    },
    "ground_landing_objective_verification": {
      "verification": "PASS",
      "checkpoint_sha256": "f" * 64,
      "native": infos["board_mount_readiness"],
    },
    "final_common_step_counter": 80000,
    "optimizer_parameter_states": 17,
    "optimizer_steps_after": [50000.0] * 17,
    "optimizer_learning_rates": sidecar["optimizer_learning_rates"],
    "critic_and_optimizer_all_finite": True,
    "trainer_sidecar_independently_matched": True,
  }
  return checkpoint, sidecar, independent


def pinned_args(tmp_path, kind):
  checkpoint, sidecar, independent = proofs()
  path = tmp_path / "synthetic-proof.json"
  path.write_text(json.dumps(sidecar if kind == "trainer_sidecar" else independent))
  args = probe.parse_args(new_args(kind))
  args.native_proof, args.native_proof_sha256 = (
    path,
    sha256(path.read_bytes()).hexdigest(),
  )
  return args, checkpoint


def test_legacy_default_has_no_added_metadata_or_proof_io():
  args = probe.parse_args(base_args())
  assert args.protocol == probe.PROTOCOL_VERSION
  assert probe.new_protocol_metadata(args) == {}
  assert probe.load_protocol_proof(args) is None
  assert probe.ROLE_COUNTS == {
    "parent": {"ppo": 2000, "bc": 2000, "adam": 40000, "controls": 64000},
    "candidate": {"ppo": 2500, "bc": 2000, "adam": 50000, "controls": 80000},
  }


@pytest.mark.parametrize(
  "field,value",
  [
    ("--expected-ppo-updates", "2500"),
    ("--expected-bc-steps", "2000"),
    ("--expected-adam-steps", "50000"),
    ("--expected-common-controls", "80000"),
    ("--expected-training-profile", "near_goal_80_10_10_v1"),
    ("--native-proof-kind", "independent"),
    ("--native-proof", "proof.json"),
    ("--native-proof-sha256", "a" * 64),
  ],
)
def test_old_mode_rejects_each_new_argument_and_new_mode_requires_it(field, value):
  with pytest.raises(SystemExit):
    probe.parse_args(base_args() + [field, value])
  argv = new_args()
  index = argv.index(field)
  del argv[index : index + 2]
  with pytest.raises(SystemExit):
    probe.parse_args(argv)


@pytest.mark.parametrize(
  "field,value",
  [
    ("--expected-ppo-updates", "2499"),
    ("--expected-bc-steps", "2001"),
    ("--expected-adam-steps", "50001"),
    ("--expected-common-controls", "80001"),
    ("--expected-training-profile", "unknown"),
    ("--native-proof-sha256", "invalid"),
  ],
)
def test_inconsistent_explicit_counts_profile_or_pin_fail_before_loading(field, value):
  argv = new_args()
  argv[argv.index(field) + 1] = value
  with pytest.raises(SystemExit):
    probe.parse_args(argv)


@pytest.mark.parametrize(
  "training_profile", ["floor_rehearsal_10_10_80_v1", "floor_rehearsal_20_10_70_v1"]
)
def test_future_counts_are_explicit_and_diagnostic_reset_remains_original(
  training_profile,
):
  args = probe.parse_args(new_args(total=2637, profile=training_profile))
  assert probe.explicit_native_expectations(args) == {
    "ppo": 2637,
    "bc": 2000,
    "adam": 52740,
    "common": 84384,
    "training_profile": training_profile,
  }
  task = STAGES["floor_free"]
  cfg, _ = configure_training_constraints(load_env_cfg(task), task)
  cfg, _ = configure_readiness_objective(cfg, pose_lambda=2.0, gamma=0.99)
  profile = probe.configure_diagnostic_reset(cfg)
  assert profile == reset_profile() and profile["probabilities"] == [0.8, 0.1, 0.1]
  assert cfg.events["reset_mount"].params["reset_profile"] == profile
  assert cfg.events["reset_mount"].params["easier_start_fraction"] == 0.0
  assert cfg.terminations["mount_success"].func is mount_readiness_success


@pytest.mark.parametrize("kind", ["independent", "trainer_sidecar"])
def test_pinned_proof_matches_actual_already_loaded_native_without_mutation(
  tmp_path, kind
):
  args, checkpoint = pinned_args(tmp_path, kind)
  before = deepcopy(checkpoint)
  loaded = probe.load_protocol_proof(args)
  provenance, verified = probe.validate_rehearsal_native(
    args,
    checkpoint["infos"],
    checkpoint["optimizer_state_dict"],
    80000,
    2492,
    loaded,
  )
  assert checkpoint == before
  assert (
    provenance["board_mount_reset_profile"]
    == checkpoint["infos"]["board_mount_reset_profile"]
  )
  assert verified["proof_sha256"] == args.native_proof_sha256
  assert verified["proof_kind"] == (
    "independent_native_inspection" if kind == "independent" else "trainer_sidecar"
  )
  metadata = probe.new_protocol_metadata(args)
  assert metadata["native_proof"]["kind"] == kind
  if kind == "trainer_sidecar":
    assert "not_independent_tensor_verification" in metadata["native_proof"]["scope"]
  args.native_proof.write_text("{}")
  with pytest.raises(ValueError, match="SHA"):
    probe.load_protocol_proof(args)


@pytest.mark.parametrize(
  "fault",
  ["optimizer", "controls", "iteration", "sha", "expectation", "profile", "kind"],
)
def test_sidecar_does_not_override_actual_native_or_declared_expectations(
  tmp_path, fault
):
  args, checkpoint = pinned_args(tmp_path, "trainer_sidecar")
  loaded = probe.load_protocol_proof(args)
  controls, iteration = 80000, 2492
  if fault == "optimizer":
    checkpoint["optimizer_state_dict"]["state"][0]["exp_avg_sq"][0] = float("nan")
  elif fault == "controls":
    controls += 32
  elif fault == "iteration":
    iteration += 1
  elif fault == "sha":
    args.checkpoint_sha256 = "b" * 64
  elif fault == "expectation":
    (
      args.expected_ppo_updates,
      args.expected_adam_steps,
      args.expected_common_controls,
    ) = 2501, 50020, 80032
  elif fault == "profile":
    args.expected_training_profile = "floor_rehearsal_10_10_80_v1"
  elif fault == "kind":
    args.native_proof_kind = "independent"
  with pytest.raises((ValueError, probe.CalibrationProtocolError)):
    probe.validate_rehearsal_native(
      args,
      checkpoint["infos"],
      checkpoint["optimizer_state_dict"],
      controls,
      iteration,
      loaded,
    )


def test_schema2_floor_candidate_preserves_neargoal_history_in_fixed_diagnostic_probe(
  tmp_path,
):
  from mjlab.tasks.pupper_skate.board_aware_objective import (
    ReadinessObjectiveProvenance,
  )
  from mjlab.tasks.pupper_skate.board_ground_landing import ground_landing_objective
  from mjlab.tasks.pupper_skate.board_reset_provenance import ResetProfileProvenance

  parent_args, parent = pinned_args(tmp_path, "independent")
  independent = probe.load_protocol_proof(parent_args)
  target = "floor_rehearsal_20_10_70_v1"
  profile = ResetProfileProvenance(
    reset_profile(target),
    checkpoint_sha256=parent_args.checkpoint_sha256,
    allow_profile_transition=True,
    transition_proof=independent,
    transition_proof_sha256=parent_args.native_proof_sha256,
  )
  readiness = ReadinessObjectiveProvenance(
    ground_landing_objective(),
    checkpoint_sha256=parent_args.checkpoint_sha256,
  )
  state = parent["infos"]["board_aware_training_state"]
  for adapter in (profile, readiness):
    adapter.accept_load(
      adapter.prepare_load(
        parent["infos"],
        state,
        False,
        actual_sha256=parent_args.checkpoint_sha256,
      ),
      False,
    )
  # Synthetic lineage arithmetic only: no optimizer, policy, or training call.
  candidate_state = {
    **deepcopy(state),
    "actor_updates_completed": 2637,
    "actor_updates_since_load": 137,
    "source_checkpoint_sha256": parent_args.checkpoint_sha256,
  }
  infos = {
    "board_aware_training_state": candidate_state,
    **readiness.infos(candidate_state),
    **profile.infos(candidate_state),
  }
  optimizer = deepcopy(parent["optimizer_state_dict"])
  for value in optimizer["state"].values():
    value["step"] = 52740.0
  sidecar = native_state_proof(
    training_state=candidate_state,
    readiness_state=infos["board_mount_readiness"],
    reset_profile_state=infos["board_mount_reset_profile"],
    optimizer_state=optimizer,
    common_step_counter=84384,
    native_iteration=2628,
    checkpoint_sha256="c" * 64,
  )
  args = probe.parse_args(new_args(total=2637, profile=target))
  args.role, args.checkpoint_sha256 = "candidate", "c" * 64
  args.native_proof = tmp_path / "candidate-sidecar.json"
  args.native_proof.write_text(json.dumps(sidecar))
  args.native_proof_sha256 = sha256(args.native_proof.read_bytes()).hexdigest()
  saved, _ = probe.validate_rehearsal_native(
    args,
    infos,
    optimizer,
    84384,
    2628,
    probe.load_protocol_proof(args),
  )
  assert saved["board_mount_reset_profile"]["schema_version"] == 2
  assert saved["board_mount_reset_profile"]["profile_ppo_updates"] == {
    "legacy_reset": 2000,
    "near_goal_80_10_10_v1": 500,
    target: 137,
  }
  assert saved["board_mount_reset_profile"]["configured_profile"] == reset_profile(
    target
  )
  assert probe.PROTOCOL["reset_profile_name"] == "near_goal_80_10_10_v1"
