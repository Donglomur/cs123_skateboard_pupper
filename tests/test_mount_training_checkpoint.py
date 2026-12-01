"""Native checkpoint objective provenance without physics or optimizer steps."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from skateboard.tools.train_mount import configure_mount_training_constraints
from test_mount_reference_runner import (
  LEGACY_TASK,
  REFERENCE_TASK,
  _equal,
  _NoPhysicsEnv,
  _parent_learning_stub,
  _raw_env,
  _save,
  _set_nonconstant_mean,
  _set_warmup_progress,
  _state,
  _warmup_stub,
)

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.pupper.rl import PupperOnPolicyRunner
from mjlab.tasks.pupper_skate import rl as mount_rl
from mjlab.tasks.pupper_skate.mdp.mount import (
  MountTrainingContract,
  mount_training_contract_metadata,
)
from mjlab.tasks.registry import load_env_cfg

CONTRACT = "mount_training_contract"
PROVENANCE = "mount_training_contract_provenance"


def _runner(
  *,
  reference: bool = True,
  configured: bool = False,
  weight: float = -10.0,
  seed: int = 7,
  env_cfg: ManagerBasedRlEnvCfg | None = None,
  contract: MountTrainingContract | None = None,
  **overrides: Any,
) -> mount_rl.MountOnPolicyRunner:
  task = REFERENCE_TASK if reference else LEGACY_TASK
  raw_cfg = env_cfg or load_env_cfg(task)
  if configured:
    raw_cfg.rewards["mount_failure"].weight = weight
    raw_cfg, contract = configure_mount_training_constraints(
      raw_cfg, task_id=task, training=True
    )
  raw = _NoPhysicsEnv(reference=reference, cfg=raw_cfg)
  wrapped = RslRlVecEnvWrapper(cast(Any, raw))
  cfg = mount_rl.MountRunnerCfg(
    initialize_zero_residual=reference,
    mount_training_contract=contract,
    logger="tensorboard",
    upload_model=False,
    num_steps_per_env=2,
  )
  cfg.actor.hidden_dims = (32, 24)
  cfg.critic.hidden_dims = (24, 16)
  cfg.actor.obs_normalization = cfg.critic.obs_normalization = True
  cfg.actor.distribution_cfg = {
    "class_name": "GaussianDistribution",
    "std_type": "scalar",
    "init_std": 0.23,
  }
  config = asdict(cfg)
  config.update(overrides)
  with torch.random.fork_rng():
    torch.manual_seed(seed)
    runner = mount_rl.MountOnPolicyRunner(wrapped, config, device="cpu")
  assert raw.reset_calls == 1 and raw.step_calls == 0
  return runner


def _metadata(checkpoint: dict[str, Any]) -> dict[str, Any]:
  return {key: deepcopy(checkpoint["infos"][key]) for key in (CONTRACT, PROVENANCE)}


def _sha(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def _expected_provenance(
  *,
  source: Path | None = None,
  source_contract: MountTrainingContract | None = None,
  actor: int = 0,
  critic: int = 0,
) -> dict[str, Any]:
  return {
    "schema_version": 1,
    "assignment": "configured_training_objective_not_retroactive",
    "source_checkpoint_sha256": _sha(source) if source is not None else None,
    "source_checkpoint_contract": source_contract,
    "actor_updates_since_load": actor,
    "critic_warmup_updates_since_load": critic,
  }


@pytest.mark.parametrize("reference", (False, True))
def test_unconfigured_checkpoints_never_fabricate_training_objective(
  reference, tmp_path, monkeypatch
):
  assert mount_rl.MountRunnerCfg().mount_training_contract is None
  runner = _runner(reference=reference)
  assert runner.mount_training_contract_infos() == {}
  saved = _save(runner, tmp_path / "legacy.pt", monkeypatch, {"note": "unchanged"})
  assert saved["infos"]["note"] == "unchanged"
  assert CONTRACT not in saved["infos"] and PROVENANCE not in saved["infos"]
  for key in (CONTRACT, PROVENANCE):
    rejected = tmp_path / f"forged_{key}.pt"
    with pytest.raises(ValueError, match="unconfigured"):
      _save(runner, rejected, monkeypatch, {key: {"schema_version": 1}})
    assert not rejected.exists()


@pytest.mark.parametrize("reference", (False, True))
def test_configured_objective_is_authoritative_and_returns_independent_copies(
  reference, tmp_path, monkeypatch
):
  runner = _runner(reference=reference, configured=True)
  task = REFERENCE_TASK if reference else LEGACY_TASK
  expected = {
    CONTRACT: mount_training_contract_metadata(task, -10.0),
    PROVENANCE: _expected_provenance(),
  }
  assert runner.mount_training_contract_infos() == expected
  caller = {CONTRACT: {"forged": True}, PROVENANCE: {}, "note": ["keep"]}
  before = deepcopy(caller)
  saved = _save(runner, tmp_path / "configured.pt", monkeypatch, caller)
  assert _metadata(saved) == expected
  assert saved["infos"]["note"] == ["keep"] and caller == before
  returned = runner.mount_training_contract_infos()
  returned[CONTRACT]["tolerance_rad"] = 1.0
  returned[PROVENANCE]["actor_updates_since_load"] = 999
  runner.cfg[CONTRACT]["tolerance_rad"] = 2.0
  assert runner.mount_training_contract_infos() == expected


def test_prior_ppo_and_warmup_counts_are_not_relabelled_as_new_constraint_training(
  tmp_path, monkeypatch
):
  source = _runner(reference_critic_warmup_iterations=32)
  _set_nonconstant_mean(source.alg.actor)
  _set_warmup_progress(source, completed=32)
  source._reference_actor_updates = 160
  source.current_learning_iteration = 159
  path = tmp_path / "prior_160.pt"
  _save(source, path, monkeypatch)
  source_sha = _sha(path)

  target = _runner(configured=True, seed=18)
  target.load(str(path), map_location="cpu")
  _equal(_state(target.alg.actor), _state(source.alg.actor))
  _equal(_state(target.alg.critic), _state(source.alg.critic))
  _equal(target.alg.optimizer.state_dict(), source.alg.optimizer.state_dict())
  assert target.current_learning_iteration == 159
  assert target._reference_actor_updates == 160
  assert target._reference_warmup["completed_iterations"] == 32
  assert target.mount_training_contract_infos()[PROVENANCE] == (
    _expected_provenance(source=path)
  )

  actor_before, critic_before = _state(target.alg.actor), _state(target.alg.critic)
  monkeypatch.setattr(target.alg, "update", lambda: {"synthetic": 0.0})
  calls = _parent_learning_stub(monkeypatch, update=True)
  target.learn(2, init_at_random_ep_len=True)
  assert calls == [(2, False)]
  assert target._reference_actor_updates == 162
  assert target.mount_training_contract_infos()[PROVENANCE] == (
    _expected_provenance(source=path, actor=2)
  )
  _equal(_state(target.alg.actor), actor_before)
  _equal(_state(target.alg.critic), critic_before)
  assert _raw_env(target).step_calls == 0 and _sha(path) == source_sha
  saved = _save(target, tmp_path / "new_objective.pt", monkeypatch)
  assert saved["infos"]["reference_training_state"]["actor_updates_completed"] == 162
  assert saved["infos"][PROVENANCE]["actor_updates_since_load"] == 2


@pytest.mark.parametrize("source_weight", (-20.0, -10.0))
def test_current_objective_overrides_loaded_objective_without_rewriting_source(
  source_weight, tmp_path, monkeypatch
):
  source = _runner(configured=True, weight=source_weight)
  monkeypatch.setattr(source.alg, "update", lambda: {"synthetic": 0.0})
  _parent_learning_stub(monkeypatch, update=True)
  source.learn(2)
  path = tmp_path / "old_objective.pt"
  checkpoint = _save(source, path, monkeypatch)
  source_sha = _sha(path)
  assert checkpoint["infos"][PROVENANCE]["actor_updates_since_load"] == 2

  target = _runner(configured=True, weight=-10.0)
  target.load(str(path), map_location="cpu")
  expected = {
    CONTRACT: mount_training_contract_metadata(REFERENCE_TASK, -10.0),
    PROVENANCE: _expected_provenance(
      source=path,
      source_contract=mount_training_contract_metadata(REFERENCE_TASK, source_weight),
    ),
  }
  assert target.mount_training_contract_infos() == expected
  saved = _save(target, tmp_path / "current_objective.pt", monkeypatch)
  assert _metadata(saved) == expected and _sha(path) == source_sha


@pytest.mark.parametrize("reference", (False, True))
def test_audit_only_load_preserves_saved_history_without_alias_or_resume_permission(
  reference, tmp_path, monkeypatch
):
  source = _runner(reference=reference, configured=True)
  monkeypatch.setattr(source.alg, "update", lambda: {"synthetic": 0.0})
  _parent_learning_stub(monkeypatch, update=True)
  source.learn(2)
  path = tmp_path / "trained.pt"
  checkpoint = _save(source, path, monkeypatch)
  expected = _metadata(checkpoint)

  audit = _runner(reference=reference, seed=13)
  loaded_infos = audit.load(str(path), map_location="cpu")
  assert audit.mount_training_contract_infos() == expected
  loaded_infos[CONTRACT]["failure_reward_weight"] = -999.0
  loaded_infos[PROVENANCE]["actor_updates_since_load"] = 999
  returned = audit.mount_training_contract_infos()
  returned[CONTRACT]["task_id"] = "not-the-saved-task"
  returned[PROVENANCE]["source_checkpoint_sha256"] = "a" * 64
  assert audit.mount_training_contract_infos() == expected
  resaved = _save(audit, tmp_path / "audit_copy.pt", monkeypatch)
  assert _metadata(resaved) == expected

  def export_stub(_runner, out_dir):
    (out_dir / "policy.json").write_text(json.dumps({"sentinel": "base export"}))

  monkeypatch.setattr(PupperOnPolicyRunner, "_export_deploy_json", export_stub)
  audit._export_deploy_json(tmp_path)
  exported = json.loads((tmp_path / "policy.json").read_text())
  assert {key: exported[key] for key in expected} == expected
  assert exported["sentinel"] == "base export"

  def forbidden(*_args, **_kwargs):
    pytest.fail("An audit-only load must reject before warmup or parent learning")

  monkeypatch.setattr(PupperOnPolicyRunner, "learn", forbidden)
  monkeypatch.setattr(audit, "_run_reference_warmup", forbidden)
  with pytest.raises(RuntimeError, match="training entrypoint"):
    audit.learn(1)
  assert _raw_env(audit).step_calls == 0


def test_resumed_critic_warmup_counts_only_updates_after_objective_assignment(
  tmp_path, monkeypatch
):
  source = _runner(reference_critic_warmup_iterations=32)
  _set_warmup_progress(source, completed=7)
  path = tmp_path / "seven_prior_critic_updates.pt"
  _save(source, path, monkeypatch)
  target = _runner(configured=True, reference_critic_warmup_iterations=32)
  target.load(str(path), map_location="cpu")
  assert target.mount_training_contract_infos()[PROVENANCE] == (
    _expected_provenance(source=path)
  )
  before = _state(target.alg.actor)
  warmup_calls = _warmup_stub(monkeypatch)
  parent_calls = _parent_learning_stub(monkeypatch)
  target.learn(0)
  assert warmup_calls == [(25, 7, True)] and parent_calls == [(0, False)]
  assert target._reference_warmup["completed_iterations"] == 32
  assert target.mount_training_contract_infos()[PROVENANCE] == (
    _expected_provenance(source=path, critic=25)
  )
  _equal(_state(target.alg.actor), before)
  assert _raw_env(target).step_calls == 0


@pytest.mark.parametrize("reference", (False, True))
def test_interrupted_learning_counts_only_successfully_returned_updates(
  reference, monkeypatch
):
  runner = _runner(reference=reference, configured=True)
  calls = 0

  def interrupted_update():
    nonlocal calls
    calls += 1
    if calls == 2:
      raise RuntimeError("synthetic interrupted update")
    return {"synthetic": 0.0}

  monkeypatch.setattr(runner.alg, "update", interrupted_update)
  _parent_learning_stub(monkeypatch, update=True)
  actor_before = _state(runner.alg.actor)
  optimizer_before = deepcopy(runner.alg.optimizer.state_dict())
  with pytest.raises(RuntimeError, match="synthetic interrupted"):
    runner.learn(3)
  assert calls == 2 and runner.alg.update is interrupted_update
  assert runner.mount_training_contract_infos()[PROVENANCE] == (
    _expected_provenance(actor=1)
  )
  _equal(_state(runner.alg.actor), actor_before)
  _equal(runner.alg.optimizer.state_dict(), optimizer_before)
  assert _raw_env(runner).step_calls == 0


@pytest.mark.parametrize(
  ("section", "field", "value"),
  [
    (CONTRACT, "schema_version", True),
    (CONTRACT, "tolerance_rad", 0.001),
    (CONTRACT, "time_out", 0),
    (CONTRACT, "failure_reward_weight", -10),
    (CONTRACT, "scope", "evaluation"),
    (CONTRACT, "extra", "not canonical"),
    (PROVENANCE, "schema_version", True),
    (PROVENANCE, "assignment", "retroactive"),
    (PROVENANCE, "source_checkpoint_sha256", "A" * 64),
    (PROVENANCE, "source_checkpoint_sha256", "0" * 63),
    (PROVENANCE, "source_checkpoint_sha256", 123),
    (PROVENANCE, "source_checkpoint_contract", {"schema_version": 1}),
    (PROVENANCE, "actor_updates_since_load", True),
    (PROVENANCE, "actor_updates_since_load", 1.0),
    (PROVENANCE, "actor_updates_since_load", -1),
    (PROVENANCE, "critic_warmup_updates_since_load", True),
    (PROVENANCE, "critic_warmup_updates_since_load", -1),
    (PROVENANCE, "extra", "not canonical"),
  ],
)
def test_malformed_metadata_rejects_before_native_checkpoint_mutation(
  section, field, value, tmp_path, monkeypatch
):
  source = _runner(configured=True)
  _set_nonconstant_mean(source.alg.actor)
  source._reference_actor_updates = 3
  checkpoint = _save(source, tmp_path / "valid.pt", monkeypatch)
  checkpoint["infos"][section][field] = value
  bad = tmp_path / "invalid.pt"
  torch.save(checkpoint, bad)

  target = _runner(configured=True, seed=23)
  actor_before, critic_before = _state(target.alg.actor), _state(target.alg.critic)
  optimizer_before = deepcopy(target.alg.optimizer.state_dict())
  metadata_before = target.mount_training_contract_infos()
  episode_before = _raw_env(target).episode_length_buf.clone()
  with pytest.raises(ValueError, match="[Mm]ount training"):
    target.load(str(bad), map_location="cpu")
  _equal(_state(target.alg.actor), actor_before)
  _equal(_state(target.alg.critic), critic_before)
  _equal(target.alg.optimizer.state_dict(), optimizer_before)
  _equal(_raw_env(target).episode_length_buf, episode_before)
  assert target.mount_training_contract_infos() == metadata_before
  assert target.current_learning_iteration == 0
  assert target._reference_actor_updates == 0
  assert _raw_env(target).common_step_counter == 19
  assert _raw_env(target).step_calls == 0


@pytest.mark.parametrize("missing", (CONTRACT, PROVENANCE))
def test_checkpoint_requires_contract_and_provenance_together(
  missing, tmp_path, monkeypatch
):
  source = _runner(configured=True)
  checkpoint = _save(source, tmp_path / "valid.pt", monkeypatch)
  del checkpoint["infos"][missing]
  path = tmp_path / "missing.pt"
  torch.save(checkpoint, path)
  target = _runner()
  before = _state(target.alg.actor)
  with pytest.raises(ValueError, match="[Mm]ount training"):
    target.load(str(path), map_location="cpu")
  _equal(_state(target.alg.actor), before)
  assert target.mount_training_contract_infos() == {}


@pytest.mark.parametrize("reference", (False, True))
def test_metadata_alone_cannot_claim_constraint_is_installed(reference):
  task = REFERENCE_TASK if reference else LEGACY_TASK
  with pytest.raises(ValueError, match="installed environment"):
    _runner(
      reference=reference,
      contract=mount_training_contract_metadata(task, -10.0),
    )
