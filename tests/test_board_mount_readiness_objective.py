"""Source/configuration and tensor-only checks: no model or physics execution."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_mount_training_constraints import _same, _tool

from mjlab.managers.reward_manager import RewardManager
from mjlab.managers.termination_manager import TerminationManager, TerminationTermCfg
from mjlab.tasks.pupper_skate.board_aware_objective import (
  GUARD_LIMITS,
  READINESS_KEY,
  ReadinessObjectiveProvenance,
  readiness_objective,
  validate_readiness_provenance,
)
from mjlab.tasks.pupper_skate.board_aware_rl import (
  BoardAwareMountOnPolicyRunner,
  board_aware_mount_runner_cfg,
)
from mjlab.tasks.pupper_skate.mdp import mount
from mjlab.tasks.pupper_skate.mdp import mount_readiness as ready
from mjlab.tasks.pupper_skate.rl import MountOnPolicyRunner
from mjlab.tasks.registry import load_env_cfg

cli = _tool("train_board_mount")
audit = _tool("mount_audit")
TASK = cli.STAGES["floor_free"]


def _configured(weight=0.0):
  original = load_env_cfg(TASK)
  constrained, _ = cli.configure_training_constraints(original, TASK)
  changed, recipe = ready.configure_readiness_objective(
    constrained, pose_lambda=weight, gamma=0.99
  )
  return original, constrained, changed, recipe


@pytest.mark.parametrize("weight", [0.0, 2.0, 10.999])
def test_explicit_configuration_changes_only_training_success_and_optional_reward(
  weight,
):
  original, constrained, configured, recipe = _configured(weight)
  assert configured is not constrained
  restored = deepcopy(configured)
  restored.terminations["mount_success"] = deepcopy(
    constrained.terminations["mount_success"]
  )
  restored.rewards.pop("mount_near_goal_max_pose", None)
  _same(restored, constrained)
  _same(load_env_cfg(TASK), original)
  assert original.terminations["mount_success"].func is mount.mount_success
  assert configured.terminations["mount_success"].func is ready.mount_readiness_success
  assert list(configured.terminations)[-2:] == [
    "mount_joint_limit_violation",
    "mount_success",
  ]
  assert configured.rewards["mount_completion"].func is mount.mount_completion
  assert ("mount_near_goal_max_pose" in configured.rewards) == (weight > 0)
  assert recipe == readiness_objective(weight)
  assert (
    board_aware_mount_runner_cfg("floor_free").board_mount_readiness_objective is None
  )
  assert audit.GUARD_LIMITS == GUARD_LIMITS
  assert audit.GUARD_DWELL_S == recipe["guard_dwell_s"]
  # Existing audit takes the physical dwell then removes training success/bonus.
  baseline_audit, selected_audit = deepcopy(original), deepcopy(configured)
  baseline_dwell = audit.configure_audit(baseline_audit)
  selected_dwell = audit.configure_audit(selected_audit)
  assert baseline_dwell == selected_dwell == 1.5
  assert "mount_success" not in selected_audit.terminations
  assert "mount_completion" not in selected_audit.rewards


@pytest.mark.parametrize("weight", [None, True, -0.01, 11, float("nan"), float("inf")])
def test_coefficient_is_required_finite_and_bounded_in_api(weight):
  with pytest.raises(ValueError):
    readiness_objective(weight)


@pytest.mark.parametrize(
  "extra",
  [
    ["--readiness-objective"],
    ["--readiness-pose-lambda=0"],
    ["--readiness-objective", "--readiness-pose-lambda=11"],
    ["--readiness-objective", "--readiness-pose-lambda=nan"],
    ["--readiness-objective", "--readiness-pose-lambda=-1"],
  ],
)
def test_cli_rejects_implicit_or_invalid_selection(tmp_path, extra):
  with pytest.raises(SystemExit):
    cli.parse_args(["--stage=settle_fixed", "--output-dir", str(tmp_path)] + extra)


def test_cli_default_and_explicit_zero_are_distinct(tmp_path):
  arguments = ["--stage=settle_fixed", "--output-dir", str(tmp_path)]
  legacy = cli.parse_args(arguments)
  selected = cli.parse_args(
    arguments + ["--readiness-objective", "--readiness-pose-lambda=0"]
  )
  assert not legacy.readiness_objective and legacy.readiness_pose_lambda is None
  assert selected.readiness_objective and selected.readiness_pose_lambda == 0


@pytest.mark.parametrize(
  "change", ["gamma", "dt", "bonus", "weight", "success", "failure_order", "metadata"]
)
def test_changed_recipe_is_rejected(change):
  _, _, cfg, recipe = _configured(2.0)
  gamma = 0.99
  if change == "gamma":
    gamma = 0.98
  if change == "dt":
    cfg.decimation += 1
  if change == "bonus":
    cfg.rewards["mount_completion"].weight = 49
  if change == "weight":
    cfg.rewards["mount_near_goal_max_pose"].weight = 1
  if change == "success":
    cfg.terminations["mount_success"].params["guard_dwell_s"] = 0.5
  if change == "failure_order":
    cfg.terminations["late_failure"] = TerminationTermCfg(func=mount.mount_failure)
  if change == "metadata":
    recipe = None
  with pytest.raises(ValueError):
    ready.validate_readiness_configuration(cfg, recipe, gamma=gamma)


def _env(n=4):
  metrics = {
    "stable": torch.ones(n, dtype=torch.bool),
    "deck_contacts": torch.ones(n, 2, dtype=torch.bool),
    "ground_contacts": torch.ones(n, 2, dtype=torch.bool),
    "joint_error": torch.zeros(n, 12),
  }
  data = SimpleNamespace(
    projected_gravity_b=torch.tensor([0.0, 0.0, -1.0]).expand(n, -1).clone(),
    root_link_ang_vel_b=torch.zeros(n, 3),
    joint_vel=torch.zeros(n, 12),
  )
  values = {
    name: torch.zeros(n, dtype=torch.bool)
    for name in ("timeout", "failure", "mount_success")
  }
  manager = SimpleNamespace(
    active_terms=list(values),
    get_term=lambda name: values[name],
    get_term_cfg=lambda name: SimpleNamespace(time_out=name == "timeout"),
  )
  env = SimpleNamespace(
    num_envs=n,
    device="cpu",
    step_dt=0.02,
    termination_manager=manager,
    scene={
      "robot": SimpleNamespace(
        data=data, find_joints=lambda names, **kw: (list(range(12)), names)
      )
    },
  )
  return env, metrics, values


def test_physical_dwell_alone_no_longer_ends_training_and_guard_gets_full_second(
  monkeypatch,
):
  env, metrics, values = _env(1)
  metrics["joint_error"][0, 8] = 0.4
  monkeypatch.setattr(mount, "mount_metrics", lambda _: metrics)
  legacy = mount.mount_success(None, env)
  selected = ready.mount_readiness_success(None, env)
  for _ in range(75):
    old = legacy(env, dwell_s=1.5)
    new = selected(env, dwell_s=1.5, guard_dwell_s=1.0)
  assert old.item() and not new.item()
  assert metrics["joint_error"].square().mean().sqrt() < 0.3
  metrics["joint_error"].zero_()
  for _ in range(49):
    assert not selected(env, dwell_s=1.5, guard_dwell_s=1.0).item()
  assert selected(env, dwell_s=1.5, guard_dwell_s=1.0).item()
  values["mount_success"].fill_(True)
  assert mount.mount_completion(env).item() == 50


def test_both_contiguous_timers_and_concurrent_failure_precedence(monkeypatch):
  env, metrics, values = _env()
  monkeypatch.setattr(mount, "mount_metrics", lambda _: metrics)
  selected = ready.mount_readiness_success(None, env)
  for step in range(75):
    metrics["stable"][1] = step != 40
    metrics["joint_error"][2, 0] = 0.4 if step == 40 else 0
    values["failure"][3] = step == 74
    result = selected(env, dwell_s=1.5, guard_dwell_s=1.0)
    if step < 74:
      assert not result.any()
  assert result.tolist() == [True, False, False, False]
  assert selected.stable_time[3] == selected.guard_time[3] == 0
  values["mount_success"][:] = True  # even stale/manual success cannot beat failure
  assert mount.mount_completion(env).tolist() == [50.0, 50.0, 50.0, 0.0]
  values["timeout"][0] = True
  assert not mount._failed(env)[0]
  assert ready.mount_readiness_success.__call__ is not mount.mount_success.__call__


@pytest.mark.parametrize(
  "selection,indices",
  [
    (torch.tensor([1]), [1]),
    (slice(1, 3), [1, 2]),
    (torch.tensor([], dtype=torch.long), []),
    (None, [0, 1, 2, 3]),
  ],
)
def test_reset_only_selected_worlds(selection, indices):
  env, _, _ = _env()
  selected = ready.mount_readiness_success(None, env)
  selected.stable_time[:] = torch.tensor([0.1, 0.2, 0.3, 0.4])
  selected.guard_time[:] = torch.tensor([0.5, 0.6, 0.7, 0.8])
  before = selected.stable_time.clone(), selected.guard_time.clone()
  selected.reset(selection)
  for i in range(4):
    assert selected.stable_time[i] == (0 if i in indices else before[0][i])
    assert selected.guard_time[i] == (0 if i in indices else before[1][i])


@pytest.mark.parametrize("name,limit", list(GUARD_LIMITS.items()))
def test_guard_thresholds_and_nonfinite_match_unchanged_audit(monkeypatch, name, limit):
  env, metrics, _ = _env(5)
  values = {key: torch.zeros(5) for key in GUARD_LIMITS}
  boundary = torch.tensor(limit)
  values[name][:] = torch.stack(
    (
      torch.nextafter(boundary, torch.tensor(-float("inf"))),
      boundary,
      torch.nextafter(boundary, torch.tensor(float("inf"))),
      torch.tensor(float("nan")),
      torch.tensor(float("inf")),
    )
  )
  monkeypatch.setattr(ready, "guard_measurements", lambda *_: values)
  expected = audit.readiness_proxy(*(value.numpy() for value in values.values()))
  assert expected.tolist() == [True, True, False, False, False]
  np.testing.assert_array_equal(ready.guard_ready(env, metrics).numpy(), expected)
  metrics["deck_contacts"][0, 1] = False
  assert not ready.guard_ready(env, metrics)[0]


def test_true_guard_measurements_use_absolute_tilt_actual_velocities_and_max_error():
  env, metrics, _ = _env(1)
  data = env.scene["robot"].data
  data.projected_gravity_b[0] = torch.tensor([0.0, 0.5, -np.sqrt(0.75)])
  data.root_link_ang_vel_b[0] = torch.tensor([0.3, 0.4, 0.0])
  data.joint_vel[0, 8] = -1.2
  metrics["joint_error"][0, 8] = -0.4
  measured = ready.guard_measurements(env, metrics)
  assert measured["body_tilt"].item() == pytest.approx(np.pi / 6)
  assert measured["angular_speed"].item() == pytest.approx(0.5)
  assert measured["joint_speed"].item() == pytest.approx(1.2)
  assert measured["rider_pose_error"].item() == pytest.approx(0.4)


def test_bounded_pose_reward_only_inside_unchanged_physical_goal(monkeypatch):
  env, metrics, _ = _env(4)
  metrics["stable"][1] = False
  metrics["joint_error"][2, 8] = 0.25
  metrics["joint_error"][3, 8] = float("nan")
  monkeypatch.setattr(mount, "mount_metrics", lambda _: metrics)
  actual = ready.near_goal_max_pose(env)
  torch.testing.assert_close(
    actual, torch.tensor([1, 0, np.exp(-1), 0], dtype=torch.float32)
  )
  assert torch.isfinite(actual).all() and (actual >= 0).all() and (actual <= 1).all()


def _state(updates=0, sha=None, total=None):
  return {
    "actor_updates_since_load": updates,
    "source_checkpoint_sha256": sha,
    "actor_updates_completed": (
      max(updates, 1000 if sha else 0) if total is None else total
    ),
  }


def test_old_recipe_compatibility_and_nonretroactive_objective_transition():
  legacy = ReadinessObjectiveProvenance()
  assert legacy.infos(_state()) == {}
  target = ReadinessObjectiveProvenance(readiness_objective(0))
  assert target.prepare_load({}, _state(), False) is None
  target.accept_load(None, False)
  state = _state(0, "a" * 64)
  initial = target.infos(state)[READINESS_KEY]
  assert initial["last_ppo_objective"] is None
  state["actor_updates_since_load"] = (
    1  # synthetic returned-update fixture, no optimizer
  )
  updated = target.infos(state)[READINESS_KEY]
  assert updated["last_ppo_objective"] == readiness_objective(0)
  assert updated["source_last_ppo_objective"] is None
  assert (
    validate_readiness_provenance(json.loads(json.dumps(updated)), state) == updated
  )


def test_resume_requires_same_explicit_recipe_but_actor_only_export_preserves_it():
  recipe = readiness_objective(2.0)
  source = ReadinessObjectiveProvenance(recipe)
  state = _state(7, "a" * 64)
  infos = source.infos(state)
  for configured in (None, readiness_objective(0)):
    runner = ReadinessObjectiveProvenance(configured)
    with pytest.raises(ValueError, match="same explicit"):
      runner.prepare_load(infos, state, False)
  resumed = ReadinessObjectiveProvenance(recipe)
  resumed.accept_load(resumed.prepare_load(infos, state, False), False)
  resumed_info = resumed.infos(_state(0, "b" * 64))[READINESS_KEY]
  assert (
    resumed_info["last_ppo_objective"]
    == resumed_info["source_last_ppo_objective"]
    == recipe
  )
  exported = ReadinessObjectiveProvenance()
  exported.accept_load(exported.prepare_load(infos, state, True), True)
  assert exported.configured is None
  assert exported.infos(_state(0, "b" * 64))[READINESS_KEY] == resumed_info


@pytest.mark.parametrize(
  "mutation", ["version", "threshold", "lambda", "count", "source", "retroactive"]
)
def test_corrupt_metadata_is_rejected_before_resume(mutation):
  adapter = ReadinessObjectiveProvenance(readiness_objective(0))
  state = _state(0, "a" * 64)
  infos = adapter.infos(state)
  value = infos[READINESS_KEY]
  if mutation == "version":
    value["schema_version"] = 99
  if mutation == "threshold":
    value["configured_objective"]["guard_limits"]["rider_pose_error"] = 0.3
  if mutation == "lambda":
    value["configured_objective"]["pose_lambda"] = float("nan")
  if mutation == "count":
    value["actor_updates_since_load"] = 1
  if mutation == "source":
    value["source_checkpoint_sha256"] = "b" * 64
  if mutation == "retroactive":
    value["last_ppo_objective"] = readiness_objective(0)
  with pytest.raises(ValueError):
    adapter.prepare_load(infos, state, False)


@pytest.mark.parametrize("sha,total", [(None, 0), (None, 1000), ("a" * 64, 0)])
def test_corrupt_joint_ancestry_cannot_attribute_objective_without_source_or_ppo(
  sha, total
):
  recipe = readiness_objective(0)
  adapter = ReadinessObjectiveProvenance(recipe)
  state = _state(0, sha, total)
  infos = adapter.infos(state)
  infos[READINESS_KEY]["source_last_ppo_objective"] = recipe
  infos[READINESS_KEY]["last_ppo_objective"] = recipe
  with pytest.raises(ValueError, match="PPO lineage"):
    adapter.prepare_load(infos, state, False)


def _bare_runner(recipe=None):
  """Exercise real metadata/save/load wiring without constructing any model."""
  runner = BoardAwareMountOnPolicyRunner.__new__(BoardAwareMountOnPolicyRunner)
  runner._board_contract = {"synthetic_test_contract": True}
  runner._board_stage = runner._board_policy_stage = "floor_free"
  runner._board_source_stage = runner._board_source_sha = None
  runner._board_actor_updates = runner._board_updates_since_load = 0
  runner._board_bc_steps = runner._board_bc_steps_since_load = 0
  runner._board_last_update_method = "baseline"
  runner._board_supervised_initialization = None
  runner._board_partial_load = False
  runner._board_archive_dir = None
  runner._board_readiness = ReadinessObjectiveProvenance(recipe)
  runner._mount_learning_rate = None
  runner._configured_mount_training_contract = None
  runner._loaded_mount_training_infos = {}
  runner._try_export = lambda: None
  runner.alg = SimpleNamespace(
    learning_rate=0.0003, save=lambda: {"synthetic_tensor": torch.zeros(1)}
  )
  runner.env = SimpleNamespace(unwrapped=SimpleNamespace(common_step_counter=0))
  runner.current_learning_iteration = 0
  runner.cfg = {"upload_model": False}
  return runner


def test_real_native_save_and_load_metadata_wiring_without_models(
  tmp_path, monkeypatch
):
  recipe = readiness_objective(0)
  source = _bare_runner(recipe)
  path = tmp_path / "synthetic_metadata_only.pt"
  captured = {}

  def capture_save(value, target):
    captured.update(deepcopy(value))
    # Only a hashable sentinel; no native checkpoint/model bytes are produced.
    path.write_bytes(b"metadata wiring test sentinel")

  monkeypatch.setattr(torch, "save", capture_save)
  monkeypatch.setattr(torch, "load", lambda *args, **kwargs: deepcopy(captured))
  source.save(str(path))
  saved = captured
  assert saved["infos"][READINESS_KEY]["configured_objective"] == recipe
  assert saved["infos"][READINESS_KEY]["last_ppo_objective"] is None
  before = deepcopy(saved["infos"]["board_aware_training_state"])
  calls = []
  monkeypatch.setattr(
    MountOnPolicyRunner, "load", lambda *args: calls.append(True) or saved["infos"]
  )
  rejected = _bare_runner()
  with pytest.raises(ValueError, match="same explicit"):
    rejected.load(str(path))
  assert calls == []  # metadata rejection happens before inherited native load
  resumed = _bare_runner(recipe)
  resumed.load(str(path))
  assert calls == [True]
  resumed_state = resumed.board_aware_training_infos()["board_aware_training_state"]
  assert (
    resumed_state["actor_updates_completed"] == before["actor_updates_completed"] == 0
  )
  assert (
    resumed_state["bc_optimizer_steps_completed"]
    == before["bc_optimizer_steps_completed"]
    == 0
  )
  assert (
    resumed_state["source_checkpoint_sha256"]
    == hashlib.sha256(path.read_bytes()).hexdigest()
  )
  exported = _bare_runner()
  exported.load(str(path), load_cfg={"actor": True})
  policy = {"contract_version": 4, "mount_skill": {}}
  exported.stamp_board_aware_policy(policy)  # shared automatic/standalone-export stamp
  assert policy[READINESS_KEY]["configured_objective"] == recipe
  assert policy[READINESS_KEY]["last_ppo_objective"] is None
  assert exported._board_readiness.configured is None
  assert validate_readiness_provenance(
    policy[READINESS_KEY], policy["board_aware_training_state"]
  )


def test_caller_cannot_forge_readiness_metadata_on_legacy_native_save(tmp_path):
  legacy = _bare_runner()
  with pytest.raises(ValueError, match="unconfigured readiness"):
    legacy.save(str(tmp_path / "not_created.pt"), {READINESS_KEY: {}})
  assert not (tmp_path / "not_created.pt").exists()


def test_actual_managers_pay_only_ready_success_with_concurrent_hard_limit_failure(
  monkeypatch,
):
  _, _, cfg, _ = _configured(0)
  env, metrics, _ = _env()
  robot = env.scene["robot"]
  robot.data.joint_pos = torch.zeros(4, 12)
  robot.data.joint_pos_limits = torch.tensor([-0.5, 0.5]).expand(4, 12, 2).clone()
  monkeypatch.setattr(mount, "mount_metrics", lambda _: metrics)
  env.termination_manager = TerminationManager(
    {
      "timeout": TerminationTermCfg(
        func=lambda _: torch.tensor([False, False, True, False]), time_out=True
      ),
      "mount_joint_limit_violation": cfg.terminations["mount_joint_limit_violation"],
      "mount_success": cfg.terminations["mount_success"],
    },
    env,
  )
  manager = env.termination_manager
  success = manager.get_term_cfg("mount_success").func
  assert isinstance(success, ready.mount_readiness_success)
  success.stable_time[:] = 1.5 - env.step_dt
  success.guard_time[:] = 1.0 - env.step_dt
  robot.data.joint_pos[1, 8] = torch.nextafter(
    torch.tensor(0.5 + 1e-4), torch.tensor(float("inf"))
  )
  metrics["stable"][2] = False
  metrics["joint_error"][3, 8] = 0.4
  assert manager.compute().tolist() == [True, True, True, False]
  assert manager.get_term("mount_success").tolist() == [True, False, False, False]
  reward = RewardManager(
    {name: cfg.rewards[name] for name in ("mount_completion", "mount_failure")}, env
  )
  torch.testing.assert_close(
    reward.compute(env.step_dt), torch.tensor([50.0, -10.0, 0.0, 0.0])
  )
  previous = success.stable_time.clone(), success.guard_time.clone()
  manager.reset(torch.tensor([0]))
  assert success.stable_time[0] == success.guard_time[0] == 0
  torch.testing.assert_close(success.stable_time[1:], previous[0][1:])
  torch.testing.assert_close(success.guard_time[1:], previous[1][1:])


def test_local_cli_binds_run_recipe_and_training_config_without_constructing_runtime(
  tmp_path, monkeypatch
):
  from mjlab.scripts import export_pupper_policy, train

  captured = {}

  def fake_train(task, cfg, output):
    captured.update(task=task, cfg=cfg)
    (output / "model_0.pt").write_bytes(b"CLI wiring sentinel; not a native checkpoint")

  def fake_export(task, cfg):
    assert task == TASK
    from pathlib import Path

    Path(cfg.output).write_text(
      json.dumps({"contract_version": 4, "mount_skill": {"schema_version": 3}})
    )

  monkeypatch.setattr(train, "run_train", fake_train)
  monkeypatch.setattr(export_pupper_policy, "run_export", fake_export)
  output = tmp_path / "local_hook"
  cli.main(
    [
      "--stage=floor_free",
      "--from-scratch",
      "--device=cpu",
      "--iterations=1",
      "--output-dir",
      str(output),
      "--readiness-objective",
      "--readiness-pose-lambda=0",
    ]
  )
  record = json.loads((output / "run.json").read_text())
  recipe = readiness_objective(0)
  assert record["board_mount_readiness_objective"] == recipe
  assert captured["cfg"].agent.board_mount_readiness_objective == recipe
  assert (
    captured["cfg"].env.terminations["mount_success"].func
    is ready.mount_readiness_success
  )
  assert record["learning_iterations_requested"] == 1
  assert (
    "ppo_updates" not in record
  )  # never invent completed updates from requested work


def _smoke_installation():
  _, _, cfg, recipe = _configured(2.0)
  env, _, _ = _env(2)
  env.cfg = cfg
  live = ready.mount_readiness_success(None, env)
  env.termination_manager = SimpleNamespace(
    get_term_cfg=lambda name: SimpleNamespace(func=live)
  )
  return env, recipe, live


def test_runtime_smoke_evidence_checks_live_term_without_claiming_learning():
  env, recipe, _ = _smoke_installation()
  result = cli.readiness_smoke_evidence(env, recipe, policy_steps=10)
  assert result["physical_dwell_s"] == 1.5
  assert result["guard_dwell_s"] == 1.0
  assert result["pose_lambda"] == 2.0
  assert result["num_envs"] == 2
  assert result["policy_steps"] == 10 and result["ppo_updates"] == 0
  assert result["installed_success_class"].endswith(".mount_readiness_success")


@pytest.mark.parametrize(
  "fault", ["legacy_term", "timer_shape", "timer_nan", "steps", "reward"]
)
def test_runtime_smoke_rejects_mismatched_or_invalid_live_installation(fault):
  env, recipe, live = _smoke_installation()
  if fault == "legacy_term":
    env.termination_manager.get_term_cfg = lambda name: SimpleNamespace(
      func=mount.mount_success(None, env)
    )
  elif fault == "timer_shape":
    live.stable_time = torch.zeros(1)
  elif fault == "timer_nan":
    live.guard_time[0] = float("nan")
  elif fault == "reward":
    env.cfg.rewards["mount_near_goal_max_pose"].weight = 1.0
  with pytest.raises((ValueError, RuntimeError)):
    cli.readiness_smoke_evidence(
      env, recipe, policy_steps=9 if fault == "steps" else 10
    )
