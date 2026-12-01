"""Training/audit hard-limit agreement, without physics or policy updates."""

from __future__ import annotations

import importlib.util
import json
import sys
from copy import deepcopy
from dataclasses import fields, is_dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast, get_type_hints

import numpy as np
import pytest
import torch

import mjlab.tasks  # noqa: F401 -- register configurations, not environments
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.reward_manager import RewardManager
from mjlab.managers.termination_manager import TerminationManager, TerminationTermCfg
from mjlab.tasks.pupper_skate.mdp import mount
from mjlab.tasks.registry import load_env_cfg


def _tool(name: str) -> ModuleType:
  path = Path(__file__).parents[1] / "skateboard" / "tools" / f"{name}.py"
  spec = importlib.util.spec_from_file_location(f"constraint_test_{name}", path)
  assert spec is not None and spec.loader is not None
  module = importlib.util.module_from_spec(spec)
  sys.modules[spec.name] = module
  spec.loader.exec_module(module)
  return module


train_mount = _tool("train_mount")
mount_audit = _tool("mount_audit")
TERM = "mount_joint_limit_violation"
TASKS = tuple(train_mount.STAGES.values())


def _joint_env(position: torch.Tensor, limits: torch.Tensor) -> SimpleNamespace:
  data = SimpleNamespace(
    joint_pos=position,
    joint_pos_limits=limits,
    joint_pos_target=limits.mean(dim=-1),
  )
  return SimpleNamespace(
    num_envs=position.shape[0],
    device="cpu",
    step_dt=0.02,
    scene={"robot": SimpleNamespace(data=data)},
  )


def _same(actual: Any, expected: Any) -> None:
  """Compare full nested configs, including arrays and unchanged callables."""
  assert type(actual) is type(expected)
  if isinstance(actual, torch.Tensor):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
  elif isinstance(actual, np.ndarray):
    np.testing.assert_array_equal(actual, expected)
  elif is_dataclass(actual) and not isinstance(actual, type):
    for field in fields(actual):
      _same(getattr(actual, field.name), getattr(expected, field.name))
  elif isinstance(actual, dict):
    assert list(actual) == list(expected)
    for key in actual:
      _same(actual[key], expected[key])
  elif isinstance(actual, (tuple, list)):
    assert len(actual) == len(expected)
    for left, right in zip(actual, expected, strict=True):
      _same(left, right)
  else:
    assert actual == expected


@pytest.mark.parametrize("joint", range(12))
@pytest.mark.parametrize("side", (0, 1), ids=("lower", "upper"))
def test_float32_boundary_and_nextafter_match_unchanged_audit(joint: int, side: int):
  # Distinct limits across joints and worlds catch accidental scalar/default use.
  lower = np.linspace(-1.3, -0.4, 12, dtype=np.float32)[None, :]
  lower = lower + np.arange(6, dtype=np.float32)[:, None] * np.float32(0.073)
  limits = np.stack((lower, lower + np.float32(1.8)), axis=-1)
  q = limits.mean(axis=-1)
  sign = np.float32(-1 if side == 0 else 1)
  threshold = limits[:, joint, side] + sign * np.float32(1e-4)
  q[1, joint] = limits[1, joint, side]
  q[2, joint] = np.nextafter(threshold[2], -sign * np.float32(np.inf))
  q[3, joint] = threshold[3]
  q[4, joint] = np.nextafter(threshold[4], sign * np.float32(np.inf))
  # Preserve the public audit's literal expression, including scalar promotion.
  expected = np.any((q < limits[..., 0] - 1e-4) | (q > limits[..., 1] + 1e-4), axis=1)
  assert expected.tolist() == [False, False, False, False, True, False]
  raw = _joint_env(torch.from_numpy(q.copy()), torch.from_numpy(limits.copy()))
  actual = mount.mount_joint_limit_violation(cast(ManagerBasedRlEnv, raw))
  assert mount.MOUNT_JOINT_LIMIT_TOLERANCE == 1e-4
  assert actual.dtype == torch.bool and actual.shape == (6,)
  np.testing.assert_array_equal(actual.numpy(), expected)
  np.testing.assert_array_equal(raw.scene["robot"].data.joint_pos.numpy(), q)
  np.testing.assert_array_equal(
    raw.scene["robot"].data.joint_pos_limits.numpy(), limits
  )


def test_actual_overshoot_is_detected_even_when_commanded_targets_are_interior():
  limits = torch.tensor([-0.5, 0.5]).expand(2, 12, 2).clone()
  q = torch.zeros(2, 12)
  threshold = limits[0, 11, 1] + 1e-4
  q[0, 11] = torch.nextafter(threshold, torch.tensor(float("inf")))
  raw = _joint_env(q, limits)
  target = raw.scene["robot"].data.joint_pos_target
  assert ((target > limits[..., 0]) & (target < limits[..., 1])).all()
  assert mount.mount_joint_limit_violation(cast(ManagerBasedRlEnv, raw)).tolist() == [
    True,
    False,
  ]
  # Conversely, a target outside the limit is not itself a measured crossing.
  target[1, 0] = 3.0
  assert mount.mount_joint_limit_violation(cast(ManagerBasedRlEnv, raw)).tolist() == [
    True,
    False,
  ]


@pytest.mark.parametrize("task_id", TASKS)
def test_training_overlay_changes_only_the_new_failure_term(task_id: str):
  cfg = load_env_cfg(task_id)
  before = deepcopy(cfg)
  configured, metadata = train_mount.configure_mount_training_constraints(
    cfg, task_id=task_id, training=True
  )
  assert configured is not cfg
  _same(cfg, before)
  assert list(configured.terminations)[-2:] == [TERM, "mount_success"]
  term = configured.terminations[TERM]
  assert term.func is mount.mount_joint_limit_violation
  assert term.time_out is False and term.params == {}
  without_overlay = deepcopy(configured)
  without_overlay.terminations.pop(TERM)
  # This includes action semantics, rewards, physics, sensors, resets and dwell.
  _same(without_overlay, before)
  assert configured.rewards["mount_failure"].weight == -10.0
  assert configured.rewards["mount_completion"].weight == 50.0
  assert configured.terminations["mount_success"].params["dwell_s"] == 1.5
  assert metadata["task_id"] == task_id
  # A nested mutation of the returned config cannot leak back to the registry.
  configured.terminations["mount_success"].params["dwell_s"] = 99.0
  _same(cfg, before)
  _same(load_env_cfg(task_id), before)


@pytest.mark.parametrize("task_id", TASKS)
@pytest.mark.parametrize("play", (False, True))
def test_registered_play_and_audit_configs_keep_original_episode_evolution(
  task_id: str, play: bool
):
  original = load_env_cfg(task_id, play=play)
  train_mount.configure_mount_training_constraints(
    original, task_id=task_id, training=True
  )
  evaluation = load_env_cfg(task_id, play=play)
  _same(evaluation, original)
  assert TERM not in evaluation.terminations
  dwell = mount_audit.configure_audit(evaluation)
  assert dwell == 1.5 and evaluation.auto_reset is False
  assert TERM not in evaluation.terminations
  assert "mount_success" not in evaluation.terminations
  assert "mount_completion" not in evaluation.rewards


def test_flat_typed_training_metadata_survives_json_without_coercion():
  task_id = TASKS[-1]
  _, metadata = train_mount.configure_mount_training_constraints(
    load_env_cfg(task_id), task_id=task_id, training=True
  )
  expected = {
    "schema_version": 1,
    "scope": "training_only",
    "task_id": task_id,
    "termination": TERM,
    "position_source": "robot.data.joint_pos",
    "limits_source": "robot.data.joint_pos_limits",
    "tolerance_rad": 1e-4,
    "predicate": "any(q < lower - tolerance or q > upper + tolerance)",
    "time_out": False,
    "before_termination": "mount_success",
    "failure_reward_weight": -10.0,
    "evaluation_config_changed": False,
  }
  assert set(get_type_hints(mount.MountTrainingContract)) == set(expected)
  _same(metadata, expected)
  _same(json.loads(json.dumps(metadata, allow_nan=False)), expected)


def test_real_managers_veto_goal_and_pay_failure_on_the_dwell_boundary(monkeypatch):
  cfg, _ = train_mount.configure_mount_training_constraints(
    load_env_cfg(TASKS[-1]), task_id=TASKS[-1], training=True
  )
  q = torch.zeros(4, 12)
  limits = torch.tensor([-0.5, 0.5]).expand(4, 12, 2).clone()
  raw = _joint_env(q, limits)
  ready = torch.tensor([True, True, False, False])
  monkeypatch.setattr(mount, "mount_ready", lambda _: ready)
  # Only timeout is synthetic; failure and dwell use the installed real terms.
  terminations = {
    "test_timeout": TerminationTermCfg(
      func=lambda _: torch.tensor([False, False, True, False]), time_out=True
    ),
    TERM: cfg.terminations[TERM],
    "mount_success": cfg.terminations["mount_success"],
  }
  env = cast(ManagerBasedRlEnv, raw)
  raw.termination_manager = TerminationManager(terminations, env)
  manager = raw.termination_manager
  success = cast(mount.mount_success, manager.get_term_cfg("mount_success").func)
  success.stable_time[:] = 1.5 - raw.step_dt
  # The crossing first occurs at the prospective completion step.
  q[1, 7] = torch.nextafter(limits[1, 7, 1] + 1e-4, torch.tensor(float("inf")))
  assert manager.compute().tolist() == [True, True, True, False]
  assert manager.get_term(TERM).tolist() == [False, True, False, False]
  assert manager.get_term("mount_success").tolist() == [True, False, False, False]
  assert manager.terminated.tolist() == [True, True, False, False]
  assert manager.time_outs.tolist() == [False, False, True, False]
  torch.testing.assert_close(success.stable_time, torch.tensor([1.5, 0.0, 0.0, 0.0]))
  rewards = RewardManager(
    {name: cfg.rewards[name] for name in ("mount_completion", "mount_failure")}, env
  )
  torch.testing.assert_close(
    rewards.compute(raw.step_dt), torch.tensor([50, -10, 0, 0.0])
  )
  assert dict(rewards.get_active_iterable_terms(1))["mount_completion"] == [0.0]
  # A reset clears dwell; recovery cannot inherit the rejected completion time.
  manager.reset(torch.tensor([1]))
  q[1, 7] = 0.0
  manager.compute()
  assert not manager.get_term("mount_success")[1]
  assert success.stable_time[1].item() == pytest.approx(raw.step_dt)


@pytest.mark.parametrize("training", (False, 1))
def test_rejects_nontraining_or_truthy_nonboolean_use(training):
  cfg = load_env_cfg(TASKS[-1])
  before = deepcopy(cfg)
  with pytest.raises(ValueError, match="training only"):
    train_mount.configure_mount_training_constraints(
      cfg, task_id=TASKS[-1], training=training
    )
  _same(cfg, before)


@pytest.mark.parametrize(
  "invalid",
  (
    "wrong_task",
    "missing_goal",
    "goal_wrong_function",
    "goal_timeout",
    "goal_not_last",
    "missing_failure_reward",
    "failure_wrong_function",
    "duplicate",
  ),
)
def test_rejects_incompatible_config_before_mutating_it(invalid: str):
  task_id = TASKS[-1]
  cfg = load_env_cfg(task_id)
  if invalid == "wrong_task":
    task_id = "Mjlab-SkateSplit-Ride-Pupper-v3"
  elif invalid == "missing_goal":
    cfg.terminations.pop("mount_success")
  elif invalid == "goal_wrong_function":
    cfg.terminations["mount_success"].func = mount.mount_out_of_reach
  elif invalid == "goal_timeout":
    cfg.terminations["mount_success"].time_out = True
  elif invalid == "goal_not_last":
    cfg.terminations["late_failure"] = TerminationTermCfg(func=mount.mount_out_of_reach)
  elif invalid == "missing_failure_reward":
    cfg.rewards.pop("mount_failure")
  elif invalid == "failure_wrong_function":
    cfg.rewards["mount_failure"].func = mount.mount_completion
  else:
    cfg.terminations[TERM] = TerminationTermCfg(func=mount.mount_joint_limit_violation)
  before = deepcopy(cfg)
  with pytest.raises(ValueError):
    train_mount.configure_mount_training_constraints(
      cfg, task_id=task_id, training=True
    )
  _same(cfg, before)
