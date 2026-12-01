"""Real RSL value-update checks with a small deterministic transition fixture.

The fixture verifies implementation accounting, not mounting physics or learning.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

from mjlab.tasks.pupper_skate.mdp.mount_reference import MountReferenceAction
from mjlab.tasks.pupper_skate.reference_learning import (
  ReferenceWarmupError,
  run_reference_critic_warmup,
)


class TransitionFixture:
  def __init__(self, num_envs: int = 4):
    self.num_envs = num_envs
    self.device = "cpu"
    self.unwrapped = self
    self.cfg = SimpleNamespace(is_finite_horizon=True, episode_length_s=15.0)
    self.step_dt = 0.02
    self.max_episode_length = 750
    self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long)
    self.action = object.__new__(MountReferenceAction)
    self.action.reference_tick = torch.zeros(num_envs, dtype=torch.long)
    self.action.reference_active = torch.ones(num_envs, dtype=torch.bool)
    self.action_manager = SimpleNamespace(get_term=lambda _: self.action)
    self.applied = []
    self.steps = 0
    self.extra = {}
    self.fail = None

  def get_observations(self):
    index = torch.arange(self.num_envs, dtype=torch.float32)[:, None]
    phase = self.episode_length_buf[:, None].float()
    return TensorDict(
      {
        "actor": torch.cat([index + phase, index - phase, phase + 1, index + 1], 1),
        "critic": torch.cat(
          [index + phase, index - phase, phase + 1, index + 1, phase / 10], 1
        ),
      },
      batch_size=[self.num_envs],
    )

  def step(self, actions):
    if self.fail is not None:
      raise self.fail
    self.applied.append(actions.clone())
    self.steps += 1
    self.episode_length_buf += 1
    self.action.reference_tick += 1
    done = (self.episode_length_buf + torch.arange(self.num_envs)) % 5 == 0
    self.episode_length_buf[done] = 0
    self.action.reference_tick[done] = 0
    reward = torch.arange(self.num_envs).float() * 0.1 + 1
    return self.get_observations(), reward, done.long(), self.extra.copy()


def make_runner() -> Any:
  torch.manual_seed(19)
  env = TransitionFixture()
  obs = env.get_observations()
  groups = {"actor": ["actor"], "critic": ["critic"]}
  actor = MLPModel(
    obs,
    groups,
    "actor",
    12,
    hidden_dims=(8,),
    obs_normalization=True,
    distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.03},
  )
  critic = MLPModel(obs, groups, "critic", 1, hidden_dims=(8,), obs_normalization=True)
  head = actor.mlp[-1]
  assert isinstance(head, torch.nn.Linear) and head.bias is not None
  with torch.no_grad():
    head.weight.zero_()
    head.bias.zero_()
  storage = RolloutStorage("rl", env.num_envs, 4, obs, (12,))
  alg = PPO(
    actor,
    critic,
    storage,
    num_learning_epochs=2,
    num_mini_batches=2,
    learning_rate=0.01,
    entropy_coef=0.013,
    schedule="adaptive",
  )
  logger = SimpleNamespace(writer=Mock(), process_env_step=Mock())
  return SimpleNamespace(
    alg=alg,
    env=env,
    device="cpu",
    logger=logger,
    cfg={"num_steps_per_env": 4},
    is_distributed=False,
    current_learning_iteration=23,
  )


def parameter_copies(model):
  return [parameter.clone() for parameter in model.parameters()]


def assert_parameters_equal(model, copies):
  assert all(torch.equal(p, q) for p, q in zip(model.parameters(), copies, strict=True))


def assert_state_equal(actual, saved):
  for key, value in saved.items():
    if isinstance(value, torch.Tensor):
      assert torch.equal(actual[key], value)
    else:
      assert actual[key] == value


def test_real_value_update_preserves_actor_and_adam_state():
  runner = make_runner()
  alg = runner.alg
  # Populate Adam momentum, then restore the valid zero-residual output head.
  for parameter in (*alg.actor.parameters(), *alg.critic.parameters()):
    parameter.grad = torch.ones_like(parameter)
  alg.optimizer.step()
  with torch.no_grad():
    alg.actor.mlp[-1].weight.zero_()
    alg.actor.mlp[-1].bias.zero_()
  actor = parameter_copies(alg.actor)
  critic = parameter_copies(alg.critic)
  optimizer = {p: copy.deepcopy(alg.optimizer.state[p]) for p in alg.actor.parameters()}
  callbacks = []
  report = run_reference_critic_warmup(
    runner, 2, completed_iterations=3, on_iteration=callbacks.append
  )
  assert_parameters_equal(alg.actor, actor)
  assert any(
    not torch.equal(p, q) for p, q in zip(alg.critic.parameters(), critic, strict=True)
  )
  for parameter, state in optimizer.items():
    assert_state_equal(alg.optimizer.state[parameter], state)
  assert len(runner.env.applied) == 8
  assert all(torch.count_nonzero(actions) == 0 for actions in runner.env.applied)
  assert torch.count_nonzero(alg.storage.actions) == 0
  assert runner.current_learning_iteration == 23
  assert report["ppo_actor_updates"] == 0
  assert report["completed_iterations"] == 5
  assert report["collected_transitions"] == 32
  assert [row["completed_iterations"] for row in callbacks] == [4, 5]
  assert report["normalizers_frozen"]
  assert alg.actor.obs_normalizer.until == alg.critic.obs_normalizer.until == 0
  assert alg.actor.obs_normalizer.count == alg.critic.obs_normalizer.count == 32
  assert alg.storage.step == 0 and alg.transition.actions is None
  assert alg.schedule == "adaptive" and alg.learning_rate == 0.01
  assert alg.entropy_coef == 0.013
  assert runner.logger.process_env_step.call_count == 0
  assert runner.logger.writer.add_scalar.call_count == 8


def test_records_applied_actions_and_recomputed_zero_log_probability():
  runner = make_runner()
  recorded = []
  process = runner.alg.process_env_step

  def inspect(*args):
    transition = runner.alg.transition
    expected = runner.alg.actor.get_output_log_prob(
      torch.zeros_like(transition.actions)
    )
    assert torch.equal(transition.actions_log_prob, expected)
    recorded.append(transition.actions.clone())
    process(*args)

  runner.alg.process_env_step = inspect
  run_reference_critic_warmup(runner, 1)
  assert all(
    torch.equal(a, b) for a, b in zip(recorded, runner.env.applied, strict=True)
  )


def test_reopens_normalizers_and_restores_mixed_modes_and_flags():
  runner = make_runner()
  alg = runner.alg
  alg.actor.eval()
  alg.critic.train()
  alg.critic.mlp[0].eval()
  first = next(alg.actor.parameters())
  first.requires_grad_(False)
  modes = [
    (m, m.training) for model in (alg.actor, alg.critic) for m in model.modules()
  ]
  flags = [p.requires_grad for p in alg.actor.parameters()]
  alg.actor.obs_normalizer.until = 0
  alg.critic.obs_normalizer.until = 999
  run_reference_critic_warmup(runner, 1, freeze_normalizers=False)
  assert alg.actor.obs_normalizer.count == alg.critic.obs_normalizer.count == 16
  assert alg.actor.obs_normalizer.until == 0
  assert alg.critic.obs_normalizer.until == 999
  assert all(module.training == mode for module, mode in modes)
  assert [p.requires_grad for p in alg.actor.parameters()] == flags


@pytest.mark.parametrize("invalid", [0, -1, 1.5, True])
def test_rejects_bad_iteration_count_without_advancing(invalid):
  runner = make_runner()
  with pytest.raises(ValueError, match="iterations"):
    run_reference_critic_warmup(runner, invalid)
  assert runner.env.steps == 0


@pytest.mark.parametrize(
  "change",
  [
    lambda r: setattr(r.env.cfg, "is_finite_horizon", False),
    lambda r: setattr(r.env.cfg, "episode_length_s", 20.0),
    lambda r: r.env.episode_length_buf.fill_(1),
    lambda r: r.env.action.reference_tick.fill_(1),
    lambda r: r.env.action.reference_active.fill_(False),
    lambda r: setattr(r.alg.storage, "step", 1),
    lambda r: setattr(r.alg, "is_multi_gpu", True),
    lambda r: setattr(r.alg, "rnd", object()),
  ],
)
def test_rejects_invalid_task_or_rollout_state(change):
  runner = make_runner()
  change(runner)
  with pytest.raises(ValueError):
    run_reference_critic_warmup(runner, 1)
  assert runner.env.steps == 0


def test_rejects_nonzero_actor_head_before_collecting():
  runner = make_runner()
  with torch.no_grad():
    runner.alg.actor.mlp[-1].bias[0] = 1e-9
  with pytest.raises(ValueError, match="exactly zero"):
    run_reference_critic_warmup(runner, 1)
  assert runner.env.steps == 0


def test_rejects_shared_parameters():
  runner = make_runner()
  runner.alg.critic.register_parameter(
    "shared_actor_parameter", next(runner.alg.actor.parameters())
  )
  with pytest.raises(ValueError, match="share"):
    run_reference_critic_warmup(runner, 1)


def test_finite_horizon_never_bootstraps_timeout_extras():
  runner = make_runner()
  runner.env.extra["time_outs"] = torch.zeros(4)
  with pytest.raises(ReferenceWarmupError, match="timeout bootstrapping") as error:
    run_reference_critic_warmup(runner, 1)
  assert error.value.report["collected_transitions"] == 4
  assert not error.value.report["partial_update_possible"]
  assert runner.alg.storage.step == 0
  assert runner.alg.transition.actions is None


def test_partial_update_failure_restores_control_settings_and_reports_uncertainty():
  runner = make_runner()
  alg = runner.alg
  actor = parameter_copies(alg.actor)
  alg.actor.obs_normalizer.until = 0
  alg.critic.obs_normalizer.until = 17
  original = alg.update

  def fail_after_mutation():
    assert alg.schedule == "fixed" and alg.entropy_coef == 0
    original()
    raise ArithmeticError("partially applied optimizer update")

  alg.update = fail_after_mutation
  with pytest.raises(ReferenceWarmupError) as error:
    run_reference_critic_warmup(runner, 2)
  report = error.value.report
  assert report["status"] == "failed" and report["partial_update_possible"]
  assert report["completed_iterations"] == 0
  assert report["collected_transitions"] == 16
  assert_parameters_equal(alg.actor, actor)
  assert alg.schedule == "adaptive" and alg.entropy_coef == 0.013
  assert alg.learning_rate == alg.optimizer.param_groups[0]["lr"] == 0.01
  assert alg.actor.obs_normalizer.until == 0
  assert alg.critic.obs_normalizer.until == 17
  assert all(p.requires_grad for p in alg.actor.parameters())
  assert alg.storage.step == 0 and alg.transition.observations is None


def test_callback_failure_records_completed_update_without_claiming_roll_back():
  runner = make_runner()

  def fail(_):
    raise RuntimeError("checkpoint callback failure")

  with pytest.raises(ReferenceWarmupError) as error:
    run_reference_critic_warmup(runner, 2, on_iteration=fail)
  assert error.value.report["completed_iterations"] == 1
  assert not error.value.report["partial_update_possible"]
  assert "not rolled back" in error.value.report["recovery"]


def test_returned_nonfinite_loss_records_optimizer_mutation():
  runner = make_runner()
  original = runner.alg.update

  def invalid_loss():
    losses = original()
    losses["value"] = float("nan")
    return losses

  runner.alg.update = invalid_loss
  with pytest.raises(
    ReferenceWarmupError, match="Non-finite critic warmup loss"
  ) as error:
    run_reference_critic_warmup(runner, 1)
  report = error.value.report
  assert report["completed_iterations"] == 0
  assert report["optimizer_update_attempts"] == 1
  assert report["optimizer_updates_returned"] == 1
  assert report["unvalidated_optimizer_update"]
  assert report["partial_update_possible"]


def test_nonfinite_observation_is_rejected_with_restored_actor():
  runner = make_runner()
  step = runner.env.step

  def inf_step(actions):
    obs, rewards, done, extra = step(actions)
    obs["actor"][0, 0] = float("inf")
    return obs, rewards, done, extra

  runner.env.step = inf_step
  with pytest.raises(ReferenceWarmupError, match="Non-finite observations"):
    run_reference_critic_warmup(runner, 1)
  assert all(p.requires_grad for p in runner.alg.actor.parameters())
  assert runner.alg.transition.actions is None


def test_keyboard_interrupt_preserves_interrupt_type_and_progress():
  runner = make_runner()
  runner.env.fail = KeyboardInterrupt()
  with pytest.raises(KeyboardInterrupt) as error:
    run_reference_critic_warmup(runner, 1)
  assert error.value.__dict__["reference_warmup_report"]["status"] == "failed"
  assert runner.alg.schedule == "adaptive"
  assert runner.alg.storage.step == 0
