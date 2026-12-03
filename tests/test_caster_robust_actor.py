"""Actual pinned actor/AdamW/export checks; saved observations, no simulator.

Optimizer steps below test frozen-block correctness with an artificial loss.
They are not PPO training, physical rollouts or evidence of improved mounting.
"""

from __future__ import annotations

import io
import json
import tarfile
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP
from rsl_rl.modules.distribution import GaussianDistribution
from rsl_rl.modules.normalization import EmpiricalNormalization
from skateboard.caster_mount.robust_actor import (
  BASE_DIMS,
  FIXED_STD,
  HIDDEN_DIMS,
  RESIDUAL_DIMS,
  FrozenBaseGuard,
  configure_actor,
  create_actor,
  initialize,
)
from tensordict import TensorDict
from torch import nn

from mjlab.tasks.pupper.export import convert_pupper_policy, json_forward
from mjlab.tasks.tracking.config.pupper.export_trick import TRICK_OBS_COMPONENTS
from mjlab.tasks.tracking.config.pupper.native_actor import native_actor_hidden_dims

ROOT = Path(__file__).parents[1]
PACKAGE = ROOT / "skateboard/caster_mount"
CHECKPOINT = PACKAGE / "release_inputs/residual_v2_model_0.pt"
POLICY = ROOT / "skateboard/policies/skate_mount_caster_residual_v2_policy.json"
Factory = Callable[..., tuple[MLPModel, FrozenBaseGuard]]
COST = {
  "NN_samples": 0,
  "JSON_samples": 0,
  "optimizer_unit_steps": 0,
  "physics_steps": 0,
}


@pytest.fixture(scope="module", autouse=True)
def bounded_cost_receipt():
  wall, cpu = time.monotonic(), time.process_time()
  previous = torch.get_num_threads()
  torch.set_num_threads(4)
  yield
  torch.set_num_threads(previous)
  print(
    "robust_actor_unit_cost="
    + json.dumps(
      {
        **COST,
        "wall_seconds": time.monotonic() - wall,
        "CPU_seconds": time.process_time() - cpu,
        "threads": 4,
        "scope": "correctness/parity only; artificial-loss optimizer steps; no PPO or physics",
      },
      sort_keys=True,
    )
  )


@pytest.fixture(scope="module")
def observations() -> torch.Tensor:
  with tarfile.open(PACKAGE / "release_inputs/training_inputs_v2.tar.gz") as bundle:
    handle = bundle.extractfile("bc_cpu_nominal_fixed_s44/teacher_data.npz")
    assert handle is not None
    with np.load(io.BytesIO(handle.read())) as data:
      saved = data["observations"]
      rows = saved[np.linspace(0, len(saved) - 1, 16, dtype=int)].copy()
  return torch.as_tensor(rows, dtype=torch.float32)


@pytest.fixture
def factory() -> Factory:
  def make(seed: int = 4404) -> tuple[MLPModel, FrozenBaseGuard]:
    actor, guard = create_actor(CHECKPOINT, residual_seed=seed)

    def count(_module: nn.Module, inputs: tuple[Any, ...], _output: Any) -> None:
      COST["NN_samples"] += int(inputs[0].shape[0])

    actor.mlp.register_forward_hook(count)
    guard.base.mlp.register_forward_hook(count)
    return actor, guard

  return make


def _optimizer(guard: FrozenBaseGuard) -> torch.optim.AdamW:
  critic = nn.Parameter(torch.tensor([0.25, -0.1]))
  optimizer = torch.optim.AdamW(
    [
      {"params": guard.trainable_parameters(), "lr": 1e-3},
      {"params": [critic], "lr": 1e-3},
    ],
    weight_decay=0.2,
    amsgrad=True,
  )
  guard.install_optimizer_guards(optimizer)
  return optimizer


def _unit_step(
  guard: FrozenBaseGuard, optimizer: torch.optim.AdamW, raw: torch.Tensor
) -> None:
  optimizer.zero_grad(set_to_none=True)
  error = guard.anchor_error(raw)
  target = torch.linspace(0.01, 0.12, 12)
  critic = optimizer.param_groups[1]["params"][0]
  loss = (error - target).square().mean() + critic.square().mean()
  loss.backward()
  # Autograd hooks must mask before the norm calculation, not merely at step().
  params = dict(guard.actor.named_parameters())
  for index, width in enumerate(BASE_DIMS):
    grad = params[f"mlp.{2 * index}.weight"].grad
    assert grad is not None and torch.count_nonzero(grad[:width]) == 0
  final_gradient = params["mlp.6.weight"].grad
  assert final_gradient is not None
  assert torch.count_nonzero(final_gradient[:, : BASE_DIMS[-1]]) == 0
  nn.utils.clip_grad_norm_(guard.trainable_parameters(), 0.5)
  optimizer.step()
  COST["optimizer_unit_steps"] += 1
  guard.validate(optimizer)


def _trained(factory: Factory, observations: torch.Tensor):
  actor, guard = factory()
  optimizer = _optimizer(guard)
  for _ in range(2):
    _unit_step(guard, optimizer, observations[:4])
  return actor, guard, optimizer


def _export(actor: MLPModel, template: dict[str, Any]) -> dict[str, Any]:
  converted = convert_pupper_policy(
    actor,
    action_scale=template["action_scale"],
    kp=template["kp"],
    kd=template["kd"],
    default_joint_pos=template["default_joint_pos"],
    joint_lower_limits=template["joint_lower_limits"],
    joint_upper_limits=template["joint_upper_limits"],
    observation_history=1,
    single_obs_dim=69,
    obs_components=TRICK_OBS_COMPONENTS,
  )
  return {**template, "layers": converted["layers"]}


def test_real_rsl_initial_actor_and_stock_json_preserve_qualified_mean(
  factory: Factory, observations: torch.Tensor
):
  actor, guard = factory()
  with torch.no_grad():
    mean = actor(TensorDict({"actor": observations}, batch_size=[len(observations)]))
    expected = guard.frozen_base_mean(observations)
  torch.testing.assert_close(mean, expected, rtol=0, atol=1e-6)
  template = json.loads(POLICY.read_text())
  exported = _export(actor, template)
  np.testing.assert_allclose(
    json_forward(template, observations.numpy()), mean.numpy(), rtol=0, atol=1e-3
  )
  np.testing.assert_allclose(
    json_forward(exported, observations.numpy()), mean.numpy(), rtol=0, atol=1e-3
  )
  COST["JSON_samples"] += 2 * len(observations)
  assert (
    native_actor_hidden_dims(
      {"actor_state_dict": actor.state_dict(), "infos": guard.metadata}
    )
    == HIDDEN_DIMS
  )
  audit = guard.audit()
  assert audit["residual_output_weight_nonzero"] == 0
  assert audit["residual_output_bias_nonzero"] == 0
  distribution = cast(GaussianDistribution, actor.distribution)
  distribution.update(mean)
  torch.testing.assert_close(
    distribution.std, torch.full_like(mean, FIXED_STD), rtol=0, atol=0
  )


def test_adamw_updates_all_residual_outputs_but_no_base_crossblock_or_std(
  factory: Factory, observations: torch.Tensor
):
  actor, guard, optimizer = _trained(factory, observations)
  parts = guard.extract_base_residual()
  for name, value in guard.base.mlp.state_dict().items():
    assert torch.equal(parts["base"][name], value)
  assert torch.all(torch.any(parts["residual"]["6.weight"] != 0, dim=1))
  assert torch.all(parts["residual"]["6.bias"] != 0)
  assert actor.distribution is not None
  assert not next(actor.distribution.parameters()).requires_grad
  assert optimizer.param_groups[1]["params"][0][0].item() != 0.25
  assert (
    torch.count_nonzero(
      parts["residual"]["0.weight"] - guard._reference["mlp.0.weight"][320:]
    )
    > 0
  )


def test_normalization_freeze_survives_training_mode_and_anchor_does_not_mutate_distribution(
  factory: Factory, observations: torch.Tensor
):
  actor, guard = factory()
  actor.train()
  actor.update_normalization(
    TensorDict({"actor": observations + 10}, batch_size=[len(observations)])
  )
  with torch.no_grad():
    actor(
      TensorDict({"actor": observations[:2]}, batch_size=[2]), stochastic_output=True
    )
  distribution = cast(GaussianDistribution, actor.distribution)
  prior = tuple(value.clone() for value in distribution.params)
  error = guard.anchor_error(observations[:4])
  assert error.requires_grad
  for before, after in zip(prior, distribution.params, strict=True):
    assert torch.equal(before, after)
  guard.validate()


def test_nonzero_residual_extract_and_standard_json_parity(
  factory: Factory, observations: torch.Tensor
):
  actor, guard, _optimizer_state = _trained(factory, observations)
  parts = guard.extract_base_residual()
  base, residual = MLP(69, 12, BASE_DIMS, "elu"), MLP(69, 12, RESIDUAL_DIMS, "elu")
  base.load_state_dict(parts["base"])
  residual.load_state_dict(parts["residual"])
  raw = observations[:4]
  with torch.no_grad():
    normalized = actor.obs_normalizer(raw)
    expected = base(normalized) + residual(normalized)
    actual = actor.mlp(normalized)
  COST["NN_samples"] += 2 * len(raw)
  torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)
  exported = _export(actor, json.loads(POLICY.read_text()))
  np.testing.assert_allclose(
    json_forward(exported, raw.numpy()), actual.numpy(), rtol=0, atol=1e-3
  )
  COST["JSON_samples"] += len(raw)


def test_native_resume_preserves_actor_moments_and_next_guarded_step(
  factory: Factory, observations: torch.Tensor, tmp_path: Path
):
  actor, guard, optimizer = _trained(factory, observations)
  path = tmp_path / "native.pt"
  torch.save(
    {
      "actor_state_dict": actor.state_dict(),
      "optimizer_state_dict": optimizer.state_dict(),
      "guard": guard.state_dict(),
      "infos": guard.metadata,
    },
    path,
  )
  saved = torch.load(path, weights_only=False)
  resumed, resumed_guard = factory(999)
  resumed_optimizer = _optimizer(resumed_guard)
  resumed.load_state_dict(saved["actor_state_dict"], strict=True)
  resumed_optimizer.load_state_dict(saved["optimizer_state_dict"])
  resumed_guard.load_state_dict(saved["guard"])
  _unit_step(guard, optimizer, observations[:4])
  _unit_step(resumed_guard, resumed_optimizer, observations[:4])
  assert guard.state_dict() == resumed_guard.state_dict()


@pytest.mark.parametrize(
  "failure",
  [
    "base",
    "cross",
    "mean",
    "count",
    "until",
    "eps",
    "std",
    "std_trainable",
    "base_until",
    "base_eps",
  ],
)
def test_resume_rejects_invariant_corruption_before_projection(
  factory: Factory, failure: str
):
  actor, guard = factory()
  saved = guard.state_dict()
  normalizer = cast(EmpiricalNormalization, actor.obs_normalizer)
  base_normalizer = cast(EmpiricalNormalization, guard.base.obs_normalizer)
  params = dict(actor.named_parameters())
  with torch.no_grad():
    if failure == "base":
      params["mlp.0.weight"][0, 0] += 0.1
    elif failure == "cross":
      params["mlp.2.weight"][0, 320] = 0.1
    elif failure == "mean":
      cast(torch.Tensor, normalizer._mean)[0, 0] += 0.1
    elif failure == "count":
      cast(torch.Tensor, normalizer.count).add_(1)
    elif failure == "until":
      normalizer.until = None
    elif failure == "eps":
      normalizer.eps = 0.1
    elif failure == "std":
      params["distribution.std_param"].fill_(0.1)
    elif failure == "std_trainable":
      params["distribution.std_param"].requires_grad_(True)
    elif failure == "base_until":
      base_normalizer.until = None
    else:
      base_normalizer.eps = 0.1
  with pytest.raises(ValueError):
    guard.load_state_dict(saved)


@pytest.mark.parametrize(
  "failure", ["forbidden_moment", "allowed_moment", "equal_shape_swap", "group_order"]
)
def test_resume_rejects_optimizer_corruption(
  factory: Factory, observations: torch.Tensor, failure: str
):
  actor, guard, optimizer = _trained(factory, observations)
  saved = guard.state_dict()
  params = dict(actor.named_parameters())
  if failure == "forbidden_moment":
    optimizer.state[params["mlp.2.weight"]]["exp_avg"][0, 0] = 0.1
  elif failure == "allowed_moment":
    optimizer.state[params["mlp.6.bias"]]["exp_avg"][0] += 0.1
  elif failure == "equal_shape_swap":
    first, second = params["mlp.2.bias"], params["mlp.4.bias"]
    optimizer.state[first], optimizer.state[second] = (
      optimizer.state[second],
      optimizer.state[first],
    )
  else:
    optimizer.param_groups[0]["params"].reverse()
  with pytest.raises(ValueError):
    guard.load_state_dict(saved)
  if failure == "forbidden_moment":
    assert optimizer.state[params["mlp.2.weight"]]["exp_avg"][0, 0] != 0


def test_pinned_base_rejection_and_config_contract(factory: Factory, tmp_path: Path):
  config = SimpleNamespace(actor=SimpleNamespace())
  configure_actor(config)
  assert config.actor.hidden_dims == HIDDEN_DIMS
  assert config.actor.distribution_cfg["learn_std"] is False
  actor, _guard = factory()
  changed = tmp_path / "not_qualified.pt"
  changed.write_bytes(CHECKPOINT.read_bytes() + b"altered")
  with pytest.raises(ValueError, match="pinned qualified"):
    initialize(actor, changed)


def test_explicit_cpu_residual_seed_does_not_reseed_cuda(
  monkeypatch: pytest.MonkeyPatch,
):
  calls: list[int] = []
  monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: calls.append(seed))
  actor = MLPModel(
    obs=TensorDict({"actor": torch.zeros(1, 69)}, batch_size=[1]),
    obs_groups={"actor": ["actor"]},
    obs_set="actor",
    output_dim=12,
    hidden_dims=HIDDEN_DIMS,
    activation="elu",
    obs_normalization=True,
    distribution_cfg={
      "class_name": "rsl_rl.modules.distribution:GaussianDistribution",
      "init_std": 0.005,
    },
  )
  before = torch.get_rng_state().clone()
  initialize(actor, CHECKPOINT, residual_seed=4404)
  assert torch.equal(before, torch.get_rng_state())
  assert calls == []
