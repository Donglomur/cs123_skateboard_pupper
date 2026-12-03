"""Train a new branch while preserving the complete qualified mount actor.

The deployed actor is an ordinary RSL dense ELU MLP. Its frozen blocks contain
the whole qualified 320/192/192 network; a new 64/64/64 branch sees the same
normalized 69 inputs. The final dense bias is base bias plus residual bias.
Optimizer guards preserve the base and zero cross-blocks, including with AdamW.
No environment is constructed here. Checkpoint validation never repairs a bad
resume: load the actor and optimizer, then validate the saved guard state before
any rollout or optimizer step.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP
from rsl_rl.modules.distribution import GaussianDistribution
from rsl_rl.modules.normalization import EmpiricalNormalization
from tensordict import TensorDict
from torch import nn
from torch.optim import Optimizer

from mjlab.tasks.tracking.config.pupper.native_actor import native_actor_hidden_dims

CONTRACT = "caster_frozen_qualified_residual_actor_v1"
BASE_NATIVE_SHA = "aa0fbf5fad6d8c39791bdc4ff4032382786ae98cc76ffd8be8675ebff25b7872"
BASE_POLICY_SHA = "176dd31ecd9d8c8211b3a9351dc18a3d7deae7c00c31cd690297f3da7e6fbbf2"
MOTION_SHA = "77ff9aa2d128295c94914167ab014f9cb0a18bd92b2d11a7d0e2f42ab7d74855"
BASE_DIMS = (320, 192, 192)
RESIDUAL_DIMS = (64, 64, 64)
HIDDEN_DIMS = (384, 256, 256)
INPUT_SIZE = 69
OUTPUT_SIZE = 12
FIXED_STD = 0.005


def _digest(tensors: Mapping[str, torch.Tensor]) -> str:
  digest = hashlib.sha256()
  for key, tensor in sorted(tensors.items()):
    value = tensor.detach().cpu().contiguous()
    digest.update(json.dumps([key, str(value.dtype), list(value.shape)]).encode())
    digest.update(value.numpy().tobytes())
  return digest.hexdigest()


def _normalizer(actor: MLPModel) -> EmpiricalNormalization:
  if not isinstance(actor.obs_normalizer, EmpiricalNormalization):
    raise ValueError("qualified actor requires its empirical normalizer")
  return actor.obs_normalizer


def _layers(actor: MLPModel, widths: tuple[int, ...]) -> list[nn.Linear]:
  # RSL reuses one ELU instance; children() deduplicates it, Sequential does not.
  modules = list(actor.mlp)
  if len(modules) != 7:
    raise ValueError("actor must have four linear layers and three ELU activations")
  result = []
  for index, (inputs, outputs) in enumerate(zip(widths[:-1], widths[1:], strict=True)):
    layer = modules[2 * index]
    if not isinstance(layer, nn.Linear) or layer.bias is None:
      raise ValueError("actor dense layers require biases")
    if tuple(layer.weight.shape) != (outputs, inputs):
      raise ValueError("actor architecture differs from the frozen residual contract")
    if layer.weight.dtype != torch.float32:
      raise ValueError("qualified actor requires float32 parameters")
    if index < 3:
      activation = modules[2 * index + 1]
      if not isinstance(activation, nn.ELU) or activation.alpha != 1.0:
        raise ValueError("qualified actor requires ordinary ELU activations")
    result.append(layer)
  return result


def configure_actor(runner_cfg: Any) -> None:
  """Configure the ordinary RSL actor before constructing the runner."""
  runner_cfg.actor.hidden_dims = HIDDEN_DIMS
  runner_cfg.actor.activation = "elu"
  runner_cfg.actor.obs_normalization = True
  runner_cfg.actor.distribution_cfg = {
    "class_name": "rsl_rl.modules.distribution:GaussianDistribution",
    "init_std": FIXED_STD,
    "std_type": "scalar",
    "learn_std": False,
    "std_range": (FIXED_STD, FIXED_STD),
  }


def _make_actor(hidden_dims: tuple[int, ...]) -> MLPModel:
  return MLPModel(
    obs=TensorDict({"actor": torch.zeros(1, INPUT_SIZE)}, batch_size=[1]),
    obs_groups={"actor": ["actor"]},
    obs_set="actor",
    output_dim=OUTPUT_SIZE,
    hidden_dims=hidden_dims,
    activation="elu",
    obs_normalization=True,
    distribution_cfg={
      "class_name": "rsl_rl.modules.distribution:GaussianDistribution",
      "init_std": FIXED_STD,
      "std_type": "scalar",
      "learn_std": False,
    },
  )


def _load_base(checkpoint: Path, device: torch.device) -> MLPModel:
  if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != BASE_NATIVE_SHA:
    raise ValueError("base native checkpoint is not the pinned qualified actor")
  saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
  if native_actor_hidden_dims(saved) != BASE_DIMS:
    raise ValueError("base must preserve the entire qualified 320/192/192 actor")
  info = saved["infos"]["caster_residual_distillation"]
  if info.get("motion_sha256") != MOTION_SHA:
    raise ValueError("qualified base motion reference mismatch")
  with torch.random.fork_rng(devices=[]):
    base = _make_actor(BASE_DIMS)
  base.load_state_dict(saved["actor_state_dict"], strict=True)
  normalizer = _normalizer(base)
  count = int(cast(torch.Tensor, normalizer.count).item())
  if count != info.get("normalizer_until_count") or count <= 0:
    raise ValueError("qualified base normalizer freeze metadata mismatch")
  normalizer.until = count
  return base.to(device).eval().requires_grad_(False)


class FrozenBaseGuard:
  """Masks, provenance and strict resume checks for one compiled actor."""

  def __init__(self, actor: MLPModel, base: MLPModel):
    self.actor = actor
    self.base = base
    self._params = dict(actor.named_parameters())
    self._masks = {
      name: torch.zeros_like(parameter, dtype=torch.bool)
      for name, parameter in self._params.items()
    }
    for index, base_width in enumerate(BASE_DIMS):
      self._masks[f"mlp.{2 * index}.bias"][base_width:] = True
      weight_mask = self._masks[f"mlp.{2 * index}.weight"]
      if index == 0:
        weight_mask[base_width:, :] = True
      else:
        weight_mask[base_width:, BASE_DIMS[index - 1] :] = True
    self._masks["mlp.6.weight"][:, BASE_DIMS[-1] :] = True
    # This is the additive residual bias, expressed in the compiled bias tensor.
    self._masks["mlp.6.bias"][:] = True
    self._reference = {
      key: value.detach().clone() for key, value in actor.state_dict().items()
    }
    self._base_reference = {
      key: value.detach().clone() for key, value in base.state_dict().items()
    }
    self._normalizer_count = int(cast(torch.Tensor, _normalizer(base).count).item())
    self._normalizer_eps = _normalizer(base).eps
    self._optimizer: Optimizer | None = None
    self._hook_handles: list[Any] = []
    self._optimizer_handles: list[Any] = []
    for name, parameter in self._params.items():
      trainable = bool(self._masks[name].any())
      parameter.requires_grad_(trainable)
      if trainable:
        mask = self._masks[name]
        self._hook_handles.append(
          parameter.register_hook(
            lambda gradient, mask=mask: gradient.masked_fill(~mask, 0)
          )
        )
    self._metadata = {
      "contract": CONTRACT,
      "base_native_sha256": BASE_NATIVE_SHA,
      "base_policy_sha256": BASE_POLICY_SHA,
      "motion_sha256": MOTION_SHA,
      "actor_hidden_dims": list(HIDDEN_DIMS),
      "actor_activation": "elu",
      "actor_input_size": INPUT_SIZE,
      "actor_output_size": OUTPUT_SIZE,
      "base_hidden_dims": list(BASE_DIMS),
      "residual_hidden_dims": list(RESIDUAL_DIMS),
      "normalizer_until_count": self._normalizer_count,
      "normalizer_eps": self._normalizer_eps,
      "fixed_raw_std": FIXED_STD,
      "base_state_sha256": _digest(self._base_reference),
      "trainable_masks_sha256": _digest(self._masks),
      "frozen_slices_sha256": _digest(
        {key: self._reference[key][~mask] for key, mask in self._masks.items()}
      ),
      "normalizer_state_sha256": _digest(
        {
          key: value
          for key, value in self._reference.items()
          if key.startswith("obs_normalizer.")
        }
      ),
      "final_bias_interpretation": "frozen original base bias plus learned residual delta",
      "all_12_residual_outputs_trainable": True,
      "runtime_external_branch": False,
    }
    self.validate()

  @property
  def metadata(self) -> dict[str, Any]:
    return copy.deepcopy(self._metadata)

  def trainable_parameters(self) -> list[nn.Parameter]:
    return [parameter for parameter in self._params.values() if parameter.requires_grad]

  def mask_gradients(self) -> None:
    """Also usable explicitly immediately before PPO's gradient clipping."""
    for name, parameter in self._params.items():
      if parameter.grad is not None:
        parameter.grad.masked_fill_(~self._masks[name], 0)

  def _optimizer_signature(self, optimizer: Optimizer) -> list[list[dict[str, Any]]]:
    names = {id(parameter): name for name, parameter in self._params.items()}
    found: set[int] = set()
    signature = []
    for group_index, group in enumerate(optimizer.param_groups):
      members = []
      for index, parameter in enumerate(group["params"]):
        if id(parameter) in found:
          raise ValueError("optimizer contains a duplicate parameter")
        found.add(id(parameter))
        members.append(
          {
            "name": names.get(id(parameter), f"external:{group_index}:{index}"),
            "shape": list(parameter.shape),
          }
        )
      signature.append(members)
    if any(id(parameter) not in found for parameter in self.trainable_parameters()):
      raise ValueError("optimizer omits a trainable residual parameter")
    return signature

  def _moment_tensors(self, optimizer: Optimizer):
    for name, parameter in self._params.items():
      state = optimizer.state.get(parameter, {})
      for key, value in state.items():
        if isinstance(value, torch.Tensor):
          if key == "step" and value.numel() == 1:
            continue
          if value.shape != parameter.shape:
            raise ValueError(f"unsupported optimizer moment shape for {name}/{key}")
          yield name, key, value
        elif key != "step":
          raise ValueError(f"unsupported optimizer state for {name}/{key}")

  @torch.no_grad()
  def project_after_step(self, optimizer: Optimizer) -> None:
    """Project after legitimate steps; do not use this to repair a resume."""
    for name, parameter in self._params.items():
      parameter.copy_(torch.where(self._masks[name], parameter, self._reference[name]))
    for name, _key, moment in self._moment_tensors(optimizer):
      moment.masked_fill_(~self._masks[name], 0)

  def install_optimizer_guards(self, optimizer: Optimizer) -> None:
    """Install before training, then validate loaded resume state separately."""
    if self._optimizer is not None:
      raise ValueError("optimizer guards are already installed")
    self.validate(optimizer)
    self._optimizer = optimizer

    def before(_optimizer: Optimizer, _args: Any, _kwargs: Any) -> None:
      self.mask_gradients()

    def after(current: Optimizer, _args: Any, _kwargs: Any) -> None:
      self.project_after_step(current)

    self._optimizer_handles = [
      optimizer.register_step_pre_hook(before),
      optimizer.register_step_post_hook(after),
    ]

  def validate(self, optimizer: Optimizer | None = None) -> None:
    """Reject changed base/cross-blocks/normalization/std or forbidden moments."""
    _layers(self.actor, (INPUT_SIZE, *HIDDEN_DIMS, OUTPUT_SIZE))
    parameters = dict(self.actor.named_parameters())
    if parameters.keys() != self._params.keys() or any(
      parameters[name] is not parameter for name, parameter in self._params.items()
    ):
      raise ValueError("actor parameters were replaced after guard installation")
    for name, parameter in self._params.items():
      mask = self._masks[name]
      if parameter.device != mask.device or not torch.isfinite(parameter).all():
        raise ValueError(f"actor parameter device or finiteness changed: {name}")
      if parameter.requires_grad != bool(mask.any()):
        raise ValueError(f"actor trainability changed: {name}")
      if not torch.equal(parameter.detach()[~mask], self._reference[name][~mask]):
        raise ValueError(f"frozen actor slice changed: {name}")
    normalizer = _normalizer(self.actor)
    if (
      normalizer.until != self._normalizer_count
      or normalizer.eps != self._normalizer_eps
    ):
      raise ValueError("normalizer freeze count/epsilon changed")
    for name, value in self.actor.state_dict().items():
      if name.startswith("obs_normalizer.") and not torch.equal(
        value, self._reference[name]
      ):
        raise ValueError(f"frozen normalizer changed: {name}")
    distribution = self.actor.distribution
    if (
      not isinstance(distribution, GaussianDistribution)
      or distribution.std_type != "scalar"
      or distribution.std_range != [FIXED_STD, FIXED_STD]
    ):
      raise ValueError("fixed scalar Gaussian distribution contract changed")
    for name, value in self.base.state_dict().items():
      if not torch.equal(value, self._base_reference[name]):
        raise ValueError(f"frozen reference base changed: {name}")
    if any(parameter.requires_grad for parameter in self.base.parameters()):
      raise ValueError("reference base became trainable")
    base_normalizer = _normalizer(self.base)
    if (
      base_normalizer.until != self._normalizer_count
      or base_normalizer.eps != self._normalizer_eps
    ):
      raise ValueError("reference base normalizer freeze count/epsilon changed")
    if optimizer is not None:
      self._optimizer_signature(optimizer)
      for name, key, moment in self._moment_tensors(optimizer):
        if not torch.isfinite(moment).all() or torch.count_nonzero(
          moment[~self._masks[name]]
        ):
          raise ValueError(f"invalid or forbidden optimizer moments: {name}/{key}")

  def _optimizer_fingerprint(self, optimizer: Optimizer) -> str:
    tensors = {}
    for name, parameter in self._params.items():
      for key, value in optimizer.state.get(parameter, {}).items():
        tensors[f"{name}/{key}"] = (
          value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
        )
    return _digest(tensors)

  def state_dict(self, optimizer: Optimizer | None = None) -> dict[str, Any]:
    optimizer = optimizer if optimizer is not None else self._optimizer
    self.validate(optimizer)
    return {
      "metadata": self.metadata,
      "actor_state_sha256": _digest(self.actor.state_dict()),
      "optimizer_parameter_groups": None
      if optimizer is None
      else self._optimizer_signature(optimizer),
      "optimizer_actor_state_sha256": None
      if optimizer is None
      else self._optimizer_fingerprint(optimizer),
    }

  def load_state_dict(
    self, state: Mapping[str, Any], optimizer: Optimizer | None = None
  ) -> None:
    """Validate already-loaded actor/optimizer, before any projection or rollout."""
    optimizer = optimizer if optimizer is not None else self._optimizer
    if state.get("metadata") != self._metadata:
      raise ValueError("frozen actor guard metadata mismatch")
    current = self.state_dict(optimizer)
    if dict(state) != current:
      raise ValueError(
        "resume actor, optimizer moments or parameter group/order mismatch"
      )

  def _raw(self, observations: torch.Tensor) -> torch.Tensor:
    if observations.ndim != 2 or observations.shape[1] != INPUT_SIZE:
      raise ValueError("replay observations must have shape (N, 69)")
    parameter = next(self.actor.parameters())
    return observations.to(device=parameter.device, dtype=parameter.dtype)

  @torch.no_grad()
  def frozen_base_mean(self, observations: torch.Tensor) -> torch.Tensor:
    raw = self._raw(observations)
    return self.base.mlp(self.base.obs_normalizer(raw)).detach()

  def anchor_error(self, observations: torch.Tensor) -> torch.Tensor:
    """Mean-action error without changing the PPO action distribution object."""
    raw = self._raw(observations)
    return self.actor.mlp(self.actor.obs_normalizer(raw)) - self.frozen_base_mean(raw)

  def anchor_loss(self, observations: torch.Tensor) -> torch.Tensor:
    return self.anchor_error(observations).square().mean()

  def extract_base_residual(self) -> dict[str, dict[str, torch.Tensor]]:
    """Return standalone dense state dicts; final residual bias is a delta."""
    self.validate()
    base_layers = _layers(self.base, (INPUT_SIZE, *BASE_DIMS, OUTPUT_SIZE))
    compiled = _layers(self.actor, (INPUT_SIZE, *HIDDEN_DIMS, OUTPUT_SIZE))
    parts: dict[str, dict[str, torch.Tensor]] = {"base": {}, "residual": {}}
    for index, (base, layer) in enumerate(zip(base_layers, compiled, strict=True)):
      name = str(index * 2)
      if index == 3:
        base_weight = layer.weight[:, : BASE_DIMS[-1]]
        residual_weight = layer.weight[:, BASE_DIMS[-1] :]
        base_bias = cast(torch.Tensor, base.bias)
        residual_bias = cast(torch.Tensor, layer.bias) - base_bias
      else:
        width = BASE_DIMS[index]
        previous = INPUT_SIZE if index == 0 else BASE_DIMS[index - 1]
        base_weight = layer.weight[:width, :previous]
        residual_weight = (
          layer.weight[width:, :] if index == 0 else layer.weight[width:, previous:]
        )
        base_bias = cast(torch.Tensor, layer.bias)[:width]
        residual_bias = cast(torch.Tensor, layer.bias)[width:]
      for part, weight, bias in (
        ("base", base_weight, base_bias),
        ("residual", residual_weight, residual_bias),
      ):
        parts[part][name + ".weight"] = weight.detach().clone()
        parts[part][name + ".bias"] = bias.detach().clone()
    return parts

  def audit(self, optimizer: Optimizer | None = None) -> dict[str, Any]:
    self.validate(optimizer)
    parts = self.extract_base_residual()
    return {
      **self.metadata,
      "frozen_invariants_pass": True,
      "extracted_base_sha256": _digest(parts["base"]),
      "extracted_residual_sha256": _digest(parts["residual"]),
      "trainable_scalar_count": sum(
        int(mask.sum().item()) for mask in self._masks.values()
      ),
      "residual_output_weight_nonzero": int(
        torch.count_nonzero(parts["residual"]["6.weight"]).item()
      ),
      "residual_output_bias_nonzero": int(
        torch.count_nonzero(parts["residual"]["6.bias"]).item()
      ),
    }


def initialize(
  actor: MLPModel, base_checkpoint: Path, *, residual_seed: int | None = None
) -> FrozenBaseGuard:
  """Initialize once before rollout; resume subsequently loads native state."""
  layers = _layers(actor, (INPUT_SIZE, *HIDDEN_DIMS, OUTPUT_SIZE))
  base = _load_base(base_checkpoint, layers[0].weight.device)
  normalizer = _normalizer(actor)
  normalizer.load_state_dict(_normalizer(base).state_dict(), strict=True)
  normalizer.until = _normalizer(base).until
  normalizer.eps = _normalizer(base).eps
  distribution = actor.distribution
  if (
    not isinstance(distribution, GaussianDistribution)
    or distribution.std_type != "scalar"
  ):
    raise ValueError("robust actor requires a scalar Gaussian distribution")
  distribution.std_range = [FIXED_STD, FIXED_STD]
  distribution.log_std_range = [float(torch.log(torch.tensor(FIXED_STD)))] * 2
  with torch.no_grad():
    cast(nn.Parameter, distribution.std_param).fill_(FIXED_STD)
  # Construct the branch on CPU so an explicit seed does not perturb CUDA RNG.
  if residual_seed is None:
    residual = MLP(INPUT_SIZE, OUTPUT_SIZE, RESIDUAL_DIMS, "elu")
  else:
    with torch.random.fork_rng(devices=[]):
      torch.set_rng_state(
        torch.Generator(device="cpu").manual_seed(residual_seed).get_state()
      )
      residual = MLP(INPUT_SIZE, OUTPUT_SIZE, RESIDUAL_DIMS, "elu")
  residual = residual.to(layers[0].weight.device)
  residual_layers = [
    layer for layer in residual.children() if isinstance(layer, nn.Linear)
  ]
  with torch.no_grad():
    residual_layers[-1].weight.zero_()
    cast(torch.Tensor, residual_layers[-1].bias).zero_()
    base_layers = _layers(base, (INPUT_SIZE, *BASE_DIMS, OUTPUT_SIZE))
    for index, (target, frozen, new) in enumerate(
      zip(layers, base_layers, residual_layers, strict=True)
    ):
      target.weight.zero_()
      target_bias = cast(torch.Tensor, target.bias)
      if index == 3:
        target.weight[:, : BASE_DIMS[-1]].copy_(frozen.weight)
        target.weight[:, BASE_DIMS[-1] :].copy_(new.weight)
        target_bias.copy_(
          cast(torch.Tensor, frozen.bias) + cast(torch.Tensor, new.bias)
        )
      else:
        width = BASE_DIMS[index]
        previous = INPUT_SIZE if index == 0 else BASE_DIMS[index - 1]
        target.weight[:width, :previous].copy_(frozen.weight)
        if index == 0:
          target.weight[width:, :].copy_(new.weight)
        else:
          target.weight[width:, previous:].copy_(new.weight)
        target_bias[:width].copy_(cast(torch.Tensor, frozen.bias))
        target_bias[width:].copy_(cast(torch.Tensor, new.bias))
  return FrozenBaseGuard(actor, base)


def create_actor(
  base_checkpoint: Path, *, device: str = "cpu", residual_seed: int | None = None
) -> tuple[MLPModel, FrozenBaseGuard]:
  """Construct a real RSL actor without a simulator, for export/unit checks."""
  actor = _make_actor(HIDDEN_DIMS).to(device)
  return actor, initialize(actor, base_checkpoint, residual_seed=residual_seed)
