"""Native actor sizing and real RSL load/export parity without robot physics."""

from __future__ import annotations

import copy
from dataclasses import asdict
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
import torch
from rsl_rl.env.vec_env import VecEnv
from tensordict import TensorDict

from mjlab.tasks.pupper.export import convert_pupper_policy, json_forward
from mjlab.tasks.tracking.config.pupper.export_trick import TRICK_OBS_COMPONENTS
from mjlab.tasks.tracking.config.pupper.native_actor import (
  DEFAULT_HIDDEN_DIMS,
  configure_native_actor,
  native_actor_hidden_dims,
)
from mjlab.tasks.tracking.config.pupper.rl_cfg import pupper_tracking_ppo_runner_cfg
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner


class ObservationOnlyEnv:
  """Only runner-construction interfaces; no simulator or step method."""

  def __init__(self):
    self.num_envs, self.num_actions, self.device = 8, 12, "cpu"
    self.unwrapped = self
    self.cfg = SimpleNamespace()
    self.common_step_counter = 0
    self.obs = TensorDict(
      {"actor": torch.zeros(8, 69), "critic": torch.zeros(8, 156)}, batch_size=[8]
    )

  def get_observations(self):
    return self.obs


@pytest.mark.parametrize(
  "hidden,declared", [(DEFAULT_HIDDEN_DIMS, False), ((320, 192, 192), True)]
)
def test_real_runner_native_load_and_robot_export_parity(tmp_path, hidden, declared):
  torch.manual_seed(71)
  cfg = pupper_tracking_ppo_runner_cfg()
  cfg.actor.hidden_dims = hidden
  cfg.logger, cfg.upload_model = "tensorboard", False
  original = MotionTrackingOnPolicyRunner(
    cast(VecEnv, ObservationOnlyEnv()), asdict(cfg), device="cpu"
  )
  actor = original.alg.get_policy()
  with torch.no_grad():
    cast(torch.Tensor, actor.obs_normalizer._mean).copy_(
      torch.linspace(-0.1, 0.1, 69).reshape(1, 69)
    )
    cast(torch.Tensor, actor.obs_normalizer._std).copy_(
      torch.linspace(0.8, 1.2, 69).reshape(1, 69)
    )
  saved = original.alg.save()
  saved.update(iter=-1, infos={"env_state": {"common_step_counter": 0}})
  if declared:
    saved["infos"].update(actor_hidden_dims=list(hidden), actor_activation="elu")
    saved["infos"]["caster_residual_distillation"] = {
      "actor_hidden_dims": list(hidden),
      "actor_activation": "elu",
      "actor_input_size": 69,
      "actor_output_size": 12,
    }
    # Actor export/evaluation must not require unrelated critic or optimizer
    # state, even though training-resumable artifacts normally include both.
    saved.pop("critic_state_dict")
    saved.pop("optimizer_state_dict")
  checkpoint = tmp_path / "model_0.pt"
  torch.save(saved, checkpoint)
  restored_cfg = pupper_tracking_ppo_runner_cfg()
  restored_cfg.logger, restored_cfg.upload_model = "tensorboard", False
  assert configure_native_actor(restored_cfg, checkpoint) == hidden
  restored = MotionTrackingOnPolicyRunner(
    cast(VecEnv, ObservationOnlyEnv()), asdict(restored_cfg), device="cpu"
  )
  restored.load(
    str(checkpoint), load_cfg={"actor": True}, strict=True, map_location="cpu"
  )
  restored.alg.eval_mode()
  restored_actor = restored.alg.get_policy()
  policy = convert_pupper_policy(
    restored_actor,
    action_scale=0.75,
    kp=5.5,
    kd=0.25,
    default_joint_pos=[0.0] * 12,
    joint_lower_limits=[-3.0] * 12,
    joint_upper_limits=[3.0] * 12,
    observation_history=1,
    single_obs_dim=69,
    obs_components=TRICK_OBS_COMPONENTS,
  )
  assert [layer["shape"][1] for layer in policy["layers"]] == [*hidden, 12]
  assert policy["in_shape"] == [None, 69]
  values = torch.linspace(-0.8, 0.8, 8 * 69).reshape(8, 69)
  observations = TensorDict({"actor": values}, batch_size=[8])
  with torch.inference_mode():
    expected = restored_actor(observations).numpy()
  actual = json_forward(policy, values.numpy())
  np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)
  # Equal state tensors establish exact native loading without another forward.
  for key, value in actor.state_dict().items():
    assert torch.equal(restored_actor.state_dict()[key], value), key


def checkpoint_shapes(hidden, *, metadata=True):
  widths = (69, *hidden, 12)
  state = {}
  for index, (input_size, output_size) in enumerate(
    zip(widths, widths[1:], strict=False)
  ):
    state[f"mlp.{2 * index}.weight"] = torch.empty(output_size, input_size)
    state[f"mlp.{2 * index}.bias"] = torch.empty(output_size)
  return {
    "actor_state_dict": state,
    "infos": {"actor_hidden_dims": list(hidden)} if metadata else {},
  }


def test_rejects_wide_checkpoint_without_explicit_metadata():
  with pytest.raises(ValueError, match="shape differs"):
    native_actor_hidden_dims(checkpoint_shapes((320, 192, 192), metadata=False))


@pytest.mark.parametrize("hidden", [DEFAULT_HIDDEN_DIMS, (320, 192, 192)])
def test_legacy_model_state_dict_matches_runner_migration(hidden):
  checkpoint = checkpoint_shapes(hidden, metadata=hidden != DEFAULT_HIDDEN_DIMS)
  actor_state = checkpoint.pop("actor_state_dict")
  legacy_state = {
    key.replace("mlp.", "actor."): value for key, value in actor_state.items()
  }
  legacy_state["critic.0.weight"] = torch.empty(1, 1)
  checkpoint["model_state_dict"] = legacy_state
  # The runner's legacy migration takes precedence over any actor_state_dict.
  checkpoint["actor_state_dict"] = {"mlp.0.weight": torch.empty(1, 1)}
  before = dict(legacy_state)
  assert native_actor_hidden_dims(checkpoint) == hidden
  assert list(legacy_state) == list(before)
  assert all(legacy_state[key] is value for key, value in before.items())


def test_rejects_inconsistent_metadata_and_layer_shapes():
  checkpoint = checkpoint_shapes((320, 192, 192))
  checkpoint["infos"]["caster_residual_distillation"] = {
    "actor_hidden_dims": [256, 128, 128]
  }
  with pytest.raises(ValueError, match="conflicting"):
    native_actor_hidden_dims(checkpoint)
  del checkpoint["infos"]["caster_residual_distillation"]
  checkpoint["actor_state_dict"]["mlp.2.weight"] = torch.empty(192, 319)
  with pytest.raises(ValueError, match="shape differs"):
    native_actor_hidden_dims(checkpoint)


def test_rejects_changed_input_or_activation_contract():
  checkpoint = checkpoint_shapes((320, 192, 192))
  for field, value in (
    ("actor_input_size", 268),
    ("actor_activation", "relu"),
    ("actor_hidden_dims", [True, 192, 192]),
  ):
    invalid = copy.deepcopy(checkpoint)
    invalid["infos"][field] = value
    with pytest.raises(ValueError):
      native_actor_hidden_dims(invalid)


def test_export_cli_actor_only_load_and_inference_buffer_io(tmp_path, monkeypatch):
  """Exercise the real CLI function's wiring, with no simulator/NN execution."""
  import mjlab.envs
  import mjlab.rl
  import mjlab.tasks.pupper.export as network_export
  import mjlab.tasks.registry
  import mjlab.tasks.tracking.rl as tracking_rl
  from mjlab.tasks.tracking.config.pupper import env_cfgs, export_trick

  checkpoint = tmp_path / "actor_only.pt"
  torch.save(checkpoint_shapes((320, 192, 192)), checkpoint)
  cfg = SimpleNamespace(scene=SimpleNamespace(num_envs=0))
  observed = {"steps": 0, "resets": 0, "reads": 0, "closed": False}

  class FakeEnv:
    def __init__(self, cfg, device):
      assert cfg.scene.num_envs == 1

    def close(self):
      observed["closed"] = True

  class InferenceBufferWrapper:
    def __init__(self, env):
      with torch.inference_mode():
        self.buffer = torch.zeros(1)

    def get_observations(self):
      assert torch.is_inference_mode_enabled()
      self.buffer.add_(1)  # Raises outside inference mode, like DelayBuffer.
      observed["reads"] += 1
      return TensorDict({"actor": torch.zeros(1, 69)}, batch_size=[1])

    def reset(self):
      assert torch.is_inference_mode_enabled()
      self.buffer.zero_()
      observed["resets"] += 1
      return self.get_observations(), {}

    def step(self, action):
      assert torch.is_inference_mode_enabled()
      observed["steps"] += 1
      return self.get_observations(), None, None, None

  class WiringRunner:
    def __init__(self, wrapped, runner_cfg, device):
      assert not torch.is_inference_mode_enabled(), (
        "model parameters must remain normal tensors"
      )
      assert tuple(runner_cfg["actor"]["hidden_dims"]) == (320, 192, 192)
      wrapped.get_observations()
      self.alg = SimpleNamespace(get_policy=lambda: object())

    def load(self, path, *, load_cfg, strict, map_location):
      assert path == str(checkpoint)
      assert load_cfg == {"actor": True} and strict is True
      observed["actor_only_load"] = True

    def get_inference_policy(self, device):
      return lambda obs: torch.zeros(1, 12)

  monkeypatch.setattr(mjlab.envs, "ManagerBasedRlEnv", FakeEnv)
  monkeypatch.setattr(mjlab.rl, "RslRlVecEnvWrapper", InferenceBufferWrapper)
  monkeypatch.setattr(tracking_rl, "MotionTrackingOnPolicyRunner", WiringRunner)
  monkeypatch.setattr(
    mjlab.tasks.registry, "load_rl_cfg", lambda task: pupper_tracking_ppo_runner_cfg()
  )
  monkeypatch.setattr(env_cfgs, "pupper_tracking_env_cfg", lambda **kwargs: cfg)
  monkeypatch.setattr(
    export_trick,
    "export_trick_policy_from_env",
    lambda *args: {
      "trick": {"frames": 751, "duration_s": 15.02},
      "in_shape": [None, 69],
    },
  )
  monkeypatch.setattr(
    network_export, "json_forward", lambda policy, observations: np.zeros((1, 12))
  )
  output = tmp_path / "policy.json"
  export_trick.main(checkpoint, tmp_path / "motion.npz", "skate_mount", output)
  assert output.exists() and observed["closed"] and observed["actor_only_load"]
  assert observed["resets"] == 1 and observed["steps"] == 100
  assert observed["reads"] >= 102
