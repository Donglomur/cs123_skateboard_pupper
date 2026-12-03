"""Real qualified actor/RSL PPO unit steps, recorded inputs, no environment.

Artificial rewards/zero advantages isolate optimizer and anchor correctness;
these checks do not establish learning or physical mounting performance.
"""

from __future__ import annotations

import copy
import io
import json
import tarfile
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import resolve_callable
from skateboard.caster_mount.robust_actor import HIDDEN_DIMS
from skateboard.caster_mount.robust_ppo import ACTOR_LR, CRITIC_LR, RobustPPO
from skateboard.caster_mount.robust_train import build_anchor_bank, validate_anchor_bank
from tensordict import TensorDict

ROOT = Path(__file__).parents[1]
INPUTS = ROOT / "skateboard/caster_mount/release_inputs"
BASE = INPUTS / "residual_v2_model_0.pt"


def construct(
  anchors: Path, observations: TensorDict, resume: Path | None = None
) -> RobustPPO:
  groups = {"actor": ["actor"], "critic": ["critic"]}
  actor = MLPModel(
    observations,
    groups,
    "actor",
    12,
    hidden_dims=HIDDEN_DIMS,
    activation="elu",
    obs_normalization=True,
    distribution_cfg={
      "class_name": "GaussianDistribution",
      "init_std": 0.005,
      "std_type": "scalar",
      "learn_std": False,
    },
  )
  critic = MLPModel(
    observations,
    groups,
    "critic",
    1,
    hidden_dims=(16, 16),
    activation="elu",
    obs_normalization=True,
  )
  storage = RolloutStorage("rl", 4, 2, observations, [12], "cpu")
  return RobustPPO(
    actor,
    critic,
    storage,
    base_checkpoint=str(BASE),
    anchor_path=str(anchors),
    anchor_batch_size=4,
    integration_preflight=True,
    critic_warmup_updates=1,
    num_learning_epochs=1,
    num_mini_batches=1,
    resume_state_path=str(resume) if resume else None,
    device="cpu",
  )


def collect(alg: RobustPPO, obs: TensorDict) -> None:
  with torch.inference_mode():
    for _ in range(2):
      alg.act(obs)
      alg.process_env_step(obs, torch.ones(4), torch.zeros(4, dtype=torch.bool), {})
    alg.compute_returns(obs)


@pytest.fixture(scope="module")
def completed_preflight(tmp_path_factory):
  started, cpu_started = time.monotonic(), time.process_time()
  previous_threads = torch.get_num_threads()
  torch.set_num_threads(2)
  tmp = tmp_path_factory.mktemp("robust_ppo_unit")
  with tarfile.open(INPUTS / "training_inputs_v2.tar.gz") as bundle:
    handle = bundle.extractfile("bc_cpu_nominal_fixed_s44/teacher_data.npz")
    assert handle is not None
    with np.load(io.BytesIO(handle.read())) as data:
      values = np.asarray(data["observations"][:8], dtype=np.float32).copy()
  anchors = tmp / "anchors.npz"
  np.savez(anchors, observations=values)
  obs = TensorDict(
    {"actor": torch.from_numpy(values[:4]), "critic": torch.zeros(4, 156)},
    batch_size=[4],
  )
  torch.manual_seed(4404)
  alg = construct(anchors, obs)
  original = {key: value.clone() for key, value in alg.actor.state_dict().items()}
  generator_before = alg.anchor_generator.get_state().clone()
  collect(alg, obs)
  warmup_loss = alg.update()
  assert warmup_loss["critic_warmup"] == 1
  assert all(
    torch.equal(alg.actor.state_dict()[key], value) for key, value in original.items()
  )
  assert all(
    parameter.grad is None and parameter not in alg.optimizer.state
    for parameter in alg.guard.trainable_parameters()
  )
  assert torch.equal(generator_before, alg.anchor_generator.get_state())
  # Introduce only a valid residual bias. With zero advantages, an inward
  # update can only come from the replay term in the actual PPO objective.
  bias = dict(alg.actor.named_parameters())["mlp.6.bias"]
  with torch.no_grad():
    bias[0].add_(0.001)
  before_bias = bias.detach().clone()
  collect(alg, obs)
  with torch.inference_mode():
    alg.storage.advantages.zero_()
  residual_loss = alg.update()
  assert residual_loss["critic_warmup"] == 0 and residual_loss["surrogate"] == 0
  assert residual_loss["anchor"] > 0 and bias[0] < before_bias[0]
  alg.validate_invariants()
  state = copy.deepcopy(alg.save())
  checkpoint = tmp / "native.pt"
  torch.save(state, checkpoint)
  yield {
    "algorithm": alg,
    "state": state,
    "checkpoint": checkpoint,
    "anchors": anchors,
    "observations": obs,
    "loss": residual_loss,
  }
  print(
    "robust_ppo_unit_cost="
    + json.dumps(
      {
        **alg.costs,
        "physics_steps": 0,
        "environment_controls": 0,
        "wall_seconds": time.monotonic() - started,
        "cpu_seconds": time.process_time() - cpu_started,
        "scope": "2 actual PPO optimizer unit steps on recorded observations and artificial rewards; no environment or performance claim",
      },
      sort_keys=True,
    )
  )
  torch.set_num_threads(previous_threads)


def test_real_ppo_warmup_then_replay_loss_and_fixed_groups(completed_preflight):
  alg = completed_preflight["algorithm"]
  assert resolve_callable("skateboard.caster_mount.robust_ppo:RobustPPO") is RobustPPO
  assert alg.completed_updates == 2
  assert alg.costs["critic_warmup_updates"] == 1 and alg.costs["residual_updates"] == 1
  assert [group["lr"] for group in alg.optimizer.param_groups] == [ACTOR_LR, CRITIC_LR]
  assert (
    alg.costs["anchor_base_samples"] == 8 and alg.costs["anchor_actor_samples"] == 4
  )
  assert completed_preflight["loss"]["anchor_max"] > 0


def test_native_resume_restores_replay_rng_cache_optimizer_and_guards(
  completed_preflight,
):
  case = completed_preflight
  resumed = construct(case["anchors"], case["observations"], case["checkpoint"])
  assert resumed.costs["anchor_base_samples"] == 0  # Cache reused, not recomputed.
  assert resumed.load(copy.deepcopy(case["state"]), None, True)
  assert resumed.completed_updates == 2
  assert torch.equal(resumed.anchor_targets, case["algorithm"].anchor_targets)
  assert torch.equal(
    resumed.anchor_generator.get_state(), case["algorithm"].anchor_generator.get_state()
  )
  assert resumed.guard.state_dict() == case["algorithm"].guard.state_dict()
  assert resumed.costs == case["algorithm"].costs
  with pytest.raises(RuntimeError, match="dose exhausted"):
    resumed.update()


@pytest.mark.parametrize("field,value", [("lr", 1e-3), ("eps", 0.1)])
def test_resume_rejects_optimizer_hyperparameter_drift(
  completed_preflight, field, value
):
  case = completed_preflight
  resumed = construct(case["anchors"], case["observations"], case["checkpoint"])
  saved = copy.deepcopy(case["state"])
  saved["optimizer_state_dict"]["param_groups"][0][field] = value
  with pytest.raises(ValueError, match="optimizer|rates"):
    resumed.load(saved, None, True)


def test_selected_replay_bank_is_exact_recorded_nominal_sources(tmp_path):
  path = tmp_path / "selected_replay.npz"
  metadata = build_anchor_bank(INPUTS / "training_inputs_v2.tar.gz", path)
  validated = validate_anchor_bank(path)
  assert validated["rows"] == 5680
  assert [source["rows"] for source in metadata["sources"]] == [3600, 1040, 1040]
  assert metadata["prepared_failure_states_included"] is False
  with np.load(path) as original:
    observations = original["observations"].copy()
    meta = original["metadata_json"].copy()
  observations[0, 0] += 1
  corrupted = tmp_path / "corrupted.npz"
  np.savez(corrupted, observations=observations, metadata_json=meta)
  with pytest.raises(ValueError, match="selected nominal"):
    validate_anchor_bank(corrupted)
