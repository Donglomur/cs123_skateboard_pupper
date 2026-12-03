"""Exercise checkpoint/resume and signal boundaries with the real RSL loop.

The environment and PPO math are test doubles: these checks establish restart
semantics, not learning or physical feasibility. No simulation is performed.
"""

from __future__ import annotations

import importlib.util
import json
import signal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict

SCRIPT = Path(__file__).parents[1] / "skateboard/caster_mount/train.py"
spec = importlib.util.spec_from_file_location("caster_train_tested", SCRIPT)
assert spec is not None and spec.loader is not None
train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train)


def fake_actor_weights():
  widths = (69, 256, 128, 128, 12)
  state = {}
  for index, (input_size, output_size) in enumerate(
    zip(widths, widths[1:], strict=False)
  ):
    state[f"mlp.{index * 2}.weight"] = torch.zeros(output_size, input_size)
    state[f"mlp.{index * 2}.bias"] = torch.zeros(output_size)
  return state


class FakeWriter:
  def flush(self):
    pass

  def close(self):
    pass


class FakeLogger:
  def __init__(self, log_dir):
    self.log_dir = log_dir
    self.writer = FakeWriter()
    self.iterations = []

  def init_logging_writer(self):
    pass

  def stop_logging_writer(self):
    pass

  def process_env_step(self, *args):
    pass

  def log(self, **kwargs):
    self.iterations.append(kwargs["it"])


class FakeAlgorithm:
  def __init__(self, num_envs):
    self.num_envs = num_envs
    self.learning_rate = 1e-3
    self.optimizer = SimpleNamespace(param_groups=[{"lr": 1e-3}], state={})
    self.updates = 0
    self.actor = SimpleNamespace(
      output_std=torch.ones(12),
      bootstrap_marker=0,
      obs_normalizer=SimpleNamespace(count=torch.tensor(0), until=None),
    )

  def train_mode(self):
    pass

  def act(self, obs):
    normalizer = self.actor.obs_normalizer
    if normalizer.until is None or normalizer.count < normalizer.until:
      normalizer.count += self.num_envs
    return torch.zeros(self.num_envs, 12)

  def process_env_step(self, *args):
    pass

  def compute_returns(self, obs):
    pass

  def update(self):
    # A loaded optimizer rate must also be installed in the separate scalar.
    assert self.optimizer.param_groups[0]["lr"] == self.learning_rate
    self.updates += 1
    self.learning_rate *= 0.5
    self.optimizer.param_groups[0]["lr"] = self.learning_rate
    return {}

  def get_policy(self):
    return self.actor

  def save(self):
    return {
      "actor_state_dict": {
        **fake_actor_weights(),
        "updates": self.updates,
        "normalizer_count": int(self.actor.obs_normalizer.count.item()),
        "bootstrap_marker": self.actor.bootstrap_marker,
      },
      "optimizer_state_dict": {"lr": self.optimizer.param_groups[0]["lr"]},
    }

  def load(self, saved, load_cfg, strict=True):
    assert load_cfg == {
      "actor": True,
      "critic": False,
      "optimizer": False,
      "iteration": False,
      "rnd": False,
    }
    self.actor.obs_normalizer.count.fill_(saved["actor_state_dict"]["normalizer_count"])
    self.actor.bootstrap_marker = saved["actor_state_dict"]["bootstrap_marker"]


class FakeEnv:
  interrupt_on_step: int | None = None

  def __init__(self, cfg, device):
    self.cfg = cfg
    self.device = device
    self.num_envs = cfg.scene.num_envs
    self.common_step_counter = 0
    self.unwrapped = self
    self.max_episode_length = 749
    self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long)

  def get_observations(self):
    return TensorDict(
      {"actor": torch.zeros(self.num_envs, 69)}, batch_size=[self.num_envs]
    )

  def step(self, actions):
    self.common_step_counter += 1
    if self.common_step_counter == self.interrupt_on_step:
      signal.raise_signal(signal.SIGUSR1)
    return (
      self.get_observations(),
      torch.zeros(self.num_envs),
      torch.zeros(self.num_envs, dtype=torch.long),
      {},
    )

  def close(self):
    pass


class FakeRunner(OnPolicyRunner):
  # The real runner loop is exercised with minimal algorithm/environment doubles.
  alg: Any
  env: Any

  def __init__(self, env, cfg, log_dir, device, registry_name=None):
    self.env = env
    self.device = device
    self.cfg = cfg
    self.cfg["algorithm"]["rnd_cfg"] = None
    self.alg = FakeAlgorithm(env.num_envs)
    self.logger = FakeLogger(log_dir)
    self.current_learning_iteration = 0
    self.is_distributed = False

  def _export(self, directory):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "policy.json").write_text(json.dumps({"updates": self.alg.updates}))

  def load(self, path, load_cfg=None, strict=True, map_location=None):
    loaded = torch.load(path, map_location=map_location, weights_only=False)
    self.alg.updates = loaded["actor_state_dict"]["updates"]
    self.alg.actor.obs_normalizer.count.fill_(
      loaded["actor_state_dict"]["normalizer_count"]
    )
    self.alg.actor.bootstrap_marker = loaded["actor_state_dict"]["bootstrap_marker"]
    self.alg.optimizer.param_groups[0]["lr"] = loaded["optimizer_state_dict"]["lr"]
    self.current_learning_iteration = loaded["iter"]
    self.env.common_step_counter = loaded["infos"]["env_state"]["common_step_counter"]
    return loaded["infos"]


@pytest.fixture
def fake_runtime(monkeypatch):
  import mjlab.envs
  import mjlab.rl
  from mjlab.tasks.tracking.config.pupper import runner

  monkeypatch.setattr(mjlab.envs, "ManagerBasedRlEnv", FakeEnv)
  monkeypatch.setattr(mjlab.rl, "RslRlVecEnvWrapper", lambda env, **kwargs: env)
  monkeypatch.setattr(runner, "PupperTrickRunner", FakeRunner)
  previous = {
    sig: signal.getsignal(sig)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1)
  }
  yield
  for sig, handler in previous.items():
    signal.signal(sig, handler)
  FakeEnv.interrupt_on_step = None


def invoke(directory, total, *extra):
  return train.main(
    [
      "--run-dir",
      str(directory),
      "--total-iterations",
      str(total),
      "--num-envs",
      "2",
      "--seed",
      "42",
      "--device",
      "cpu",
      "--checkpoint-every",
      "2",
      *extra,
    ]
  )


def test_real_rsl_loop_exact_counts_and_optimizer_resume(tmp_path, fake_runtime):
  assert invoke(tmp_path, 2) == 0
  assert sorted(path.name for path in tmp_path.glob("model_*.pt")) == [
    "model_0.pt",
    "model_2.pt",
  ]
  assert json.loads((tmp_path / "policy.json").read_text())["updates"] == 2
  assert invoke(tmp_path, 5, "--resume", str(tmp_path / "latest.pt")) == 0
  saved = torch.load(tmp_path / "latest.pt", weights_only=False)
  assert saved["iter"] == 4
  assert saved["actor_state_dict"]["updates"] == 5
  assert saved["infos"]["caster_training"]["completed_updates"] == 5
  assert saved["infos"]["env_state"]["common_step_counter"] == 120
  assert saved["infos"]["caster_training"]["learning_rate"] == 1e-3 / 32
  result = json.loads((tmp_path / "result.json").read_text())
  assert result["updates_this_invocation"] == 3
  assert result["vector_control_steps_this_invocation"] == 72
  assert json.loads((tmp_path / "policy.json").read_text())["updates"] == 5


def test_mid_rollout_signal_checkpoints_only_completed_update(tmp_path, fake_runtime):
  FakeEnv.interrupt_on_step = 7
  assert invoke(tmp_path, 5) == 75
  saved = torch.load(tmp_path / "latest.pt", weights_only=False)
  assert saved["actor_state_dict"]["updates"] == 1
  assert saved["infos"]["env_state"]["common_step_counter"] == 24
  result = json.loads((tmp_path / "result.json").read_text())
  assert result["state"] == "checkpointed_stop"
  assert result["stop_reason"] == ["SIGUSR1"]
  FakeEnv.interrupt_on_step = None
  assert invoke(tmp_path, 3, "--resume", str(tmp_path / "latest.pt")) == 0
  assert json.loads((tmp_path / "policy.json").read_text())["updates"] == 3


def test_refuses_to_overwrite_or_resume_changed_recipe(tmp_path, fake_runtime):
  assert invoke(tmp_path, 2) == 0
  original = (tmp_path / "recipe.json").read_bytes()
  with pytest.raises(ValueError, match="explicitly"):
    invoke(tmp_path, 3)
  with pytest.raises(ValueError, match="different recipe"):
    invoke(
      tmp_path, 3, "--resume", str(tmp_path / "latest.pt"), "--profile", "upstream"
    )
  assert (tmp_path / "recipe.json").read_bytes() == original


def test_actor_only_bootstrap_and_frozen_normalizer_survive_resume(
  tmp_path, fake_runtime
):
  from mjlab.tasks.registry import load_env_cfg

  cfg = load_env_cfg(train.TASK)
  bootstrap = tmp_path / "bootstrap.pt"
  torch.save(
    {
      "actor_state_dict": {
        **fake_actor_weights(),
        "normalizer_count": 1234,
        "bootstrap_marker": 99,
      },
      "infos": {
        "caster_bootstrap": {
          "contract": "caster_tracking_bc_v1",
          "completed_ppo_updates": 0,
          "actor_input_size": 69,
          "normalizer_until_count": 1234,
          "motion_sha256": train.file_sha256(
            Path(cast(Any, cfg.commands["motion"]).motion_file)
          ),
          "exploration_std": 0.15,
        }
      },
    },
    bootstrap,
  )
  run_dir = tmp_path / "ppo"
  assert invoke(run_dir, 2, "--bootstrap", str(bootstrap)) == 0
  saved = torch.load(run_dir / "latest.pt", weights_only=False)
  provenance = saved["infos"]["caster_training"]["bootstrap"]
  assert provenance["checkpoint_sha256"] == train.file_sha256(bootstrap)
  assert saved["actor_state_dict"]["updates"] == 2
  assert saved["actor_state_dict"]["bootstrap_marker"] == 99
  assert saved["actor_state_dict"]["normalizer_count"] == 1234
  assert saved["infos"]["caster_training"]["actor_normalizer_until"] == 1234
  bootstrap.unlink()  # Native PPO resume must not need the original BC file.
  assert invoke(run_dir, 4, "--resume", str(run_dir / "latest.pt")) == 0
  resumed = torch.load(run_dir / "latest.pt", weights_only=False)
  assert resumed["actor_state_dict"]["updates"] == 4
  assert resumed["actor_state_dict"]["normalizer_count"] == 1234
  assert resumed["infos"]["caster_training"]["actor_normalizer_until"] == 1234
  assert resumed["infos"]["caster_training"]["bootstrap"] == provenance


def test_bootstrap_and_resume_are_mutually_exclusive(tmp_path):
  with pytest.raises(SystemExit) as failure:
    train.parse_args(
      [
        "--run-dir",
        str(tmp_path),
        "--total-iterations",
        "1",
        "--resume",
        "r.pt",
        "--bootstrap",
        "b.pt",
      ]
    )
  assert failure.value.code == 2


def test_candidate_pair_is_immutable_and_hash_matched_across_later_saves(
  tmp_path,
  fake_runtime,
  monkeypatch,
):
  original_export = FakeRunner._export

  def export_and_advance_rng(self, directory):
    original_export(self, directory)
    # Emulate a bookkeeping/RNG difference between repeated saves of identical
    # actor weights. Native resume saves must remain allowed to differ.
    torch.rand(1)

  monkeypatch.setattr(FakeRunner, "_export", export_and_advance_rng)
  assert invoke(tmp_path, 2) == 0
  manifest_path = tmp_path / "candidate_2.json"
  original_manifest = manifest_path.read_bytes()
  candidate = json.loads(original_manifest)
  native_path = tmp_path / candidate["checkpoint"]
  export_path = tmp_path / candidate["policy"]
  original_native, original_export_bytes = (
    native_path.read_bytes(),
    export_path.read_bytes(),
  )
  saved = torch.load(native_path, weights_only=False)
  info = saved["infos"]["caster_training"]
  assert candidate["checkpoint_sha256"] == train.file_sha256(native_path)
  assert candidate["policy_sha256"] == train.file_sha256(export_path)
  assert candidate["checkpoint"] == "candidate_2.pt"
  assert candidate["completed_updates"] == info["completed_updates"] == 2
  assert (
    json.loads(original_export_bytes)["updates"]
    == saved["actor_state_dict"]["updates"]
    == 2
  )
  for key in ("motion_sha256", "bootstrap", "actor_normalizer_until"):
    assert candidate[key] == info[key]
  assert candidate["qualified"] is False
  latest = json.loads((tmp_path / "latest.json").read_text())
  assert latest["checkpoint"] == "model_2.pt"
  assert latest["checkpoint_sha256"] == train.file_sha256(tmp_path / "latest.pt")
  assert latest["checkpoint_sha256"] != candidate["checkpoint_sha256"]
  assert (tmp_path / "policy.json").read_bytes() == original_export_bytes
  assert invoke(tmp_path, 4, "--resume", str(tmp_path / "latest.pt")) == 0
  assert manifest_path.read_bytes() == original_manifest
  assert native_path.read_bytes() == original_native
  assert export_path.read_bytes() == original_export_bytes
  assert json.loads((tmp_path / "policy.json").read_text())["updates"] == 4


def test_nominal_profile_keeps_training_rewards_and_terminations():
  import mjlab.tasks  # noqa: F401 -- registers the task before load_env_cfg
  from mjlab.tasks.registry import load_env_cfg

  cfg = load_env_cfg(train.TASK)
  rewards, terminations = cfg.rewards, cfg.terminations
  actor_observations = cfg.observations["actor"]
  articulation = cfg.scene.entities["robot"].articulation
  train.configure_training_profile(cfg, "nominal")
  assert cfg.rewards is rewards and rewards
  assert cfg.terminations is terminations and terminations
  assert cfg.observations["actor"] is actor_observations
  assert actor_observations.enable_corruption
  assert cfg.scene.entities["robot"].articulation is articulation
  assert set(cfg.events) == {"reset_board", "reset_caster_swivel", "pd_gains"}
  assert cfg.events["pd_gains"].params["kp_range"] == (1.0, 1.0)
  assert cfg.events["reset_board"].params["y_range"] == (0.0, 0.0)
  assert cfg.events["reset_caster_swivel"].params["position_range"] == (0.0, 0.0)
  assert cast(Any, cfg.commands["motion"]).pose_range == {}
  assert cast(Any, cfg.commands["motion"]).joint_position_range == (0.0, 0.0)


def test_prepared_entry_requires_explicit_nominal_profile(tmp_path):
  argv = [
    "--run-dir",
    str(tmp_path),
    "--total-iterations",
    "1",
    "--prepared-entry-bank",
    "entry.npz",
  ]
  with pytest.raises(SystemExit) as failure:
    train.parse_args(argv)
  assert failure.value.code == 2
  args = train.parse_args(argv + ["--profile", "nominal"])
  assert args.prepared_entry_bank == Path("entry.npz")
