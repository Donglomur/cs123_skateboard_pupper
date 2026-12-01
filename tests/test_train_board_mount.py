"""Board-stage CLI and checkpoint wiring without physics or optimization."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch
from rsl_rl.models import MLPModel
from tensordict import TensorDict

_PATH = Path(__file__).parents[1] / "skateboard/tools/train_board_mount.py"
_SPEC = importlib.util.spec_from_file_location("tested_train_board_mount", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
cli = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = cli
_SPEC.loader.exec_module(cli)


def _args(tmp_path: Path, stage: str = "settle_fixed") -> list[str]:
  return ["--stage", stage, "--output-dir", str(tmp_path / "output"), "--device", "cpu"]


@pytest.mark.parametrize("name", ("iterations", "num-envs", "save-interval"))
@pytest.mark.parametrize("value", ("0", "-1"))
def test_positive_workload_arguments(tmp_path, name, value):
  with pytest.raises(SystemExit) as error:
    cli.parse_args(_args(tmp_path) + [f"--{name}={value}"])
  assert error.value.code == 2


@pytest.mark.parametrize("name", ("action-std", "learning-rate"))
@pytest.mark.parametrize("value", ("0", "-1", "nan", "inf"))
def test_finite_positive_optimizer_overrides(tmp_path, name, value):
  with pytest.raises(SystemExit):
    cli.parse_args(_args(tmp_path) + [f"--{name}={value}"])


@pytest.mark.parametrize("value", ("-0.01", "1", "nan", "inf"))
def test_invalid_curriculum_mixture_rejected_before_runtime(tmp_path, value):
  with pytest.raises(SystemExit):
    cli.parse_args(
      _args(tmp_path, "floor_free")
      + ["--from-scratch", f"--easier-start-fraction={value}"]
    )


def test_settle_cannot_silently_mix_nonexistent_easier_stage(tmp_path):
  with pytest.raises(SystemExit):
    cli.parse_args(_args(tmp_path) + ["--easier-start-fraction", "0.1"])


@pytest.mark.parametrize("stage", ("one_foot_fixed", "floor_fixed", "floor_free"))
def test_later_stage_requires_exact_checkpoint_or_explicit_fresh_start(tmp_path, stage):
  arguments = _args(tmp_path, stage)
  with pytest.raises(SystemExit):
    cli.parse_args(arguments)
  fresh = cli.parse_args(arguments + ["--from-scratch"])
  assert fresh.checkpoint is None and fresh.from_scratch
  checkpoint = tmp_path / "parent.pt"
  checkpoint.write_bytes(b"checkpoint")
  resumed = cli.parse_args(arguments + ["--checkpoint", str(checkpoint)])
  assert resumed.checkpoint == checkpoint.resolve()


def test_checkpoint_missing_or_initialization_conflict_rejected(tmp_path):
  missing = tmp_path / "missing.pt"
  with pytest.raises(SystemExit):
    cli.parse_args(_args(tmp_path) + ["--checkpoint", str(missing)])
  missing.write_bytes(b"checkpoint")
  with pytest.raises(SystemExit):
    cli.parse_args(
      _args(tmp_path) + ["--initialize-only", "--checkpoint", str(missing)]
    )


@dataclass
class _Scene:
  num_envs: int = 2048


@dataclass
class _Event:
  params: dict[str, Any] = field(default_factory=dict)


@dataclass
class _EnvCfg:
  scene: _Scene = field(default_factory=_Scene)
  seed: int = 0
  decimation: int = 5
  events: dict[str, _Event] = field(
    default_factory=lambda: {"reset_mount": _Event({"easier_start_fraction": 0.0})}
  )


@dataclass
class _Algorithm:
  learning_rate: float = 0.001


@dataclass
class _Agent:
  seed: int = 0
  algorithm: _Algorithm = field(default_factory=_Algorithm)
  num_steps_per_env: int = 32
  clip_actions: float | None = None
  max_iterations: int = 500
  save_interval: int = 50
  logger: str = "tensorboard"
  upload_model: bool = False
  mount_training_contract: dict | None = None
  checkpoint_archive_dir: str | None = None
  action_std: float | None = None
  learning_rate_override: float | None = None
  resume: bool = False
  load_run: str = ""
  load_checkpoint: str = ""


@dataclass
class _TrainCfg:
  env: _EnvCfg = field(default_factory=_EnvCfg)
  agent: _Agent = field(default_factory=_Agent)

  @classmethod
  def from_task(cls, task: str):
    assert task in cli.STAGES.values()
    return cls()


@dataclass
class _ExportCfg:
  checkpoint_file: str
  output: str
  device: str


@pytest.fixture
def runtime(monkeypatch):
  """Stub I/O boundaries; exercise a real RSL MLP on actual TensorDict inputs."""
  calls: dict[str, Any] = {
    "raw": [],
    "runner": [],
    "train": [],
    "export": [],
    "nonfinite_step": None,
    "train_error": None,
    "make_checkpoint": True,
    "bad_export": False,
  }

  class Raw:
    def __init__(self, cfg, device):
      self.cfg, self.device = cfg, device
      self.num_envs = cfg.scene.num_envs
      self.closed = 0
      self.actions: list[torch.Tensor] = []
      calls["raw"].append(self)

  class Wrapped:
    def __init__(self, raw, clip_actions):
      self.raw, self.num_envs = raw, raw.num_envs
      self.clip_actions = clip_actions

    def get_observations(self):
      value = torch.ones(self.num_envs, 268)
      if calls["nonfinite_step"] == len(self.raw.actions):
        value[0, 0] = float("nan")
      return TensorDict({"actor": value}, batch_size=[self.num_envs])

    def step(self, actions):
      self.raw.actions.append(actions.detach().clone())
      return (
        self.get_observations(),
        torch.zeros(self.num_envs),
        torch.zeros(self.num_envs),
        {},
      )

    def close(self):
      self.raw.closed += 1

  class Runner:
    def __init__(self, env, cfg, output, device):
      self.env, self.cfg, self.output = env, cfg, output
      self.loads: list[str] = []
      self.saves: list[tuple[str, dict]] = []
      self.actor = MLPModel(
        env.get_observations(),
        {"actor": ["actor"]},
        "actor",
        12,
        hidden_dims=(8,),
        obs_normalization=False,
      )
      self.last = [m for m in self.actor.modules() if isinstance(m, torch.nn.Linear)][
        -1
      ]
      with torch.no_grad():
        self.last.weight.zero_()
        self.last.bias.zero_()
      calls["runner"].append(self)

    def load(self, path):
      self.loads.append(path)
      with torch.no_grad():
        self.last.bias.fill_(float(Path(path).read_text()))

    def get_inference_policy(self, device):
      def forward(observations):
        assert isinstance(observations, TensorDict)
        return self.actor(observations)

      return forward

    def save(self, path, infos):
      self.saves.append((path, infos))
      Path(path).write_bytes(b"untrained native checkpoint")

  def run_train(task, cfg, output):
    calls["train"].append((task, cfg, output))
    if calls["train_error"] is not None:
      raise calls["train_error"]
    if calls["make_checkpoint"]:
      (output / "model_9.pt").write_bytes(b"earlier checkpoint")
      (output / "model_11.pt").write_bytes(b"later checkpoint")

  def run_export(task, cfg):
    calls["export"].append((task, cfg))
    Path(cfg.output).write_text(
      json.dumps(
        {
          "contract_version": 3 if calls["bad_export"] else 4,
          "mount_skill": {"schema_version": 3},
        }
      )
    )

  def module(name, **members):
    value = ModuleType(name)
    value.__dict__.update(members)
    monkeypatch.setitem(sys.modules, name, value)
    return value

  module("mjlab.tasks")
  module("mjlab.envs", ManagerBasedRlEnv=Raw)
  module("mjlab.rl", RslRlVecEnvWrapper=Wrapped)
  module(
    "mjlab.scripts.export_pupper_policy", ExportConfig=_ExportCfg, run_export=run_export
  )
  module("mjlab.scripts.train", TrainConfig=_TrainCfg, run_train=run_train)
  module("mjlab.tasks.pupper_skate.board_aware_rl", BoardAwareMountRunnerCfg=_Agent)
  module("mjlab.tasks.registry", load_runner_cls=lambda task: Runner)
  module("mjlab.utils.os", dump_yaml=lambda *args: None)
  monkeypatch.setattr(cli, "source_fingerprint", lambda: "source-hash")
  monkeypatch.setattr(
    cli,
    "configure_training_constraints",
    lambda cfg, task: (deepcopy(cfg), {"task_id": task, "schema_version": 1}),
  )
  return calls


def _report(tmp_path: Path) -> dict:
  return json.loads((tmp_path / "output/run.json").read_text())


def test_smoke_uses_loaded_checkpoint_and_complete_tensordict(tmp_path, runtime):
  checkpoint = tmp_path / "old_stage.pt"
  checkpoint.write_text("0.125")
  cli.main(
    _args(tmp_path, "floor_free")
    + ["--smoke-test", "--num-envs", "7", "--checkpoint", str(checkpoint)]
  )
  raw, runner = runtime["raw"][0], runtime["runner"][0]
  assert raw.num_envs == 2 and raw.closed == 1
  assert runner.loads == [str(tmp_path / "output/resume_input.pt")]
  assert len(raw.actions) == 10
  for action in raw.actions:
    torch.testing.assert_close(action, torch.full((2, 12), 0.125))
  assert runtime["train"] == runtime["export"] == []
  report = _report(tmp_path)
  assert report["status"] == "smoke_passed" and report["ppo_updates"] == 0
  assert report["learning_iterations_requested"] == 0
  assert report["policy_steps"] == 10
  assert report["physics_substeps_per_environment"] == 50
  assert report["transitions"] == 20
  assert (
    report["checkpoint_input_sha256"]
    == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
  )


def test_smoke_failure_closes_environment_and_preserves_failure_record(
  tmp_path, runtime
):
  runtime["nonfinite_step"] = 3
  with pytest.raises(RuntimeError, match="Nonfinite"):
    cli.main(_args(tmp_path) + ["--smoke-test"])
  assert runtime["raw"][0].closed == 1
  assert len(runtime["raw"][0].actions) == 3
  report = _report(tmp_path)
  assert report["status"] == "failed"
  assert "Nonfinite" in report["error"]
  assert "finished_utc" in report and report["wall_s"] >= 0
  assert runtime["train"] == runtime["export"] == []


def test_initialize_only_records_untrained_state_and_exports_without_stepping(
  tmp_path, runtime
):
  cli.main(_args(tmp_path) + ["--initialize-only"])
  assert runtime["raw"][0].actions == [] and runtime["raw"][0].closed == 1
  assert runtime["train"] == []
  assert len(runtime["runner"][0].saves) == len(runtime["export"]) == 1
  report = _report(tmp_path)
  assert report["status"] == "initialized_untrained_constant_stance"
  assert report["ppo_updates"] == report["physics_steps"] == 0
  assert report["learning_iterations_requested"] == 0
  assert report["hardware_qualified"] is False
  assert report["checkpoint_output"].endswith("model_0.pt")


def test_stage_continuation_pins_input_and_exports_numeric_latest_checkpoint(
  tmp_path, runtime
):
  checkpoint = tmp_path / "prior[run].pt"
  checkpoint.write_bytes(b"input checkpoint")
  source_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
  archive = tmp_path / "durable"
  cli.main(
    _args(tmp_path, "floor_free")
    + [
      "--checkpoint",
      str(checkpoint),
      "--checkpoint-archive-dir",
      str(archive),
      "--iterations",
      "11",
      "--save-interval",
      "50",
      "--num-envs",
      "64",
      "--seed",
      "17",
      "--easier-start-fraction",
      "0.25",
      "--action-std",
      "0.07",
      "--learning-rate",
      "0.0002",
    ]
  )
  assert runtime["raw"] == []
  task, cfg, output = runtime["train"][0]
  assert task == cli.STAGES["floor_free"]
  assert cfg.env.scene.num_envs == 64 and cfg.env.seed == cfg.agent.seed == 17
  assert cfg.env.events["reset_mount"].params["easier_start_fraction"] == 0.25
  assert cfg.agent.resume and cfg.agent.max_iterations == cfg.agent.save_interval == 11
  assert cfg.agent.action_std == 0.07
  assert cfg.agent.algorithm.learning_rate == cfg.agent.learning_rate_override == 0.0002
  assert cfg.agent.checkpoint_archive_dir == str(archive.resolve())
  assert cfg.agent.mount_training_contract["task_id"] == task
  assert re.fullmatch(cfg.agent.load_run, output.name)
  assert re.fullmatch(cfg.agent.load_checkpoint, "resume_input.pt")
  assert not re.fullmatch(cfg.agent.load_checkpoint, "resume_inputXpt")
  assert (output / "resume_input.pt").read_bytes() == checkpoint.read_bytes()
  assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == source_hash
  assert runtime["export"][0][1].checkpoint_file.endswith("model_11.pt")
  report = _report(tmp_path)
  assert report["status"] == "trained_unaudited"
  assert (
    report["stage"] == "floor_free" and report["checkpoint_input_sha256"] == source_hash
  )
  assert report["easier_start_fraction"] == 0.25


@pytest.mark.parametrize("fault", ("train_error", "make_checkpoint", "bad_export"))
def test_training_or_export_failure_never_gets_success_metadata(
  tmp_path, runtime, fault
):
  runtime[fault] = (
    RuntimeError("optimizer failed")
    if fault == "train_error"
    else fault == "bad_export"
  )
  with pytest.raises(RuntimeError):
    cli.main(_args(tmp_path))
  report = _report(tmp_path)
  assert report["status"] == "failed" and report["error"].startswith("RuntimeError:")
  assert report["hardware_qualified"] is False
  if fault != "bad_export":
    assert runtime["export"] == []


def test_existing_output_rejected_without_overwriting_evidence(tmp_path, runtime):
  output = tmp_path / "output"
  output.mkdir()
  evidence = output / "run.json"
  evidence.write_text('{"preserve":true}\n')
  with pytest.raises(FileExistsError):
    cli.main(_args(tmp_path))
  assert evidence.read_text() == '{"preserve":true}\n'
  assert runtime["raw"] == runtime["train"] == runtime["export"] == []


def test_constraint_installation_is_copy_scoped_and_ordered_before_success():
  from mjlab.managers.termination_manager import TerminationTermCfg
  from mjlab.tasks.pupper_skate.mdp import mount

  success = TerminationTermCfg(func=mount.mount_success, params={"dwell_s": 1.5})
  cfg = SimpleNamespace(
    terminations={
      "fall": TerminationTermCfg(func=lambda env: None),
      "mount_success": success,
    },
    rewards={"mount_failure": SimpleNamespace(weight=-10.0)},
  )
  configured, contract = cli.configure_training_constraints(
    cfg, cli.STAGES["floor_free"]
  )
  assert list(cfg.terminations) == ["fall", "mount_success"]
  assert (
    configured is not cfg and configured.terminations["mount_success"] is not success
  )
  assert list(configured.terminations) == [
    "fall",
    "mount_joint_limit_violation",
    "mount_success",
  ]
  assert (
    configured.terminations["mount_joint_limit_violation"].func
    is mount.mount_joint_limit_violation
  )
  assert configured.terminations["mount_success"].params == {"dwell_s": 1.5}
  assert not configured.terminations["mount_joint_limit_violation"].time_out
  assert contract == mount.mount_training_contract_metadata(
    cli.STAGES["floor_free"], -10.0
  )
  with pytest.raises(ValueError, match="unconstrained"):
    cli.configure_training_constraints(configured, cli.STAGES["floor_free"])
