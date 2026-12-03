"""Partial trainer contracts and mocked rejection paths; no NN or physics."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from skateboard.caster_mount import robust_actor, robust_env, robust_train
from skateboard.caster_mount.robust_ppo import RobustPPO, replay_indices
from test_caster_partial_curriculum import partial_metadata
from test_caster_robust_curriculum import metadata as early_metadata
from test_caster_robust_partial_recipe import selected


def selection_cli(
  tmp_path: Path, *extra: str, recipe: str = "partial_reverse_v1"
) -> list[str]:
  config = selected()
  if recipe == "exploratory_early_v1":
    config.update(
      contract="caster_exploratory_early_training_selection_v1",
      recipe=recipe,
      reward_variant="fl_acquisition_v1",
    )
  cli: list[str] = []
  for flag, key in (
    ("base-checkpoint", "base_checkpoint_sha256"),
    ("anchors", "anchor_sha256"),
    ("entry-bank", "entry_bank_sha256"),
  ):
    path = tmp_path / flag
    path.write_bytes(flag.encode())
    config["inputs"][key] = robust_train.file_sha256(path)
    cli.extend(("--" + flag, str(path)))
  selection = tmp_path / "selection.json"
  selection.write_text(json.dumps(config))
  cli.extend(
    (
      "--run-dir",
      str(tmp_path / "run"),
      "--recipe",
      recipe,
      "--partial-selection",
      str(selection),
      "--partial-selection-sha256",
      robust_train.file_sha256(selection),
      *extra,
    )
  )
  return cli


@pytest.mark.parametrize("recipe", ["partial_reverse_v1", "exploratory_early_v1"])
def test_preflight_selection_never_defaults_training_and_pins_dose(tmp_path, recipe):
  cli = selection_cli(tmp_path, recipe=recipe)
  with pytest.raises(SystemExit):
    robust_train.parse_args(cli)
  args = robust_train.parse_args([*cli, "--partial-mode", "preflight"])
  assert (args.num_envs, args.total_updates, args.critic_warmup_updates) == (4, 2, 1)
  assert args.seed == 42 and args.anchor_seed == 4401
  assert args.integration_preflight is True
  assert args.partial_configuration["training"] is None
  for override in (
    ["--num-envs", "8"],
    ["--total-updates", "400"],
    ["--seed", "43"],
    ["--max-seconds", "300"],
    ["--anchor-seed", "0"],
  ):
    with pytest.raises(SystemExit):
      robust_train.parse_args([*cli, "--partial-mode", "preflight", *override])
  assert not (tmp_path / "run").exists()


def test_generic_flags_keep_explicit_exploratory_reward_identity(tmp_path):
  cli = selection_cli(tmp_path, recipe="exploratory_early_v1")
  aliases = {
    "--partial-selection": "--selection",
    "--partial-selection-sha256": "--selection-sha256",
  }
  cli = [aliases.get(item, item) for item in cli]
  args = robust_train.parse_args([*cli, "--selected-mode", "preflight"])
  assert args.partial_configuration["reward_variant"] == "fl_acquisition_v1"
  cli[cli.index("exploratory_early_v1")] = "partial_reverse_v1"
  with pytest.raises(SystemExit):
    robust_train.parse_args([*cli, "--selected-mode", "preflight"])


def test_partial_selection_is_required_and_input_bytes_cannot_change(tmp_path):
  cli = selection_cli(tmp_path, "--partial-mode", "preflight")
  (tmp_path / "entry-bank").write_bytes(b"changed")
  with pytest.raises(SystemExit):
    robust_train.parse_args(cli)
  with pytest.raises(SystemExit):
    robust_train.parse_args(cli[: cli.index("--partial-selection")])


def test_entry_reader_is_explicitly_strict_and_rejects_legacy_bank(
  monkeypatch, tmp_path
):
  from skateboard.caster_mount import robust_entry

  path = tmp_path / "bank.npz"
  metadata = partial_metadata()
  np.savez(path, metadata_json=np.asarray(json.dumps(metadata)))
  calls = []

  def strict_reader(path, *, require_strict_restore):
    calls.append(require_strict_restore)
    return metadata, {}

  monkeypatch.setattr(robust_entry, "read_robust_bank", strict_reader)
  assert robust_train.validate_entry_recipe(path, "partial_reverse_v1") == metadata
  assert calls == [True]
  metadata["contract"] = "caster_robust_entry_v2"
  np.savez(path, metadata_json=np.asarray(json.dumps(metadata)))
  with pytest.raises(ValueError, match="distinct"):
    robust_train.validate_entry_recipe(path, "partial_reverse_v1")
  assert calls == [True]


def test_every_world_coverage_and_actual_frontier_are_checked_without_model():
  metadata = partial_metadata(cpu_available=(780,))
  receipt = robust_train.partial_curriculum_receipt(metadata, 4)
  assert receipt["prepared_start_control_ticks"] == [780]
  assert receipt["nominal_start_control_tick"] == 0
  assert receipt["source_counts"] == {"nominal": 2, "prepared": 2}
  assert receipt["full_start_qualification"] is False
  assert receipt["source_available_start_control_ticks"]["gpu_prepared"] == [780, 650]
  with pytest.raises(ValueError, match="cover every source"):
    robust_train.partial_curriculum_receipt(metadata, 2)
  metadata["prepared_start_control_ticks"] = [780, 650]
  metadata["prepared_start_levels_s"] = [15, 12.5]
  with pytest.raises(ValueError, match="intersection"):
    robust_train.partial_curriculum_receipt(metadata, 4)


def test_early_curriculum_keeps_actual_failed_future_states_and_nominal_zero():
  metadata = early_metadata()
  receipt = robust_train.exploratory_curriculum_receipt(metadata, 4)
  assert receipt["prepared_start_control_ticks"] == [156, 0]
  assert receipt["nominal_start_control_tick"] == 0
  assert receipt["admission_policy"] == "recorded_clean_prefix_future_failure_allowed"
  assert receipt["full_start_qualification"] is False
  with pytest.raises(ValueError, match="every recorded source"):
    robust_train.exploratory_curriculum_receipt(metadata, 2)
  with pytest.raises(ValueError, match="actual3"):
    robust_train.exploratory_curriculum_receipt(partial_metadata(), 4)


def checkpoint_fixture():
  recipe = {
    "contract": "caster_partial_reverse_mount_training_v1",
    "maximum_updates": 2,
    "source_sha256": {"robust_reset_control.py": "a" * 64},
  }
  recipe["sha256"] = hashlib.sha256(
    json.dumps(recipe, sort_keys=True).encode()
  ).hexdigest()
  saved = {
    "recipe": copy.deepcopy(recipe),
    "iter": 0,
    "infos": {
      "caster_robust_training": {
        "contract": recipe["contract"],
        "recipe_sha256": recipe["sha256"],
        "completed_updates": 1,
      }
    },
    "robust_ppo": {"completed_updates": 1},
  }
  return recipe, saved


def test_resume_binds_source_semantics_and_completed_update_identity():
  recipe, saved = checkpoint_fixture()
  robust_train.validate_resume_recipe(saved, recipe)
  old = copy.deepcopy(saved)
  old["recipe"]["source_sha256"].pop("robust_reset_control.py")
  with pytest.raises(ValueError, match="before environment construction"):
    robust_train.validate_resume_recipe(old, recipe)
  for key, value in (("iter", 1), ("robust_ppo", {"completed_updates": 2})):
    bad = copy.deepcopy(saved)
    bad[key] = value
    with pytest.raises(ValueError, match="completed-update"):
      robust_train.validate_resume_recipe(bad, recipe)


def test_source_identity_covers_strict_restore_and_transitive_reset_code():
  identity = robust_train.training_source_identity("partial_reverse_v1")
  for name in (
    "robust_model_restore.py",
    "robust_restore_metadata.py",
    "robust_reset_control.py",
    "robust_partial_bank.py",
    "robust_curriculum.py",
    "phase_reset_contract.py",
    "robust_partial_recipe.py",
    "src/mjlab/envs/manager_based_rl_env.py",
    "src/mjlab/actuator/builtin_group.py",
    "src/mjlab/utils/buffers/delay_buffer.py",
    "src/mjlab/tasks/tracking/mdp/commands.py",
    "src/mjlab/managers/curriculum_manager.py",
  ):
    assert name in identity
    assert len(identity[name]) == 64 and not Path(name).is_absolute()


def test_old_resume_rejected_before_simulator_and_runner(monkeypatch, tmp_path):
  import mjlab.envs
  import mjlab.tasks.registry

  cli = selection_cli(
    tmp_path,
    "--partial-mode",
    "preflight",
    "--device",
    "cpu",
    "--resume",
    str(tmp_path / "old.pt"),
  )
  bank = partial_metadata()
  bank["admission_policy"] = "validated_suffix_pass_only"

  @dataclass
  class RlConfig:
    algorithm: dict = field(default_factory=dict)
    clip_actions: None = None

  env_cfg = SimpleNamespace(
    scene=SimpleNamespace(num_envs=0),
    seed=0,
    commands={"motion": SimpleNamespace(motion_file="motion.npz")},
  )
  monkeypatch.setattr(mjlab.tasks.registry, "load_env_cfg", lambda _: env_cfg)
  monkeypatch.setattr(mjlab.tasks.registry, "load_rl_cfg", lambda _: RlConfig())
  monkeypatch.setattr(robust_actor, "configure_actor", lambda cfg: None)
  monkeypatch.setattr(
    robust_env, "configure_robust_env", lambda *a, **k: {"strict": True}
  )
  monkeypatch.setattr(robust_train, "validate_entry_recipe", lambda *a: bank)
  monkeypatch.setattr(
    robust_train, "validate_anchor_bank", lambda *a, **k: {"rows": 6720}
  )
  monkeypatch.setattr(
    robust_train, "training_source_identity", lambda _: {"new_reset": "a" * 64}
  )
  original_sha = robust_train.file_sha256
  monkeypatch.setattr(
    robust_train,
    "file_sha256",
    lambda path: robust_train.MOTION_SHA
    if str(path) == "motion.npz"
    else original_sha(path),
  )
  calls = []
  monkeypatch.setattr(
    mjlab.envs, "ManagerBasedRlEnv", lambda *a, **k: calls.append("environment")
  )
  monkeypatch.setattr(torch, "load", lambda *a, **k: {"recipe": {"legacy": True}})
  assert robust_train.main(cli) == 2
  assert calls == []
  report = json.loads((tmp_path / "run/result.json").read_text())
  assert "before environment construction" in report["error"]
  assert report["environment_controls_this_invocation"] == 0
  assert report["cumulative_algorithm_costs"] == {}


@pytest.mark.parametrize("recipe", ["partial_reverse_v1", "exploratory_early_v1"])
def test_partial_replay_keeps_selected_strata_and_no_extra_rng_draws(recipe):
  kwargs: dict[str, Any] = dict(
    rows=6720, batch_size=256, critical_indices=torch.tensor([5683, 5685])
  )
  legacy = torch.Generator().manual_seed(4)
  partial = torch.Generator().manual_seed(4)
  expected = replay_indices(legacy, recipe="goal_reverse_v2", **kwargs)
  actual = replay_indices(partial, recipe=recipe, **kwargs)
  assert torch.equal(actual, expected)
  assert torch.equal(partial.get_state(), legacy.get_state())


@pytest.mark.parametrize("recipe", ["partial_reverse_v1", "exploratory_early_v1"])
def test_partial_algorithm_missing_selection_rejects_before_model_initialization(
  recipe,
):
  with pytest.raises(ValueError, match="explicit selection and mode"):
    RobustPPO(
      None,
      None,
      None,
      base_checkpoint="unused",
      anchor_path="unused",
      training_recipe=recipe,
    )
