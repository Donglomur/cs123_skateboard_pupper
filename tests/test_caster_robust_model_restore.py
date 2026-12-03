"""Destructive-recompute storage doubles; no MuJoCo model/FK/physics or NN."""

import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from skateboard.caster_mount.robust_model_restore import RecordedModelRestorer

FIELDS = (
  "actuator_acc0",
  "actuator_biasprm",
  "actuator_gainprm",
  "body_inertia",
  "body_invweight0",
  "body_ipos",
  "body_iquat",
  "body_mass",
  "body_subtreemass",
  "dof_damping",
  "dof_frictionloss",
  "dof_invweight0",
  "geom_friction",
  "geom_pos",
  "jnt_stiffness",
  "tendon_invweight0",
  "tendon_length0",
)


def setup_storage(*, neq=1):
  entries = [
    {"source_name": "nominal", "profile": "nominal"},
    {"source_name": "prepared", "profile": "prepared"},
    {"source_name": "nominal", "profile": "nominal"},
  ]
  sources = {
    name: {"profile": name, "source_template_model_mjb_sha256": letter * 64}
    for name, letter in (("nominal", "a"), ("prepared", "b"))
  }
  declarations = {
    "nominal": {
      "origin": "compiled_nominal_template",
      "source_template_model_mjb_sha256": "a" * 64,
      "historical_meaninertia_recorded": True,
      "meaninertia_float32": 1.25,
      "source_qpos0_float32": [0.0] * 32,
    },
    "prepared": {
      "origin": "reconstructed_from_recorded_primaries_at_qpos0",
      "source_template_model_mjb_sha256": "b" * 64,
      "historical_meaninertia_recorded": False,
      "source_qpos0_float32": [0.0] * 32,
    },
  }
  equality = {
    "eq_names": ["steer_r"] if neq else [],
    "eq_type": [2] if neq else [],
    "eq_obj1id": [4] if neq else [],
    "eq_obj2id": [6] if neq else [],
    "eq_objtype": [3] if neq else [],
    "eq_active0": [1] if neq else [],
    "eq_data": [[0.0, 0.25] + [0.0] * 9] if neq else [],
    "eq_solref": [[0.125, 1.0]] if neq else [],
    "eq_solimp": [[0.5, 0.875, 0.125, 0.5, 2.0]] if neq else [],
    "joint_names": [["truck_r_yaw", "deck_roll"]] if neq else [],
  }
  for declaration in declarations.values():
    declaration["source_equality"] = copy.deepcopy(equality)
  metadata = {
    "entries": entries,
    "sources": sources,
    "layout": {"nq": 32},
    "model_fields": list(FIELDS),
    "restore_semantics": {
      "contract": "caster_recorded_model_restore_v1",
      "authoritative_model_fields": list(FIELDS),
      "model_scope": {"neq": neq, "ntendon": 0, "nflex": 0},
      "sources": declarations,
    },
  }
  bank = {}
  model_fields = {}
  for index, name in enumerate(FIELDS):
    width = 0 if name.startswith("tendon_") else 2
    bank["model__" + name] = torch.tensor(
      [[index + 1.0] * width, [index + 2.0] * width, [index + 1.0] * width],
      dtype=torch.float32,
    )
    model_fields[name] = (
      torch.arange(3 * width, dtype=torch.float32).reshape(3, width) + 100 + index
    )
  model = SimpleNamespace(
    **model_fields,
    stat=SimpleNamespace(meaninertia=torch.tensor([0.25, 0.5, 0.75])),
    qpos0=torch.zeros(1, 32),
  )
  scope = SimpleNamespace(
    neq=neq,
    ntendon=0,
    nflex=0,
    names=b"steer_r\0truck_r_yaw\0deck_roll\0",
    name_eqadr=[0] if neq else [],
    name_jntadr=[0, 0, 0, 0, 8, 0, 20],
  )
  for key in ("eq_type", "eq_obj1id", "eq_obj2id", "eq_objtype", "eq_active0"):
    value = torch.tensor(
      equality[key], dtype=torch.bool if key == "eq_active0" else torch.int32
    )
    setattr(model, key, value.clone())
    setattr(scope, key, value.clone())
  model.eq_data = torch.tensor(equality["eq_data"], dtype=torch.float32).reshape(
    1, neq, 11
  )
  model.eq_solref = torch.tensor(equality["eq_solref"], dtype=torch.float32).reshape(
    1, neq, 2
  )
  model.eq_solimp = torch.tensor(equality["eq_solimp"], dtype=torch.float32).reshape(
    1, neq, 5
  )
  restorer = RecordedModelRestorer(metadata, FIELDS, num_envs=3, device="cpu")
  calls: list[dict[str, Any]] = []

  def destructive_recompute():
    calls.append({name: getattr(model, name).clone() for name in FIELDS})
    # Mimic a global backend rebuild, intentionally clobbering primaries too.
    # The expected prepared stat depends only on pre-call recorded primaries.
    new_stat = model.body_mass[:, 0].clone() / 4
    for index, name in enumerate(FIELDS):
      getattr(model, name)[:] = -1000 - index
    model.stat.meaninertia[:] = new_stat

  return restorer, model, scope, bank, calls, destructive_recompute


def snapshot(model):
  return {
    **{name: getattr(model, name).clone() for name in FIELDS},
    "stat": model.stat.meaninertia.clone(),
  }


def assert_selected(model, bank, env_ids, entry_ids):
  for name in FIELDS:
    assert torch.equal(
      getattr(model, name)[env_ids], bank["model__" + name][entry_ids]
    ), name


def assert_live(model, before, rows):
  for name in FIELDS:
    assert torch.equal(getattr(model, name)[rows], before[name][rows]), name
  assert torch.equal(model.stat.meaninertia[rows], before["stat"][rows])


def test_cold_mixed_reset_reapplies_all_fields_and_nominal_stat_preserving_live_rows():
  restorer, model, scope, bank, calls, recompute = setup_storage()
  before = snapshot(model)
  pointers = {name: getattr(model, name).data_ptr() for name in FIELDS}
  stat_pointer = model.stat.meaninertia.data_ptr()
  result = restorer.restore(
    model, scope, bank, torch.tensor([2, 1]), torch.tensor([1, 0]), recompute=recompute
  )
  assert len(calls) == 1 and result["changed_rows"] == 2
  assert_selected(model, bank, [2, 1], [1, 0])
  assert_live(model, before, [0])
  assert model.stat.meaninertia[1].item() == 1.25
  assert model.stat.meaninertia[2].item() == bank["model__body_mass"][1, 0].item() / 4
  assert model.stat.meaninertia.data_ptr() == stat_pointer
  for name in FIELDS:
    assert getattr(model, name).data_ptr() == pointers[name]


def test_cached_phase_reset_skips_only_while_fields_and_stat_remain_exact():
  restorer, model, scope, bank, calls, recompute = setup_storage()
  restorer.restore(
    model, scope, bank, torch.tensor([1]), torch.tensor([0]), recompute=recompute
  )
  model.actuator_gainprm[0] += 37  # Unreset world can change gains during its episode.
  model.stat.meaninertia[0] = 0.875
  before = snapshot(model)
  result = restorer.restore(
    model, scope, bank, torch.tensor([1]), torch.tensor([2]), recompute=recompute
  )
  assert len(calls) == 1 and result["cached_rows"] == 1 and not result["recomputed"]
  assert_live(model, before, [0, 2])
  model.actuator_acc0[1, 0] += 0.0001
  result = restorer.restore(
    model, scope, bank, torch.tensor([1]), torch.tensor([2]), recompute=recompute
  )
  assert len(calls) == 2 and result["changed_rows"] == 1
  assert_selected(model, bank, [1], [2])
  assert_live(model, before, [0, 2])
  model.stat.meaninertia[1] += 0.125
  restorer.restore(
    model, scope, bank, torch.tensor([1]), torch.tensor([0]), recompute=recompute
  )
  assert len(calls) == 3 and model.stat.meaninertia[1] == 1.25


def test_cached_prepared_stat_and_live_gains_survive_other_world_recompute():
  restorer, model, scope, bank, calls, recompute = setup_storage()
  restorer.restore(
    model, scope, bank, torch.tensor([1]), torch.tensor([1]), recompute=recompute
  )
  prepared_stat = model.stat.meaninertia[1].clone()
  model.actuator_gainprm[1] += 0.25
  before = snapshot(model)
  restorer.restore(
    model, scope, bank, torch.tensor([2]), torch.tensor([0]), recompute=recompute
  )
  assert_live(model, before, [0, 1])
  assert model.stat.meaninertia[1] == prepared_stat
  # Its next own reset detects live gain drift and rebuilds from bank primaries.
  restorer.restore(
    model, scope, bank, torch.tensor([1]), torch.tensor([1]), recompute=recompute
  )
  assert len(calls) == 3
  assert_selected(model, bank, [1], [1])


@pytest.mark.parametrize(
  "bad",
  [
    "scope_eq",
    "scope_tendon",
    "scope_flex",
    "qpos0",
    "metadata",
    "dtype",
    "duplicate",
    "stat_nan",
  ],
)
def test_invalid_provenance_scope_storage_or_rows_fail_before_any_mutation(bad):
  restorer, model, scope, bank, calls, recompute = setup_storage()
  env_ids, entry_ids = torch.tensor([1]), torch.tensor([0])
  if bad.startswith("scope"):
    setattr(
      scope,
      {"scope_eq": "neq", "scope_tendon": "ntendon", "scope_flex": "nflex"}[bad],
      2 if bad == "scope_eq" else 1,
    )
  elif bad == "qpos0":
    model.qpos0[0, 8] = 0.125
  elif bad == "metadata":
    restorer.metadata["restore_semantics"]["sources"]["nominal"][
      "source_template_model_mjb_sha256"
    ] = "f" * 64
  elif bad == "dtype":
    bank["model__body_mass"] = bank["model__body_mass"].double()
  elif bad == "duplicate":
    env_ids, entry_ids = torch.tensor([1, 1]), torch.tensor([0, 1])
  elif bad == "stat_nan":
    model.stat.meaninertia[0] = float("nan")
  before = snapshot(model)
  with pytest.raises(ValueError):
    restorer.restore(model, scope, bank, env_ids, entry_ids, recompute=recompute)
  assert not calls
  for key, value in snapshot(model).items():
    torch.testing.assert_close(value, before[key], rtol=0, atol=0, equal_nan=True)
  assert (restorer.restored_world_ids == -1).all()


@pytest.mark.parametrize("failure", ["exception", "invalid_reconstructed_stat"])
def test_failed_global_recompute_rolls_back_live_storage_and_cache(failure):
  restorer, model, scope, bank, calls, recompute = setup_storage()
  before = snapshot(model)

  def failing():
    recompute()
    if failure == "exception":
      raise RuntimeError("deliberately failed global rebuild")
    model.stat.meaninertia[1] = float("nan")

  with pytest.raises((ValueError, RuntimeError)):
    restorer.restore(
      model, scope, bank, torch.tensor([1]), torch.tensor([1]), recompute=failing
    )
  assert len(calls) == 1
  assert_live(model, before, [0, 1, 2])
  assert (restorer.restored_world_ids == -1).all()


def test_missing_strict_metadata_is_rejected_without_model_access():
  restorer, _, _, _, _, _ = setup_storage()
  metadata = copy.deepcopy(dict(restorer.metadata))
  del metadata["restore_semantics"]
  with pytest.raises(ValueError, match="requires restore_semantics"):
    RecordedModelRestorer(metadata, FIELDS, num_envs=3, device="cpu")


def test_strict_scene_requires_the_recorded_caster_steering_equality():
  restorer, _, _, _, _, _ = setup_storage()
  metadata = copy.deepcopy(dict(restorer.metadata))
  metadata["restore_semantics"]["model_scope"]["neq"] = 0
  with pytest.raises(ValueError):
    RecordedModelRestorer(metadata, FIELDS, num_envs=3, device="cpu")


@pytest.mark.parametrize(
  "change",
  [
    "connect",
    "weld",
    "polynomial",
    "name",
    "object_id",
    "active",
    "solref",
    "solimp",
    "joint_name",
  ],
)
def test_unpinned_or_recomputed_equality_is_rejected_before_mutation(change):
  restorer, model, scope, bank, calls, recompute = setup_storage()
  if change in {"connect", "weld"}:
    model.eq_type[0] = 0 if change == "connect" else 1
  elif change == "polynomial":
    model.eq_data[0, 0, 1] = -0.5
  elif change == "name":
    scope.names = b"different\0"
  elif change == "object_id":
    model.eq_obj1id[0] = 5
  elif change in {"solref", "solimp"}:
    getattr(model, "eq_" + change)[0, 0, 0] += 0.125
  elif change == "joint_name":
    scope.names = b"steer_r\0wrong_joint\0deck_roll\0"
  else:
    model.eq_active0[0] = False
  before = snapshot(model)
  with pytest.raises(ValueError, match="equality"):
    restorer.restore(
      model, scope, bank, torch.tensor([0]), torch.tensor([0]), recompute=recompute
    )
  assert not calls
  assert_live(model, before, [0, 1, 2])


@pytest.mark.parametrize(
  "changed_field", ["eq_data", "eq_type", "eq_solref", "eq_solimp", "qpos0"]
)
def test_unexpected_recompute_identity_change_is_detected_and_rolled_back(
  changed_field,
):
  restorer, model, scope, bank, calls, recompute = setup_storage()
  before = snapshot(model)
  pinned = getattr(model, changed_field).clone()

  def destructive():
    recompute()
    getattr(model, changed_field).view(-1)[0] += 1

  with pytest.raises(ValueError, match="changed pinned"):
    restorer.restore(
      model, scope, bank, torch.tensor([1]), torch.tensor([1]), recompute=destructive
    )
  assert len(calls) == 1
  assert_live(model, before, [0, 1, 2])
  assert torch.equal(getattr(model, changed_field), pinned)
  assert (restorer.restored_world_ids == -1).all()


def test_actual_command_subset_reset_uses_strict_restorer_before_state_handoff():
  # Reuse the existing real-command/buffer fixture without creating an environment.
  path = Path(__file__).with_name("test_caster_robust_entry.py")
  spec = importlib.util.spec_from_file_location("robust_entry_storage_fixture", path)
  assert spec is not None and spec.loader is not None
  fixture = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(fixture)
  command, _, _, _ = fixture.fake_robust_command()
  prototype, extra_model, scope, _, _, _ = setup_storage()
  metadata = copy.deepcopy(dict(prototype.metadata))
  metadata["entries"] = metadata["entries"][:2]
  restorer = RecordedModelRestorer(metadata, FIELDS, num_envs=3, device="cpu")
  command._strict_model_restorer = restorer
  model = command._env.sim.model
  for name in (
    "stat",
    "qpos0",
    "eq_type",
    "eq_obj1id",
    "eq_obj2id",
    "eq_objtype",
    "eq_active0",
    "eq_data",
    "eq_solref",
    "eq_solimp",
  ):
    setattr(model, name, getattr(extra_model, name))
  command._env.sim.mj_model = scope
  before = snapshot(model)
  live_qpos = command._env.sim.data.qpos[1].clone()
  calls = []

  def destructive(level):
    calls.append(level.name)
    for name in FIELDS:
      getattr(model, name)[:] = -777
    model.stat.meaninertia[:] = 2.0

  command._env.sim.recompute_constants = destructive
  command.restore_entries(torch.tensor([2, 0]), torch.tensor([0, 1]))
  assert calls == ["set_const"]
  assert_selected(model, command.entry, [2, 0], [0, 1])
  assert_live(model, before, [1])
  assert model.stat.meaninertia[2] == 1.25
  assert model.stat.meaninertia[0] == 2.0
  assert torch.equal(command._env.sim.data.qpos[1], live_qpos)
  assert command.reference_control_ticks.tolist() == [156, 24, 0]
  assert command.last_model_restore["strict_recorded_restore"]


def test_new_constructed_prepared_goal_uses_reported_stat_instead_of_reconstruction():
  prototype, model, scope, bank, calls, recompute = setup_storage()
  metadata = copy.deepcopy(dict(prototype.metadata))
  source = metadata["sources"]["prepared"]
  source.update(
    source_state_origin="constructed_terminal_goal", source_goal_report_sha256="c" * 64
  )
  metadata["entries"][1]["source_state_origin"] = "constructed_terminal_goal"
  declared = metadata["restore_semantics"]["sources"]["prepared"]
  declared.update(
    origin="recorded_constructed_goal_report",
    source_goal_report_sha256="c" * 64,
    historical_meaninertia_recorded=True,
    meaninertia_float32=3.5,
  )
  restorer = RecordedModelRestorer(metadata, FIELDS, num_envs=3, device="cpu")
  result = restorer.restore(
    model, scope, bank, torch.tensor([1]), torch.tensor([1]), recompute=recompute
  )
  assert len(calls) == 1
  assert model.stat.meaninertia[1] == 3.5
  assert result["stat_origins"]["prepared"] == "recorded_constructed_goal_report"


def test_strict_metadata_selection_remains_required_at_later_command_construction(
  tmp_path, monkeypatch
):
  from skateboard.caster_mount import robust_entry

  prototype, _, _, _, _, _ = setup_storage()
  metadata = copy.deepcopy(dict(prototype.metadata))
  metadata.update(
    contract="caster_robust_entry_v1",
    source_policy_sha256="d" * 64,
    missing_state=[],
    missing_state_handling="not a continuation",
  )
  # This tests config wiring only; read/hash/schema behavior has separate checks.
  monkeypatch.setattr(
    robust_entry, "read_robust_bank", lambda *args, **kwargs: (metadata, {})
  )
  monkeypatch.setattr(robust_entry, "file_sha256", lambda path: "e" * 64)
  monkeypatch.setattr(
    robust_entry,
    "RobustEntryMotionCommandCfg",
    lambda **kwargs: SimpleNamespace(**kwargs),
  )
  motion = SimpleNamespace(
    **{field.name: None for field in robust_entry.fields(robust_entry.MotionCommandCfg)}
  )
  cfg = SimpleNamespace(
    sim=SimpleNamespace(mujoco=SimpleNamespace(timestep=1 / 520)),
    decimation=10,
    observations={
      "actor": SimpleNamespace(
        terms=dict.fromkeys(
          (
            "command",
            "motion_anchor_ori_b",
            "base_ang_vel",
            "joint_pos",
            "joint_vel",
            "actions",
          )
        )
      )
    },
    scene=SimpleNamespace(
      entities={
        "robot": SimpleNamespace(
          articulation=SimpleNamespace(
            actuators=[SimpleNamespace(delay_min_lag=8, delay_max_lag=8)]
          )
        )
      }
    ),
    commands={"motion": motion},
    events={},
    episode_length_s=0.0,
  )
  robust_entry.configure_robust_entry(cfg, tmp_path / "strict.npz")
  assert cfg.commands["motion"].require_strict_restore is True
