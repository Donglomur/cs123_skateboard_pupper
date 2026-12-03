"""Physical parameter algebra and call ordering; no simulator or NN execution."""

import copy
import json
from types import SimpleNamespace

import pytest
import torch
from skateboard.caster_mount import prepared_contraction as contraction
from skateboard.caster_mount.controller_sequence import parse_args
from skateboard.caster_mount.evaluate import build_eval_env_cfg


def arrays():
  defaults = {
    "body_mass": torch.tensor([0.0, 1.0, 2.0]),
    "body_inertia": torch.tensor([[0.0, 0.0, 0.0], [0.2, 0.3, 0.4], [0.1, 0.12, 0.15]]),
    "body_ipos": torch.tensor([[0.0, 0.0, 0.0], [0.02, 0.0, 0.01], [0.0, 0.03, 0.0]]),
    "body_iquat": torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 3),
    "actuator_gainprm": torch.tensor([[5.5, 0.0, 0.0]] * 2),
    "actuator_biasprm": torch.tensor([[0.0, -5.5, -0.25]] * 2),
    "geom_friction": torch.tensor(
      [[1.0, 0.005, 0.0001], [0.9, 0.005, 0.0001], [0.8, 0.02, 0.01]]
    ),
    "geom_pos": torch.zeros(3, 3),
    "jnt_stiffness": torch.tensor([15.0, 0.0, 0.0]),
    "dof_damping": torch.tensor([0.25, 0.0002, 0.0005]),
    "dof_frictionloss": torch.tensor([0.0, 0.002, 0.0005]),
  }
  draw = {k: v.expand(2, *v.shape).clone() for k, v in defaults.items()}
  scales = torch.tensor([[1.0, 0.8, 1.2], [1.0, 1.1, 0.7]])
  draw["body_mass"] *= scales
  draw["body_inertia"] *= scales[..., None]
  # Equivalent principal frame with swapped x/y moments must remain acceptable.
  draw["body_inertia"] = draw["body_inertia"][:, :, [1, 0, 2]]
  draw["body_iquat"][:, 1:] = torch.tensor([2**-0.5, 0.0, 0.0, 2**-0.5])
  draw["actuator_gainprm"][:, :, 0] *= 0.6
  draw["actuator_biasprm"][:, :, 1] *= 0.6
  draw["actuator_biasprm"][:, :, 2] *= 1.5
  draw["geom_friction"][:, :, 0] = 0.6
  draw["geom_pos"][:, 0, 2] = 0.01
  draw["jnt_stiffness"][:, 0] *= 0.3
  draw["dof_damping"][:, 1] *= 12
  draw["dof_frictionloss"][:, 1] *= 12
  draw["dof_damping"][:, 2] *= 10
  draw["dof_frictionloss"][:, 2] *= 10
  return defaults, draw


@pytest.mark.parametrize("alpha", [0.0, 0.0625, 0.125, 0.25, 1.0])
def test_density_ray_preserves_physical_tensor_and_distinct_friction_centers(alpha):
  default, draw = arrays()
  before = {k: v.clone() for k, v in draw.items()}
  out = contraction.contract_primary_arrays(default, draw, alpha)
  expected_mass = default["body_mass"] + alpha * (
    draw["body_mass"] - default["body_mass"]
  )
  torch.testing.assert_close(out["body_mass"], expected_mass)
  tensor = contraction._inertia_tensor(out["body_inertia"], out["body_iquat"])
  tensor0 = contraction._inertia_tensor(default["body_inertia"], default["body_iquat"])
  expected = tensor0 + alpha * (
    contraction._inertia_tensor(draw["body_inertia"], draw["body_iquat"]) - tensor0
  )
  torch.testing.assert_close(tensor, expected)
  torch.testing.assert_close(
    out["geom_friction"][0, :, 0],
    torch.tensor([1.0, 0.9, 0.8]) + alpha * torch.tensor([-0.4, -0.3, -0.2]),
  )
  torch.testing.assert_close(
    out["geom_friction"][:, :, 1:], draw["geom_friction"][:, :, 1:]
  )
  torch.testing.assert_close(
    out["actuator_gainprm"][:, :, 0], -out["actuator_biasprm"][:, :, 1]
  )
  torch.testing.assert_close(
    out["dof_damping"][:, 1] / 0.0002, out["dof_frictionloss"][:, 1] / 0.002
  )
  assert torch.all(out["jnt_stiffness"][:, 0] == 15 * (1 - 0.7 * alpha))
  for key in draw:
    assert torch.equal(draw[key], before[key])
    if alpha == 1:
      assert torch.equal(out[key], draw[key])
    if alpha == 0:
      assert torch.equal(out[key], default[key].expand_as(draw[key]))


@pytest.mark.parametrize("key", ["body_ipos", "body_inertia", "body_mass", "geom_pos"])
def test_rejects_inconsistent_source_without_mutating_arrays(key):
  default, draw = arrays()
  if key == "body_mass":
    draw[key][0, 0] = 1  # zero-mass world cannot acquire a ratio
  elif key == "geom_pos":
    draw[key][0, 0, 0] = float("nan")
  else:
    draw[key][0, 1, 0] += 0.1
  with pytest.raises(ValueError):
    contraction.contract_primary_arrays(default, draw, 0.25)


@pytest.mark.parametrize("alpha", [-0.1, 1.1, float("nan"), float("inf"), True])
def test_rejects_invalid_strength(alpha):
  with pytest.raises(ValueError):
    contraction.validate_alpha(alpha)


def test_configuration_changes_reset_ranges_only_and_preserves_order():
  cfg = build_eval_env_cfg(profile="prepared")
  old = copy.deepcopy(cfg.events)
  before_order = list(cfg.events)
  receipt = contraction.configure_prepared_contraction(cfg, 0.25, "prepared")
  assert list(cfg.events) == before_order
  for name, event in cfg.events.items():
    if event.mode == "startup":
      assert event == old[name]
  assert cfg.events["reset_board"].params["x_range"] == (-0.0025, 0.0025)
  assert (
    cfg.events["reset_board"].params["board_offset"]
    == old["reset_board"].params["board_offset"]
  )
  assert cfg.events["reset_board"].params["stop_height_range"] == (-0.01, -0.01)
  assert cfg.events["reset_caster_swivel"].params["position_range"][1] == pytest.approx(
    torch.pi / 48
  )
  assert json.loads(json.dumps(receipt))["alpha"] == 0.25
  assert not hasattr(
    build_eval_env_cfg(profile="prepared"), "_caster_prepared_contraction"
  )


def test_configuration_rejects_distribution_changes_and_ambiguous_overrides():
  cfg = build_eval_env_cfg(profile="prepared")
  cfg.events["inertial"].params["d_range"] = (-0.1, 0.1)
  with pytest.raises(ValueError, match="density-only"):
    contraction.configure_prepared_contraction(cfg, 0.25, "prepared")
  with pytest.raises(ValueError, match="profile prepared"):
    build_eval_env_cfg(profile="nominal", prepared_alpha=0.25)
  with pytest.raises(ValueError, match="overrides"):
    build_eval_env_cfg(profile="prepared", prepared_alpha=0.25, board_x=0.01)


def fake_environment():
  defaults, draw = arrays()
  cfg = build_eval_env_cfg(profile="prepared", prepared_alpha=0.25)
  calls = []
  model = SimpleNamespace(**draw, body_subtreemass=torch.tensor([123.0]))
  sim = SimpleNamespace(
    model=model,
    get_default_field=lambda k: defaults[k],
    recompute_constants=lambda level: calls.append(
      ("recompute", level.name, model.body_mass.clone())
    ),
  )
  env = SimpleNamespace(
    cfg=cfg,
    sim=sim,
    num_envs=2,
    _sim_step_counter=0,
    scene={
      "robot": SimpleNamespace(
        data=SimpleNamespace(encoder_bias=torch.full((2, 12), 0.01))
      )
    },
    command_manager=SimpleNamespace(
      get_term=lambda _: SimpleNamespace(command_counter=torch.zeros(2))
    ),
  )
  return env, defaults, draw, calls


def test_apply_is_pre_reset_once_and_recomputes_after_primary_writes(monkeypatch):
  from skateboard.caster_mount import robust_entry

  env, defaults, draw, calls = fake_environment()
  expected = contraction.contract_primary_arrays(defaults, draw, 0.25)
  monkeypatch.setattr(
    robust_entry,
    "ensure_per_world_meaninertia",
    lambda sim, n: calls.append(("expand", n)),
  )
  receipt = contraction.apply_prepared_contraction(env)
  assert calls[0] == ("expand", 2)
  assert calls[1][:2] == ("recompute", "set_const")
  torch.testing.assert_close(calls[1][2], expected["body_mass"])
  assert env.sim.model.body_subtreemass.item() == 123  # never blended
  assert torch.all(env.scene["robot"].data.encoder_bias == 0.0025)
  assert receipt["prepared_draw_sha256"] != receipt["contracted_primary_sha256"]
  assert receipt["applied_before_first_reset"] and not receipt["state_transplant"]
  assert "/Users/" not in json.dumps(receipt)
  with pytest.raises(ValueError, match="already applied"):
    contraction.apply_prepared_contraction(env)


def test_rejects_after_reset_or_physics_and_default_apply_is_noop():
  env, _, _, calls = fake_environment()
  env._sim_step_counter = 1
  with pytest.raises(ValueError, match="first floor reset"):
    contraction.apply_prepared_contraction(env)
  env._sim_step_counter = 0
  env.command_manager.get_term = lambda _: SimpleNamespace(
    command_counter=torch.ones(2)
  )
  with pytest.raises(ValueError, match="first floor reset"):
    contraction.apply_prepared_contraction(env)
  assert not calls
  assert (
    contraction.apply_prepared_contraction(SimpleNamespace(cfg=SimpleNamespace()))
    is None
  )


def test_controller_optional_flag_validates_before_execution():
  base = [
    "--mount-policy",
    "mount.json",
    "--walk-policy",
    "walk.json",
    "--output",
    "unused",
  ]
  assert parse_args(base).prepared_alpha is None
  assert (
    parse_args(
      base + ["--profile", "prepared", "--prepared-alpha", ".125"]
    ).prepared_alpha
    == 0.125
  )
  for extra in (
    ["--prepared-alpha", ".25"],
    ["--profile", "prepared", "--prepared-alpha", "nan"],
  ):
    with pytest.raises(SystemExit):
      parse_args(base + extra)


@pytest.mark.parametrize("seed", [101, 116])
def test_protected_seeds_rejected_in_both_clis_and_configuration(seed, monkeypatch):
  from skateboard.caster_mount import evaluate

  controller = [
    "--mount-policy",
    "unused.json",
    "--walk-policy",
    "unused.json",
    "--output",
    "unused",
    "--profile",
    "prepared",
    "--prepared-alpha",
    "0",
    "--seed",
    str(seed),
  ]
  with pytest.raises(SystemExit) as stopped:
    parse_args(controller)
  assert stopped.value.code == 2
  monkeypatch.setattr(
    "sys.argv",
    [
      "evaluate",
      "--reference",
      "--output",
      "unused",
      "--profile",
      "prepared",
      "--prepared-alpha",
      "0",
      "--seed",
      str(seed),
    ],
  )
  with pytest.raises(SystemExit) as stopped:
    evaluate.main()
  assert stopped.value.code == 2
  with pytest.raises(ValueError, match="protected seeds"):
    build_eval_env_cfg(profile="prepared", seed=seed, prepared_alpha=0)
