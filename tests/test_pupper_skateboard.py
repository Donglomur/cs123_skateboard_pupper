"""Physics checks for the mini cruiser skateboard asset (plain MuJoCo, CPU)."""

import dataclasses
import hashlib
import re

import mujoco
import numpy as np
import pytest
from scipy.spatial import ConvexHull

from mjlab.asset_zoo.robots.mini_cruiser.skateboard_constants import (
  CASTER4_WIDE_PARAMS,
  CASTER_FRONT_WIDE_PARAMS,
  CASTER_PARAMS,
  CASTER_SINGLE_PARAMS,
  CASTER_WIDE_Y,
  DECK_GEOM_NAME,
  DECK_ROLL_JOINT_NAME,
  FRONT_CASTER_PARAMS,
  LEGACY_BOX_PARAMS,
  WHEEL_GEOM_NAMES,
  SkateboardParams,
  deck_half_width_at,
  get_skateboard_cfg,
  get_skateboard_spec,
  wheel_geom_names,
)
from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import PUPPER_MUJOCO_OPTIONS
from mjlab.entity import Entity
from mjlab.sim.sim import MujocoCfg
from mjlab.viewer.model_sync import disable_model_sameframe_shortcuts

WHEEL_SPIN_JOINTS = (
  "wheel_fl_spin",
  "wheel_fr_spin",
  "wheel_rl_spin",
  "wheel_rr_spin",
)


def _board_on_floor(
  spec: mujoco.MjSpec | None = None,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
  """The board alone on a floor, under Pupper's solver settings, not yet stepped."""
  spec = spec or get_skateboard_spec()
  spec.worldbody.add_geom(
    name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.05)
  )
  model = spec.compile()
  MujocoCfg(**PUPPER_MUJOCO_OPTIONS).apply(model)
  return model, mujoco.MjData(model)


@pytest.fixture
def board() -> tuple[mujoco.MjModel, mujoco.MjData]:
  """The board alone on a floor, under Pupper's solver settings, settled."""
  model, data = _board_on_floor()
  _step(model, data, 1.0)
  return model, data


def _step(model: mujoco.MjModel, data: mujoco.MjData, seconds: float) -> None:
  for _ in range(round(seconds / model.opt.timestep)):
    mujoco.mj_step(model, data)


def _push_forward(model: mujoco.MjModel, data: mujoco.MjData, speed: float) -> None:
  data.qvel[0] = speed
  for name in WHEEL_SPIN_JOINTS:
    data.qvel[model.joint(name).dofadr[0]] = speed / SkateboardParams().wheel_radius


def test_skateboard_entity_compiles() -> None:
  model = Entity(get_skateboard_cfg()).compile()
  assert model.nq == 7 + 7  # Freejoint, deck roll, two truck yaws, four wheels.
  assert model.nu == 0
  assert model.neq == 2
  assert model.body_subtreemass[1] == pytest.approx(SkateboardParams().mass, rel=0.02)


def test_deck_rests_at_listed_height(board) -> None:
  model, data = board
  p = SkateboardParams()
  deck_top = data.site("deck_site").xpos[2]
  assert deck_top == pytest.approx(p.deck_top_height, abs=0.003)
  assert np.abs(data.qvel).max() < 1e-2


def test_board_rolls_straight_and_coasts_to_a_stop(board) -> None:
  model, data = board
  _push_forward(model, data, 1.0)
  _step(model, data, 10.0)
  assert 0.5 < data.qpos[0] < 5.0
  assert abs(data.qpos[1]) < 0.01
  assert abs(data.qvel[0]) < 0.05


def test_board_resists_a_sideways_shove(board) -> None:
  model, data = board
  data.qvel[1] = 1.0
  _step(model, data, 1.0)
  assert abs(data.qpos[1]) < 0.05
  deck_up = data.body("deck").xmat.reshape(3, 3)[2, 2]
  assert deck_up > 0.99


def test_leaning_right_steers_right(board) -> None:
  model, data = board
  _push_forward(model, data, 1.0)
  roll_dof = model.joint(DECK_ROLL_JOINT_NAME).dofadr[0]
  for _ in range(750):  # 3 s: the board has coasted to a stop.
    data.qfrc_applied[roll_dof] = 3.0  # +x torque pushes the right edge down.
    mujoco.mj_step(model, data)
  roll = data.joint(DECK_ROLL_JOINT_NAME).qpos[0]
  full_yaw = SkateboardParams().steer_gain * roll
  front = data.joint("truck_f_yaw").qpos[0]
  rear = data.joint("truck_r_yaw").qpos[0]
  assert roll > 0.01
  # Front yaws against the lean and rear with it, by the same amount: the full
  # steer_gain * roll. (The 45% shortfall seen before was the truck yaw limit,
  # compiled as 0.0029 rad, fighting the joint equality.)
  assert rear == pytest.approx(-front, abs=1e-4)
  assert rear == pytest.approx(full_yaw, rel=0.01)
  assert data.qpos[1] < -0.02  # Measured -0.22.


def test_board_joint_limits_are_in_radians() -> None:
  p = SkateboardParams()
  model = get_skateboard_spec().compile()
  roll = model.joint(DECK_ROLL_JOINT_NAME).range
  np.testing.assert_allclose(roll, (-p.roll_limit, p.roll_limit), atol=1e-6)
  yaw = p.steer_gain * p.roll_limit + 0.05  # Margin above the steer coupling.
  for name in ("truck_f_yaw", "truck_r_yaw"):
    np.testing.assert_allclose(model.joint(name).range, (-yaw, yaw), atol=1e-6)


def test_load_on_the_deck_edge_leans_the_deck(board) -> None:
  model, data = board
  deck = model.body("deck").id
  edge = np.array([0.0, -SkateboardParams().deck_width / 2, 0.0])
  force, torque = np.array([0.0, 0.0, -15.0]), np.zeros(3)
  for _ in range(500):  # 2 s: 15 N straight down on the right edge.
    data.qfrc_applied[:] = 0.0
    point = data.body("deck").xpos + data.body("deck").xmat.reshape(3, 3) @ edge
    mujoco.mj_applyFT(model, data, force, torque, point, deck, data.qfrc_applied)
    mujoco.mj_step(model, data)
  # With the limit compiled as 0.0035 rad the soft limit let this reach 0.015;
  # now it is 0.042.
  assert data.joint(DECK_ROLL_JOINT_NAME).qpos[0] > 0.02


##
# The deck outline traced from the team's board (assets/board_geometry.json).
##

_BALL_RADIUS = 0.005


def _deck_vertices(model: mujoco.MjModel) -> np.ndarray:
  """The deck's collision hull vertices in the deck body's frame (x = nose)."""
  geom = model.geom(DECK_GEOM_NAME)
  mesh = geom.dataid[0]
  # mesh_graph: vertex count, face count, then each hull vertex's edge address
  # and its index into the mesh's vertices.
  adr = model.mesh_graphadr[mesh]
  count = model.mesh_graph[adr]
  hull = model.mesh_graph[adr + 2 + count : adr + 2 + 2 * count]
  vert = model.mesh_vert[model.mesh_vertadr[mesh] + hull]
  rot = np.zeros(9)
  mujoco.mju_quat2Mat(rot, geom.quat)
  return vert @ rot.reshape(3, 3).T + geom.pos


def _hull_half_width(vert: np.ndarray, x: float) -> float:
  """Largest |y| of the hull's top-view outline on the line at ``x``."""
  outline = vert[ConvexHull(vert[:, :2]).vertices, :2]
  a, b = outline, np.roll(outline, -1, axis=0)
  cross = (a[:, 0] - x) * (b[:, 0] - x) <= 0
  a, b = a[cross], b[cross]
  t = (x - a[:, 0]) / np.where(b[:, 0] == a[:, 0], 1.0, b[:, 0] - a[:, 0])
  return float(np.abs(a[:, 1] + t * (b[:, 1] - a[:, 1])).max())


def _with_ball(spec: mujoco.MjSpec, x: float, y: float, z: float) -> mujoco.MjSpec:
  """Add a free 10 g ball centred at (x, y, z) to the board spec."""
  ball = spec.worldbody.add_body(name="ball", pos=(x, y, z))
  ball.add_freejoint(name="ball_free")
  ball.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=(_BALL_RADIUS, 0, 0), mass=0.01)
  return spec


def _ball_rest_height(
  y: float, params: SkateboardParams | None = None, deck_offset: float = 0.0
) -> float:
  """Drop the ball just above the deck top at x = -0.114 m; its height after 1 s.

  ``deck_offset`` moves the deck geom in z as the ``deck_height`` event does.
  Like mujoco_warp, the CPU model then skips the same-frame shortcuts, which
  would ignore the moved geom_pos.
  """
  p = params or SkateboardParams()
  top = p.deck_top_height + deck_offset
  spec = _with_ball(get_skateboard_spec(p), -0.114, y, top + _BALL_RADIUS + 0.003)
  model, data = _board_on_floor(spec)
  disable_model_sameframe_shortcuts(model)
  model.geom_pos[model.geom(DECK_GEOM_NAME).id, 2] += deck_offset
  _step(model, data, 1.0)
  return float(data.body("ball").xpos[2])


def test_deck_half_width_follows_the_traced_stations() -> None:
  # Deck centre is 292.1 mm from the nose, between the 279.4 mm (156.9) and
  # 304.8 mm (155.7) stations.
  assert deck_half_width_at(0.0) == pytest.approx(0.1563 / 2, abs=0.001)
  for x in (0.2922, -0.2922, 0.4, -0.4):
    assert deck_half_width_at(x) == 0.0
  # 1 inch either side of the 7 and 16 inch stations from the nose: the nose
  # half is the wider one.
  assert 2 * deck_half_width_at(0.114) == pytest.approx(0.1486, abs=0.0015)
  assert 2 * deck_half_width_at(-0.114) == pytest.approx(0.1370, abs=0.0015)


def test_deck_half_width_of_the_box_is_flat() -> None:
  p = SkateboardParams(deck_shape="box")
  for x in (-0.25, 0.0, 0.25):
    assert deck_half_width_at(x, p) == p.deck_width / 2
  assert deck_half_width_at(p.deck_length / 2 + 0.001, p) == 0.0


def test_deck_mesh_matches_the_outline_with_the_nose_forward() -> None:
  model = get_skateboard_spec().compile()
  assert model.geom(DECK_GEOM_NAME).type[0] == mujoco.mjtGeom.mjGEOM_MESH
  vert = _deck_vertices(model)
  # Centred on the deck body, tip to tip, after MuJoCo's recentring.
  np.testing.assert_allclose(vert[:, 0].min(), -0.2921, atol=0.001)
  np.testing.assert_allclose(vert[:, 0].max(), 0.2921, atol=0.001)
  np.testing.assert_allclose(vert[:, 1].min(), -vert[:, 1].max(), atol=0.001)
  for x in (-0.24, -0.18, -0.114, 0.0, 0.114, 0.18, 0.24):
    half = _hull_half_width(vert, x)
    assert half == pytest.approx(deck_half_width_at(x), abs=0.002), x
  # Nose forward: the deck is wider 0.114 m ahead of centre than behind it.
  assert _hull_half_width(vert, 0.114) - _hull_half_width(vert, -0.114) > 0.004


def test_deck_mesh_keeps_the_box_frame(board) -> None:
  # What base_near_deck, reset_tripod_layout and the tools assume: the deck
  # geom's world z is the deck body's, its top face is that plus half the
  # thickness, and the top is at deck_top_height with the board on its wheels.
  model, data = board
  p = SkateboardParams()
  geom = model.geom(DECK_GEOM_NAME).id
  assert model.geom_pos[geom, 2] == pytest.approx(0.0, abs=1e-9)
  assert data.geom_xpos[geom, 2] == pytest.approx(data.body("deck").xpos[2], abs=1e-6)
  vert = _deck_vertices(model)
  np.testing.assert_allclose(vert[:, 2].max(), p.deck_thickness / 2, atol=1e-6)
  np.testing.assert_allclose(vert[:, 2].min(), -p.deck_thickness / 2, atol=1e-6)
  top = data.geom_xpos[geom, 2] + p.deck_thickness / 2
  assert top == pytest.approx(p.deck_top_height, abs=0.003)
  assert data.site("deck_site").xpos[2] == pytest.approx(top, abs=1e-6)
  assert model.body("deck").mass[0] == pytest.approx(0.6 * p.mass)


def test_ball_rests_on_the_deck_inside_the_outline() -> None:
  top = SkateboardParams().deck_top_height
  assert _ball_rest_height(0.060) == pytest.approx(top + _BALL_RADIUS, abs=0.005)


def test_ball_misses_the_deck_past_the_outline() -> None:
  # 0.076 m out at x = -0.114 m is past the traced edge (0.0685 m) but on the
  # old 0.161 m box.
  top = SkateboardParams().deck_top_height
  assert _ball_rest_height(0.076) < top - 0.02
  old_box = SkateboardParams(deck_shape="box", deck_width=0.161)
  assert _ball_rest_height(0.076, old_box) == pytest.approx(
    top + _BALL_RADIUS, abs=0.005
  )


def test_moving_the_deck_geom_moves_the_collision_surface() -> None:
  # The deck_height event adds to the deck geom's z; the ball lands on the
  # moved surface.
  top = SkateboardParams().deck_top_height
  for offset in (-0.018, 0.010):
    rest = _ball_rest_height(0.0, deck_offset=offset)
    assert rest == pytest.approx(top + offset + _BALL_RADIUS, abs=0.005), offset


def test_box_deck_is_the_old_box() -> None:
  p = SkateboardParams(deck_shape="box", deck_width=0.161)
  model = get_skateboard_spec(p).compile()
  geom = model.geom(DECK_GEOM_NAME)
  assert geom.type[0] == mujoco.mjtGeom.mjGEOM_BOX
  np.testing.assert_allclose(geom.size, (0.292, 0.0805, 0.015), atol=1e-9)
  np.testing.assert_allclose(geom.pos, 0.0, atol=1e-12)
  assert model.nmesh == 0


##
# The caster board: four swivel plate casters in place of the trucks.
##

# sha256 of get_skateboard_spec(p).to_xml() for the default and legacy box
# params, computed on the code before the casters were added (MuJoCo 3.10.0),
# with the mesh's content_type dropped: to_xml writes it or not depending on
# what else the process has compiled (an Entity, for one).
_TRUCKS_XML_SHA256 = "0881905b7eadec3a7ea0f8a79b6e7729c1bc66d55367d31eb0b3d4bf6708ec82"
_BOX_XML_SHA256 = "19cd40cc1cfd39105788c9a49be0e3b7f475b3e1feb426d7be76d226bcee53f6"
_CORNERS = ("fl", "fr", "rl", "rr")
_PUSH = 2.0  # N, for 1 s.
_TWIST = 0.4  # N*m about z, for 1 s.


def _settled(
  params: SkateboardParams | None = None,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
  model, data = _board_on_floor(get_skateboard_spec(params))
  _step(model, data, 1.0)
  return model, data


def _push(
  model: mujoco.MjModel,
  data: mujoco.MjData,
  force: tuple[float, float, float],
  torque: tuple[float, float, float] = (0.0, 0.0, 0.0),
  seconds: float = 1.0,
) -> tuple[list[float], float]:
  """Push the deck centre for ``seconds``.

  Returns the board's yaw before and after each step, and how far the rear
  axle's midpoint slid sideways in the board's own frame (summed |speed|).
  """
  deck = model.body("deck").id
  rear = [model.body(f"wheel_{c}").id for c in ("rl", "rr")]
  f, t = np.array(force), np.array(torque)

  def yaw() -> float:
    rot = data.body("board").xmat.reshape(3, 3)
    return float(np.arctan2(rot[1, 0], rot[0, 0]))

  yaws, slip = [yaw()], 0.0
  vel = np.zeros(6)
  for _ in range(round(seconds / model.opt.timestep)):
    data.qfrc_applied[:] = 0.0
    mujoco.mj_applyFT(
      model, data, f, t, data.body("deck").xpos, deck, data.qfrc_applied
    )
    mujoco.mj_step(model, data)
    yaws.append(yaw())
    side = data.body("board").xmat.reshape(3, 3)[:, 1]
    mid = np.zeros(3)
    for body in rear:
      mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body, vel, 0)
      mid += vel[3:] / 2
    slip += abs(float(mid @ side)) * model.opt.timestep
  data.qfrc_applied[:] = 0.0
  return yaws, slip


def _moved_along(
  params: SkateboardParams | None, direction: tuple[float, float]
) -> float:
  model, data = _settled(params)
  unit = np.array(direction) / np.linalg.norm(direction)
  start = data.qpos[:2].copy()
  _push(model, data, (_PUSH * unit[0], _PUSH * unit[1], 0.0))
  return float((data.qpos[:2] - start) @ unit)


def test_default_board_is_unchanged() -> None:
  for params, expected in (
    (SkateboardParams(), _TRUCKS_XML_SHA256),
    (LEGACY_BOX_PARAMS, _BOX_XML_SHA256),
  ):
    xml = get_skateboard_spec(params).to_xml()
    xml = xml.replace(' content_type="model/stl"', "").encode()
    assert hashlib.sha256(xml).hexdigest() == expected


def test_caster_board_keeps_the_task_names() -> None:
  model = get_skateboard_spec(CASTER_PARAMS).compile()
  assert model.joint("board_free").type[0] == mujoco.mjtJoint.mjJNT_FREE
  model.body("board")
  model.body("deck")
  model.joint(DECK_ROLL_JOINT_NAME)
  model.geom(DECK_GEOM_NAME)
  model.site("deck_site")
  for corner in _CORNERS:
    model.body(f"wheel_{corner}")
    model.joint(f"wheel_{corner}_spin")
    model.geom(f"wheel_{corner}_collision")
    model.body(f"caster_{corner}")
    model.joint(f"caster_{corner}_swivel")
  for geom in WHEEL_GEOM_NAMES:
    assert model.geom(geom).size[0] == CASTER_PARAMS.caster_wheel_radius
  names = [model.joint(i).name for i in range(model.njnt)]
  assert not [n for n in names if n.startswith("truck_")]
  assert model.neq == 0


def test_caster_board_entity_compiles_at_the_stated_mass() -> None:
  p = CASTER_PARAMS
  model = Entity(get_skateboard_cfg(p)).compile()
  # Stock board less 0.9 kg of trucks and wheels (assumed), plus four casters.
  assert p.mass == pytest.approx(1.523 - 0.9 + 4 * 0.177)
  assert model.body_subtreemass[1] == pytest.approx(p.mass, rel=1e-6)
  assert p.deck_top_height == pytest.approx(
    p.caster_mount_height + p.real_deck_thickness
  )
  assert p.wheel_radius == p.caster_wheel_radius


def test_caster_plates_fit_side_by_side_under_the_deck() -> None:
  p = CASTER_PARAMS
  across, along = p.caster_plate_size
  # The two plates on either end do not overlap across the centre line.
  assert p.caster_y - across / 2 >= 0.0
  # No plate overhangs the traced deck edge anywhere along its length.
  for x0 in (p.caster_x, -p.caster_x):
    for x in np.linspace(x0 - along / 2, x0 + along / 2, 9):
      assert p.caster_y + across / 2 <= deck_half_width_at(x, p), x


def test_locked_rear_casters_have_no_swivel() -> None:
  p = dataclasses.replace(CASTER_PARAMS, caster_rear_swivel=False)
  model = get_skateboard_spec(p).compile()
  names = [model.joint(i).name for i in range(model.njnt)]
  assert "caster_fl_swivel" in names and "caster_fr_swivel" in names
  assert "caster_rl_swivel" not in names and "caster_rr_swivel" not in names
  model.body("caster_rl")


def test_caster_board_rests_on_its_four_wheels() -> None:
  model, data = _settled(CASTER_PARAMS)
  assert data.site("deck_site").xpos[2] == pytest.approx(0.0755, abs=0.002)
  floor = model.geom("floor").id
  touching = set()
  for contact in data.contact[: data.ncon]:
    pair = {int(contact.geom1), int(contact.geom2)}
    if floor in pair:
      touching |= pair - {floor}
  wheels = {model.geom(name).id for name in WHEEL_GEOM_NAMES}
  assert wheels <= touching
  assert np.abs(data.qvel).max() < 1e-2


def test_caster_board_moves_freely_in_every_direction() -> None:
  for direction in ((1.0, 0.0), (0.0, 1.0), (1.0, 1.0)):
    assert _moved_along(CASTER_PARAMS, direction) > 0.15, direction
  # The trucks board rolls along x but will not slide sideways.
  assert _moved_along(None, (1.0, 0.0)) > 0.15
  assert abs(_moved_along(None, (0.0, 1.0))) < 0.02


def test_casters_turn_to_trail_a_sideways_push() -> None:
  model, data = _settled(CASTER_PARAMS)
  _push(model, data, (0.0, _PUSH, 0.0))
  for corner in _CORNERS:
    angle = data.joint(f"caster_{corner}_swivel").qpos[0]
    angle = (angle + np.pi) % (2 * np.pi) - np.pi
    assert abs(abs(angle) - np.pi / 2) < 0.3, corner


def test_locked_rear_pivots_about_the_rear_axle() -> None:
  # Sideways in the board's frame: once the board has turned, the push rolls it
  # forward along its heading, which moves the rear axle in world y without
  # the rear wheels sliding.
  p = dataclasses.replace(CASTER_PARAMS, caster_rear_swivel=False)
  model, data = _settled(p)
  yaws, slip = _push(model, data, (0.0, _PUSH, 0.0))
  assert slip < 0.03  # Measured 0.002.
  assert abs(np.unwrap(yaws)[-1] - yaws[0]) >= 0.3  # Measured 1.17.


def _yawed(params: SkateboardParams | None) -> float:
  model, data = _settled(params)
  yaws, _ = _push(model, data, (0.0, 0.0, 0.0), torque=(0.0, 0.0, _TWIST))
  return float(np.unwrap(yaws)[-1] - yaws[0])


def test_casters_free_the_board_to_yaw() -> None:
  assert _yawed(CASTER_PARAMS) >= 0.5
  assert abs(_yawed(None)) < 0.05


_TIP_LOAD = 15.0  # N straight down, about half of Pupper's weight.


def _wheel_geoms(model: mujoco.MjModel) -> set[int]:
  """Every wheel's collision geom: four on most layouts, three on one caster."""
  names = [model.geom(i).name for i in range(model.ngeom)]
  return {i for i, n in enumerate(names) if re.fullmatch(r"wheel_.*_collision", n)}


def _wheels_on_floor(model: mujoco.MjModel, data: mujoco.MjData) -> int:
  floor = model.geom("floor").id
  wheels = _wheel_geoms(model)
  touching = set()
  for contact in data.contact[: data.ncon]:
    pair = {int(contact.geom1), int(contact.geom2)}
    if floor in pair:
      touching |= (pair - {floor}) & wheels
  return len(touching)


def _tip(
  params: SkateboardParams | None, y: float, swivel: float | None = None
) -> tuple[int, float]:
  """Load the deck top at (0, ``y``) for 1 s, from rest with the casters set
  to ``swivel``. Returns the wheels on the floor and the deck's world roll."""
  model, data = _board_on_floor(get_skateboard_spec(params))
  if swivel is not None:
    for i in range(model.njnt):
      if model.joint(i).name.endswith("_swivel"):
        data.qpos[model.jnt_qposadr[i]] = swivel
  _step(model, data, 1.0)
  deck = model.body("deck").id
  force, torque = np.array([0.0, 0.0, -_TIP_LOAD]), np.zeros(3)
  for _ in range(round(1.0 / model.opt.timestep)):
    data.qfrc_applied[:] = 0.0
    rot = data.body("deck").xmat.reshape(3, 3)
    point = data.site("deck_site").xpos + rot @ np.array([0.0, y, 0.0])
    mujoco.mj_applyFT(model, data, force, torque, point, deck, data.qfrc_applied)
    mujoco.mj_step(model, data)
  rot = data.body("deck").xmat.reshape(3, 3)
  return _wheels_on_floor(model, data), float(np.arctan2(rot[2, 1], rot[2, 2]))


def test_caster_board_tip_margin() -> None:
  # The swivel axes are 0.050 m apart. A wheel at swivel angle a sits
  # caster_trail * sin(a) towards -y of its axis, so -pi/2 puts the wheels
  # towards the loaded +y side and +pi/2 away from it (0.001 m off centre).
  # The board (13.1 N) tips once the load is past about 1.9 times the loaded
  # wheels' y. Full table in the task 14 report.
  # The collision deck is 0.03 thick, not the real 0.012, so on this bare
  # board its underside sits at 0.0455 m against the real 0.0635 and meets the
  # floor at a smaller roll: a "tip" here comes earlier than on hardware.
  for y, swivel in ((0.02, 0.0), (0.02, -np.pi / 2), (0.06, -np.pi / 2)):
    wheels, roll = _tip(CASTER_PARAMS, y, swivel)
    assert wheels == 4 and abs(roll) < 0.05, (y, swivel)  # Measured <= 0.042.
  for y, swivel in ((0.06, 0.0), (0.02, np.pi / 2)):
    wheels, roll = _tip(CASTER_PARAMS, y, swivel)
    assert wheels < 4 and roll < -0.3, (y, swivel)  # Measured -2.76, -0.57.


##
# Front casters: two swivel casters in front, the stock rear truck kept.
##


def test_front_caster_board_keeps_the_task_names() -> None:
  model = get_skateboard_spec(FRONT_CASTER_PARAMS).compile()
  model.joint("board_free")
  model.joint(DECK_ROLL_JOINT_NAME)
  model.geom(DECK_GEOM_NAME)
  model.site("deck_site")
  for corner in _CORNERS:
    model.body(f"wheel_{corner}")
    model.joint(f"wheel_{corner}_spin")
    model.geom(f"wheel_{corner}_collision")
  for side in ("l", "r"):
    model.body(f"caster_f{side}")
    model.joint(f"caster_f{side}_swivel")
  model.body("truck_r")
  # The rear truck is a fixed axle: its yaw is locked by a 1 mrad limit.
  np.testing.assert_allclose(model.joint("truck_r_yaw").range, (-1e-3, 1e-3))
  names = [model.joint(i).name for i in range(model.njnt)]
  assert "truck_f_yaw" not in names
  assert not [n for n in names if n.startswith("caster_r")]
  assert model.neq == 0
  rear = model.geom("wheel_rl_collision").size[0]
  assert rear == SkateboardParams().wheel_radius
  front = model.geom("wheel_fl_collision").size[0]
  assert front == FRONT_CASTER_PARAMS.caster_wheel_radius


def test_front_caster_board_mass_and_riser() -> None:
  p = FRONT_CASTER_PARAMS
  model = Entity(get_skateboard_cfg(p)).compile()
  # Stock board less one truck and its wheels (0.45 kg, assumed), plus two
  # casters.
  assert p.mass == pytest.approx(1.523 - 0.45 + 2 * 0.177)
  assert model.body_subtreemass[1] == pytest.approx(p.mass, rel=1e-6)
  assert p.caster_riser == pytest.approx(0.103 - 0.0635 - 0.012)
  assert p.deck_top_height == SkateboardParams().deck_top_height


def test_front_caster_board_rests_level_on_four_wheels() -> None:
  model, data = _settled(FRONT_CASTER_PARAMS)
  assert data.site("deck_site").xpos[2] == pytest.approx(0.103, abs=0.002)
  assert _wheels_on_floor(model, data) == 4
  deck = data.body("deck").xmat.reshape(3, 3)
  assert abs(np.arcsin(deck[2, 0])) < 0.01  # Level in pitch.
  assert np.abs(data.qvel).max() < 1e-2


def test_front_caster_board_rolls_and_pivots_about_the_rear_truck() -> None:
  assert _moved_along(FRONT_CASTER_PARAMS, (1.0, 0.0)) > 0.15
  model, data = _settled(FRONT_CASTER_PARAMS)
  yaws, slip = _push(model, data, (0.0, _PUSH, 0.0))
  assert slip < 0.03  # Measured 0.002.
  assert abs(np.unwrap(yaws)[-1] - yaws[0]) >= 0.3  # Measured 1.16.
  # Turns about the rear axle under the yaw torque: 1.48 rad, against 3.49 on
  # four swivel casters and 0.002 on the trucks.
  assert _yawed(FRONT_CASTER_PARAMS) >= 0.5


def test_front_caster_rear_truck_weighs_what_the_stock_one_does() -> None:
  # The kept rear truck's wheels and axle carry the stock board's masses; the
  # rest of the 0.45 kg assumed for a truck and its wheels is in the deck and
  # chassis, as it is on the stock board.
  stock = get_skateboard_spec().compile()
  for p in (FRONT_CASTER_PARAMS, CASTER_FRONT_WIDE_PARAMS):
    model = get_skateboard_spec(p).compile()
    for name in ("wheel_rl", "wheel_rr", "truck_r"):
      assert model.body(name).mass[0] == pytest.approx(stock.body(name).mass[0])
    assert model.body_subtreemass[1] == pytest.approx(1.427, abs=1e-6)


##
# The wide caster boards: the casters on an adapter block, axes 0.12 m apart.
##

_WIDE = (CASTER4_WIDE_PARAMS, CASTER_FRONT_WIDE_PARAMS)
_WIDE_IDS = ("four", "front")


def test_wide_caster_presets() -> None:
  assert CASTER_WIDE_Y == 0.06
  four, front = CASTER4_WIDE_PARAMS, CASTER_FRONT_WIDE_PARAMS
  assert four.running_gear == "casters"
  assert front.running_gear == "front_casters"
  for p in _WIDE:
    assert p.caster_y == CASTER_WIDE_Y
    # The 27.5 mm block: the deck top is the stock board's in every layout.
    assert p.caster_riser == FRONT_CASTER_PARAMS.caster_riser
    assert p.caster_riser == pytest.approx(0.0275)
    assert p.deck_top_height == pytest.approx(0.103)
    model = get_skateboard_spec(p).compile()
    ends = ("f", "r") if p is four else ("f",)
    for end in ends:
      left = model.body(f"caster_{end}l").pos
      right = model.body(f"caster_{end}r").pos
      assert left[1] - right[1] == pytest.approx(0.12)
  # Only the spacing and the block change: masses are the narrow boards'.
  assert four.mass == CASTER_PARAMS.mass
  assert four.wheel_radius == four.caster_wheel_radius
  assert front.mass == FRONT_CASTER_PARAMS.mass
  assert front.wheel_radius == SkateboardParams().wheel_radius


@pytest.mark.parametrize("p", _WIDE, ids=_WIDE_IDS)
def test_wide_caster_pairs_cannot_overlap_at_any_swivel(p) -> None:
  model = get_skateboard_spec(p).compile()
  ends = ("f", "r") if p.running_gear == "casters" else ("f",)
  angles = np.linspace(-np.pi, np.pi, 73)
  for end in ends:
    axes, offsets, radii = [], [], []
    for side in ("l", "r"):
      axes.append(model.body(f"caster_{end}{side}").pos[:2])
      offsets.append(model.body(f"wheel_{end}{side}").pos[:2])
      radii.append(model.geom(f"wheel_{end}{side}_collision").size[0])

    # The wheel's centre at swivel a: its offset turned by a about the axis.
    # The sphere bounds the real wheel (every point of it is within the radius
    # of its centre), so sphere clearance is wheel clearance.
    c, s = np.cos(angles), np.sin(angles)
    centres = [
      axis + np.stack((c * dx - s * dy, s * dx + c * dy), axis=1)
      for axis, (dx, dy) in zip(axes, offsets, strict=True)
    ]
    gap = np.linalg.norm(centres[0][:, None] - centres[1][None], axis=2)
    gap = gap.min() - sum(radii)
    # Worst case from geometry: both wheels turned toward each other, the
    # axes' spacing less two reaches (trail + radius).
    reach = p.caster_trail + p.caster_wheel_radius
    assert gap == pytest.approx(2 * p.caster_y - 2 * reach, abs=1e-6)
    assert gap > 0.02, end  # 0.12 - 2 * 0.0494 = 0.0212.


@pytest.mark.parametrize("p", _WIDE, ids=_WIDE_IDS)
def test_wide_caster_board_rests_level_on_four_wheels(p) -> None:
  model, data = _settled(p)
  assert data.site("deck_site").xpos[2] == pytest.approx(0.103, abs=0.002)
  assert _wheels_on_floor(model, data) == 4
  deck = data.body("deck").xmat.reshape(3, 3)
  assert abs(np.arcsin(deck[2, 0])) < 0.01
  assert np.abs(data.qvel).max() < 1e-2


def test_wide_caster_boards_roll_and_turn() -> None:
  four, front = _WIDE
  for direction in ((1.0, 0.0), (0.0, 1.0), (1.0, 1.0)):
    assert _moved_along(four, direction) > 0.15, direction
  assert _moved_along(front, (1.0, 0.0)) > 0.15
  for p in _WIDE:
    assert _yawed(p) >= 0.5


# Every swivel angle, all casters set alike: 0 trails, +pi/2 puts the wheels
# away from the loaded +y side (toward the centre line on the loaded left
# pair), -pi/2 toward it, pi leads.
_TIP_ANGLES = tuple(np.linspace(-np.pi, np.pi, 8, endpoint=False))


@pytest.mark.parametrize("p", _WIDE, ids=_WIDE_IDS)
def test_wide_caster_board_holds_half_of_pupper_4_cm_off_centre(p) -> None:
  # The loaded wheels sit at least caster_y - caster_trail = 0.036 off the
  # centre line, so the four-swivel board (13.1 N plus 15 N) should tip only
  # past about 1.9 times that, 0.068. Full table in the task 15 report. The
  # thick collision deck reaches lower than the real one (see
  # test_caster_board_tip_margin), so a tip here is early, never late.
  for swivel in _TIP_ANGLES:
    wheels, roll = _tip(p, 0.04, swivel)
    assert wheels == 4 and abs(roll) < 0.05, swivel


##
# The board as built: one swivel caster at the front, the stock rear truck.
##

_SINGLE = CASTER_SINGLE_PARAMS


def test_single_caster_board_names_and_joints() -> None:
  p = _SINGLE
  assert p.running_gear == "front_caster_single"
  model = get_skateboard_spec(p).compile()
  for name in ("board_free", DECK_ROLL_JOINT_NAME, "truck_r_yaw", "caster_f_swivel"):
    model.joint(name)
  model.geom(DECK_GEOM_NAME)
  model.site("deck_site")
  for name in ("caster_f", "wheel_f", "truck_r", "wheel_rl", "wheel_rr"):
    model.body(name)
  # One front wheel, not a faked pair: the layout's own wheel list.
  names = (
    "wheel_f_collision",
    "wheel_rl_collision",
    "wheel_rr_collision",
  )
  assert wheel_geom_names(p) == names
  assert {model.geom(n).id for n in names} == _wheel_geoms(model)
  joints = [model.joint(i).name for i in range(model.njnt)]
  spins = [n for n in joints if re.fullmatch(r"wheel_.*_spin", n)]
  assert spins == ["wheel_f_spin", "wheel_rl_spin", "wheel_rr_spin"]
  assert "truck_f_yaw" not in joints
  assert not [n for n in joints if n.startswith("caster_") and n != "caster_f_swivel"]
  # The other layouts keep the four names.
  for other in (None, FRONT_CASTER_PARAMS, CASTER_FRONT_WIDE_PARAMS, CASTER_PARAMS):
    assert wheel_geom_names(other) == WHEEL_GEOM_NAMES
  # The deck rolls live on the rear truck's bushings: one truck's share of
  # the two-truck stiffness and damping, and the stock limit.
  stock = SkateboardParams()
  roll = model.joint(DECK_ROLL_JOINT_NAME)
  assert roll.stiffness[0] == pytest.approx(0.5 * stock.roll_stiffness)
  assert model.dof_damping[roll.dofadr[0]] == pytest.approx(0.5 * stock.roll_damping)
  np.testing.assert_allclose(roll.range, (-stock.roll_limit, stock.roll_limit))
  # The rear truck steers with the lean, as on the trucks board.
  yaw = stock.steer_gain * stock.roll_limit + 0.05
  np.testing.assert_allclose(model.joint("truck_r_yaw").range, (-yaw, yaw))
  assert model.neq == 1
  eq = model.eq("steer_r")
  assert eq.obj1id[0] == model.joint("truck_r_yaw").id
  assert eq.obj2id[0] == roll.id
  np.testing.assert_allclose(eq.data[:5], (0.0, stock.steer_gain, 0.0, 0.0, 0.0))


def test_single_caster_sits_on_the_front_bolt_pattern() -> None:
  p = _SINGLE
  # The plate is centred on the front truck's bolt pattern, the trace's 0.339
  # m spacing (see SkateboardParams.caster_single_x), not the old axle.
  assert p.caster_single_x == pytest.approx(0.339 / 2)
  assert p.caster_single_y == 0.0
  model, data = _settled(p)
  # It bolts to the deck, so it hangs from the deck body.
  caster = model.body("caster_f")
  assert model.body(caster.parentid[0]).name == "deck"
  board = data.body("board")
  rel = board.xmat.reshape(3, 3).T @ (data.body("caster_f").xpos - board.xpos)
  assert rel[0] == pytest.approx(p.caster_single_x, abs=1e-3)
  assert rel[1] == pytest.approx(0.0, abs=1e-3)
  # The rear truck stays where the stock board has it.
  stock = get_skateboard_spec().compile()
  np.testing.assert_allclose(model.body("truck_r").pos, stock.body("truck_r").pos)
  off = dataclasses.replace(p, caster_single_y=0.01)
  moved = get_skateboard_spec(off).compile()
  assert moved.body("caster_f").pos[1] == pytest.approx(0.01)


def test_single_caster_board_mass_and_riser() -> None:
  p = _SINGLE
  model = Entity(get_skateboard_cfg(p)).compile()
  # Stock board less one truck and its wheels (0.45 kg, assumed), plus one
  # caster and the printed adapter block (0.05 kg, assumed).
  assert p.caster_adapter_mass == 0.05
  assert p.mass == pytest.approx(1.523 - 0.45 + 0.177 + 0.05)
  assert model.body_subtreemass[1] == pytest.approx(p.mass, rel=1e-6)
  assert p.caster_riser == pytest.approx(0.103 - 0.0635 - 0.012)
  assert p.deck_top_height == SkateboardParams().deck_top_height
  assert p.wheel_radius == SkateboardParams().wheel_radius
  stock = get_skateboard_spec().compile()
  for name in ("wheel_rl", "wheel_rr", "truck_r"):
    assert model.body(name).mass[0] == pytest.approx(stock.body(name).mass[0])


def test_single_caster_board_rests_level_on_three_wheels() -> None:
  model, data = _settled(_SINGLE)
  assert data.site("deck_site").xpos[2] == pytest.approx(0.103, abs=0.002)
  assert _wheels_on_floor(model, data) == 3
  deck = data.body("deck").xmat.reshape(3, 3)
  assert abs(np.arcsin(deck[2, 0])) < 0.01  # Level in pitch.
  assert abs(np.arctan2(deck[2, 1], deck[2, 2])) < 0.01  # And in roll.
  assert np.abs(data.qvel).max() < 1e-2


def test_single_caster_board_rolls_and_pivots_about_the_rear_truck() -> None:
  assert _moved_along(_SINGLE, (1.0, 0.0)) > 0.15
  model, data = _settled(_SINGLE)
  yaws, slip = _push(model, data, (0.0, _PUSH, 0.0))
  assert np.isfinite(data.qpos).all()
  assert slip < 0.03
  assert abs(np.unwrap(yaws)[-1] - yaws[0]) >= 0.3


def test_single_caster_board_turns_under_a_yaw_torque() -> None:
  # Recorded in the task 17 report; the front-caster board turns 1.48 rad.
  assert _yawed(_SINGLE) >= 0.5


def test_single_caster_deck_leans_and_the_rear_truck_steers_with_it() -> None:
  p = _SINGLE
  model, data = _settled(p)
  deck = model.body("deck").id
  # Right of centre, over the back left foot's x: inside the support triangle
  # (the front contact to the rear wheels), which is 0.039 m wide there. At the
  # deck centre a 15 N load 2 cm off the line already tips the board over.
  edge = np.array([-0.10, -0.03, 0.0])
  force, torque = np.array([0.0, 0.0, -15.0]), np.zeros(3)
  for _ in range(500):  # 2 s.
    data.qfrc_applied[:] = 0.0
    rot = data.body("deck").xmat.reshape(3, 3)
    point = data.site("deck_site").xpos + rot @ edge
    mujoco.mj_applyFT(model, data, force, torque, point, deck, data.qfrc_applied)
    mujoco.mj_step(model, data)
  assert np.isfinite(data.qpos).all()
  roll = data.joint(DECK_ROLL_JOINT_NAME).qpos[0]
  rear = data.joint("truck_r_yaw").qpos[0]
  # Right side down is +roll, as on the trucks board, and the rear truck yaws
  # with it by steer_gain * roll (test_leaning_right_steers_right).
  assert _wheels_on_floor(model, data) == 3
  assert roll > 0.02  # Measured 0.051.
  assert rear == pytest.approx(p.steer_gain * roll, rel=0.02)


def _steady_load(
  params: SkateboardParams | None, x: float, y: float, swivel: float = 0.0
) -> tuple[int, float]:
  """15 N down on the deck top at (``x``, ``y``), ramped in over 0.5 s and held
  1.5 s, from rest with the casters at ``swivel``. Returns the wheels on the
  floor and the deck's world roll."""
  model, data = _board_on_floor(get_skateboard_spec(params))
  for i in range(model.njnt):
    if model.joint(i).name.endswith("_swivel"):
      data.qpos[model.jnt_qposadr[i]] = swivel
  _step(model, data, 1.0)
  deck = model.body("deck").id
  ramp = round(0.5 / model.opt.timestep)
  torque = np.zeros(3)
  for k in range(round(2.0 / model.opt.timestep)):
    force = np.array([0.0, 0.0, -_TIP_LOAD * min(1.0, (k + 1) / ramp)])
    data.qfrc_applied[:] = 0.0
    rot = data.body("deck").xmat.reshape(3, 3)
    point = data.site("deck_site").xpos + rot @ np.array([x, y, 0.0])
    mujoco.mj_applyFT(model, data, force, torque, point, deck, data.qfrc_applied)
    mujoco.mj_step(model, data)
  rot = data.body("deck").xmat.reshape(3, 3)
  return _wheels_on_floor(model, data), float(np.arctan2(rot[2, 1], rot[2, 2]))


def test_single_caster_board_tips_where_its_support_triangle_is_narrow() -> None:
  # The support is a triangle: the front wheel's contact (trailing 0.024 behind
  # the swivel at 0.1695, so at 0.1455 when it trails) and the rear wheels
  # 0.104 apart. 0.10 ahead of centre it is 0.007 wide either side, at the back
  # left foot's x (-0.10) 0.039. Full table (three boards, three swivel angles,
  # three x, y to 0.04) in the task 17 report; asserted here only where the
  # outcome has margin. The trucks and two-caster boards hold all of it.
  for swivel in (0.0, np.pi / 2, -np.pi / 2):
    wheels, roll = _steady_load(_SINGLE, -0.10, 0.02, swivel)
    assert wheels == 3 and abs(roll) < 0.06, swivel  # Measured <= 0.038.
  # 0.10 ahead and 4 cm left, the wheel trailing: over it goes.
  wheels, roll = _steady_load(_SINGLE, 0.10, 0.04, 0.0)
  assert abs(roll) > 0.5
  for p in (None, CASTER_FRONT_WIDE_PARAMS):
    wheels, roll = _steady_load(p, 0.10, 0.04)
    assert wheels == 4 and abs(roll) < 0.03  # Measured 0.021, 0.012.
