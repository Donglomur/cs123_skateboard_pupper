"""Mini cruiser skateboard (Mammygol 23 inch) as a passive, free-floating entity.

Same structure as the HUSKY skateboard (arXiv 2602.03205): a deck that rolls on
a bushing spring, two trucks that yaw, and joint equalities that turn deck roll
into truck yaw (lean to steer). Nothing is actuated; the bushings are joint
stiffness and damping.

Deck length, deck width, wheel radius, deck height, wheelbase and track are
measured on the team's board. Mass and the truck, bushing and wheel numbers are
still guesses; change them in `SkateboardParams`.

The deck outline is a teammate's trace of a top-down photo of the board
(`assets/board_geometry.json`, and its extrusion `assets/board_deck.stl`).

`CASTER_PARAMS` swaps the trucks for four swivel plate casters bolted under the
deck, so the board turns and slides sideways freely: Everbilt model 4334024EB,
a 2 inch gray TPR (rubber-like) wheel on a swivel plate with a wheel brake.
Its dimensions are the retailer's listing; the trail is estimated.

`CASTER_SINGLE_PARAMS` is the board as built: one such caster at the front on a
printed adapter block bolted through the front truck's holes, and the stock
rear truck. The deck rolls on the rear truck's bushings alone and the lean
steers the rear truck.
"""

import json
from dataclasses import dataclass
from typing import Literal

import mujoco
import numpy as np

from mjlab import MJLAB_SRC_PATH
from mjlab.entity import EntityCfg

_ASSETS = MJLAB_SRC_PATH / "asset_zoo" / "robots" / "mini_cruiser" / "assets"
DECK_MESH_FILE = _ASSETS / "board_deck.stl"
_DECK_MESH_THICKNESS = 0.012
"""The STL's placeholder thickness [m]; scaled to `deck_thickness`."""


def _load_stations() -> tuple[np.ndarray, np.ndarray]:
  """The traced full-width stations as (x, half-width) [m] in the board frame.

  The trace measures x from the nose tip towards the tail; the board frame has
  x forward (towards the nose) from the deck centre.
  """
  with open(_ASSETS / "board_geometry.json") as f:
    geometry = json.load(f)
  length = geometry["length_mm"] / 1000
  stations = geometry["stations_every_inch"]
  x = np.array([length / 2 - s["x_mm"] / 1000 for s in stations])
  half = np.array([s["width_mm"] / 2000 for s in stations])
  order = np.argsort(x)
  return x[order], half[order]


DECK_STATIONS_X, DECK_STATIONS_HALF_WIDTH = _load_stations()

DECK_GEOM_NAME = "deck_collision"
WHEEL_GEOM_NAMES: tuple[str, ...] = (
  "wheel_fl_collision",
  "wheel_fr_collision",
  "wheel_rl_collision",
  "wheel_rr_collision",
)
DECK_ROLL_JOINT_NAME = "deck_roll"
SINGLE_CASTER_WHEEL_GEOM_NAMES: tuple[str, ...] = (
  "wheel_f_collision",
  "wheel_rl_collision",
  "wheel_rr_collision",
)
"""The single-caster board's wheels: its one front wheel and the rear truck's."""


@dataclass(frozen=True)
class SkateboardParams:
  deck_shape: Literal["outline", "box"] = "outline"
  """"outline": the traced deck as a mesh (MuJoCo collides its convex hull, so
  the hand-grab slot is filled in). "box": the old `deck_length` by
  `deck_width` box, kept for A/B checks and as a fallback."""
  deck_length: float = 0.584
  """Measured."""
  deck_width: float = 0.1571
  """The traced maximum width. The caliper read 0.161; the trace is the
  narrower, safer number. Only the box uses it; the outline has its own."""
  wheel_radius: float = 0.029
  """Measured: 58 mm wheels."""
  deck_top_height: float = 0.103
  """Measured. Floor to top of deck with the board resting on its wheels."""
  deck_thickness: float = 0.03
  """Collision box thickness, not the real 12 mm: Pupper's soft foot contacts
  sink about 1 to 3 cm, so the box is thick enough to keep them from tunnelling
  through. The top face stays at `deck_top_height`."""
  wheelbase: float = 0.365
  """Measured, less accurately: front axle to rear axle, longer than the
  caliper reaches. The trace's 0.339 is the truck bolt-pattern spacing, not
  the axles."""
  track: float = 0.104
  """Measured. Left wheel centre to right wheel centre."""
  mass: float = 1.523
  """Measured 2026-11-16 on the stock trucks. Whole board."""
  roll_stiffness: float = 30.0
  """Guess. Bushing spring about the roll axis, N*m/rad."""
  roll_damping: float = 0.5
  roll_limit: float = 0.2
  """Deck roll range, rad (wheel bite on the real board)."""
  steer_gain: float = 0.577
  """Guess. Truck yaw per unit deck roll: tan(30 deg kingpin rake), as in HUSKY."""
  wheel_damping: float = 2e-4
  wheel_frictionloss: float = 2e-3
  """Guess for bearing drag. Fit to a coast-down of the real board."""
  deck_friction: tuple[float, float, float] = (1.0, 0.02, 0.01)
  wheel_friction: tuple[float, float, float] = (0.9, 0.005, 0.0001)

  running_gear: Literal["trucks", "casters", "front_casters", "front_caster_single"] = (
    "trucks"
  )
  """"trucks": the stock board. "casters": four swivel plate casters bolted to
  the deck's underside (`CASTER_PARAMS`). "front_casters": two swivel casters
  in place of the front truck, with the stock rear truck kept as a fixed axle
  (`FRONT_CASTER_PARAMS`). "front_caster_single": one swivel caster in place of
  the front truck and the stock rear truck, steering with the lean
  (`CASTER_SINGLE_PARAMS`). With casters the fields below apply, and
  `wheel_radius`, `deck_top_height` and `mass` must match them."""
  caster_wheel_radius: float = 0.0254
  """Listed by the retailer: 2 inch wheel."""
  caster_wheel_width: float = 0.0218
  """Listed by the retailer: 0.86 inch. Documentation only: the wheel collides
  as a sphere of `caster_wheel_radius`."""
  caster_mount_height: float = 0.0635
  """Listed by the retailer: 2.50 inch product height, floor to the top of the
  plate, which bolts to the underside of the deck."""
  caster_plate_size: tuple[float, float] = (0.0483, 0.0671)
  """Listed by the retailer: about 1.9 by 2.64 inch plate, as (across the
  board, along it). Placement only; the plate has no geom. Turned the other
  way (long side across) it does not fit under the tail."""
  caster_overall_size: tuple[float, float] = (0.0828, 0.0589)
  """Listed by the retailer: 3.26 inch overall length (plate plus trailing
  wheel) by 2.32 inch width. Documentation only."""
  caster_trail: float = 0.024
  """Estimated: the listed overall length 0.0828 less half the plate length
  (0.0335) and the wheel radius (0.0254) gives 0.024, and a photo of the part
  agrees to within about 5 mm; not measured directly. Horizontal distance from
  the swivel axis back to the wheel axle."""
  caster_x: float = 0.17
  """Swivel axes at plus and minus this ahead of the deck centre, near the old
  truck positions. Each axis is taken to be at its plate's centre (assumed)."""
  caster_y: float = 0.025
  """Swivel axes at plus and minus this from the centre line: the widest
  position at which the listed plate fits under the deck near the tail without
  overhang (it reaches the traced edge at 0.0258 and the plates touch at
  0.0242; 0.025 keeps about 0.8 mm from each). For a wider stance, for example
  on an adapter plate, raise it; nothing checks the fit.

  At 0.025 the real wheels of a left and right pair interfere: each reaches
  `caster_trail` + `caster_wheel_radius` = 0.049 from its axis and the axes are
  0.050 apart. They clear each other only near zero swivel. Both turned the
  same way sideways (a sideways push) they overlap about 0.8 mm; turned toward
  each other, about 48 mm. The model excludes wheel-wheel contacts at each
  end, so its free sideways glide relies on wheels passing through each other,
  which the real board cannot do. A real build needs the casters staggered in
  x by more than about 0.05 m, or a wider adapter plate (axes at least 0.099
  apart)."""
  caster_rear_swivel: bool = True
  """False locks the two rear casters straight, like a shopping cart."""
  caster_swivel_damping: float = 0.0005
  """Assumed; a ball-bearing swivel raceway, to be randomised in training.
  N*m*s/rad; stops a wheel in the air from spinning about z. At 0.002 with
  0.005 friction loss the casters stalled about 0.4 rad short of trailing a
  2 N sideways push."""
  caster_swivel_frictionloss: float = 0.0005
  """Assumed; a ball-bearing swivel raceway, to be randomised in training.
  N*m."""
  caster_mass: float = 0.177
  """Reported by the owner (about 0.39 lb). Each caster: plate, fork and
  wheel."""
  caster_riser: float = 0.0
  """Spacer between the caster plate and the deck's underside. The deck top
  sits at `caster_mount_height + caster_riser + real_deck_thickness`."""
  real_deck_thickness: float = 0.012
  """The real deck's thickness, used only to place the caster plates under
  it. The collision deck stays `deck_thickness` thick with its top face at
  `deck_top_height`."""
  caster_wheel_friction: tuple[float, float, float] = (1.0, 0.005, 0.0001)
  """Assumed. Soft rubber on the floor."""
  caster_single_x: float = 0.339 / 2
  """The single caster's swivel axis, this far ahead of the deck centre. Its
  plate is centred on the front truck's four-bolt pattern (owner's photo), so
  the axis is at that pattern's centre: half the traced 0.339 m spacing of the
  two trucks' bolt patterns (`assets/board_geometry.json`, `bolt_holes`). The
  trace's own front pattern centre, measured from its nose tip, is 0.1744 m
  ahead of centre, but the trace is about 5 mm asymmetric (assumed length) and
  the model places both trucks symmetrically, so half the spacing keeps the
  traced axle-to-caster distance from the rear truck (0.352 m)."""
  caster_single_y: float = 0.0
  """The single caster's swivel axis off the centre line (+y left). To be
  measured: the photo shows the plate about centred, possibly 1 cm off."""
  caster_adapter_mass: float = 0.05
  """Assumed, not weighed: the printed block between the single caster's
  plate and the deck."""


# The centred stance and tripod layouts were solved on this box and do not fit
# the traced outline (the tripod's back left foot lands past the tail, and the
# balance stance keeps only 9 to 13 mm to the edge), so the centred tasks use it
# until they are re-solved.
LEGACY_BOX_PARAMS = SkateboardParams(deck_shape="box", deck_width=0.161)

_CASTER_DEFAULTS = SkateboardParams()
CASTER_PARAMS = SkateboardParams(
  running_gear="casters",
  wheel_radius=_CASTER_DEFAULTS.caster_wheel_radius,
  deck_top_height=_CASTER_DEFAULTS.caster_mount_height
  + _CASTER_DEFAULTS.real_deck_thickness,
  # The stock board (1.523 kg, measured) less its trucks and wheels (0.9 kg,
  # assumed: not weighed) plus four 0.177 kg casters: 1.331 kg.
  mass=_CASTER_DEFAULTS.mass - 0.9 + 4 * _CASTER_DEFAULTS.caster_mass,
)
"""The board on four swivel plate casters, deck top at 0.0755 m. At its plate-fit
`caster_y` the real wheels of a pair hit each other once they swivel (see
`caster_y`); the model lets them pass through each other, so the real board
needs casters staggered in x or a wider adapter plate."""

_TRUCK_AND_WHEELS_MASS = 0.45
"""Assumed, not weighed: one truck and its two wheels, half of 0.9 kg."""

FRONT_CASTER_PARAMS = SkateboardParams(
  running_gear="front_casters",
  # The riser that keeps the deck level at the stock truck's 0.103 m: 0.0275.
  caster_riser=_CASTER_DEFAULTS.deck_top_height
  - _CASTER_DEFAULTS.caster_mount_height
  - _CASTER_DEFAULTS.real_deck_thickness,
  # The stock board less one truck and its wheels (0.45 kg, assumed) plus two
  # 0.177 kg casters: 1.427 kg.
  mass=_CASTER_DEFAULTS.mass
  - _TRUCK_AND_WHEELS_MASS
  + 2 * _CASTER_DEFAULTS.caster_mass,
)
"""Two swivel casters at the front on a riser, the stock rear truck locked
straight at the back; deck level at 0.103 m. Without the riser the deck would
pitch nose-down by about 4.5 degrees (0.0275 m over the 0.3525 m from the rear
axle to the front swivel axes); that build is not provided."""

CASTER_WIDE_Y = 0.06
"""Swivel axes this far from the centre line on an adapter block wider than the
deck (0.12 m apart). Each wheel reaches `caster_trail` + `caster_wheel_radius`
= 0.049 from its axis, so the two wheels of a pair clear each other by 0.021 m
at any pair of swivel angles, and the loaded wheels stay at least 0.036 m off
the centre line however the casters point."""

CASTER4_WIDE_PARAMS = SkateboardParams(
  running_gear="casters",
  caster_y=CASTER_WIDE_Y,
  # The front layout's 0.0275 m block under each caster: the deck top is the
  # stock board's 0.103 m.
  caster_riser=FRONT_CASTER_PARAMS.caster_riser,
  wheel_radius=_CASTER_DEFAULTS.caster_wheel_radius,
  deck_top_height=_CASTER_DEFAULTS.caster_mount_height
  + FRONT_CASTER_PARAMS.caster_riser
  + _CASTER_DEFAULTS.real_deck_thickness,
  mass=CASTER_PARAMS.mass,
)
"""Four swivel casters on 27.5 mm adapter blocks, axes `CASTER_WIDE_Y` off the
centre line; deck top at 0.103 m. The blocks' own mass is not added (unknown)."""

CASTER_FRONT_WIDE_PARAMS = SkateboardParams(
  running_gear="front_casters",
  caster_y=CASTER_WIDE_Y,
  caster_riser=FRONT_CASTER_PARAMS.caster_riser,
  mass=FRONT_CASTER_PARAMS.mass,
)
"""`FRONT_CASTER_PARAMS` with the front casters on a block `CASTER_WIDE_Y` off the
centre line, the stock rear truck kept as a fixed axle; deck top at 0.103 m. The
block's own mass is not added (unknown). This is the layout the team built (front
casters on a block, near where the truck's wheels were); its spacing and block
thickness are not measured yet: set `caster_y` here once it is (the stock track
puts the wheels 0.052 m off the centre line). A block that leaves the deck pitched
is not modelled: `caster_riser` must keep `deck_top_height` level."""

_STOCK_WHEEL_MASS = 0.3 * _CASTER_DEFAULTS.mass / 4
"""Each wheel's mass on the stock trucks board (0.114 kg), kept on the front-caster
board's rear truck so the wheels spin as they do on the stock board."""
_KEPT_TRUCK_MODEL_MASS = 0.01 + 2 * _STOCK_WHEEL_MASS
"""The kept rear truck's geom and wheels (0.238 kg). As on the stock board, the
rest of the truck's assumed mass is carried by the deck and chassis, so the
board still totals `mass` (1.427 kg for `FRONT_CASTER_PARAMS`)."""

CASTER_SINGLE_PARAMS = SkateboardParams(
  running_gear="front_caster_single",
  # The adapter block that keeps the deck level at the stock truck's 0.103 m:
  # 0.0275 m.
  caster_riser=_CASTER_DEFAULTS.deck_top_height
  - _CASTER_DEFAULTS.caster_mount_height
  - _CASTER_DEFAULTS.real_deck_thickness,
  # The stock board less one truck and its wheels (0.45 kg, assumed) plus one
  # 0.177 kg caster and the adapter block (0.05 kg, assumed): 1.300 kg.
  mass=_CASTER_DEFAULTS.mass
  - _TRUCK_AND_WHEELS_MASS
  + _CASTER_DEFAULTS.caster_mass
  + _CASTER_DEFAULTS.caster_adapter_mass,
)
"""The board as built: one swivel caster on the front truck's bolt pattern
(`caster_single_x`), on a printed adapter block that keeps the deck level at
0.103 m, and the stock rear truck with its steer coupling. Three wheels. The
deck rolls on the rear truck's bushings alone: half the two-truck roll
stiffness and damping, the stock roll limit."""

_CASTER_WHEEL_MASS_FRACTION = 1 / 3
"""Assumed. Share of `caster_mass` in the wheel; the rest is plate and fork."""
_CASTER_CHASSIS_SHARE = 0.1
"""Share of the board less its running gear in the chassis, as on the trucks."""
_CASTER_ROLL_LIMIT = 1e-3
"""Deck roll range on the caster boards, rad: the roll is locked by this limit
alone (and so is the kept rear truck's yaw on the front-caster board). MuJoCo
refuses a zero range, and a high stiffness would be rescaled by the tasks'
bushing stiffness randomisation. The bushing stiffness and damping
are zeroed there (a scale keeps them zero): under Pupper's explicit Euler the
0.5 roll damping blew up whenever two wheels left the floor."""


def deck_half_width_at(x: float, params: SkateboardParams | None = None) -> float:
  """Half-width of the deck [m] at ``x`` m ahead of the deck centre.

  Board frame, +x forward (the nose). The outline interpolates the traced
  stations linearly and is 0 beyond the tips; the box is `deck_width / 2`
  inside `deck_length` and 0 outside.
  """
  p = params or SkateboardParams()
  if p.deck_shape == "box":
    return p.deck_width / 2 if abs(x) <= p.deck_length / 2 else 0.0
  return float(
    np.interp(x, DECK_STATIONS_X, DECK_STATIONS_HALF_WIDTH, left=0.0, right=0.0)
  )


def get_skateboard_spec(
  params: SkateboardParams | None = None,
) -> mujoco.MjSpec:
  p = params or SkateboardParams()
  casters = p.running_gear != "trucks"
  single = p.running_gear == "front_caster_single"
  # The mass left for the chassis and deck once the running gear is taken out.
  body_mass = p.mass
  if casters:
    _check_caster_params(p)
    body_mass = _caster_board_body_mass(p)
  hinge = mujoco.mjtJoint.mjJNT_HINGE
  box = mujoco.mjtGeom.mjGEOM_BOX
  spec = mujoco.MjSpec()
  # Every angle here is in radians. MjSpec defaults to degrees, which shrank the
  # deck roll and truck yaw limits about 57 times so the deck could not lean.
  spec.compiler.degree = False

  # Root frame sits at axle height, midway between the trucks.
  board = spec.worldbody.add_body(name="board", pos=(0, 0, p.wheel_radius))
  board.add_freejoint(name="board_free")
  board.add_geom(
    name="chassis",
    type=box,
    size=(p.wheelbase / 2, 0.01, 0.005),
    mass=_CASTER_CHASSIS_SHARE * body_mass if casters else 0.1 * p.mass,
    contype=0,
    conaffinity=0,
  )

  # Deck: rolls about the axle line, held level by the bushing spring. Casters
  # bolt straight to the deck, so there the roll is locked by a tiny range.
  # They hang from the board body, though, as the trucks do: with the deck
  # carrying them, the board body floats on the roll joint with almost no
  # inertia and the roll damping blew up under explicit Euler in 3 steps. The
  # single caster is the exception: the board body keeps the rear truck and
  # its wheels, and the caster rides on the deck without trouble.
  deck_z = p.deck_top_height - p.deck_thickness / 2 - p.wheel_radius
  deck = board.add_body(name="deck", pos=(0, 0, deck_z))
  # The single caster leaves the deck free to roll on the rear truck alone:
  # that truck's share (half) of the two-truck bushing.
  locked = casters and not single
  share = 0.5 if single else 1.0
  roll_limit = _CASTER_ROLL_LIMIT if locked else p.roll_limit
  deck.add_joint(
    name=DECK_ROLL_JOINT_NAME,
    type=hinge,
    axis=(1, 0, 0),
    pos=(0, 0, -deck_z),
    stiffness=0.0 if locked else share * p.roll_stiffness,
    damping=0.0 if locked else share * p.roll_damping,
    range=(-roll_limit, roll_limit),
    limited=True,
  )
  deck_mass = 0.6 * p.mass
  if casters:
    deck_mass = (1 - _CASTER_CHASSIS_SHARE) * body_mass
  deck_geom = deck.add_geom(
    name=DECK_GEOM_NAME,
    mass=deck_mass,
    friction=p.deck_friction,
    rgba=(0.95, 0.45, 0.65, 1.0),
  )
  if p.deck_shape == "box":
    deck_geom.type = box
    deck_geom.size = np.array(
      (p.deck_length / 2, p.deck_width / 2, p.deck_thickness / 2)
    )
  else:
    # The STL is centred on the deck at mid-thickness with its nose at -x:
    # turn it half a turn about z so the nose points forward. MuJoCo moves the
    # geom frame to the mesh's centre of mass (a few mm off the deck centre in
    # x and y, none in z) and principal axes, but the mesh stays where it is put
    # here: centred on the deck body, with the geom's world z at the body's.
    # The full hull keeps 5596 of the STL's 7256 vertices and made the split
    # ride env step at 0.66x the box; 64 stays within 2 mm of the trace.
    spec.assets = {DECK_MESH_FILE.name: DECK_MESH_FILE.read_bytes()}
    spec.add_mesh(
      name="deck_mesh",
      file=DECK_MESH_FILE.name,
      scale=(1.0, 1.0, p.deck_thickness / _DECK_MESH_THICKNESS),
      maxhullvert=64,
    )
    deck_geom.type = mujoco.mjtGeom.mjGEOM_MESH
    deck_geom.meshname = "deck_mesh"
    deck_geom.quat = np.array((0.0, 0.0, 0.0, 1.0))
  deck.add_site(name="deck_site", pos=(0, 0, p.deck_thickness / 2))

  if p.running_gear == "casters":
    _add_casters(spec, board, p, ("f", "r"))
    return spec
  if single:
    # Bolted to the deck, it hangs from the deck body (deck_z below the board
    # frame), so it rolls with the deck.
    plate_z = p.caster_mount_height - p.wheel_radius - deck_z
    pos = (p.caster_single_x, p.caster_single_y, plate_z)
    _add_caster(spec, deck, p, "f", pos)
    # The printed block between plate and deck: no contacts, the plate's
    # footprint (the block's own size is not measured).
    across, along = p.caster_plate_size
    deck.add_geom(
      name="caster_f_adapter",
      type=box,
      size=(along / 2, across / 2, max(p.caster_riser, 1e-3) / 2),
      pos=(pos[0], pos[1], plate_z + p.caster_riser / 2),
      mass=p.caster_adapter_mass,
      contype=0,
      conaffinity=0,
      rgba=(0.95, 0.95, 0.95, 1.0),
    )
    # The stock rear truck, steering with the lean as on the trucks board.
    yaw_limit = p.steer_gain * p.roll_limit + 0.05
    _add_truck(spec, board, p, "r", yaw_limit, _STOCK_WHEEL_MASS)
    steer = spec.add_equality(
      name="steer_r",
      type=mujoco.mjtEq.mjEQ_JOINT,
      name1="truck_r_yaw",
      name2=DECK_ROLL_JOINT_NAME,
      objtype=mujoco.mjtObj.mjOBJ_JOINT,
    )
    steer.data[:5] = [0.0, p.steer_gain, 0.0, 0.0, 0.0]
    return spec
  if p.running_gear == "front_casters":
    _add_casters(spec, board, p, ("f",))
    # The kept rear truck: no steer equality, yaw locked like the deck roll.
    # A fixed axle, with the stock board's wheel and truck-geom masses.
    _add_truck(spec, board, p, "r", _CASTER_ROLL_LIMIT, _STOCK_WHEEL_MASS)
    return spec

  # Trucks: front yaws against the lean and rear with it, so the board carves
  # towards the low side.
  yaw_limit = p.steer_gain * p.roll_limit + 0.05
  for end, sign in (("f", -1.0), ("r", 1.0)):
    _add_truck(spec, board, p, end, yaw_limit, 0.3 * p.mass / 4)
    steer = spec.add_equality(
      name=f"steer_{end}",
      type=mujoco.mjtEq.mjEQ_JOINT,
      name1=f"truck_{end}_yaw",
      name2=DECK_ROLL_JOINT_NAME,
      objtype=mujoco.mjtObj.mjOBJ_JOINT,
    )
    steer.data[:5] = [0.0, sign * p.steer_gain, 0.0, 0.0, 0.0]

  return spec


def _add_truck(
  spec: mujoco.MjSpec,
  board: mujoco.MjsBody,
  p: SkateboardParams,
  end: str,
  yaw_limit: float,
  wheel_mass: float,
) -> None:
  """A truck (front "f" or rear "r") that yaws within ``yaw_limit``, with its
  two wheels."""
  x = p.wheelbase / 2 if end == "f" else -p.wheelbase / 2
  truck = board.add_body(name=f"truck_{end}", pos=(x, 0, 0))
  truck.add_joint(
    name=f"truck_{end}_yaw",
    type=mujoco.mjtJoint.mjJNT_HINGE,
    axis=(0, 0, 1),
    range=(-yaw_limit, yaw_limit),
    limited=True,
    armature=1e-4,
    damping=0.01,
  )
  truck.add_geom(
    name=f"truck_{end}_geom",
    type=mujoco.mjtGeom.mjGEOM_BOX,
    size=(0.005, p.track / 2, 0.005),
    mass=0.01,
    contype=0,
    conaffinity=0,
  )
  for side, y in (("l", p.track / 2), ("r", -p.track / 2)):
    wheel = truck.add_body(name=f"wheel_{end}{side}", pos=(0, y, 0))
    wheel.add_joint(
      name=f"wheel_{end}{side}_spin",
      type=mujoco.mjtJoint.mjJNT_HINGE,
      axis=(0, 1, 0),
      damping=p.wheel_damping,
      frictionloss=p.wheel_frictionloss,
    )
    # Spheres, not cylinders: one contact per wheel and no edge catching.
    wheel.add_geom(
      name=f"wheel_{end}{side}_collision",
      type=mujoco.mjtGeom.mjGEOM_SPHERE,
      size=(p.wheel_radius, 0, 0),
      mass=wheel_mass,
      friction=p.wheel_friction,
      rgba=(0.9, 0.9, 0.95, 1.0),
    )
    # The thickened deck box overlaps the wheels at full lean.
    spec.add_exclude(bodyname1="deck", bodyname2=f"wheel_{end}{side}")


def _caster_board_body_mass(p: SkateboardParams) -> float:
  """The chassis and deck mass: the board's less its casters and kept truck."""
  if p.running_gear == "casters":
    return p.mass - 4 * p.caster_mass
  if p.running_gear == "front_caster_single":
    return p.mass - p.caster_mass - p.caster_adapter_mass - _KEPT_TRUCK_MODEL_MASS
  return p.mass - 2 * p.caster_mass - _KEPT_TRUCK_MODEL_MASS


def _check_caster_params(p: SkateboardParams) -> None:
  """The board-wide fields the tasks read must agree with the casters.

  On the all-caster board `wheel_radius` (the board frame's height) is the
  caster wheel's; on the front-caster board it is the kept rear truck's.
  """
  if p.running_gear == "casters":
    if abs(p.wheel_radius - p.caster_wheel_radius) > 1e-9:
      raise ValueError("casters: wheel_radius must equal caster_wheel_radius")
  top = p.caster_mount_height + p.caster_riser + p.real_deck_thickness
  if abs(p.deck_top_height - top) > 1e-9:
    raise ValueError(
      "casters: deck_top_height must be caster_mount_height + caster_riser"
      " + real_deck_thickness"
    )
  if _caster_board_body_mass(p) <= 0:
    raise ValueError("casters: mass must exceed the running gear's mass")


def _add_casters(
  spec: mujoco.MjSpec,
  board: mujoco.MjsBody,
  p: SkateboardParams,
  ends: tuple[str, ...],
) -> None:
  """Swivel plate casters under the deck at the front ("f") and or rear ("r")
  ``ends``, named as the trucks' wheels are.

  Each caster body sits on its swivel axis at the plate's top face, with the
  swivel hinge about z (none for a locked rear caster). Its wheel trails
  `caster_trail` behind the axis at zero swivel and spins about the caster's
  y. The wheel is a sphere, as on the trucks: what makes a caster follow the
  direction of travel is that it rolls freely about its axle but must slide
  sideways, and the sliding friction at the trailing contact turns it.
  """
  # The board frame is at axle height (wheel_radius) above the floor. A riser
  # sits between the plate and the deck; it is not modelled as a part.
  plate_z = p.caster_mount_height - p.wheel_radius
  for end in ends:
    x = p.caster_x if end == "f" else -p.caster_x
    for side, y in (("l", p.caster_y), ("r", -p.caster_y)):
      _add_caster(spec, board, p, f"{end}{side}", (x, y, plate_z))
    # The spheres (0.0508 across) overlap at 2 * caster_y = 0.050; without this
    # the left and right wheels jammed together and the board barely slid
    # sideways. The real wheels (0.0218 wide) clear each other there only near
    # zero swivel: turned sideways they overlap about 0.8 mm, turned toward each
    # other about 48 mm (see caster_y). With the exclusion they pass through.
    spec.add_exclude(bodyname1=f"wheel_{end}l", bodyname2=f"wheel_{end}r")


def _add_caster(
  spec: mujoco.MjSpec,
  parent: mujoco.MjsBody,
  p: SkateboardParams,
  corner: str,
  pos: tuple[float, float, float],
) -> mujoco.MjsBody:
  """One caster, `caster_{corner}` at ``pos`` in ``parent``'s frame (the plate's
  top face on the swivel axis), with its wheel `wheel_{corner}`."""
  drop = p.caster_mount_height - p.caster_wheel_radius
  wheel_mass = _CASTER_WHEEL_MASS_FRACTION * p.caster_mass
  caster = parent.add_body(name=f"caster_{corner}", pos=pos)
  if corner[0] == "f" or p.caster_rear_swivel:
    caster.add_joint(
      name=f"caster_{corner}_swivel",
      type=mujoco.mjtJoint.mjJNT_HINGE,
      axis=(0, 0, 1),
      damping=p.caster_swivel_damping,
      frictionloss=p.caster_swivel_frictionloss,
    )
  # Plate and fork, visual only: from the plate down to the axle.
  caster.add_geom(
    name=f"caster_{corner}_fork",
    type=mujoco.mjtGeom.mjGEOM_BOX,
    size=(p.caster_trail / 2 + 0.005, 0.012, drop / 2),
    pos=(-p.caster_trail / 2, 0, -drop / 2),
    mass=p.caster_mass - wheel_mass,
    contype=0,
    conaffinity=0,
    rgba=(0.6, 0.6, 0.65, 1.0),
  )
  wheel = caster.add_body(name=f"wheel_{corner}", pos=(-p.caster_trail, 0, -drop))
  wheel.add_joint(
    name=f"wheel_{corner}_spin",
    type=mujoco.mjtJoint.mjJNT_HINGE,
    axis=(0, 1, 0),
    damping=p.wheel_damping,
    frictionloss=p.wheel_frictionloss,
  )
  wheel.add_geom(
    name=f"wheel_{corner}_collision",
    type=mujoco.mjtGeom.mjGEOM_SPHERE,
    size=(p.caster_wheel_radius, 0, 0),
    mass=wheel_mass,
    friction=p.caster_wheel_friction,
    rgba=(0.2, 0.2, 0.25, 1.0),
  )
  # The thickened deck box reaches down past the wheel tops.
  spec.add_exclude(bodyname1="deck", bodyname2=f"wheel_{corner}")
  return caster


def wheel_geom_names(params: SkateboardParams | None = None) -> tuple[str, ...]:
  """The board's wheel collision geoms: `WHEEL_GEOM_NAMES` on every layout
  but the single caster's, which has one front wheel
  (`SINGLE_CASTER_WHEEL_GEOM_NAMES`)."""
  p = params or SkateboardParams()
  if p.running_gear == "front_caster_single":
    return SINGLE_CASTER_WHEEL_GEOM_NAMES
  return WHEEL_GEOM_NAMES


def get_skateboard_cfg(params: SkateboardParams | None = None) -> EntityCfg:
  p = params or SkateboardParams()
  return EntityCfg(
    init_state=EntityCfg.InitialStateCfg(
      pos=(0.0, 0.0, p.wheel_radius),
      joint_pos={".*": 0.0},
      joint_vel={".*": 0.0},
    ),
    spec_fn=lambda: get_skateboard_spec(p),
  )


if __name__ == "__main__":
  import mujoco.viewer as viewer

  from mjlab.entity.entity import Entity

  viewer.launch(Entity(get_skateboard_cfg()).spec.compile())
