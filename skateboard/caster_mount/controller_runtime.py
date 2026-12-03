"""Ordinary Pupper controller semantics, independent of the physics backend.

This is a Python transcription of neural_controller.cpp, trick_motion.hpp and
command_filter.hpp, not execution of the ROS controller binary. It deliberately
does not use the older PR's custom mount/handoff ABI. Policies and motion data
come from the exact deploy JSONs. Physical qualification is a separate layer.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

V19_SHA256 = "d8e0d211a744dd1381434c07b41655f0a4525e6dfac7e3065a0da3b7e1d73f85"
WALK_SHA256 = "ecf3a4ab8ea392dccda64977faa29d813dadc0d6099ae3abff5f84cc57156712"


def sha256(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def rotation(q: np.ndarray) -> np.ndarray:
  q = np.asarray(q, dtype=float)
  if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-8:
    raise ValueError("Invalid measured wxyz quaternion")
  w, x, y, z = q / np.linalg.norm(q)
  return np.array(
    [
      [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]
  )


def yaw(q: np.ndarray) -> float:
  r = rotation(q)
  return math.atan2(r[1, 0], r[0, 0])


def relative_orientation(robot: np.ndarray, reference: np.ndarray, yaw_offset: float):
  c, s = math.cos(yaw_offset), math.sin(yaw_offset)
  rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
  return (rotation(robot).T @ rz @ rotation(reference))[:, :2].reshape(6)


@dataclass(frozen=True)
class Sensors:
  """Robot-facing measurements; q includes the modeled encoder bias."""

  q: np.ndarray
  qd: np.ndarray
  quat_wxyz: np.ndarray
  ang_vel_b: np.ndarray


@dataclass(frozen=True)
class Output:
  target: np.ndarray
  kp: float
  kd: float
  stage: str
  raw_action: np.ndarray
  applied_action: np.ndarray
  command: np.ndarray
  fade: float
  motion_frame: int
  inference: bool


class ExportedPolicy:
  """Preloaded RTNeural dense JSON. Normalization is folded by its exporter."""

  def __init__(self, path: Path, expected_sha: str | None = None):
    self.path = Path(path)
    self.sha256 = sha256(self.path)
    if expected_sha is not None and self.sha256 != expected_sha:
      raise ValueError(f"Unexpected policy bytes: {self.path}")
    self.data = json.loads(self.path.read_text())
    self.default = np.asarray(self.data["default_joint_pos"], dtype=np.float32)
    self.lower = np.asarray(self.data["joint_lower_limits"], dtype=np.float32)
    self.upper = np.asarray(self.data["joint_upper_limits"], dtype=np.float32)
    self.scale = float(self.data["action_scale"])
    self.kp, self.kd = float(self.data["kp"]), float(self.data["kd"])
    spec = self.data["obs_spec"]
    if spec["frame_order"] != "newest_first":
      raise ValueError("Controller requires newest-first exported observations")
    self.components = [(c["name"], int(c["size"])) for c in spec["components"]]
    self.width = sum(n for _, n in self.components)
    self.history = int(spec["history"])
    self.layers = []
    width = self.width * self.history
    for layer in self.data["layers"]:
      if layer["type"] != "dense" or layer["activation"] not in ("elu", ""):
        raise ValueError("Only exported ELU dense policies are supported")
      w, b = [np.asarray(a, dtype=np.float32) for a in layer["weights"]]
      if w.ndim != 2 or w.shape[0] != width or b.shape != (w.shape[1],):
        raise ValueError("Malformed network dimensions")
      self.layers.append((w, b, layer["activation"]))
      width = len(b)
    if width != 12 or self.default.shape != (12,):
      raise ValueError("Pupper requires twelve joint outputs")
    if self.data.get("trick", {}).get("clips"):
      raise ValueError("This mount harness requires a single non-looping motion")
    self.motion = {
      k: np.asarray(v, dtype=np.float32) for k, v in self.data.get("motion", {}).items()
    }
    self.gait = self.data.get("gait_reference")
    if self.gait:
      self.gait = dict(self.gait)
      for k in ("trot_table", "gallop_table", "lift_table", "gallop_back_table"):
        if k in self.gait:
          self.gait[k] = np.asarray(self.gait[k], dtype=np.float64)

  def __call__(self, x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.shape != (self.width * self.history,) or not np.isfinite(x).all():
      raise ValueError("Nonfinite or incorrectly shaped policy input")
    for w, b, activation in self.layers:
      x = x @ w + b
      if activation == "elu":
        # Avoid overflow in the unused positive branch of np.where(exp(x),...).
        x = np.maximum(x, 0) + np.expm1(np.minimum(x, 0))
    if not np.isfinite(x).all():
      raise ValueError("Nonfinite policy action")
    return x


class ScriptedReferenceMount:
  """Diagnostic teacher, never a learned network or deployable policy export.

  It consumes the same reference observation the tracker receives and directly
  commands its gravity-compensated joint target. No JSON weights are created.
  """

  is_scripted_reference = True

  def __init__(self, path: Path, home_policy: ExportedPolicy):
    self.path = Path(path)
    self.sha256 = sha256(self.path)
    self.default = home_policy.default.copy()
    self.lower, self.upper = home_policy.lower.copy(), home_policy.upper.copy()
    self.kp, self.kd, self.scale = 5.5, 0.25, 0.75
    self.width, self.history = 69, 1
    self.components = [
      ("motion_command", 24),
      ("motion_anchor_ori_b", 6),
      ("base_ang_vel", 3),
      ("joint_pos_rel", 12),
      ("joint_vel_rel", 12),
      ("last_action", 12),
    ]
    self.gait = None
    with np.load(self.path, allow_pickle=False) as source:
      names = list(source["body_names"])
      anchor = names.index("base_link")
      self.motion = {
        "joint_pos": source["joint_pos"].copy(),
        "joint_vel": source["joint_vel"].copy(),
        "anchor_quat_wxyz": source["body_quat_w"][:, anchor].copy(),
      }
      fps = float(source["fps"].reshape(-1)[0])
    self.data = {
      "kind": "scripted_reference_not_learned",
      "trick": {"name": "skate_mount_reference", "fps": fps},
    }
    if self.motion["joint_pos"].shape[1:] != (12,) or fps != 50:
      raise ValueError("Expected the corrected 50Hz twelve-joint mount reference")

  def __call__(self, observation):
    observation = np.asarray(observation, dtype=np.float32)
    if observation.shape != (69,) or not np.isfinite(observation).all():
      raise ValueError("Invalid scripted-reference observation")
    return (observation[:12] - self.default) / self.scale


def gait_reference(gait: dict, default: np.ndarray, t: float, cmd: np.ndarray):
  vx, vy, wz = map(float, cmd)
  fast = abs(vx) >= gait["gallop_speed"]
  frequency = gait["frequency"] * (gait["gallop_freq_mult"] if fast else 1.0)
  phase = t * frequency - math.trunc(t * frequency)
  translating = abs(vx) >= gait["dir_threshold"]
  direction = vx if translating else wz
  pos = (phase if direction >= 0 else -phase) * gait["n_samples"]
  lo = math.floor(pos) % gait["n_samples"]
  hi = (lo + 1) % gait["n_samples"]
  a = pos - math.floor(pos)
  slow = (
    gait["trot_table"] if translating else gait.get("lift_table", gait["trot_table"])
  )
  quick = (
    gait["gallop_table"]
    if direction >= 0
    else gait.get("gallop_back_table", gait["gallop_table"])
  )
  table = quick if fast else slow
  blend = min(float(np.linalg.norm(cmd)) / gait["blend_speed"], 1.0)
  return blend * ((1 - a) * table[lo] + a * table[hi] - default)


class Controller:
  """One configured neural_controller instance, with its own history/clock."""

  def __init__(
    self,
    policy: ExportedPolicy,
    *,
    init_s=2.0,
    fade_s=2.0,
    init_kp=7.5,
    max_tilt=1.5,
    walking=False,
  ):
    self.policy = policy
    self.init_s, self.fade_s = float(init_s), float(fade_s)
    self.init_kp, self.max_tilt = float(init_kp), float(max_tilt)
    self.walking = walking
    self.history = np.zeros((policy.history, policy.width), dtype=np.float32)
    offset = 0
    for name, width in policy.components:
      if name == "projected_gravity":
        self.history[:, offset + 2] = -1
      offset += width
    self.previous = np.zeros(12, dtype=np.float32)
    self.activated = False
    self.estop = False
    self.heading_active = False
    self.heading_target = 0.0
    self.yaw_offset = None

  def activate(self, t: float, measured: Sensors):
    # New controller object for each activation guarantees buffers reset.
    if self.activated:
      raise RuntimeError("Reactivation requires a fresh controller instance")
    self.started = float(t)
    self.initial_q = np.asarray(measured.q, dtype=np.float32).copy()
    self.activated = True

  def initialization_output(self, t: float) -> Output | None:
    """Stock's pre-decimation ramp; evaluating it never advances actor state.

    neural_controller.cpp updates this command at every manager tick, then
    returns before its repeat_action counter, observations and inference.
    """
    if not self.activated:
      raise RuntimeError("Controller not activated")
    elapsed = float(t) - self.started
    if elapsed >= self.init_s - 1e-9:
      return None
    a = max(0.0, elapsed / self.init_s)
    target = self.initial_q * (1 - a) + self.policy.default * a
    zero = np.zeros(12, dtype=np.float32)
    return Output(
      target, self.init_kp, 0.25, "init", zero, zero, np.zeros(3), 0, -1, False
    )

  def step(self, t: float, sensors: Sensors, raw_command: np.ndarray) -> Output:
    if not self.activated:
      raise RuntimeError("Controller not activated")
    p = self.policy
    elapsed = float(t) - self.started
    zero = np.zeros(12, dtype=np.float32)
    cmd = np.asarray(raw_command, dtype=np.float32).copy()
    if not np.isfinite(cmd).all() or cmd.shape != (3,):
      self.estop = True
    if self.estop:
      return Output(
        np.zeros(12), 0.0, 0.1, "stop", zero, zero, np.zeros(3), 0, -1, False
      )
    initialization = self.initialization_output(t)
    if initialization is not None:
      return initialization
    gravity = rotation(sensors.quat_wxyz).T @ np.array([0.0, 0.0, -1.0])
    if -gravity[2] < math.cos(self.max_tilt):
      self.estop = True
      return self.step(t, sensors, cmd)
    fade_time = max(0.0, elapsed - self.init_s)
    fade = min(fade_time / self.fade_s, 1.0)
    for i, axis in enumerate(("vx", "vy", "wz")):
      if axis in p.data.get("command_clip", {}):
        cmd[i] = np.clip(cmd[i], *p.data["command_clip"][axis])
    if self.walking:
      cmd[0] = np.clip(cmd[0], -0.3, 0.49)
    heading = p.data.get("heading_hold")
    if heading and heading.get("kp", 0) > 0:
      active = (
        abs(cmd[2]) < heading["yaw_threshold"]
        and np.linalg.norm(cmd[:2]) > heading["walk_threshold"]
      )
      current = yaw(sensors.quat_wxyz)
      if active and not self.heading_active:
        self.heading_target = current
      self.heading_active = active
      if active:
        # C++ wrap_to_pi preserves +pi (a modulo-to-half-open interval does not).
        error = self.heading_target - current
        if error > math.pi:
          error -= 2 * math.pi
        elif error < -math.pi:
          error += 2 * math.pi
        cmd[2] = np.clip(heading["kp"] * error, -heading["clip"], heading["clip"])
    frame = -1
    values = {
      "base_ang_vel": sensors.ang_vel_b,
      "projected_gravity": gravity,
      "command": cmd,
      "desired_world_z": np.array([0.0, 0.0, 1.0]),
      "joint_pos_rel": sensors.q - p.default,
      "joint_vel_rel": sensors.qd,
      "last_action": self.previous,
    }
    if p.gait:
      values["gait_reference"] = gait_reference(p.gait, p.default, fade_time, cmd)
    if p.motion:
      frames = len(p.motion["joint_pos"])
      motion_time = max(0.0, fade_time - self.fade_s)
      frame = min(int(motion_time * float(p.data["trick"]["fps"]) + 1e-6), frames - 1)
      if self.yaw_offset is None:
        self.yaw_offset = yaw(sensors.quat_wxyz) - yaw(p.motion["anchor_quat_wxyz"][0])
      values["motion_command"] = np.concatenate(
        (p.motion["joint_pos"][frame], p.motion["joint_vel"][frame])
      )
      values["motion_anchor_ori_b"] = relative_orientation(
        sensors.quat_wxyz, p.motion["anchor_quat_wxyz"][frame], self.yaw_offset
      )
    newest = []
    for name, size in p.components:
      value = np.asarray(values[name], dtype=np.float32)
      if value.shape != (size,):
        raise ValueError(f"Wrong {name} width: {value.shape}")
      newest.append(value)
    self.history[0] = np.clip(np.concatenate(newest), -100, 100)
    action = p(self.history.reshape(-1))
    self.history[1:] = self.history[:-1].copy()
    # Faded RAW action goes into the next observation, before joint clipping.
    self.previous = np.asarray(fade * action, dtype=np.float32)
    target = np.clip(p.default + p.scale * self.previous, p.lower, p.upper)
    return Output(
      target,
      p.kp,
      p.kd,
      "active" if fade >= 1 else "fade",
      action,
      self.previous.copy(),
      cmd,
      fade,
      frame,
      not getattr(p, "is_scripted_reference", False),
    )


class ButtonRouter:
  """Fresh software button edges route the four deployed controller slots."""

  def __init__(self, walk: ExportedPolicy, mount: ExportedPolicy, ride: ExportedPolicy):
    self.policies = {"x": walk, "circle": mount, "triangle": ride, "square": ride}
    self.previous_buttons: set[str] = set()
    self.current: Controller | None = None
    self.mode = "off"
    self.events: list[dict] = []
    self.stopped = False

  def update(self, t: float, sensors: Sensors, buttons: set[str]):
    unknown = buttons - {"x", "circle", "triangle", "square", "stop"}
    if unknown:
      raise ValueError(f"Unsupported buttons: {unknown}")
    rising = buttons - self.previous_buttons
    self.previous_buttons = set(buttons)
    if "stop" in rising:
      self.stopped = True
      if self.current is not None:
        self.current.estop = True
      self.events.append({"time_s": float(t), "button": "stop", "mode": self.mode})
      return
    choices = rising & self.policies.keys()
    if len(choices) > 1:
      raise ValueError("Simultaneous mode buttons have undefined switch ordering")
    if not choices or self.stopped:
      return
    name = next(iter(choices))
    kwargs = {"walking": name == "x", "max_tilt": 1.0 if name == "x" else 1.5}
    if name == "triangle":
      kwargs.update(init_s=5.0, fade_s=1_000_000.0, init_kp=5.5)
    self.current = Controller(self.policies[name], **kwargs)
    self.current.activate(t, sensors)
    self.mode = {"x": "walk", "circle": "mount", "triangle": "hold", "square": "ride"}[
      name
    ]
    self.events.append(
      {
        "time_s": float(t),
        "button": name,
        "mode": self.mode,
        "policy_sha256": self.policies[name].sha256,
      }
    )

  def step(self, t: float, sensors: Sensors, command: np.ndarray) -> Output:
    if self.current is None:
      raise RuntimeError("Press X before stepping the physical sequence")
    return self.current.step(t, sensors, command)
