"""Offline recorded-state video: no environment, controller, or policy execution.

Validation imports only NumPy and the standard library. Rendering lazily loads
MuJoCo into a fresh private model, assigns recorded states, and computes forward
kinematics. It never integrates physics or reconstructs missing coordinates.
Bundles are trusted local captures: hashes detect corruption, not malicious
native models or false claims made by a producer.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import sys
import tempfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

FORMAT = "pupper_board_handoff_replay"
FILES = {"model.mjb", "states.npz", "model_fields.npz"}
STATE_NAMES = {
  "qpos",
  "qvel",
  "act",
  "mocap_pos",
  "mocap_quat",
  "sim_time",
  "control_step",
  "physics_step",
  "control_time_s",
}
BOARD_JOINTS = {
  "deck_roll",
  "truck_f_yaw",
  "truck_r_yaw",
  "wheel_fl_spin",
  "wheel_fr_spin",
  "wheel_rl_spin",
  "wheel_rr_spin",
}
PREPARED_WALKING_PROTOCOL = (
  "board_aware_cpp_walking_prepared_measured_q_board_relative_yaw_hold_v1"
)
WALKING_PROTOCOLS = {
  "board_aware_cpp_walking_neutral_handoff_v2",
  "board_aware_cpp_walking_fade20ms_handoff_v1",
  "board_aware_cpp_walking_board_relative_yaw_hold_v1",
  PREPARED_WALKING_PROTOCOL,
}
WALKING_PHASE_NEXT = {
  "initializing": {"fading"},
  "fading": {"walking"},
  "walking": {"settling_for_mount", "home_alignment"},
  "settling_for_mount": {"home_alignment"},
  "home_alignment": {"measured_hold"},
  "measured_hold": {"inference"},
  "inference": set(),
}
PREPARED_WALKING_PHASE_NEXT = {
  **WALKING_PHASE_NEXT,
  "home_alignment": {"home_settle"},
  "home_settle": {"measured_hold"},
}
PREPARED_PHASE_COUNTS = {
  "initializing": 100,
  "fading": 100,
  "home_alignment": 100,
  "home_settle": 75,
  "measured_hold": 100,
}


def require(condition, message):
  if not condition:
    raise ValueError(message)


def digest(payload):
  return hashlib.sha256(payload).hexdigest()


def _json(payload, label):
  def pairs(items):
    result = {}
    for key, value in items:
      require(key not in result, f"{label}: duplicate JSON key {key}")
      result[key] = value
    return result

  def reject(value):
    raise ValueError(f"{label}: nonfinite JSON value {value}")

  value = json.loads(payload, object_pairs_hook=pairs, parse_constant=reject)

  def finite(item):
    if isinstance(item, float):
      require(math.isfinite(item), f"{label}: nonfinite JSON number")
    elif isinstance(item, dict):
      for child in item.values():
        finite(child)
    elif isinstance(item, list):
      for child in item:
        finite(child)

  finite(value)
  return value


def _npz(payload, label):
  with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    names = archive.namelist()
    require(len(set(names)) == len(names), f"{label}: duplicate archive member")
    require(
      all(name.endswith(".npy") and "/" not in name for name in names),
      f"{label}: unexpected archive member",
    )
  with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
    return {name: archive[name].copy() for name in archive.files}


def _hash(value, label):
  require(
    isinstance(value, str)
    and len(value) == 64
    and all(c in "0123456789abcdef" for c in value),
    f"{label}: expected lowercase SHA256",
  )
  return value


def _integer(value, label, minimum=0):
  require(type(value) is int and value >= minimum, f"{label}: invalid integer")
  return value


def _spec(array, spec, label):
  require(
    isinstance(spec, dict) and set(spec) == {"shape", "dtype"},
    f"{label}: invalid array specification",
  )
  require(
    list(array.shape) == spec["shape"] and array.dtype.str == spec["dtype"],
    f"{label}: shape/dtype differs from metadata",
  )
  require(
    array.dtype.kind in "fiu" and np.isfinite(array).all(),
    f"{label}: only finite numeric arrays are accepted",
  )


@dataclass
class Replay:
  run: Path
  metadata: dict[str, Any]
  report: dict[str, Any]
  manifest: dict[str, Any]
  states: dict[str, np.ndarray]
  fields: dict[str, np.ndarray]
  trace: list[dict[str, Any]]
  model_bytes: bytes
  source_hashes: dict[str, str]


def _states(metadata, states):
  require(set(states) == STATE_NAMES, "states.npz: missing or unexpected state arrays")
  count = _integer(metadata.get("frame_count"), "frame_count", 1)
  dims = metadata.get("dimensions")
  require(
    isinstance(dims, dict) and set(dims) == {"nq", "nv", "na", "nmocap", "nu"},
    "dimensions must contain nq, nv, na, nmocap, nu",
  )
  for name, value in dims.items():
    _integer(value, name)
  require(dims["nq"] > 0 and dims["nv"] > 0, "empty articulated model")
  expected = {
    "qpos": (count, dims["nq"]),
    "qvel": (count, dims["nv"]),
    "act": (count, dims["na"]),
    "mocap_pos": (count, dims["nmocap"], 3),
    "mocap_quat": (count, dims["nmocap"], 4),
  }
  specs = metadata.get("state_specs")
  require(
    isinstance(specs, dict) and set(specs) == STATE_NAMES,
    "state_specs must describe every state array",
  )
  for name, array in states.items():
    _spec(array, specs[name], name)
    require(
      array.shape == expected.get(name, (count,)), f"{name}: incomplete state shape"
    )
    kind = "iu" if name in {"control_step", "physics_step"} else "f"
    require(array.dtype.kind in kind, f"{name}: invalid numeric type")
  require(
    metadata.get("control_dt_s") == 0.02, "replay requires recorded 50 Hz cadence"
  )
  require(
    metadata.get("physics_dt_s") == 0.004
    and metadata.get("physics_steps_per_control_step") == 5,
    "replay requires recorded 4 ms physics and five substeps",
  )
  steps = np.arange(count, dtype=np.int64)
  require(
    np.array_equal(states["control_step"], steps),
    "control steps must include frame zero and every completed step",
  )
  require(
    np.array_equal(states["physics_step"], steps * 5),
    "physics steps must match five substeps per completed control step",
  )
  require(
    np.allclose(states["control_time_s"], steps * 0.02, rtol=0, atol=1e-9),
    "control timestamps must match recorded 20 ms steps",
  )
  sim_time = states["sim_time"]
  # Validate Warp's repeated addition in its recorded dtype. This is clock
  # arithmetic only, not simulation. Never replace saved times with k * dt.
  require(sim_time[0] == 0, "schema 1 requires initial simulation time zero")
  expected_time = np.empty_like(sim_time)
  clock, increment = sim_time.dtype.type(0), sim_time.dtype.type(0.004)
  expected_time[0] = clock
  for frame in range(1, count):
    for _ in range(5):
      clock = sim_time.dtype.type(clock + increment)
    expected_time[frame] = clock
  require(
    np.array_equal(sim_time, expected_time),
    "sim_time differs from native repeated-add clock at completed physics steps",
  )


def _fields(metadata, fields):
  specs = metadata.get("model_field_specs")
  require(isinstance(specs, list), "missing model_field_specs")
  names, keys = set(), set()
  for spec in specs:
    require(
      isinstance(spec, dict)
      and set(spec)
      == {
        "name",
        "frames_key",
        "values_key",
        "shape",
        "dtype",
        "host_dtype",
      },
      "invalid model field specification",
    )
    name, frames_key, values_key = spec["name"], spec["frames_key"], spec["values_key"]
    require(
      isinstance(name, str)
      and re.fullmatch(r"[a-z][a-z0-9_]*", name)
      and name not in names,
      "invalid or duplicate model field",
    )
    require(
      isinstance(frames_key, str)
      and isinstance(values_key, str)
      and frames_key != values_key
      and frames_key not in keys
      and values_key not in keys,
      "invalid or duplicated model field archive keys",
    )
    names.add(name)
    keys.update((frames_key, values_key))
    require(
      frames_key in fields and values_key in fields,
      f"missing model field arrays: {name}",
    )
    frames, values = fields[frames_key], fields[values_key]
    require(
      frames.ndim == 1 and frames.dtype == np.dtype("int64") and len(frames) > 0,
      f"{name}: change frames must be a nonempty int64 vector",
    )
    require(
      frames[0] == 0
      and np.all(np.diff(frames) > 0)
      and frames[-1] < metadata["frame_count"],
      f"{name}: invalid change frames",
    )
    _spec(
      values, {"shape": [len(frames), *spec["shape"]], "dtype": spec["dtype"]}, name
    )
    require(
      np.dtype(spec["host_dtype"]).kind in "fiu"
      and np.can_cast(values.dtype, np.dtype(spec["host_dtype"]), casting="safe"),
      f"{name}: unsafe recorded-to-host dtype conversion",
    )
  require(set(fields) == keys, "unexpected model field arrays")
  require(
    metadata.get("expanded_fields") == sorted(names),
    "expanded_fields does not match captured model fields",
  )


def _mapping(metadata, states):
  mapping = metadata.get("mapping")
  require(
    isinstance(mapping, dict) and set(mapping) == {"robot", "board"},
    "missing complete robot/board joint mapping",
  )
  qpos_used, qvel_used = [], []
  for entity, count in (("robot", 12), ("board", 7)):
    entry = mapping[entity]
    require(
      isinstance(entry, dict)
      and set(entry)
      == {
        "joint_names",
        "joint_qpos_addresses",
        "joint_qvel_addresses",
        "free_joint",
      },
      f"{entity}: invalid joint mapping",
    )
    names = entry["joint_names"]
    require(
      isinstance(names, list)
      and len(names) == count
      and all(isinstance(name, str) for name in names)
      and len(set(names)) == count,
      f"{entity}: missing or duplicate joints",
    )
    if entity == "board":
      require(set(names) == BOARD_JOINTS, "all seven board joint states are required")
    for key, used in (
      ("joint_qpos_addresses", qpos_used),
      ("joint_qvel_addresses", qvel_used),
    ):
      addresses = entry[key]
      require(
        isinstance(addresses, list) and len(addresses) == count,
        f"{entity}: incomplete joint addresses",
      )
      used.extend(_integer(value, key) for value in addresses)
    free = entry["free_joint"]
    require(
      isinstance(free, dict)
      and set(free) == {"name", "qpos_address", "qvel_address"}
      and isinstance(free["name"], str)
      and free["name"],
      f"{entity}: missing free root",
    )
    qp = _integer(free["qpos_address"], "free qpos address")
    qv = _integer(free["qvel_address"], "free qvel address")
    qpos_used.extend(range(qp, qp + 7))
    qvel_used.extend(range(qv, qv + 6))
  require(
    sorted(qpos_used) == list(range(metadata["dimensions"]["nq"]))
    and sorted(qvel_used) == list(range(metadata["dimensions"]["nv"])),
    "joint mappings must cover full qpos/qvel without gaps or aliases",
  )
  for entry in mapping.values():
    qp = entry["free_joint"]["qpos_address"]
    norm = np.linalg.norm(states["qpos"][:, qp + 3 : qp + 7], axis=1)
    require(np.allclose(norm, 1, rtol=0, atol=1e-3), "invalid recorded root quaternion")
  if metadata["dimensions"]["nmocap"]:
    norm = np.linalg.norm(states["mocap_quat"], axis=2)
    require(
      np.allclose(norm, 1, rtol=0, atol=1e-3), "invalid recorded mocap quaternion"
    )


def _walking_prefix_alignment(row, frame, states, previous_sequence):
  # The walking coordinator records complete post-step plant arrays, unlike
  # the later mount rows. Validate those as well as the common measured q/dq.
  for key in ("qpos", "qvel"):
    values = np.asarray(row.get(key), dtype=np.float64)
    expected = states[key][frame : frame + 1]
    require(
      values.shape == expected.shape and np.array_equal(values, expected),
      f"walking trace {key} differs from recorded frame {frame}",
    )
  for key, expected in (
    ("command_time_s", states["control_time_s"][frame - 1]),
    ("measurement_time_s", states["control_time_s"][frame]),
  ):
    value = row.get(key)
    require(
      type(value) in (int, float)
      and math.isfinite(value)
      and abs(value - expected) <= 1e-9,
      f"walking trace {key} differs from recorded frame {frame}",
    )
  before, after = (
    row.get("measurement_sequence_before"),
    row.get("measurement_sequence_after"),
  )
  require(
    type(before) is int
    and before >= 0
    and type(after) is int
    and after == before + 1
    and (previous_sequence is None or before == previous_sequence),
    "walking trace measurement sequence is not continuous",
  )
  return after


def _trace_alignment(metadata, trace, states, manifest):
  walking = manifest.get("entry_mode") == "walking"
  require(
    walking == (manifest.get("protocol") in WALKING_PROTOCOLS),
    "walking replay entry mode and protocol disagree",
  )
  require(len(trace) == metadata["frame_count"] - 1, "trace/frame count mismatch")
  prepared = manifest.get("protocol") == PREPARED_WALKING_PROTOCOL
  phase_next = PREPARED_WALKING_PHASE_NEXT if prepared else WALKING_PHASE_NEXT
  phase_counts = {}
  previous_phase, previous_sequence = None, None
  for frame, row in enumerate(trace, start=1):
    require(
      isinstance(row, dict) and not row.get("incomplete_step"),
      "incomplete trace rows cannot be replayed",
    )
    require(
      type(row.get("control_step")) is int and row["control_step"] == frame,
      "trace control-step alignment mismatch",
    )
    if "physical_steps_attempted" in row:
      require(
        row["physical_steps_attempted"] == int(states["physics_step"][frame]),
        "trace physics-step alignment mismatch",
      )
    phase = row.get("phase")
    if walking:
      require(phase in phase_next, "unknown completed walking trace phase")
      require(
        phase == (previous_phase or "initializing")
        or (previous_phase is not None and phase in phase_next[previous_phase]),
        "walking trace phase order is invalid",
      )
      if prepared:
        if phase != previous_phase and previous_phase in PREPARED_PHASE_COUNTS:
          require(
            phase_counts[previous_phase] == PREPARED_PHASE_COUNTS[previous_phase],
            "prepared walking phase ended before its required controls",
          )
        phase_counts[phase] = phase_counts.get(phase, 0) + 1
        if phase in PREPARED_PHASE_COUNTS:
          require(
            phase_counts[phase] <= PREPARED_PHASE_COUNTS[phase],
            "prepared walking phase exceeds its required controls",
          )
      if phase != "inference":
        previous_sequence = _walking_prefix_alignment(
          row, frame, states, previous_sequence
        )
      else:
        require(
          type(row.get("physical_steps_attempted")) is int,
          "walking inference trace is missing its physics-step counter",
        )
      previous_phase = phase
    else:
      require(
        phase in {"home_settle", "measured_hold", "inference"},
        "missing or unknown completed trace phase",
      )
    robot = metadata["mapping"]["robot"]
    for key, state_name, addresses in (
      ("q", "qpos", robot["joint_qpos_addresses"]),
      ("dq", "qvel", robot["joint_qvel_addresses"]),
    ):
      values = np.asarray(row.get(key), dtype=np.float64)
      require(
        values.shape == (12,)
        and np.array_equal(values, states[state_name][frame, addresses]),
        f"trace {key} differs from recorded frame {frame}",
      )


def _provenance(metadata, manifest):
  provenance = metadata.get("input_provenance")
  require(isinstance(provenance, dict), "missing input provenance")
  for key in ("protocol", "task", "seed", "nominal", "mount", "rider"):
    require(
      key in provenance and key in manifest and provenance[key] == manifest[key],
      f"input provenance differs from manifest: {key}",
    )
  require(provenance["nominal"] is True, "schema 1 records nominal trials only")
  for name in ("mount", "rider"):
    require(isinstance(provenance[name], dict), f"missing {name} policy identity")
    _hash(provenance[name].get("sha256"), name)
  require(provenance["rider"].get("label") in {"v6", "v13"}, "unknown rider label")
  require(
    isinstance(provenance.get("mount_training_state"), dict)
    and isinstance(provenance.get("mount_skill"), dict)
    and isinstance(provenance.get("runtime"), dict),
    "missing captured policy/runtime metadata",
  )


def load_replay(run):
  """Validate immutable file snapshots; never load MuJoCo or open graphics."""
  run = Path(run).expanduser().resolve()
  source_hashes = {}

  def read(name):
    path = run / name
    require(
      path.is_file() and path.resolve().is_relative_to(run),
      f"missing or external replay input: {name}; partial traces cannot be replayed",
    )
    payload = path.read_bytes()
    source_hashes[name] = digest(payload)
    return payload

  report = _json(read("report.json"), "report.json")
  require(isinstance(report, dict), "report must be a JSON object")
  binding = report.get("replay", {})
  require(
    binding.get("enabled") is True and binding.get("capture_complete") is True,
    "run has no complete replay capture; partial traces cannot be reconstructed",
  )
  require(
    binding.get("directory") == "replay"
    and binding.get("metadata_file") == "replay/replay.json",
    "invalid replay binding",
  )
  metadata_bytes = read("replay/replay.json")
  require(
    digest(metadata_bytes) == _hash(binding.get("metadata_sha256"), "metadata hash"),
    "replay metadata hash mismatch",
  )
  metadata = _json(metadata_bytes, "replay.json")
  require(isinstance(metadata, dict), "metadata must be a JSON object")
  require(
    type(metadata.get("schema_version")) is int
    and metadata["schema_version"] == 1
    and metadata.get("format") == FORMAT,
    "unsupported replay schema",
  )
  require(metadata.get("capture_complete") is True, "incomplete replay capture")
  require(
    binding.get("frame_count") == metadata.get("frame_count"),
    "frame count binding mismatch",
  )
  require(
    metadata.get("byteorder") == sys.byteorder,
    "replay byteorder differs from this host",
  )
  require(
    isinstance(metadata.get("mujoco_version"), str) and metadata["mujoco_version"],
    "missing recorded MuJoCo version",
  )
  manifest_bytes, trace_bytes = read("manifest.json"), read("trace.jsonl")
  for name, payload in (("manifest", manifest_bytes), ("trace", trace_bytes)):
    require(
      digest(payload) == _hash(metadata.get(name + "_sha256"), name + " hash"),
      f"{name} hash mismatch",
    )
  require(
    report.get("manifest_sha256") == digest(manifest_bytes),
    "report manifest hash mismatch",
  )
  manifest = _json(manifest_bytes, "manifest.json")
  require(isinstance(manifest, dict), "manifest must be a JSON object")
  trace = [
    _json(line, f"trace row {i}") for i, line in enumerate(trace_bytes.splitlines())
  ]
  require(set(metadata.get("files", {})) == FILES, "missing or unexpected replay files")
  payloads = {}
  for name in sorted(FILES):
    payload = read("replay/" + name)
    require(
      digest(payload) == _hash(metadata["files"][name], name), f"{name}: hash mismatch"
    )
    payloads[name] = payload
  states = _npz(payloads["states.npz"], "states.npz")
  fields = _npz(payloads["model_fields.npz"], "model_fields.npz")
  _states(metadata, states)
  _fields(metadata, fields)
  _mapping(metadata, states)
  _provenance(metadata, manifest)
  _trace_alignment(metadata, trace, states, manifest)
  for array in [*states.values(), *fields.values()]:
    array.flags.writeable = False
  return Replay(
    run,
    metadata,
    report,
    manifest,
    states,
    fields,
    trace,
    payloads["model.mjb"],
    source_hashes,
  )


def _destination(output, run):
  run = Path(run).resolve()
  output = Path(output).expanduser()
  require(not output.is_symlink(), "output must not be a symlink")
  output = output.resolve()
  sidecar = output.with_suffix(".replay.json")
  require(output.suffix.lower() == ".mp4", "output must end in .mp4")
  require(
    not output.is_relative_to(run), "output must be outside the immutable input run"
  )
  for path in (output, sidecar):
    require(not os.path.lexists(path), f"output already exists: {path}")
  return output, sidecar


def _verify_model(mujoco, model, bundle):
  """Validate the actual compiled model before opening a graphics context."""
  for name, value in bundle.metadata["dimensions"].items():
    require(
      getattr(model, name) == value, f"compiled model {name} differs from metadata"
    )
  for entity, entry in bundle.metadata["mapping"].items():
    free = entry["free_joint"]
    joints = list(
      zip(
        entry["joint_names"],
        entry["joint_qpos_addresses"],
        entry["joint_qvel_addresses"],
        strict=True,
      )
    )
    joints.append((free["name"], free["qpos_address"], free["qvel_address"]))
    for index, (name, qpos, qvel) in enumerate(joints):
      full_name = name if index == len(joints) - 1 else f"{entity}/{name}"
      joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, full_name)
      require(joint >= 0, f"compiled model is missing {full_name}")
      require(
        int(model.jnt_qposadr[joint]) == qpos and int(model.jnt_dofadr[joint]) == qvel,
        f"compiled joint addresses differ: {entity}/{name}",
      )
      require(
        int(model.jnt_type[joint]) == (0 if index == len(joints) - 1 else 3),
        f"unexpected joint type: {entity}/{name}",
      )
  for spec in bundle.metadata["model_field_specs"]:
    destination = getattr(model, spec["name"], None)
    source = bundle.fields[spec["values_key"]]
    if not isinstance(destination, np.ndarray):
      raise ValueError(f"compiled model field is not a numeric array: {spec['name']}")
    require(
      destination.dtype.kind in "fiu"
      and list(destination.shape) == spec["shape"]
      and destination.dtype.str == spec["host_dtype"],
      f"compiled model field shape/type differs: {spec['name']}",
    )
    require(
      np.can_cast(source.dtype, destination.dtype, casting="safe"),
      f"unsafe recorded-to-native dtype conversion: {spec['name']}",
    )


def _apply_frame(mujoco, model, data, bundle, frame):
  for spec in bundle.metadata["model_field_specs"]:
    frames = bundle.fields[spec["frames_key"]]
    slot = int(np.searchsorted(frames, frame, side="right") - 1)
    getattr(model, spec["name"])[:] = bundle.fields[spec["values_key"]][slot]
  for name in ("qpos", "qvel", "act", "mocap_pos", "mocap_quat"):
    getattr(data, name)[:] = bundle.states[name][frame]
  data.time = float(bundle.states["sim_time"][frame])
  # Forward calculations only; contacts/forces/verdicts shown below are recorded.
  mujoco.mj_forward(model, data)
  for name in ("qpos", "qvel", "act", "mocap_pos", "mocap_quat"):
    require(
      np.array_equal(getattr(data, name), bundle.states[name][frame]),
      f"forward calculation changed recorded {name} at frame {frame}",
    )
  require(
    data.time == float(bundle.states["sim_time"][frame]),
    "forward changed recorded time",
  )


def _caption_lines(bundle, frame):
  provenance = bundle.metadata["input_provenance"]
  training = provenance["mount_training_state"]
  status = training.get("status", "training metadata unavailable")
  updates = training.get("actor_updates_completed", "unknown")
  row = bundle.trace[frame - 1] if frame else {}
  phase = row.get("phase", "initial state")
  controller = row.get("controller", {})
  snapshot = controller.get("snapshot", {})
  state = snapshot.get("stage", "inactive")
  policy = controller.get("policy", "HOLD")
  result = "PASS" if bundle.report.get("passed") is True else "FAIL / NOT PASSED"
  live = bundle.manifest.get("buttons", {}).get("mode") == "live"
  if live:
    result = (
      "INTERACTIVE criteria met"
      if bundle.report.get("interactive_criteria_met") is True
      else "INTERACTIVE criteria not met"
    )
  trained = (
    ("untrained" if updates == 0 else "updated PPO candidate")
    if type(updates) is int and updates >= 0
    else "training unknown"
  )
  bc_steps = training.get("bc_optimizer_steps_completed", 0)
  if type(bc_steps) is int and bc_steps > 0:
    trained = (
      "BC warm-start candidate"
      if training.get("last_update_method") == "behavioral_cloning"
      else "PPO candidate after BC"
    )
  return [
    (
      "OFFLINE STATE PLAYBACK | interactive simulation | no deterministic qualification"
      if live
      else "OFFLINE STATE PLAYBACK | nominal simulation only | no hardware qualification"
    ),
    f"t={bundle.states['control_time_s'][frame]:.2f}s | {phase} | controller {state} | {policy}",
    f"Mount: {trained}; {status}; actor updates={updates} (PPO); "
    f"BC optimizer steps={bc_steps} | rider: {provenance['rider']['label']}",
    f"Original trial: {result} ({bundle.report.get('status', 'unknown')}) | "
    + ("recorded live controls" if live else "recorded software buttons"),
  ]


def _annotate(pixels, lines):
  from PIL import Image, ImageDraw, ImageFont

  font = ImageFont.load_default(size=16)
  image = Image.fromarray(pixels)
  # Wrap long provenance labels so they never obscure the robot or disappear.
  probe = ImageDraw.Draw(image)
  wrapped = []
  for line in lines:
    current = ""
    for word in line.split():
      candidate = f"{current} {word}".strip()
      if current and probe.textlength(candidate, font=font) > image.width - 24:
        wrapped.append(current)
        current = word
      else:
        current = candidate
    wrapped.append(current)
  # A fixed footer makes every encoded frame the same height.
  footer = 240
  require(len(wrapped) * 20 + 16 <= footer, "caption exceeds footer; use a wider video")
  canvas = Image.new("RGB", (image.width, image.height + footer), (12, 16, 21))
  canvas.paste(image, (0, 0))
  draw = ImageDraw.Draw(canvas)
  for index, line in enumerate(wrapped):
    draw.text(
      (12, image.height + 8 + 20 * index), line, font=font, fill=(235, 239, 244)
    )
  return np.asarray(canvas)


def _native_backend(bundle, directory, width, height):
  import mujoco

  require(
    mujoco.__version__ == bundle.metadata["mujoco_version"],
    "MuJoCo version must match recorded compiled model exactly",
  )
  private_model = directory / "model.mjb"
  private_model.write_bytes(bundle.model_bytes)
  model = mujoco.MjModel.from_binary_path(str(private_model))
  _verify_model(mujoco, model, bundle)
  # Match mjlab's full transform path without touching the captured model file.
  for name in ("body_sameframe", "geom_sameframe", "site_sameframe", "body_simple"):
    getattr(model, name)[:] = 0
  model.vis.global_.offwidth, model.vis.global_.offheight = width, height
  model.stat.extent = 4.0
  data = mujoco.MjData(model)
  camera = mujoco.MjvCamera()
  mujoco.mjv_defaultFreeCamera(model, camera)
  camera.type = mujoco.mjtCamera.mjCAMERA_FREE
  camera.fixedcamid = camera.trackbodyid = -1
  robot = bundle.metadata["mapping"]["robot"]["free_joint"]["qpos_address"]
  board = bundle.metadata["mapping"]["board"]["free_joint"]["qpos_address"]
  centre = (
    bundle.states["qpos"][0, robot : robot + 3]
    + bundle.states["qpos"][0, board : board + 3]
  ) / 2
  camera.lookat[:] = centre
  camera.lookat[2] = max(float(centre[2]), 0.12)
  camera.azimuth, camera.elevation, camera.distance = 45.0, -27.0, 1.2
  renderer = mujoco.Renderer(model, height=height, width=width)
  return mujoco, model, data, camera, renderer


def _writer(path):
  import imageio.v2 as imageio

  return imageio.get_writer(path, fps=50, codec="libx264", macro_block_size=1)


def render_replay(bundle, output, sidecar, width, height):
  """Produce one image per saved frame. No native integration is available here."""
  started = time.monotonic()
  renderer_source_hash = digest(Path(__file__).read_bytes())
  output, expected_sidecar = _destination(output, bundle.run)
  require(
    Path(sidecar).resolve() == expected_sidecar, "unexpected render report destination"
  )
  sidecar = expected_sidecar
  output.parent.mkdir(parents=True, exist_ok=True)
  renderer = writer = None
  # Temporary files keep incomplete encoding from appearing as a delivered clip.
  with tempfile.TemporaryDirectory(
    prefix=".pupper-replay-", dir=output.parent
  ) as scratch:
    directory = Path(scratch)
    temporary_video = directory / "video.mp4"
    try:
      mujoco, model, data, camera, renderer = _native_backend(
        bundle, directory, width, height
      )
      writer = _writer(temporary_video)
      for frame in range(bundle.metadata["frame_count"]):
        _apply_frame(mujoco, model, data, bundle, frame)
        renderer.update_scene(data, camera=camera)
        writer.append_data(_annotate(renderer.render(), _caption_lines(bundle, frame)))
    finally:
      try:
        if writer is not None:
          writer.close()
      finally:
        if renderer is not None:
          renderer.close()
    # Source inputs may be relocated, but cannot change during this operation.
    for name, expected in bundle.source_hashes.items():
      require(
        digest((bundle.run / name).read_bytes()) == expected,
        f"input changed while rendering: {name}",
      )
    require(
      digest(Path(__file__).read_bytes()) == renderer_source_hash,
      "renderer source changed during rendering",
    )
    result = {
      "rendered": True,
      "scope": "Recorded poses only; no physics, controller or policy execution; no pixel identity across platforms.",
      "original_trial_passed": bundle.report.get("passed") is True,
      "original_trial_status": bundle.report.get("status"),
      "frame_count": bundle.metadata["frame_count"],
      "fps": 50,
      "first_control_time_s": float(bundle.states["control_time_s"][0]),
      "last_control_time_s": float(bundle.states["control_time_s"][-1]),
      "encoded_duration_s": bundle.metadata["frame_count"] / 50,
      "runtime_seconds": time.monotonic() - started,
      "mujoco_version": bundle.metadata["mujoco_version"],
      "width": width,
      "scene_height": height,
      "caption_height": 240,
      "compiled_model_checked": True,
      "source_hashes": bundle.source_hashes,
      "renderer_source_sha256": renderer_source_hash,
      "input_provenance": bundle.metadata["input_provenance"],
      "output": str(output),
      "output_sha256": digest(temporary_video.read_bytes()),
    }
    temporary_report = directory / "render.json"
    temporary_report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    # Hard-link publication is exclusive: neither existing destination is overwritten.
    os.link(temporary_video, output)
    try:
      os.link(temporary_report, sidecar)
    except BaseException:
      output.unlink()
      raise
  return result


def main(argv=None):
  parser = argparse.ArgumentParser(
    description=(
      "Render a complete captured button trial without physics or policy execution. "
      "--check validates only; old partial traces are refused."
    )
  )
  parser.add_argument("--run", type=Path, required=True)
  parser.add_argument(
    "--output", type=Path, required=True, help="new .mp4 outside the input run"
  )
  parser.add_argument(
    "--check", action="store_true", help="read-only; no graphics or MuJoCo load"
  )
  parser.add_argument("--width", type=int, default=960)
  parser.add_argument(
    "--height", type=int, default=540, help="scene height; caption footer is added"
  )
  args = parser.parse_args(argv)
  try:
    require(
      320 <= args.width <= 4096
      and 240 <= args.height <= 4096
      and args.width % 2 == 0
      and args.height % 2 == 0,
      "width/height must be even and within 320..4096 / 240..4096",
    )
    bundle = load_replay(args.run)
    output, sidecar = _destination(args.output, bundle.run)
    if args.check:
      print(
        json.dumps(
          {
            "validated": True,
            "rendered": False,
            "compiled_model_checked": False,
            "graphics_checked": False,
            "frame_count": bundle.metadata["frame_count"],
            "source_hashes": bundle.source_hashes,
          },
          sort_keys=True,
        )
      )
    else:
      print(
        json.dumps(
          render_replay(bundle, output, sidecar, args.width, args.height),
          sort_keys=True,
        )
      )
    return 0
  except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
    print(f"Replay refused: {exc}", file=sys.stderr)
    return 2
