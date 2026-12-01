"""Pinned legacy walking policy contract, independent of simulation libraries.

The JSON is a walking actor, not a mounting actor. Its 20 newest-first frames
contain raw gyro, projected gravity, velocity command, desired up, q minus HOME,
and the previous fade-scaled network output (before joint-limit clipping).
Inference is supplied by the caller; this module only loads and validates bytes.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import InitVar, dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

FRAME_SIZE = 36
HISTORY = 20
DT = 0.02
POLICY_SHA256 = "647f45d4020a4890014063ca71515231a7bd2477d9aff927571b521fc39a5833"
JOINT_NAMES = (
  "leg_front_r_1",
  "leg_front_r_2",
  "leg_front_r_3",
  "leg_front_l_1",
  "leg_front_l_2",
  "leg_front_l_3",
  "leg_back_r_1",
  "leg_back_r_2",
  "leg_back_r_3",
  "leg_back_l_1",
  "leg_back_l_2",
  "leg_back_l_3",
)
HOME = (
  0.25999999046325684,
  0.0,
  -0.5199999809265137,
  -0.25999999046325684,
  0.0,
  0.5199999809265137,
  0.25999999046325684,
  0.0,
  -0.5199999809265137,
  -0.25999999046325684,
  0.0,
  0.5199999809265137,
)
LOWER = (
  -1.2200000286102295,
  -0.41999998688697815,
  -2.7899999618530273,
  -2.509999990463257,
  -3.140000104904175,
  -0.7099999785423279,
  -1.2200000286102295,
  -0.41999998688697815,
  -2.7899999618530273,
  -2.509999990463257,
  -3.140000104904175,
  -0.7099999785423279,
)
UPPER = (
  2.509999990463257,
  3.140000104904175,
  0.7099999785423279,
  1.2200000286102295,
  0.41999998688697815,
  2.7899999618530273,
  2.509999990463257,
  3.140000104904175,
  0.7099999785423279,
  1.2200000286102295,
  0.41999998688697815,
  2.7899999618530273,
)

# Immutable provenance; dict(SOURCE_MANIFEST) is suitable for a JSON manifest.
# DT is the host adapter cadence. The ROS source repeats every 10 servo updates;
# its YAML requests 520 Hz and describes an intended 50 Hz inference rate.
SOURCE_MANIFEST = MappingProxyType(
  {
    "repository": "https://github.com/cs123-stanford/pupper_gait_deploy",
    "commit": "70df56dd47e98195b7d51fe7ff7194a2581b0e0d",
    "policy_path": "policies/legacy_walk_policy.json",
    "policy_sha256": POLICY_SHA256,
    "observation_layout_source": "src/obs_spec.hpp:52",
    "bootstrap_source": "src/neural_controller.cpp:431",
    "startup_source": "src/neural_controller.cpp:617",
    "observation_source": "src/neural_controller.cpp:873",
    "history_source": "src/neural_controller.cpp:1109",
    "action_source": "src/neural_controller.cpp:1127",
    "command_source": "config.yaml:418",
    "history_order": "newest_first",
    "host_dt_s": DT,
    "ros_requested_servo_hz": 520,
    "ros_repeat_action": 10,
    "scope": "pure host adapter; no measured walking or mount-entry qualification",
  }
)

_DENSE_SPEC = (
  (720, 1024, "elu"),
  (1024, 512, "elu"),
  (512, 512, "elu"),
  (512, 512, "elu"),
  (512, 12, "tanh"),
)
_METADATA = {
  "use_imu": True,
  "control_orientation": True,
  "observation_history": HISTORY,
  "action_scale": 1.0,
  "kp": 5.0,
  "kd": 0.25,
}
_POSE_METADATA = {
  "default_joint_pos": HOME,
  "joint_lower_limits": LOWER,
  "joint_upper_limits": UPPER,
}


def _finite_number(value: Any) -> bool:
  # bool is a Python int subclass, but is not a network weight.
  if type(value) not in (int, float):
    return False
  try:
    return math.isfinite(value)
  except OverflowError:
    return False


def _validate_document(document: Any) -> None:
  """Structural guard in addition to the byte pin; not a public loading path."""
  required = set(_METADATA) | set(_POSE_METADATA) | {"in_shape", "layers"}
  if not isinstance(document, dict) or set(document) != required:
    raise ValueError("legacy walking policy metadata keys do not match the pin")
  for key, expected in _METADATA.items():
    value = document[key]
    if type(value) is not type(expected) or value != expected:
      raise ValueError(f"legacy walking policy {key} does not match the pin")
  for key, expected_pose in _POSE_METADATA.items():
    value = document[key]
    if (
      not isinstance(value, list)
      or len(value) != len(expected_pose)
      or not all(_finite_number(item) for item in value)
      or tuple(value) != expected_pose
    ):
      raise ValueError(f"legacy walking policy {key} does not match the pin")
  shape = document["in_shape"]
  if (
    not isinstance(shape, list)
    or len(shape) != 2
    or shape[0] is not None
    or type(shape[1]) is not int
    or shape[1] != FRAME_SIZE * HISTORY
  ):
    raise ValueError("legacy walking policy in_shape must be [null, 720]")
  layers = document["layers"]
  if not isinstance(layers, list) or len(layers) != len(_DENSE_SPEC):
    raise ValueError("legacy walking policy must have five dense layers")
  for index, (layer, (n_in, n_out, activation)) in enumerate(
    zip(layers, _DENSE_SPEC, strict=True)
  ):
    prefix = f"legacy walking policy layer {index}"
    if not isinstance(layer, dict) or set(layer) != {
      "type",
      "activation",
      "shape",
      "weights",
    }:
      raise ValueError(f"{prefix} keys do not match the pin")
    if layer["type"] != "dense" or layer["activation"] != activation:
      raise ValueError(f"{prefix} must be dense with {activation} activation")
    shape = layer["shape"]
    if (
      not isinstance(shape, list)
      or len(shape) != 2
      or shape[0] is not None
      or type(shape[1]) is not int
      or shape[1] != n_out
    ):
      raise ValueError(f"{prefix} shape must be [null, {n_out}]")
    weights = layer["weights"]
    if not isinstance(weights, list) or len(weights) != 2:
      raise ValueError(f"{prefix} must have exactly one matrix and one bias")
    matrix, bias = weights
    if not isinstance(matrix, list) or len(matrix) != n_in:
      raise ValueError(f"{prefix} matrix must have {n_in} input rows")
    for row in matrix:
      if not isinstance(row, list) or len(row) != n_out:
        raise ValueError(f"{prefix} matrix rows must have {n_out} outputs")
      if not all(_finite_number(item) for item in row):
        raise ValueError(f"{prefix} matrix must contain finite numeric weights")
    if not isinstance(bias, list) or len(bias) != n_out:
      raise ValueError(f"{prefix} bias must have {n_out} outputs")
    if not all(_finite_number(item) for item in bias):
      raise ValueError(f"{prefix} bias must contain finite numeric weights")


@dataclass(frozen=True)
class LegacyWalkPolicy:
  """Validated bytes plus their parsed JSON for an injected forward function.

  Use load() to construct this object. The constructor also requires original
  pinned bytes, never an asserted digest or caller-supplied parsed dictionary.
  document is a read-only-by-contract view for existing JSON evaluators; those
  evaluators must not mutate its standard dict/list representation.
  """

  _raw: InitVar[bytes]
  document: dict[str, Any] = field(init=False, repr=False, compare=False)
  sha256: str = field(init=False)

  def __post_init__(self, _raw: bytes):
    if not isinstance(_raw, bytes):
      raise TypeError("legacy walking policy requires pinned JSON bytes")
    digest = hashlib.sha256(_raw).hexdigest()
    if digest != POLICY_SHA256:
      raise ValueError(
        f"legacy walking policy SHA-256 mismatch: expected {POLICY_SHA256}, "
        f"got {digest}"
      )
    document = json.loads(_raw)
    _validate_document(document)
    object.__setattr__(self, "document", document)
    object.__setattr__(self, "sha256", digest)

  @classmethod
  def load(cls, path: str | Path) -> LegacyWalkPolicy:
    return cls(Path(path).read_bytes())
