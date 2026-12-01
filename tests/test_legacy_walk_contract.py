"""Pure host contract tests; run pytest --noconftest (no physics imports).

Set LEGACY_WALK_POLICY to the original deployment JSON to also exercise
the full pinned artifact. The structural tests do not require external weights.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO / "skateboard/tools/legacy_walk/contract.py"
SPEC = importlib.util.spec_from_file_location("legacy_walk_contract_test", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
contract = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = contract
SPEC.loader.exec_module(contract)


@pytest.fixture
def document():
  # Reused zero rows keep this structural fixture small. It cannot pass the
  # artifact hash pin and is never evaluated as a policy.
  spec = (
    (720, 1024, "elu"),
    (1024, 512, "elu"),
    (512, 512, "elu"),
    (512, 512, "elu"),
    (512, 12, "tanh"),
  )
  return {
    "use_imu": True,
    "control_orientation": True,
    "observation_history": 20,
    "action_scale": 1.0,
    "kp": 5.0,
    "kd": 0.25,
    "default_joint_pos": list(contract.HOME),
    "joint_lower_limits": list(contract.LOWER),
    "joint_upper_limits": list(contract.UPPER),
    "in_shape": [None, 720],
    "layers": [
      {
        "type": "dense",
        "activation": activation,
        "shape": [None, n_out],
        "weights": [[[0.0] * n_out] * n_in, [0.0] * n_out],
      }
      for n_in, n_out, activation in spec
    ],
  }


def test_constants_and_provenance_are_immutable():
  assert (contract.FRAME_SIZE, contract.HISTORY, contract.DT) == (36, 20, 0.02)
  for values in (contract.HOME, contract.LOWER, contract.UPPER, contract.JOINT_NAMES):
    assert isinstance(values, tuple) and len(values) == 12
  assert contract.HOME[0] == 0.25999999046325684
  assert contract.HOME[0] != 0.26
  assert contract.SOURCE_MANIFEST["policy_sha256"] == contract.POLICY_SHA256
  with pytest.raises(TypeError):
    contract.SOURCE_MANIFEST["history_order"] = "oldest_first"


def test_rejects_unpinned_bytes_before_json_parsing(tmp_path):
  path = tmp_path / "changed_policy.json"
  path.write_bytes(b"not even JSON")
  with pytest.raises(ValueError, match="SHA-256 mismatch"):
    contract.LegacyWalkPolicy.load(path)


def test_constructor_cannot_accept_a_claimed_hash_or_unpinned_document(document):
  with pytest.raises(TypeError):
    contract.LegacyWalkPolicy(document=document, sha256=contract.POLICY_SHA256)
  with pytest.raises(TypeError, match="pinned JSON bytes"):
    contract.LegacyWalkPolicy(document)


def test_structural_contract_accepts_expected_architecture(document):
  contract._validate_document(document)


@pytest.mark.parametrize(
  ("key", "value"),
  [
    ("use_imu", 1),
    ("control_orientation", False),
    ("observation_history", 4),
    ("action_scale", 0.75),
    ("kp", 7.5),
    ("kd", float("nan")),
    ("in_shape", [None, 268]),
    ("default_joint_pos", [0.0] * 12),
    ("joint_lower_limits", [float("-inf")] * 12),
  ],
)
def test_rejects_changed_metadata(document, key, value):
  document[key] = value
  with pytest.raises(ValueError, match=key):
    contract._validate_document(document)


def test_rejects_extra_metadata(document):
  document["heading_hold"] = {"kp": 1.0}
  with pytest.raises(ValueError, match="metadata keys"):
    contract._validate_document(document)


@pytest.mark.parametrize("change", ["count", "shape", "inputs", "outputs", "bias"])
def test_rejects_changed_dense_dimensions(document, change):
  layer = document["layers"][0]
  if change == "count":
    document["layers"].pop()
  elif change == "shape":
    layer["shape"] = [None, 512]
  elif change == "inputs":
    layer["weights"][0].pop()
  elif change == "outputs":
    layer["weights"][0][0] = [0.0] * 1023
  else:
    layer["weights"][1].pop()
  with pytest.raises(ValueError, match="(dense layers|shape|input rows|outputs)"):
    contract._validate_document(document)


@pytest.mark.parametrize("layer_index,activation", [(0, "relu"), (4, "linear")])
def test_rejects_changed_activations(document, layer_index, activation):
  document["layers"][layer_index]["activation"] = activation
  with pytest.raises(ValueError, match="activation"):
    contract._validate_document(document)


@pytest.mark.parametrize(
  "value", [float("nan"), float("inf"), -float("inf"), True, "0"]
)
@pytest.mark.parametrize("part", ["matrix", "bias"])
def test_rejects_nonfinite_or_nonnumeric_weights(document, value, part):
  matrix, bias = document["layers"][0]["weights"]
  if part == "matrix":
    matrix[0] = [value] + [0.0] * 1023
  else:
    bias[0] = value
  with pytest.raises(ValueError, match="finite numeric weights"):
    contract._validate_document(document)


@pytest.fixture
def pinned_policy_path():
  configured = os.environ.get("LEGACY_WALK_POLICY")
  if configured:
    path = Path(configured)
    assert path.is_file(), "LEGACY_WALK_POLICY must name an existing file"
    return path
  path = REPO / "skateboard/policies/legacy_walk_policy.json"
  if not path.is_file():
    pytest.skip("set LEGACY_WALK_POLICY to verify the external pinned JSON")
  return path


def test_loads_original_pinned_policy_and_rejects_byte_change(
  pinned_policy_path,
):
  policy = contract.LegacyWalkPolicy.load(pinned_policy_path)
  assert policy.sha256 == contract.POLICY_SHA256
  assert policy.document["in_shape"] == [None, 720]
  assert tuple(policy.document["default_joint_pos"]) == contract.HOME
  assert tuple(policy.document["joint_lower_limits"]) == contract.LOWER
  assert tuple(policy.document["joint_upper_limits"]) == contract.UPPER
  # Even semantically identical JSON with different bytes is outside the pin.
  with pytest.raises(ValueError, match="SHA-256 mismatch"):
    contract.LegacyWalkPolicy(pinned_policy_path.read_bytes() + b"\n")
