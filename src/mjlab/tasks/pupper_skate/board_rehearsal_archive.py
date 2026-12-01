"""Per-checkpoint rehearsal durability; atomic files, never a group transaction."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path


def _sha(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def _publish(path: Path, data: bytes) -> None:
  if path.exists():
    if path.read_bytes() != data:
      raise ValueError(f"Refusing to overwrite different checkpoint metadata: {path}")
    return
  descriptor, temporary = tempfile.mkstemp(
    prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
  )
  try:
    with os.fdopen(descriptor, "wb") as stream:
      stream.write(data)
      stream.flush()
      os.fsync(stream.fileno())
    os.replace(temporary, path)
  finally:
    Path(temporary).unlink(missing_ok=True)


def archive_native(path: str | Path, directory: str | Path) -> Path:
  """Publish native bytes first, without replacing another checkpoint's bytes."""
  source, directory = Path(path), Path(directory)
  directory.mkdir(parents=True, exist_ok=True)
  target = directory / source.name
  if target.resolve() == source.resolve():
    return target
  if target.exists():
    if _sha(target) != _sha(source):
      raise ValueError("Durable native filename already belongs to different bytes")
    return target
  descriptor, temporary = tempfile.mkstemp(
    prefix=f".{target.name}.", suffix=".tmp", dir=directory
  )
  os.close(descriptor)
  try:
    shutil.copyfile(source, temporary)
    with open(temporary, "rb") as stream:
      os.fsync(stream.fileno())
    os.replace(temporary, target)
  finally:
    Path(temporary).unlink(missing_ok=True)
  return target


def archive_metadata(native: Path, proof: dict, exposure: dict) -> dict:
  """Publish a completion receipt only after both matching companions exist.

  Missing completion receipt explicitly means metadata is incomplete. Native
  bytes were already published and remain available for independent recovery.
  """
  if not isinstance(proof, dict) or not isinstance(exposure, dict):
    raise ValueError(
      "Durable rehearsal metadata requires a fresh proof and exposure snapshot"
    )
  if (
    proof["checkpoint_sha256"] != _sha(native)
    or exposure.get("protocol") != "floor_rehearsal_training_exposure_v1"
    or exposure.get("end_actual_ppo") != proof["actor_updates_completed"]
    or exposure.get("common_counter_after_observation") != proof["common_step_counter"]
    or exposure.get("common_counter_after_environment") != proof["common_step_counter"]
    or exposure.get("reset_profile")
    != proof["reset_profile_state"]["configured_profile"]
  ):
    raise ValueError(
      "Rehearsal metadata does not match the saved native PPO/profile/control boundary"
    )
  artifacts = {}
  for suffix, value in ((".proof.json", proof), (".exposure.json", exposure)):
    target = native.with_suffix(suffix)
    data = (json.dumps(value, indent=2) + "\n").encode()
    _publish(target, data)
    artifacts[target.name] = hashlib.sha256(data).hexdigest()
  receipt = {
    "schema_version": 1,
    "status": "complete",
    "scope": "atomic_individual_files_not_a_multi_file_transaction",
    "checkpoint": {"name": native.name, "sha256": proof["checkpoint_sha256"]},
    "actor_updates_completed": proof["actor_updates_completed"],
    "common_step_counter": proof["common_step_counter"],
    "artifacts": artifacts,
  }
  _publish(
    native.with_suffix(".metadata.json"),
    (json.dumps(receipt, indent=2) + "\n").encode(),
  )
  return receipt
