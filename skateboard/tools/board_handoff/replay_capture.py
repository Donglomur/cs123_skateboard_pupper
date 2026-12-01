"""Optional state-copy recorder for offline board-handoff playback.

This is not a continuation checkpoint: controller, RNG, observation and Python
actuator histories are not reconstructed. No simulator method is called.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import operator
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

_BOARD_JOINTS = {
  "deck_roll",
  "truck_f_yaw",
  "wheel_fl_spin",
  "wheel_fr_spin",
  "truck_r_yaw",
  "wheel_rl_spin",
  "wheel_rr_spin",
}
_STATE_FIELDS = {
  "qpos": "qpos",
  "qvel": "qvel",
  "act": "act",
  "mocap_pos": "mocap_pos",
  "mocap_quat": "mocap_quat",
  "sim_time": "time",
}


class ReplayCaptureError(ValueError):
  """A requested capture cannot be represented without guessing."""


def _sha(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b""):
      digest.update(block)
  return digest.hexdigest()


def _integer(value: Any, label: str) -> int:
  if isinstance(value, bool):
    raise ReplayCaptureError(f"{label} must be an integer")
  try:
    return operator.index(value)
  except TypeError as error:
    raise ReplayCaptureError(f"{label} must be an integer") from error


class ReplayCapture:
  """Copy selected world zero at frame zero and after each completed env step.

  Construction imports MuJoCo lazily, copies the compiled template model, and
  validates read access. It does not append frame zero; call capture(0, 0).
  finish preserves a valid captured prefix but marks incomplete traces or
  interrupted steps capture_complete=False. Offline playback must reject them.
  """

  def __init__(
    self,
    raw: Any,
    directory: Path,
    *,
    control_dt_s: float = 0.02,
    max_control_steps: int = 1400,
    provenance: dict[str, Any],
  ) -> None:
    import mujoco
    import numpy as np

    self._np: Any = np
    self._mujoco: Any = mujoco
    self._raw: Any = raw
    self.directory = Path(directory)
    if self.directory.name != "replay":
      raise ReplayCaptureError("replay directory must be the run's replay subdirectory")
    if self.directory.exists():
      raise ReplayCaptureError("replay directory already exists")
    self.control_dt_s = float(control_dt_s)
    self.max_control_steps = _integer(max_control_steps, "max_control_steps")
    if (
      not math.isfinite(self.control_dt_s)
      or self.control_dt_s <= 0
      or self.max_control_steps < 1
    ):
      raise ReplayCaptureError("invalid replay timing or frame bound")
    physics_dt = float(raw.physics_dt)
    self._physics_dt_s = physics_dt
    step_dt = float(raw.step_dt)
    if not math.isfinite(physics_dt) or physics_dt <= 0:
      raise ReplayCaptureError("invalid native physics_dt")
    self._substeps = round(self.control_dt_s / physics_dt)
    if (
      self._substeps != 5
      or not math.isfinite(step_dt)
      or abs(self._substeps * physics_dt - self.control_dt_s) > 1e-9
      or abs(step_dt - self.control_dt_s) > 1e-9
    ):
      raise ReplayCaptureError("replay timing differs from native environment")
    if not isinstance(provenance, dict):
      raise ReplayCaptureError("input provenance must be a JSON object")
    self._provenance = json.loads(json.dumps(provenance, allow_nan=False))
    original = raw.sim.mj_model
    self._model = copy.deepcopy(original)
    if self._model is original:
      raise ReplayCaptureError("compiled model copy must be independent")
    self._dimensions = {
      name: _integer(getattr(self._model, name), name)
      for name in ("nq", "nv", "na", "nmocap", "nu")
    }
    if (
      self._dimensions["nq"] <= 0
      or self._dimensions["nv"] <= 0
      or any(value < 0 for value in self._dimensions.values())
    ):
      raise ReplayCaptureError("invalid compiled model dimensions")
    d = self._dimensions
    self._shapes = {
      "qpos": (d["nq"],),
      "qvel": (d["nv"],),
      "act": (d["na"],),
      "mocap_pos": (d["nmocap"], 3),
      "mocap_quat": (d["nmocap"], 4),
      "sim_time": (),
    }
    self._mapping = self._read_mapping()
    names = raw.sim.expanded_fields
    if not all(isinstance(name, str) and name.isidentifier() for name in names):
      raise ReplayCaptureError("unsupported expanded model field name")
    self._field_names = sorted(names)
    self._field_specs = []
    self._field_changes: dict[str, list[tuple[int, Any]]] = {}
    for index, name in enumerate(self._field_names):
      if not hasattr(self._model, name):
        raise ReplayCaptureError(f"expanded field absent from compiled model: {name}")
      host = self._copy_array(getattr(self._model, name), f"model.{name}")
      live = self._copy_world(getattr(raw.sim.model, name), f"live model.{name}")
      if host.shape != live.shape or host.dtype.kind != live.dtype.kind:
        raise ReplayCaptureError(f"unsupported expanded field shape/type: {name}")
      self._field_specs.append(
        {
          "name": name,
          "frames_key": f"f{index:03d}_frames",
          "values_key": f"f{index:03d}_values",
          "shape": list(live.shape),
          "dtype": live.dtype.str,
          "host_dtype": host.dtype.str,
        }
      )
      self._field_changes[name] = []
    initial = self._read_states()
    self._dtypes = {name: array.dtype for name, array in initial.items()}
    self._states: dict[str, list[Any]] = {name: [] for name in _STATE_FIELDS}
    self._control_steps: list[int] = []
    self._physics_steps: list[int] = []
    self._capture_error: str | None = None
    self._finished = False
    self._sealed = False
    self._seal_errors: list[str] = []
    self._seal_diagnostics: dict[str, Any] = {}

  def _copy_array(self, value: Any, label: str) -> Any:
    for method in ("detach", "cpu", "numpy"):
      if hasattr(value, method):
        value = getattr(value, method)()
    array = self._np.array(value, copy=True)
    if array.dtype.kind not in "biuf" or not self._np.isfinite(array).all():
      raise ReplayCaptureError(f"unsupported or nonfinite array: {label}")
    return array

  def _copy_world(self, value: Any, label: str) -> Any:
    try:
      return self._copy_array(value[0], label)
    except (IndexError, TypeError, AttributeError) as error:
      raise ReplayCaptureError(f"cannot read selected world: {label}") from error

  def _read_states(self) -> dict[str, Any]:
    result = {}
    for name, source in _STATE_FIELDS.items():
      if name in ("mocap_pos", "mocap_quat") and self._dimensions["nmocap"] == 0:
        # The compiled model has no mocap values. Avoid accessing empty CPU
        # Warp vector/quaternion fields: TorchArray cannot wrap those dtypes.
        # Positive mocap counts always read and validate the real live arrays.
        array = self._np.empty(self._shapes[name], dtype=result["qpos"].dtype)
      else:
        array = self._copy_world(getattr(self._raw.sim.data, source), source)
      if array.shape != self._shapes[name] or array.dtype.kind != "f":
        raise ReplayCaptureError(f"unexpected live state shape/type: {name}")
      result[name] = array
    return result

  def _indices(self, value: Any, label: str, size: int) -> list[int]:
    array = self._copy_array(value, label)
    if array.ndim != 1 or array.dtype.kind not in "iu":
      raise ReplayCaptureError(f"invalid indexing array: {label}")
    values = [int(item) for item in array]
    if len(set(values)) != len(values) or any(
      item < 0 or item >= size for item in values
    ):
      raise ReplayCaptureError(f"out-of-range or duplicate indexing: {label}")
    return values

  def _compiled_joint(self, q_address: int, v_address: int, kind: int) -> str:
    q = self._np.asarray(self._model.jnt_qposadr)
    v = self._np.asarray(self._model.jnt_dofadr)
    kinds = self._np.asarray(self._model.jnt_type)
    if q.ndim != 1 or v.shape != q.shape or kinds.shape != q.shape:
      raise ReplayCaptureError("invalid compiled joint address tables")
    matches = self._np.flatnonzero(
      (q == q_address) & (v == v_address) & (kinds == kind)
    )
    if len(matches) != 1:
      raise ReplayCaptureError("entity indexing does not match a compiled joint")
    name = self._model.joint(int(matches[0])).name
    if not isinstance(name, str) or not name:
      raise ReplayCaptureError("compiled joint must have a name")
    return name

  def _read_mapping(self) -> dict[str, Any]:
    mapping, all_q, all_v = {}, [], []
    for name, count in (("robot", 12), ("board", 7)):
      entity = self._raw.scene[name]
      names = list(entity.joint_names)
      if (
        len(names) != count
        or len(set(names)) != count
        or not all(isinstance(n, str) for n in names)
      ):
        raise ReplayCaptureError(f"unexpected {name} joint names")
      if name == "board" and set(names) != _BOARD_JOINTS:
        raise ReplayCaptureError("expected all seven board hinges")
      idx = entity.indexing
      q = self._indices(idx.joint_q_adr, name + ".joint_q_adr", self._dimensions["nq"])
      v = self._indices(idx.joint_v_adr, name + ".joint_v_adr", self._dimensions["nv"])
      fq = self._indices(
        idx.free_joint_q_adr, name + ".free_joint_q_adr", self._dimensions["nq"]
      )
      fv = self._indices(
        idx.free_joint_v_adr, name + ".free_joint_v_adr", self._dimensions["nv"]
      )
      if len(q) != count or len(v) != count or len(fq) != 7 or len(fv) != 6:
        raise ReplayCaptureError(f"unexpected joint address widths: {name}")
      if fq != list(range(fq[0], fq[0] + 7)) or fv != list(range(fv[0], fv[0] + 6)):
        raise ReplayCaptureError(f"noncontiguous free-root mapping: {name}")
      for joint_name, q_address, v_address in zip(names, q, v, strict=True):
        compiled = self._compiled_joint(
          q_address, v_address, int(self._mujoco.mjtJoint.mjJNT_HINGE)
        )
        if compiled not in (joint_name, f"{name}/{joint_name}"):
          raise ReplayCaptureError(
            f"entity joint order/name differs from compiled model: {name}"
          )
      free_name = self._compiled_joint(
        fq[0], fv[0], int(self._mujoco.mjtJoint.mjJNT_FREE)
      )
      mapping[name] = {
        "joint_names": names,
        "joint_qpos_addresses": q,
        "joint_qvel_addresses": v,
        "free_joint": {"name": free_name, "qpos_address": fq[0], "qvel_address": fv[0]},
      }
      all_q.extend(q + fq)
      all_v.extend(v + fv)
    if sorted(all_q) != list(range(self._dimensions["nq"])) or sorted(all_v) != list(
      range(self._dimensions["nv"])
    ):
      raise ReplayCaptureError(
        "robot/board mapping must cover full qpos/qvel without overlap"
      )
    return mapping

  def _read_fields(self) -> dict[str, Any]:
    if set(self._raw.sim.expanded_fields) != set(self._field_names):
      raise ReplayCaptureError("expanded model field set changed during capture")
    result = {}
    for spec in self._field_specs:
      name = spec["name"]
      value = self._copy_world(getattr(self._raw.sim.model, name), name)
      if list(value.shape) != spec["shape"] or value.dtype.str != spec["dtype"]:
        raise ReplayCaptureError(f"expanded model field shape/dtype changed: {name}")
      result[name] = value
    return result

  def capture(self, control_step: int, physics_steps: int) -> None:
    if self._finished or self._sealed or self._capture_error is not None:
      raise ReplayCaptureError("capture is sealed, finished or faulted")
    try:
      control = _integer(control_step, "control_step")
      physics = _integer(physics_steps, "physics_steps")
      if control != len(self._control_steps) or control > self.max_control_steps:
        raise ReplayCaptureError(
          "capture requires initial frame zero and contiguous bounded steps"
        )
      if physics != control * self._substeps:
        raise ReplayCaptureError(
          "physics counter does not describe a completed control step"
        )
      if _integer(self._raw._sim_step_counter, "native physics counter") != physics:
        raise ReplayCaptureError(
          "native physics counter differs from captured completed step"
        )
      states, fields = self._read_states(), self._read_fields()
      for name, value in states.items():
        if value.dtype != self._dtypes[name]:
          raise ReplayCaptureError(f"state dtype changed: {name}")
      now = float(states["sim_time"])
      if now < 0 or (control and now <= float(self._states["sim_time"][-1])):
        raise ReplayCaptureError(
          "simulation time did not advance with the completed step"
        )
      # Commit only after every read/check succeeds; a failed read leaves a prefix.
      for name, value in states.items():
        self._states[name].append(value)
      for name, value in fields.items():
        changes = self._field_changes[name]
        if not changes or value.tobytes() != changes[-1][1].tobytes():
          changes.append((control, value))
      self._control_steps.append(control)
      self._physics_steps.append(physics)
    except Exception as error:
      self._capture_error = str(error)
      if isinstance(error, ReplayCaptureError):
        raise
      raise ReplayCaptureError(f"state capture failed: {error}") from error

  def seal(self) -> None:
    """Latch final native-state checks before raw.close; never mask trial errors."""
    if self._sealed:
      return
    self._sealed = True
    try:
      counter = _integer(self._raw._sim_step_counter, "native physics counter")
      self._seal_diagnostics["native_physics_counter_at_seal"] = counter
      if not self._physics_steps or counter != self._physics_steps[-1]:
        self._seal_errors.append(
          "native physics advanced beyond the last captured complete step"
        )
      if self._control_steps:
        current = self._read_states()
        if any(
          value.dtype != self._dtypes[name]
          or value.tobytes() != self._states[name][-1].tobytes()
          for name, value in current.items()
        ):
          self._seal_errors.append(
            "live state differs from the last captured complete step"
          )
        fields = self._read_fields()
        if any(
          value.tobytes() != self._field_changes[name][-1][1].tobytes()
          for name, value in fields.items()
        ):
          self._seal_errors.append(
            "live model fields differ from the last captured complete step"
          )
    except Exception as error:
      self._seal_errors.append(f"final native state read failed: {error}")
    finally:
      # finish must not even retain access to a closed native environment.
      self._raw = None

  def _completion_errors(self, trace: Path) -> tuple[list[str], dict[str, Any]]:
    errors = [self._capture_error] if self._capture_error is not None else []
    errors.extend(self._seal_errors)
    if not self._sealed:
      errors.append("capture was not sealed before environment closure")
    diagnostics: dict[str, Any] = {
      "captured_prefix": False,
      "sealed": self._sealed,
      **self._seal_diagnostics,
    }
    if not self._control_steps:
      errors.append("initial frame was not captured")
    try:
      records = [
        json.loads(line) for line in trace.read_text().splitlines() if line.strip()
      ]
      if not all(isinstance(row, dict) for row in records):
        raise ReplayCaptureError("trace rows must be JSON objects")
      incomplete = [row for row in records if row.get("incomplete_step", False)]
      complete = [row for row in records if not row.get("incomplete_step", False)]
      if incomplete:
        errors.append("trace contains incomplete control steps")
      steps = [_integer(row["control_step"], "trace control_step") for row in complete]
      if steps != self._control_steps[1:]:
        errors.append("completed trace steps do not match captured frames")
      for row in complete:
        if "physical_steps_attempted" in row:
          if (
            _integer(row["physical_steps_attempted"], "trace physics counter")
            != row["control_step"] * self._substeps
          ):
            errors.append("trace physics counter differs from completed control step")
      diagnostics.update(
        completed_trace_rows=len(complete), incomplete_trace_rows=len(incomplete)
      )
    except (OSError, ValueError, KeyError, TypeError) as error:
      errors.append(f"trace validation failed: {error}")
    diagnostics["captured_prefix"] = bool(errors and self._control_steps)
    return errors, diagnostics

  def finish(self, trace_path: Path, run_manifest_path: Path) -> dict[str, Any]:
    if self._finished:
      raise ReplayCaptureError("replay capture already finished")
    trace, manifest = Path(trace_path), Path(run_manifest_path)
    if self.directory.exists():
      raise ReplayCaptureError("replay directory already exists")
    trace_sha, manifest_sha = _sha(trace), _sha(manifest)
    if not isinstance(json.loads(manifest.read_text()), dict):
      raise ReplayCaptureError("run manifest must be a JSON object")
    errors, diagnostics = self._completion_errors(trace)
    np = self._np
    arrays = {
      name: np.stack(values)
      if values
      else np.empty((0, *self._shapes[name]), self._dtypes[name])
      for name, values in self._states.items()
    }
    arrays.update(
      control_step=np.asarray(self._control_steps, dtype=np.int64),
      physics_step=np.asarray(self._physics_steps, dtype=np.int64),
      control_time_s=np.asarray(self._control_steps, dtype=np.float64)
      * self.control_dt_s,
    )
    model_arrays = {}
    for spec in self._field_specs:
      changes = self._field_changes[spec["name"]]
      model_arrays[spec["frames_key"]] = np.asarray(
        [index for index, _ in changes], dtype=np.int64
      )
      model_arrays[spec["values_key"]] = (
        np.stack([value for _, value in changes])
        if changes
        else np.empty((0, *spec["shape"]), dtype=np.dtype(spec["dtype"]))
      )
    metadata = {
      "schema_version": 1,
      "format": "pupper_board_handoff_replay",
      "dimensions": self._dimensions,
      "frame_count": len(self._control_steps),
      "selected_world": 0,
      "control_dt_s": self.control_dt_s,
      "physics_dt_s": self._physics_dt_s,
      "physics_steps_per_control_step": self._substeps,
      "mujoco_version": self._mujoco.__version__,
      "byteorder": sys.byteorder,
      "state_specs": {
        name: {"shape": list(array.shape), "dtype": array.dtype.str}
        for name, array in arrays.items()
      },
      "expanded_fields": self._field_names,
      "model_field_specs": self._field_specs,
      "mapping": self._mapping,
      "input_provenance": self._provenance,
      "capture_complete": not errors,
      "capture_errors": errors,
      **diagnostics,
      "trace_sha256": trace_sha,
      "manifest_sha256": manifest_sha,
      "scope": "configuration and motion playback; not an exact continuation checkpoint",
    }
    self.directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
      prefix=".replay-", dir=self.directory.parent
    ) as temporary:
      staging = Path(temporary)
      self._mujoco.mj_saveModel(self._model, str(staging / "model.mjb"), None)
      # All arrays were restricted to numeric/bool dtypes, so none use pickle.
      np.savez_compressed(staging / "states.npz", **arrays)
      np.savez_compressed(staging / "model_fields.npz", **model_arrays)
      if _sha(trace) != trace_sha or _sha(manifest) != manifest_sha:
        raise ReplayCaptureError("trace or manifest changed during replay finalization")
      metadata["files"] = {
        name: _sha(staging / name)
        for name in ("model.mjb", "states.npz", "model_fields.npz")
      }
      metadata_path = staging / "replay.json"
      metadata_path.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
      metadata_sha = _sha(metadata_path)
      # Directory publication is last: no metadata advertises partial artifacts.
      if self.directory.exists():
        raise ReplayCaptureError("replay directory appeared during finalization")
      os.rename(staging, self.directory)
    self._finished = True
    return {
      "enabled": True,
      "capture_complete": not errors,
      "directory": "replay",
      "metadata_file": "replay/replay.json",
      "metadata_sha256": metadata_sha,
      "frame_count": len(self._control_steps),
    }
