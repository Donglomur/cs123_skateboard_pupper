"""Exact recorded model-field restoration around an all-world constant rebuild.

This helper performs no model loading, forward kinematics or physics itself.
The caller supplies the simulator's normal constant-rebuild callback. That
callback can overwrite all worlds; selected bank rows and unselected live rows
are restored afterward without replacing graph-captured storage addresses.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
from skateboard.caster_mount.robust_restore_metadata import validate_restore_metadata

DERIVED_FIELDS = frozenset(
  {
    "actuator_acc0",
    "body_invweight0",
    "body_subtreemass",
    "dof_invweight0",
    "tendon_invweight0",
    "tendon_length0",
  }
)
EQUALITY_STATIC_FIELDS = (
  "eq_type",
  "eq_obj1id",
  "eq_obj2id",
  "eq_objtype",
  "eq_active0",
)
EQUALITY_PARAMETER_WIDTHS = {"eq_data": 11, "eq_solref": 2, "eq_solimp": 5}


def restore_unique_storage(live: Any, before: torch.Tensor) -> None:
  """Restore existing storage once per location, including broadcast bridges.

  A TorchArray can expose one backing world through a zero-stride expanded
  view. Never write the expanded view wholesale or replace the captured array.
  Other internally overlapping layouts are outside this rollback contract.
  """
  current = live[:]
  if torch.equal(current, before):
    return
  if (
    current.shape != before.shape
    or current.dtype != before.dtype
    or current.device != before.device
  ):
    raise ValueError("Rollback snapshot layout differs from live storage")
  index = tuple(
    slice(0, 1) if size > 1 and stride == 0 else slice(None)
    for size, stride in zip(current.shape, current.stride(), strict=True)
  )
  unique_before = before[index]
  if not torch.equal(before, unique_before.expand_as(before)):
    raise ValueError("Rollback snapshot is not constant on broadcast axes")
  unique_live = current[index]
  if unique_live.numel() and int(torch._debug_has_internal_overlap(unique_live)) != 0:
    raise ValueError("Unsupported nonbroadcast overlapping rollback storage")
  # Use the proxy setter so a CUDA bridge retains its original stream handling.
  live[index] = unique_before


class RecordedModelRestorer:
  """Cache only verified bank fields and an explicit per-world statistic origin."""

  def __init__(
    self,
    metadata: Mapping[str, Any],
    model_fields: Sequence[str],
    *,
    num_envs: int,
    device: Any,
  ):
    self.metadata = metadata
    self._metadata_snapshot = copy.deepcopy(dict(metadata))
    self.fields = tuple(model_fields)
    self.receipt = validate_restore_metadata(metadata, self.fields, strict=True)
    self.num_envs = num_envs
    self.world_names = list(
      dict.fromkeys(entry["source_name"] for entry in metadata["entries"])
    )
    self.bank_world_ids = torch.tensor(
      [self.world_names.index(entry["source_name"]) for entry in metadata["entries"]],
      dtype=torch.long,
      device=device,
    )
    means = self.receipt["sources"]
    self.pinned_stat_by_entry = torch.tensor(
      [
        float(means[entry["source_name"]]["meaninertia_float32"])
        if means[entry["source_name"]]["meaninertia_float32"] is not None
        else float("nan")
        for entry in metadata["entries"]
      ],
      dtype=torch.float32,
      device=device,
    )
    self.qpos0_by_entry = torch.tensor(
      [
        means[entry["source_name"]]["source_qpos0_float32"]
        for entry in metadata["entries"]
      ],
      dtype=torch.float32,
      device=device,
    )
    self.neq = self.receipt["model_scope"]["neq"]
    first_equality = means[self.world_names[0]]["source_equality"]
    self.equality_names = first_equality["eq_names"]
    self.equality_joint_names = first_equality["joint_names"]
    if any(
      any(
        source["source_equality"][key] != first_equality[key]
        for key in (*EQUALITY_STATIC_FIELDS, "eq_names", "joint_names")
      )
      for source in means.values()
    ):
      raise ValueError(
        "Strict bank worlds must share pinned static equality identities"
      )
    self.equality_static = {
      key: torch.tensor(
        first_equality[key],
        dtype=torch.bool if key == "eq_active0" else torch.int32,
        device=device,
      )
      for key in EQUALITY_STATIC_FIELDS
    }
    self.equality_parameters_by_entry = {
      key: torch.tensor(
        [
          means[entry["source_name"]]["source_equality"][key]
          for entry in metadata["entries"]
        ],
        dtype=torch.float32,
        device=device,
      ).reshape(len(self.bank_world_ids), self.neq, width)
      for key, width in EQUALITY_PARAMETER_WIDTHS.items()
    }
    self.restored_world_ids = torch.full(
      (num_envs,), -1, dtype=torch.long, device=device
    )
    self.restored_meaninertia = torch.full(
      (num_envs,), float("nan"), dtype=torch.float32, device=device
    )

  def _equality_storage(
    self, model: Any, model_scope: Any, env_ids: torch.Tensor, entry_ids: torch.Tensor
  ) -> dict[str, Any]:
    if self.neq:
      names = bytes(model_scope.names)
      actual_names = [
        names[int(model_scope.name_eqadr[i]) :].split(b"\0", 1)[0].decode("utf-8")
        for i in range(self.neq)
      ]
      if actual_names != self.equality_names:
        raise ValueError("Live equality names differ from pinned source model")
      actual_joint_names = [
        [
          names[int(model_scope.name_jntadr[int(getattr(model_scope, key)[i])]) :]
          .split(b"\0", 1)[0]
          .decode("utf-8")
          for key in ("eq_obj1id", "eq_obj2id")
        ]
        for i in range(self.neq)
      ]
      if actual_joint_names != self.equality_joint_names:
        raise ValueError(
          "Live equality joint identities differ from pinned source model"
        )
    storage: dict[str, Any] = {}
    for name, expected in self.equality_static.items():
      live = getattr(model, name)
      if (
        live.shape != (self.neq,)
        or live.dtype != expected.dtype
        or live.device != expected.device
        or not torch.equal(live[:], expected)
      ):
        raise ValueError(
          f"Live equality field differs from pinned JOINT constraints: {name}"
        )
      source = torch.as_tensor(getattr(model_scope, name), device=expected.device)
      if source.shape != expected.shape or not torch.equal(source, expected):
        raise ValueError(f"Compiled template equality field differs: {name}")
      storage[name] = live
    for key, width in EQUALITY_PARAMETER_WIDTHS.items():
      data = getattr(model, key)
      if (
        data.shape not in {(1, self.neq, width), (self.num_envs, self.neq, width)}
        or data.dtype != torch.float32
        or data.device != env_ids.device
      ):
        raise ValueError(
          f"Live equality layout differs from pinned JOINT constraints: {key}"
        )
      selected = (
        data[0].expand(len(env_ids), -1, -1) if data.shape[0] == 1 else data[env_ids]
      )
      if not torch.equal(selected, self.equality_parameters_by_entry[key][entry_ids]):
        raise ValueError(
          f"Live JOINT equality parameter differs from pinned source: {key}"
        )
      storage[key] = data
    return storage

  @torch.inference_mode()
  def restore(
    self,
    model: Any,
    model_scope: Any,
    bank: Mapping[str, torch.Tensor],
    env_ids: torch.Tensor,
    entry_ids: torch.Tensor,
    *,
    recompute: Callable[[], None],
  ) -> dict[str, Any]:
    """Restore all 17 authoritative fields, preserving nonreset live gains/stat."""
    # Validate provenance/scope and every storage shape before any mutation.
    if (
      self.metadata != self._metadata_snapshot
      or validate_restore_metadata(self.metadata, self.fields, strict=True)
      != self.receipt
    ):
      raise ValueError("Recorded restore metadata changed after initialization")
    if getattr(model_scope, "neq", None) != self.neq:
      raise ValueError("Live equality count differs from strict recorded metadata")
    for key in ("ntendon", "nflex"):
      if getattr(model_scope, key, None) != 0:
        raise ValueError(f"Strict recorded restore requires zero {key}")
    if (
      env_ids.ndim != 1
      or env_ids.dtype != torch.long
      or entry_ids.shape != env_ids.shape
      or entry_ids.dtype != torch.long
      or env_ids.device != self.bank_world_ids.device
      or entry_ids.device != env_ids.device
    ):
      raise ValueError("Invalid strict restore row shape/dtype/device")
    if (
      len(torch.unique(env_ids)) != len(env_ids)
      or (env_ids < 0).any()
      or (env_ids >= self.num_envs).any()
      or (entry_ids < 0).any()
      or (entry_ids >= len(self.bank_world_ids)).any()
    ):
      raise ValueError("Invalid strict restore environment or bank row")
    qpos0 = model.qpos0
    if (
      qpos0.dtype != torch.float32
      or qpos0.device != env_ids.device
      or qpos0.shape
      not in {
        (1, self.qpos0_by_entry.shape[1]),
        (self.num_envs, self.qpos0_by_entry.shape[1]),
      }
    ):
      raise ValueError("Strict restore requires recorded float32 qpos0 layout")
    selected_qpos0 = (
      qpos0[0].expand(len(env_ids), -1) if qpos0.shape[0] == 1 else qpos0[env_ids]
    )
    if not torch.equal(selected_qpos0, self.qpos0_by_entry[entry_ids]):
      raise ValueError("Live qpos0 differs from the pinned source template")
    equality_storage = self._equality_storage(model, model_scope, env_ids, entry_ids)
    stat = model.stat.meaninertia
    if (
      stat.shape != (self.num_envs,)
      or stat.dtype != torch.float32
      or stat.device != env_ids.device
      or not torch.isfinite(stat).all()
      or (stat <= 0).any()
    ):
      raise ValueError(
        "Strict restore requires finite positive per-world float32 meaninertia"
      )
    fields: dict[str, Any] = {}
    for name in self.fields:
      live, recorded = getattr(model, name), bank["model__" + name]
      if (
        live.shape != (self.num_envs, *recorded.shape[1:])
        or recorded.shape[0] != len(self.bank_world_ids)
        or live.dtype != recorded.dtype
        or live.dtype != torch.float32
        or live.device != env_ids.device
        or recorded.device != env_ids.device
        or not torch.isfinite(recorded).all()
      ):
        raise ValueError(f"Strict model field layout/dtype/content differs: {name}")
      fields[name] = live
    if not len(env_ids):
      return {
        "strict_recorded_restore": True,
        "recomputed": False,
        "changed_rows": 0,
        "restored_rows": 0,
        "preserved_live_rows": self.num_envs,
      }
    world_ids = self.bank_world_ids[entry_ids]
    expected_stat = torch.where(
      torch.isfinite(self.pinned_stat_by_entry[entry_ids]),
      self.pinned_stat_by_entry[entry_ids],
      self.restored_meaninertia[env_ids],
    )
    faithful = (
      (self.restored_world_ids[env_ids] == world_ids)
      & torch.isfinite(expected_stat)
      & (stat[env_ids] == expected_stat)
    )
    for name, live in fields.items():
      faithful &= (
        (live[env_ids] == bank["model__" + name][entry_ids])
        .reshape(len(env_ids), -1)
        .all(dim=1)
      )
    changed = ~faithful
    changed_envs, changed_entries = env_ids[changed], entry_ids[changed]
    did_recompute = bool(changed.any())
    if did_recompute:
      # Snapshot LIVE values, including any gains changed since the bank reset.
      # No template/bank substitution is allowed for worlds outside env_ids.
      before = {name: live.clone() for name, live in fields.items()}
      before_stat = stat.clone()
      before_qpos0 = qpos0.clone()
      before_equality = {name: live.clone() for name, live in equality_storage.items()}
      try:
        for name, live in fields.items():
          if name not in DERIVED_FIELDS:
            live[changed_envs] = bank["model__" + name][changed_entries]
        recompute()
        if not torch.equal(qpos0[:], before_qpos0) or any(
          not torch.equal(live[:], before_equality[name])
          for name, live in equality_storage.items()
        ):
          raise ValueError(
            "Constant rebuild changed pinned qpos0 or JOINT equality data"
          )
        rebuilt_stat = stat[env_ids].clone()
        reconstructed = ~torch.isfinite(self.pinned_stat_by_entry[entry_ids]) & changed
        if (
          not torch.isfinite(rebuilt_stat[reconstructed]).all()
          or (rebuilt_stat[reconstructed] <= 0).any()
        ):
          raise ValueError("Reconstructed prepared meaninertia is not finite positive")
        desired_stat = torch.where(changed, rebuilt_stat, expected_stat)
        desired_stat = torch.where(
          torch.isfinite(self.pinned_stat_by_entry[entry_ids]),
          self.pinned_stat_by_entry[entry_ids],
          desired_stat,
        )
      finally:
        # Roll back these tracked model arrays if recompute raises. This is not
        # a claim to restore arbitrary simulator data or callback side effects.
        # Keep graph aliases intact by writing existing storage in place.
        for name, live in fields.items():
          restore_unique_storage(live, before[name])
        restore_unique_storage(stat, before_stat)
        restore_unique_storage(qpos0, before_qpos0)
        for name, live in equality_storage.items():
          restore_unique_storage(live, before_equality[name])
    else:
      desired_stat = expected_stat
    # All selected rows are authoritative, including same-world cached resets.
    for name, live in fields.items():
      live[env_ids] = bank["model__" + name][entry_ids]
    stat[env_ids] = desired_stat
    self.restored_world_ids[env_ids] = world_ids
    self.restored_meaninertia[env_ids] = desired_stat
    return {
      "strict_recorded_restore": True,
      "recomputed": did_recompute,
      "changed_rows": len(changed_envs),
      "restored_rows": len(env_ids),
      "preserved_live_rows": self.num_envs - len(env_ids),
      "cached_rows": int(faithful.sum().item()),
      "stat_origins": {
        self.metadata["entries"][i]["source_name"]: self.receipt["sources"][
          self.metadata["entries"][i]["source_name"]
        ]["origin"]
        for i in entry_ids.tolist()
      },
      "bitwise_continuation_claim": False,
    }
