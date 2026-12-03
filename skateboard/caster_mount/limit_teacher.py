"""Explicit BC-plus-encoder-limit teaching policy, never a learned export.

The frozen learned BC actor remains the base. A bounded correction uses only
the measured q/qdot channels already present in its 69-input observation. The
ordinary controller still owns fades, gains, motor delay and target clamping.
This teacher is an experiment/data source, not a qualified deployed actor.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class LimitTeacherConfig:
  margin_rad: float = 0.01
  lookahead_s: float = 0.06
  correction_gain: float = 2.0
  maximum_target_correction_rad: float = 0.05


CONFIG = LimitTeacherConfig()
KIND = "encoder_limit_teacher_not_learned"
COMPONENTS = [
  ("motion_command", 24),
  ("motion_anchor_ori_b", 6),
  ("base_ang_vel", 3),
  ("joint_pos_rel", 12),
  ("joint_vel_rel", 12),
  ("last_action", 12),
]


def encoder_limit_delta(
  q: np.ndarray,
  qd: np.ndarray,
  lower: np.ndarray,
  upper: np.ndarray,
) -> np.ndarray:
  """Predeclared symmetric inward target correction, in joint radians.

  The velocity term only anticipates motion toward a limit. Near-static joints
  receive no correction unless they are within the 0.01-rad interior margin.
  No limit, motor gain or reference angle is changed by this pure function.
  """
  q, qd, lower, upper = [np.asarray(x, dtype=np.float64) for x in (q, qd, lower, upper)]
  if q.shape != (12,) or any(x.shape != q.shape for x in (qd, lower, upper)):
    raise ValueError("twelve measured joints, velocities and bounds are required")
  if not all(np.isfinite(x).all() for x in (q, qd, lower, upper)):
    raise ValueError("nonfinite encoder observation or joint limits")
  if np.any(lower >= upper):
    raise ValueError("joint limits must have positive width")
  lo_distance = q - lower + CONFIG.lookahead_s * np.minimum(qd, 0.0)
  hi_distance = upper - q - CONFIG.lookahead_s * np.maximum(qd, 0.0)
  delta = CONFIG.correction_gain * (
    np.maximum(CONFIG.margin_rad - lo_distance, 0.0)
    - np.maximum(CONFIG.margin_rad - hi_distance, 0.0)
  )
  return np.clip(
    delta, -CONFIG.maximum_target_correction_rad, CONFIG.maximum_target_correction_rad
  )


class EncoderLimitTeacher:
  """Decorate the exact BC network while preserving its controller interface."""

  is_encoder_limit_teacher = True
  is_external_teacher = True

  def __init__(self, base: Any):
    if (base.width, base.history) != (69, 1) or list(base.components) != COMPONENTS:
      raise ValueError("encoder teacher requires the exact 69-input tracking actor")
    if getattr(base, "is_scripted_reference", False) or getattr(
      base, "is_external_teacher", False
    ):
      raise ValueError(
        "teacher base must be the learned BC export, not another teacher"
      )
    if not np.isfinite(base.scale) or base.scale <= 0:
      raise ValueError("invalid exported action scale")
    self._base = base
    self._samples: list[dict[str, np.ndarray]] = []

  def __getattr__(self, name: str) -> Any:
    return getattr(self._base, name)

  @property
  def sample_count(self) -> int:
    return len(self._samples)

  def __call__(self, observation: np.ndarray) -> np.ndarray:
    x = np.asarray(observation, dtype=np.float32)
    if x.shape != (69,) or not np.isfinite(x).all():
      raise ValueError("invalid 69-input encoder teacher observation")
    base_action = np.asarray(self._base(x), dtype=np.float32)
    if base_action.shape != (12,) or not np.isfinite(base_action).all():
      raise ValueError("invalid learned base action")
    measured_q = x[33:45].astype(np.float64) + self.default.astype(np.float64)
    delta = encoder_limit_delta(measured_q, x[45:57], self.lower, self.upper)
    # Correct the learned action, not the reference. Leave all ordinary
    # controller fade/clamp/last_action semantics outside this wrapper intact.
    action = base_action + (delta / self.scale).astype(np.float32)
    self._samples.append(
      {
        "observation": x.copy(),
        "base_raw_action": base_action.copy(),
        "teacher_raw_action": action.copy(),
        "delta_q": delta,
        "activation": delta != 0,
        "measured_q": measured_q,
        "measured_qd": x[45:57].copy(),
      }
    )
    return action

  def report(self) -> dict[str, Any]:
    delta = (
      np.stack([s["delta_q"] for s in self._samples])
      if self._samples
      else np.zeros((0, 12))
    )
    maximum = np.max(np.abs(delta), axis=0) if len(delta) else np.zeros(12)
    return {
      "kind": KIND,
      "qualified": False,
      "learned_goal_pass": False,
      "description": "frozen BC network plus external measured-q/qdot target correction",
      "parameters": asdict(CONFIG),
      "base_policy_sha256": self._base.sha256,
      "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
      "num_samples": self.sample_count,
      "base_network_evaluations": self.sample_count,
      "active_samples_per_joint": np.count_nonzero(delta, axis=0).tolist(),
      "samples_with_any_correction": int(np.count_nonzero(np.any(delta != 0, axis=1))),
      "maximum_abs_target_correction_rad_per_joint": maximum.tolist(),
      "maximum_abs_raw_action_correction": float(maximum.max() / self.scale),
      "observations_used": {"q": "obs[33:45] + default_joint_pos", "qd": "obs[45:57]"},
      "runtime_extra_board_inputs": False,
      "controller_fades_gains_and_clamps": "unchanged; correction precedes ordinary fade and clamp",
    }

  def save_dataset(self, path: Path) -> dict[str, Any]:
    path = Path(path)
    if path.exists():
      raise FileExistsError("preserve previous teacher data; choose a fresh output")
    path.parent.mkdir(parents=True, exist_ok=True)
    widths = {
      "observation": 69,
      "base_raw_action": 12,
      "teacher_raw_action": 12,
      "delta_q": 12,
      "activation": 12,
      "measured_q": 12,
      "measured_qd": 12,
    }
    arrays: dict[str, Any] = {
      name: np.stack([s[name] for s in self._samples])
      if self._samples
      else np.zeros((0, width), dtype=bool if name == "activation" else np.float32)
      for name, width in widths.items()
    }
    np.savez_compressed(path, **arrays)
    return {
      "path": str(path),
      "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
      "rows": self.sample_count,
      "kind": KIND,
      "row_alignment": "controller trace teacher_sample_index refers to these inference rows",
    }
