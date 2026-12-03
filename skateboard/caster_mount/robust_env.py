"""Paired-state robustness training with the stock mount clock and strict gates.

This is a training environment, not independent controller qualification. The
actor still sees only the ordinary 69 reference/IMU/encoder/action inputs.
Recorded board/model state is used for reset, rewards and the critic only.
Hard joints, finite dynamics and torque are measured each physics substep;
shell contact, tilt and loaded-foot readiness are measured each control step.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch
from skateboard.caster_mount.metrics import CRITERIA

CONTROL_HZ = 52
PHYSICS_HZ = 520
REFERENCE_FPS = 50
MOTION_SECONDS = 15
HOLD_START_TICK = MOTION_SECONDS * CONTROL_HZ
END_TICK = (MOTION_SECONDS + 3) * CONTROL_HZ
HOLD_TICKS = math.ceil(CRITERIA.minimum_hold_s * CONTROL_HZ)
READY_TICKS = math.ceil(CRITERIA.terminal_ready_dwell_s * CONTROL_HZ)
CONTRACT = "caster_paired_robust_env_v1"
BASE_POLICY_SHA256 = "176dd31ecd9d8c8211b3a9351dc18a3d7deae7c00c31cd690297f3da7e6fbbf2"
ACTOR_TERMS = (
  "command",
  "motion_anchor_ori_b",
  "base_ang_vel",
  "joint_pos",
  "joint_vel",
  "actions",
)


def strict_readiness(metrics: dict[str, torch.Tensor]) -> torch.Tensor:
  """Device-native copy of the independent qualification readiness bounds."""
  c, m = CRITERIA, metrics
  return (
    m["deck_contacts"].all(dim=1)
    & m["ground_contacts"].all(dim=1)
    & (m["yaw_error"].abs() < c.maximum_mount_yaw_rad)
    & (m["offset_error"][:, 0].abs() < c.maximum_mount_x_m)
    & (m["offset_error"][:, 1].abs() < c.maximum_mount_y_m)
    & (m["joint_rms"] < c.maximum_mount_joint_rms_rad)
    & (m["body_tilt"].abs().amax(dim=1) < c.maximum_mount_tilt_rad)
    & (m["robot_speed"] < c.maximum_robot_speed_mps)
    & (m["board_speed"] < c.maximum_board_speed_mps)
    & (m["robot_angular_speed"] < c.maximum_angular_speed_radps)
    & (m["board_angular_speed"] < c.maximum_angular_speed_radps)
    & ~m["body_collision"].bool()
  )


class EpisodeEvidence:
  """Per-row physical evidence; resetting one episode never clears another."""

  physics_samples: torch.Tensor
  saturated_samples: torch.Tensor
  controls: torch.Tensor
  hold_ticks: torch.Tensor
  ready_ticks: torch.Tensor
  joint_limit: torch.Tensor
  nonfinite: torch.Tensor
  shell: torch.Tensor
  tilt: torch.Tensor
  failed: torch.Tensor
  finished: torch.Tensor
  success: torch.Tensor
  accounted: torch.Tensor

  def __init__(self, num_envs: int, device: str | torch.device):
    if num_envs < 1:
      raise ValueError("positive environment count required")
    # Ordinary mutable buffers also work if a caller constructs under inference.
    with torch.inference_mode(False):
      for name in (
        "physics_samples",
        "saturated_samples",
        "controls",
        "hold_ticks",
        "ready_ticks",
      ):
        setattr(self, name, torch.zeros(num_envs, dtype=torch.long, device=device))
      for name in (
        "joint_limit",
        "nonfinite",
        "shell",
        "tilt",
        "failed",
        "finished",
        "success",
        "accounted",
      ):
        setattr(self, name, torch.zeros(num_envs, dtype=torch.bool, device=device))
    self._buffer_names = (
      "physics_samples",
      "saturated_samples",
      "controls",
      "hold_ticks",
      "ready_ticks",
      "joint_limit",
      "nonfinite",
      "shell",
      "tilt",
      "failed",
      "finished",
      "success",
      "accounted",
    )

  @torch.inference_mode()
  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    indices = slice(None) if env_ids is None else env_ids
    for name in self._buffer_names:
      getattr(self, name)[indices] = 0

  @torch.inference_mode()
  def physics(
    self,
    *,
    q: torch.Tensor,
    dq: torch.Tensor,
    limits: torch.Tensor,
    force: torch.Tensor,
    qpos: torch.Tensor,
    qvel: torch.Tensor,
  ) -> None:
    from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import PUPPER_EFFORT_LIMIT

    finite = (
      torch.isfinite(qpos).all(dim=1)
      & torch.isfinite(qvel).all(dim=1)
      & torch.isfinite(q).all(dim=1)
      & torch.isfinite(dq).all(dim=1)
      & torch.isfinite(force).all(dim=1)
    )
    self.nonfinite |= ~finite
    self.joint_limit |= (
      (q < limits[..., 0] - CRITERIA.joint_limit_tolerance_rad)
      | (q > limits[..., 1] + CRITERIA.joint_limit_tolerance_rad)
    ).any(dim=1)
    use = force.abs().amax(dim=1) / PUPPER_EFFORT_LIMIT
    self.saturated_samples += use >= CRITERIA.torque_saturation_threshold
    self.physics_samples += 1

  @torch.inference_mode()
  def control(
    self,
    reference_ticks: torch.Tensor,
    metrics: dict[str, torch.Tensor],
    robot_tilt: torch.Tensor,
    board_tilt: torch.Tensor,
  ) -> None:
    """Observe after physics, before the command clock advances by one tick.

    A frame0 episode has 936 actions; a 3s suffix has 780. Actions at ticks
    780..935 apply the final frame, giving exactly156 held controls. Success
    requires the last78 of those controls to be continuously ready.
    """
    self.controls += 1
    finite = torch.isfinite(robot_tilt).all(dim=1) & torch.isfinite(board_tilt).all(
      dim=1
    )
    for value in metrics.values():
      if value.is_floating_point():
        finite &= torch.isfinite(value).reshape(len(finite), -1).all(dim=1)
    self.nonfinite |= ~finite
    self.shell |= metrics["body_collision"].bool()
    self.tilt |= (robot_tilt.abs().amax(dim=1) > CRITERIA.maximum_robot_tilt_rad) | (
      board_tilt.abs().amax(dim=1) > CRITERIA.maximum_board_tilt_rad
    )
    fatal = self.joint_limit | self.nonfinite | self.shell | self.tilt
    holding = reference_ticks >= HOLD_START_TICK
    ready = strict_readiness(metrics) & ~fatal
    self.hold_ticks += holding
    self.ready_ticks.copy_(torch.where(holding & ready, self.ready_ticks + 1, 0))
    self.finished.copy_(reference_ticks + 1 >= END_TICK)
    saturation_ok = self.saturated_samples <= (
      CRITERIA.maximum_saturated_fraction * self.physics_samples
    )
    self.success.copy_(
      self.finished
      & ~fatal
      & (self.physics_samples > 0)
      & saturation_ok
      & (self.hold_ticks >= HOLD_TICKS)
      & (self.ready_ticks >= READY_TICKS)
    )
    # Saturation and missing readiness are judged at the whole-episode end;
    # an early transient fraction >5% may recover without changing the bound.
    self.failed.copy_(fatal | (self.finished & ~self.success))


class TrainingMonitor(EpisodeEvidence):
  """Use the framework's pre-reset termination boundary without extra physics.

  At this boundary derived body/contact quantities have the framework's
  documented one-physics-substep staleness. This is a training-gate
  approximation; independent controller qualification samples after forward().
  Direct q/qd/force/nonfinite monitoring remains per actual physics substep.
  """

  def __init__(self, env: Any):
    super().__init__(env.num_envs, env.device)
    self.env = env
    self.last_control_step = -1
    self.metrics: dict[str, torch.Tensor] = {}
    from skateboard.caster_mount.robust_margin import (
      REWARD_NAME,
      PhysicsMarginAccumulator,
    )

    self.margin = (
      PhysicsMarginAccumulator(
        env.num_envs, env.device, substeps_per_control=env.cfg.decimation
      )
      if REWARD_NAME in env.cfg.rewards
      else None
    )
    self.deck_ids, _ = env.scene["board"].find_bodies("deck")
    original_step = env.sim.step

    @torch.inference_mode()
    def monitored_step() -> None:
      original_step()
      robot = env.scene["robot"]
      self.physics(
        q=robot.data.joint_pos,
        dq=robot.data.joint_vel,
        limits=robot.data.joint_pos_limits,
        force=robot.data.actuator_force,
        qpos=env.sim.data.qpos,
        qvel=env.sim.data.qvel,
      )
      if self.margin is not None:
        self.margin.observe(
          env.common_step_counter,
          q=robot.data.joint_pos,
          qd=robot.data.joint_vel,
          limits=robot.data.joint_pos_limits,
        )

    env.sim.step = monitored_step

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    if self.margin is not None:
      self.margin.reset(env_ids)

  @torch.inference_mode()
  def update(self) -> None:
    if self.last_control_step == self.env.common_step_counter:
      return
    from mjlab.tasks.pupper_skate.mdp.mount import mount_metrics
    from mjlab.utils.lab_api.math import euler_xyz_from_quat

    env = self.env
    self.metrics = mount_metrics(env)
    robot, board = env.scene["robot"], env.scene["board"]
    robot_rp = torch.stack(euler_xyz_from_quat(robot.data.root_link_quat_w)[:2], dim=1)
    deck_rp = euler_xyz_from_quat(board.data.body_link_quat_w[:, self.deck_ids[0]])[:2]
    chassis_rp = euler_xyz_from_quat(board.data.root_link_quat_w)[:2]
    board_rp = torch.stack((*deck_rp, *chassis_rp), dim=1)
    command = env.command_manager.get_term("motion")
    self.control(command.reference_control_ticks, self.metrics, robot_rp, board_rp)
    self.last_control_step = env.common_step_counter


def _monitor(env: Any) -> TrainingMonitor:
  if not hasattr(env, "_caster_robust_monitor"):
    env._caster_robust_monitor = TrainingMonitor(env)
  return env._caster_robust_monitor


def anticipatory_joint_margin(env: Any) -> torch.Tensor:
  """Unweighted current-control cost; RewardManager applies -5 and dt once."""
  margin = _monitor(env).margin
  if margin is None:
    raise RuntimeError("anticipatory joint margin is enabled only by goal_reverse_v2")
  return margin.value(env.common_step_counter - 1)


class StrictMountFailure:
  """Install physics monitoring before the first environment step."""

  def __init__(self, cfg: Any, env: Any):
    del cfg
    self.monitor = _monitor(env)

  def __call__(self, env: Any) -> torch.Tensor:
    del env
    self.monitor.update()
    return self.monitor.failed

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    # Curriculum.compute consumes the completed record before command reset;
    # TerminationManager.reset runs afterwards and clears selected rows here.
    self.monitor.reset(env_ids)


def strict_mount_complete(env: Any) -> torch.Tensor:
  monitor = _monitor(env)
  monitor.update()
  return monitor.success


def _curriculum(env: Any):
  from skateboard.caster_mount.robust_curriculum import ReverseStartCurriculum

  if not hasattr(env, "_caster_reverse_curriculum"):
    command = env.command_manager.get_term("motion")
    env._caster_reverse_curriculum = ReverseStartCurriculum(
      command.bank_metadata, env.num_envs
    )
    env._caster_robust_interrupted = 0
  return env._caster_reverse_curriculum


def select_robust_entries(command: Any, env_ids: torch.Tensor) -> torch.Tensor:
  return _curriculum(command._env).select(env_ids)


def consume_completed_episodes(
  env: Any, env_ids: torch.Tensor | slice
) -> dict[str, float]:
  """Called before resets; incomplete/manual-reset episodes cannot promote."""
  curriculum = _curriculum(env)
  monitor = _monitor(env)
  ids = torch.arange(env.num_envs, device=env.device)[env_ids]
  done = (
    (monitor.failed | monitor.finished) & (monitor.controls > 0) & ~monitor.accounted
  )
  completed = ids[done[ids]]
  if len(completed):
    command = env.command_manager.get_term("motion")
    curriculum.observe(
      command.selected_entry_ids[completed],
      monitor.success[completed],
      env_ids=completed,
    )
    monitor.accounted[completed] = True
  partial = (monitor.controls[ids] > 0) & ~done[ids] & ~monitor.accounted[ids]
  env._caster_robust_interrupted += int(partial.sum().item())
  return {"prepared_start_s": float(curriculum.prepared_start_elapsed_s)}


def get_curriculum_state(env: Any) -> dict[str, Any]:
  monitor = _monitor(env)
  partial = (monitor.controls > 0) & ~(monitor.failed | monitor.finished)
  return {
    "contract": CONTRACT,
    "curriculum": _curriculum(env).state_dict(),
    "interrupted_episodes": int(env._caster_robust_interrupted),
    "partial_episodes_at_checkpoint": int(partial.sum().item()),
    "resume_semantics": "fresh paired-bank episodes; incomplete physics/rollouts are not resumed or counted as success",
  }


def set_curriculum_state(env: Any, state: dict[str, Any]) -> None:
  if state.get("contract") != CONTRACT:
    raise ValueError("different robustness environment checkpoint contract")
  for key in ("interrupted_episodes", "partial_episodes_at_checkpoint"):
    if type(state.get(key)) is not int or state[key] < 0:
      raise ValueError(f"invalid {key}")
  _curriculum(env).load_state_dict(state["curriculum"])
  env._caster_robust_interrupted = (
    state["interrupted_episodes"] + state["partial_episodes_at_checkpoint"]
  )


def deck_feet_on_time(env: Any) -> torch.Tensor:
  from mjlab.tasks.tracking.config.pupper.skate_mount_residual_env_cfg import (
    BACK_LEFT_DOWN_S,
    FRONT_LEFT_DOWN_S,
  )

  monitor = _monitor(env)
  monitor.update()
  t = env.command_manager.get_term("motion").reference_elapsed_s
  due = torch.stack((t >= FRONT_LEFT_DOWN_S, t >= BACK_LEFT_DOWN_S), dim=1)
  return (due & monitor.metrics["deck_contacts"]).float().mean(dim=1)


def mount_settled(env: Any) -> torch.Tensor:
  from mjlab.tasks.tracking.config.pupper import (
    skate_mount_residual_env_cfg as upstream,
  )

  monitor = _monitor(env)
  monitor.update()
  m = monitor.metrics
  feet = (
    torch.cat((m["deck_contacts"], m["ground_contacts"]), dim=1).float().mean(dim=1)
  )
  offset = (m["offset_error"].norm(dim=1) / upstream.SETTLED_OFFSET_STD).square()
  yaw = (m["yaw_error"] / upstream.SETTLED_YAW_STD).square()
  tilt = (m["body_tilt"].abs().amax(dim=1) / upstream.SETTLED_TILT_STD).square()
  active = (
    env.command_manager.get_term("motion").reference_elapsed_s
    >= upstream.BACK_LEFT_DOWN_S
  )
  return feet * torch.exp(-offset - yaw - tilt) * active.float()


def mounted_strict(env: Any) -> torch.Tensor:
  from mjlab.tasks.tracking.config.pupper.tricks.skate_mount import SETTLE_S

  monitor = _monitor(env)
  monitor.update()
  active = env.command_manager.get_term("motion").reference_elapsed_s >= SETTLE_S
  return (strict_readiness(monitor.metrics) & active & ~monitor.failed).float()


def configure_stock_target_clip(cfg: Any) -> dict[str, tuple[float, float]]:
  """Clip encoder commands exactly as the qualified stock controller does.

  BaseAction preserves raw previous actions, then scales/offsets/clips the
  encoder command. JointPositionAction.apply_actions subtracts encoder bias
  exactly once before the physical motor delay; no extra wrapper is needed.
  """
  from skateboard.caster_mount.prepared_entry import JOINT_NAMES

  path = (
    Path(__file__).resolve().parents[1]
    / "policies/skate_mount_caster_residual_v2_policy.json"
  )
  raw = path.read_bytes()
  if hashlib.sha256(raw).hexdigest() != BASE_POLICY_SHA256:
    raise ValueError("qualified base policy changed before target-clip configuration")
  policy = json.loads(raw)
  limits = dict(
    zip(
      JOINT_NAMES,
      zip(policy["joint_lower_limits"], policy["joint_upper_limits"], strict=True),
      strict=True,
    )
  )
  action = cfg.actions["joint_pos"]
  if float(action.scale) != policy["action_scale"] or not action.use_default_offset:
    raise ValueError(
      "robust training changed the qualified action scale/default offset"
    )
  action.clip = limits
  return limits


def configure_robust_env(
  cfg: Any,
  bank_path: Path,
  *,
  recipe: str = "paired_v1",
  require_strict_restore: bool = False,
) -> dict[str, Any]:
  """Configure the selected paired-state pilot, with no ambient reset DR."""
  from skateboard.caster_mount.robust_entry import configure_robust_entry
  from skateboard.caster_mount.robust_margin import (
    REWARD_NAME,
    REWARD_WEIGHT,
    margin_contract,
  )

  from mjlab.managers.curriculum_manager import CurriculumTermCfg
  from mjlab.managers.observation_manager import ObservationTermCfg
  from mjlab.managers.reward_manager import RewardTermCfg
  from mjlab.managers.termination_manager import TerminationTermCfg
  from mjlab.tasks.pupper_skate.mdp import mount
  from mjlab.tasks.tracking.config.pupper import (
    skate_mount_residual_env_cfg as upstream,
  )

  if recipe not in ("paired_v1", "goal_reverse_v2", "partial_reverse_v1"):
    raise ValueError("unknown robustness environment recipe")
  if type(require_strict_restore) is not bool:
    raise ValueError("require_strict_restore must be boolean")
  if tuple(cfg.observations["actor"].terms) != ACTOR_TERMS:
    raise ValueError("robust mount requires the unchanged ordered69-input actor")
  cfg.sim.mujoco.timestep = 1 / PHYSICS_HZ
  cfg.decimation = PHYSICS_HZ // CONTROL_HZ
  articulation = cfg.scene.entities["robot"].articulation
  if articulation is None:
    raise ValueError("robot articulation required")
  cfg.scene.entities["robot"].articulation = dataclasses.replace(
    articulation,
    actuators=tuple(
      dataclasses.replace(a, delay_min_lag=8, delay_max_lag=8)
      for a in articulation.actuators
    ),
  )
  # Match the qualified controller's current ideal IMU. Additional sensor
  # noise/delay is a later explicit distribution expansion, not this pilot.
  actor = cfg.observations["actor"]
  actor.enable_corruption = False
  actor.history_length = None
  for term in actor.terms.values():
    term.noise = None
    term.delay_min_lag = term.delay_max_lag = 0
    term.history_length = 0
  cfg.observations["critic"].terms["mount_state"] = ObservationTermCfg(
    func=mount.mount_observations
  )
  if recipe == "partial_reverse_v1" or require_strict_restore:
    receipt = configure_robust_entry(
      cfg,
      Path(bank_path),
      selector=select_robust_entries,
      require_strict_restore=True,
    )
  else:
    receipt = configure_robust_entry(
      cfg, Path(bank_path), selector=select_robust_entries
    )
  partial_bank = receipt.get("contract") == "caster_partial_reverse_entry_v1"
  if partial_bank != (recipe == "partial_reverse_v1"):
    raise ValueError(
      "Partial capture banks require the explicit partial_reverse_v1 recipe"
    )
  if partial_bank and not receipt.get("restore_semantics", {}).get(
    "strict_recorded_restore"
  ):
    raise ValueError("Partial capture banks require strict recorded model restoration")
  target_limits = configure_stock_target_clip(cfg)
  cfg.auto_reset = True
  cfg.is_finite_horizon = True
  cfg.episode_length_s = END_TICK / CONTROL_HZ
  cfg.curriculum = {"reverse_entry": CurriculumTermCfg(func=consume_completed_episodes)}
  # Both outcomes are terminal, not timeouts bootstrapped through fresh reset.
  cfg.terminations = {
    "strict_mount_failure": TerminationTermCfg(func=StrictMountFailure),
    "strict_mount_complete": TerminationTermCfg(func=strict_mount_complete),
  }
  for name in upstream._TRACKING_TERMS:
    cfg.rewards[name].weight *= upstream.TRACKING_SCALE
  cfg.rewards.pop("playback_deviation", None)
  cfg.rewards["deck_feet_on_time"] = RewardTermCfg(
    func=deck_feet_on_time, weight=upstream.DECK_FEET_WEIGHT
  )
  cfg.rewards["board_path"] = RewardTermCfg(
    func=upstream.board_path,
    weight=upstream.BOARD_PATH_WEIGHT,
    params={"yaw_arm": upstream.BOARD_YAW_ARM},
  )
  cfg.rewards["mount_settled"] = RewardTermCfg(
    func=mount_settled, weight=upstream.SETTLED_WEIGHT
  )
  cfg.rewards["mounted"] = RewardTermCfg(
    func=mounted_strict, weight=upstream.MOUNTED_WEIGHT
  )
  if recipe in ("goal_reverse_v2", "partial_reverse_v1"):
    if not cfg.scale_rewards_by_dt:
      raise ValueError("v2 physical-margin reward requires control-dt reward scaling")
    cfg.rewards[REWARD_NAME] = RewardTermCfg(
      func=anticipatory_joint_margin, weight=REWARD_WEIGHT
    )
  result = {
    "contract": CONTRACT,
    "bank": receipt,
    "control_hz": CONTROL_HZ,
    "physics_hz": PHYSICS_HZ,
    "reference_fps": REFERENCE_FPS,
    "reference_sampling": "integer_tick*50//52, clamped to750; no interpolation",
    "end_reference_tick": END_TICK,
    "hold_start_reference_tick": HOLD_START_TICK,
    "hold_controls": HOLD_TICKS,
    "terminal_ready_controls": READY_TICKS,
    "episode_end": "strict success or failure at absolute18s; suffix does not add18s",
    "actor_terms": list(ACTOR_TERMS),
    "actor_sensor_corruption": False,
    "actor_sensor_delay_steps": 0,
    "actor_board_inputs": False,
    "target_coordinates": "clip encodercommand to qualifiedJSON bounds, subtract bias once, physical motor delay",
    "target_limits": target_limits,
    "target_limit_source_sha256": BASE_POLICY_SHA256,
    "critic_privileged_mount_state": True,
    "physics_monitor": "per-row hardjoint/nonfinite/torque every substep; shell/tilt/loaded-readiness everycontrol",
    "training_geometry_boundary": "framework pre-reset termination boundary, derived quantities stale by one physics substep; independent post-forward controller qualification authoritative",
    "qualification": "training gates only; independent fullcontroller test remains required",
  }
  if recipe in ("goal_reverse_v2", "partial_reverse_v1"):
    result["recipe"] = recipe
    result["anticipatory_joint_margin"] = margin_contract()
  if partial_bank:
    result["admission_policy"] = "validated_suffix_pass_only"
    result["curriculum_scope"] = (
      "Nominal0; intersection of actual prepared780/650 captures only; no full-start qualification"
    )
  return result
