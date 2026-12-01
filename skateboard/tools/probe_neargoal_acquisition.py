"""Frozen parent/candidate acquisition diagnostics with original v1 termination.

The explicit free-board reset mixture is 80% stage0, 10% stage1, 10% floor.
Only each world's first episode is scored; all later batch work is counted.
The integrity gate deliberately accepts zero compatible first events. Learning
and the unchanged controller handoff are separate experiments.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from skateboard.tools.calibrate_board_landing import (
  CalibrationNumericalError,
  CalibrationProtocolError,
  FirstEpisodeCollector,
  count_actor_batch,
  frozen_components,
  observe_reset_stages,
  require_finite_tensors,
  sample_frozen_actions,
  sha256_file,
  state_digest,
  validate_work,
)

PROTOCOL_VERSION = "frozen_native_neargoal_acquisition_probe_v1"
REHEARSAL_PROTOCOL_VERSION = "frozen_native_floor_rehearsal_probe_v1"
PROTOCOL = {
  "num_envs": 2048,
  "seed": 10,
  "max_global_controls": 750,
  "step_dt": 0.02,
  "physics_substeps_per_control": 5,
  "expected_reset_stages": [0, 1, 2],
  "first_episode_only": True,
  "stochastic_policy": True,
  "reset_profile_name": "near_goal_80_10_10_v1",
  "termination": "original_physical_and_rider_readiness_v1",
}
ROLE_COUNTS = {
  "parent": {"ppo": 2000, "bc": 2000, "adam": 40000, "controls": 64000},
  "candidate": {"ppo": 2500, "bc": 2000, "adam": 50000, "controls": 80000},
}
COUNT_FIELDS = (
  "physical_stable_controls",
  "readiness_controls",
  "safe_controls",
  "stable_and_ready_controls",
  "stable_and_safe_controls",
  "ready_and_safe_controls",
  "stable_ready_safe_controls",
  "both_within_10mm_controls",
  "qualified_both_within_10mm_controls",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", required=True, type=Path)
  parser.add_argument("--checkpoint-sha256", required=True)
  parser.add_argument("--output-dir", required=True, type=Path)
  parser.add_argument("--role", required=True, choices=ROLE_COUNTS)
  parser.add_argument(
    "--protocol",
    choices=(PROTOCOL_VERSION, REHEARSAL_PROTOCOL_VERSION),
    default=PROTOCOL_VERSION,
  )
  parser.add_argument("--expected-ppo-updates", type=int)
  parser.add_argument("--expected-bc-steps", type=int)
  parser.add_argument("--expected-adam-steps", type=int)
  parser.add_argument("--expected-common-controls", type=int)
  parser.add_argument("--expected-training-profile")
  parser.add_argument("--native-proof-kind", choices=("independent", "trainer_sidecar"))
  parser.add_argument("--native-proof", type=Path)
  parser.add_argument("--native-proof-sha256")
  parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
  args = parser.parse_args(argv)
  if re.fullmatch(r"[0-9a-f]{64}", args.checkpoint_sha256) is None:
    parser.error("--checkpoint-sha256 must be a lowercase SHA256")
  new_fields = (
    "expected_ppo_updates",
    "expected_bc_steps",
    "expected_adam_steps",
    "expected_common_controls",
    "expected_training_profile",
    "native_proof_kind",
    "native_proof",
    "native_proof_sha256",
  )
  if args.protocol == PROTOCOL_VERSION:
    if any(getattr(args, name) is not None for name in new_fields):
      parser.error(
        "Native expectations/proof arguments require the explicit floor-rehearsal protocol"
      )
  else:
    if any(getattr(args, name) is None for name in new_fields):
      parser.error(
        "The floor-rehearsal protocol requires every expected count/profile and pinned proof argument"
      )
    if re.fullmatch(r"[0-9a-f]{64}", args.native_proof_sha256) is None:
      parser.error("--native-proof-sha256 must be a lowercase SHA256")
    try:
      explicit_native_expectations(args)
    except ValueError as exc:
      parser.error(str(exc))
  return args


def explicit_native_expectations(args: argparse.Namespace) -> dict:
  """Require declared counters; no future endpoint or training mixture is selected."""
  from mjlab.tasks.pupper_skate.board_reset_profile import reset_profile

  counts = {
    "ppo": args.expected_ppo_updates,
    "bc": args.expected_bc_steps,
    "adam": args.expected_adam_steps,
    "common": args.expected_common_controls,
  }
  if (
    any(type(value) is not int for value in counts.values())
    or counts["ppo"] < 2500
    or counts["bc"] != 2000
    or counts["adam"] != 20 * counts["ppo"]
    or counts["common"] != 32 * counts["ppo"]
  ):
    raise ValueError(
      "Expected native counts require PPO>=2500, BC2000, Adam=20*PPO and controls=32*PPO"
    )
  profile = reset_profile(args.expected_training_profile)
  return {**counts, "training_profile": profile["name"]}


def new_protocol_metadata(args: argparse.Namespace) -> dict:
  """Add no fields to legacy reports; label trainer proofs without promoting them."""
  if args.protocol == PROTOCOL_VERSION:
    return {}
  scope = (
    "pinned_independent_native_verification_crosschecked_against_loaded_native_metadata_and_optimizer_census"
    if args.native_proof_kind == "independent"
    else "pinned_trainer_sidecar_crosschecked_against_loaded_native_metadata_and_optimizer_census_not_independent_tensor_verification"
  )
  return {
    "native_expectations": explicit_native_expectations(args),
    "native_proof": {
      "kind": args.native_proof_kind,
      "sha256": args.native_proof_sha256,
      "scope": scope,
      "independent_verification_required_after_training": True,
    },
  }


def load_protocol_proof(args: argparse.Namespace) -> dict | None:
  if args.protocol == PROTOCOL_VERSION:
    return None
  from mjlab.tasks.pupper_skate.board_profile_source_proof import (
    load_independent_profile_proof,
    load_trainer_profile_proof,
  )

  loader = (
    load_independent_profile_proof
    if args.native_proof_kind == "independent"
    else load_trainer_profile_proof
  )
  return loader(args.native_proof, args.native_proof_sha256)


def configure_diagnostic_reset(cfg) -> dict:
  """Always retain the original near-goal probe distribution, independent of history."""
  from mjlab.tasks.pupper_skate.board_reset_profile import reset_profile
  from mjlab.tasks.pupper_skate.mdp.mount_curriculum import (
    validate_reset_profile_configuration,
  )

  profile = reset_profile(PROTOCOL["reset_profile_name"])
  cfg.events["reset_mount"].params["easier_start_fraction"] = 0.0
  cfg.events["reset_mount"].params["reset_profile"] = profile
  validate_reset_profile_configuration(cfg, profile)
  return profile


def validate_rehearsal_native(
  args: argparse.Namespace,
  infos: dict,
  optimizer: dict,
  common_counter: int,
  native_iteration: int,
  proof: dict,
) -> tuple[dict, dict]:
  """Crosscheck an already loaded full native state; never reload a checkpoint."""
  from mjlab.tasks.pupper_skate.board_aware_objective import (
    READINESS_KEY,
    validate_readiness_provenance,
  )
  from mjlab.tasks.pupper_skate.board_ground_landing import ground_landing_objective
  from mjlab.tasks.pupper_skate.board_ground_native_proof import (
    validate_optimizer_counters,
  )
  from mjlab.tasks.pupper_skate.board_profile_source_proof import (
    validate_independent_profile_proof,
    validate_trainer_profile_proof,
  )
  from mjlab.tasks.pupper_skate.board_reset_profile import reset_profile
  from mjlab.tasks.pupper_skate.board_reset_provenance import (
    PROFILE_KEY,
    validate_reset_profile_provenance,
  )

  expected = explicit_native_expectations(args)
  state = infos["board_aware_training_state"]
  readiness = validate_readiness_provenance(infos.get(READINESS_KEY), state)
  profile = validate_reset_profile_provenance(infos.get(PROFILE_KEY), state)
  expected_profile = reset_profile(expected["training_profile"])
  if (
    readiness is None
    or readiness["configured_objective"] != ground_landing_objective()
    or readiness["last_ppo_objective"] != ground_landing_objective()
    or profile is None
    or profile["configured_profile"] != expected_profile
    or profile["last_ppo_profile"] != expected_profile
  ):
    raise CalibrationProtocolError(
      "Loaded rehearsal objective/profile differs from explicit native expectations"
    )
  census = validate_optimizer_counters(state, optimizer, common_counter)
  # Both proof kinds are checked against actual optimizer state, including
  # finite moments, complete parameter membership, LR, Adam and control counts.
  validator = (
    validate_independent_profile_proof
    if args.native_proof_kind == "independent"
    else validate_trainer_profile_proof
  )
  validated = validator(
    proof,
    checkpoint_sha256=args.checkpoint_sha256,
    training_state=state,
    readiness_state=readiness,
    reset_profile_state=profile,
    optimizer_census=census,
    native_iteration=native_iteration,
    expected_counts={key: expected[key] for key in ("ppo", "bc", "adam", "common")},
    expected_profile=expected["training_profile"],
  )
  return (
    {
      "board_aware_training_state": copy.deepcopy(state),
      READINESS_KEY: readiness,
      PROFILE_KEY: profile,
    },
    validated,
  )


class AcquisitionCollector(FirstEpisodeCollector):
  """Bounded reductions of exact shared tensor measurements, one row/world."""

  def __init__(self, stages: np.ndarray, step_dt: float = 0.02):
    super().__init__(stages, step_dt)
    for trial in self.trials:
      trial["diagnostics"] = {
        "maximum_physical_dwell_s": 0.0,
        "maximum_readiness_dwell_s": 0.0,
        "maximum_qualified_foot_dwell_s": 0.0,
        **dict.fromkeys(COUNT_FIELDS, 0),
        "minimum_foot_norm_m": [None, None],
        "minimum_simultaneous_max_norm_m": None,
        "stable_gated_foot_shaping_sum": 0.0,
        "stable_gated_foot_shaping_reward_sum": 0.0,
      }

  def update(self, *, foot_shaping, both_within_10mm, **measurements) -> None:
    n = len(self.stages)
    shaping = np.asarray(foot_shaping)
    within = np.asarray(both_within_10mm)
    if shaping.shape != (n,) or within.shape != (n,):
      raise CalibrationProtocolError("Acquisition telemetry vector shape mismatch")
    if not np.isfinite(shaping).all():
      raise CalibrationNumericalError("Nonfinite shared foot shaping")
    if np.any(shaping < 0) or np.any(shaping > 1 + 1e-6):
      raise CalibrationProtocolError("Shared foot shaping outside [0,1]")
    # Snapshot membership before base.update marks terminal first episodes done.
    active = self.active.copy()
    super().update(**measurements)
    stable = np.asarray(measurements["stable"], dtype=bool)
    ready = np.asarray(measurements["guard"], dtype=bool)
    safe = ~np.asarray(measurements["current_failure"], dtype=bool)
    within = within.astype(bool)
    joint = stable & ready & safe
    predicates = (
      stable,
      ready,
      safe,
      stable & ready,
      stable & safe,
      ready & safe,
      joint,
      within,
      joint & within,
    )
    for i in np.flatnonzero(active):
      values = self.trials[i]["diagnostics"]
      for output, source in (
        ("maximum_physical_dwell_s", "physical_dwell"),
        ("maximum_readiness_dwell_s", "guard_dwell"),
        ("maximum_qualified_foot_dwell_s", "foot_dwell"),
      ):
        values[output] = max(values[output], float(measurements[source][i]))
      for name, predicate in zip(COUNT_FIELDS, predicates, strict=True):
        values[name] += int(predicate[i])
      norms = measurements["norm_errors"][i]
      for foot in (0, 1):
        prior = values["minimum_foot_norm_m"][foot]
        value = float(norms[foot])
        values["minimum_foot_norm_m"][foot] = (
          value if prior is None else min(prior, value)
        )
      prior = values["minimum_simultaneous_max_norm_m"]
      maximum = float(max(norms))
      values["minimum_simultaneous_max_norm_m"] = (
        maximum if prior is None else min(prior, maximum)
      )
      values["stable_gated_foot_shaping_sum"] += float(shaping[i])
      values["stable_gated_foot_shaping_reward_sum"] += (
        2.0 * self.step_dt * float(shaping[i])
      )

  def summary(self) -> dict:
    result = super().summary()
    for label, summary in result["by_stage"].items():
      trials = [trial for trial in self.trials if trial["reset_stage"] == int(label)]
      summary["scored_controls"] = sum(trial["scored_controls"] for trial in trials)
      summary["diagnostic_control_counts"] = {
        name: sum(trial["diagnostics"][name] for trial in trials)
        for name in COUNT_FIELDS
      }
      for name in (
        "stable_gated_foot_shaping_sum",
        "stable_gated_foot_shaping_reward_sum",
      ):
        summary[name] = sum(trial["diagnostics"][name] for trial in trials)
    result["telemetry"] = {
      "clock_and_geometry_source": "shared_GroundLandingState_float32_tensor_buffers",
      "foot_order": ["FR", "BR"],
      "foot_frame": "articulated_deck_body",
      "shaping_sum": "sum_of_shared_stable_gated_exp_score_without_weight_or_dt",
      "shaping_reward_sum": "2.0*0.02*shaping_sum",
      "no_event_geometry": "bounded_first_episode_minima_and_maximum_dwells",
    }
    return result


def probe_gate(first_episodes: dict, errors: dict, frozen_unchanged: bool) -> dict:
  counts = {
    label: int(first_episodes["by_stage"][label]["worlds"]) for label in ("0", "1", "2")
  }
  result = {
    "expected_stage_counts": counts,
    "protocol_error_count": len(errors["protocol"]),
    "configuration_error_count": len(errors["configuration"]),
    "numerical_error_count": len(errors["numerical"]),
    "frozen_state_unchanged": frozen_unchanged,
    "positive_event_requirement": False,
  }
  result["passed"] = bool(
    all(value > 0 for value in counts.values())
    and not any(errors.values())
    and frozen_unchanged
  )
  result["meaning"] = (
    "Integrity only; zero compatible first events is a valid diagnostic result"
  )
  return result


def validate_native_role(
  role: str, state: dict, adam_steps: list, common_counter: int
) -> None:
  expected = ROLE_COUNTS[role]
  if (
    state["actor_updates_completed"] != expected["ppo"]
    or state["bc_optimizer_steps_completed"] != expected["bc"]
    or common_counter != expected["controls"]
    or len(adam_steps) != 17
    or any(step != expected["adam"] for step in adam_steps)
  ):
    raise CalibrationProtocolError(
      "Loaded full native counts do not match the selected probe role"
    )


def validate_loaded_provenance(role: str, infos: dict) -> dict:
  """Keep saved training labels distinct from the diagnostic v1 environment."""
  from mjlab.tasks.pupper_skate.board_aware_objective import (
    READINESS_KEY,
    readiness_objective,
    validate_readiness_provenance,
  )
  from mjlab.tasks.pupper_skate.board_ground_landing import ground_landing_objective
  from mjlab.tasks.pupper_skate.board_reset_profile import reset_profile
  from mjlab.tasks.pupper_skate.board_reset_provenance import (
    PROFILE_KEY,
    validate_reset_profile_provenance,
  )

  state = infos["board_aware_training_state"]
  readiness = validate_readiness_provenance(infos.get(READINESS_KEY), state)
  profile = validate_reset_profile_provenance(infos.get(PROFILE_KEY), state)
  expected = (
    readiness_objective(2.0) if role == "parent" else ground_landing_objective()
  )
  if (
    readiness is None
    or readiness["configured_objective"] != expected
    or readiness["last_ppo_objective"] != expected
  ):
    raise CalibrationProtocolError("Loaded objective does not match probe role")
  if role == "parent":
    if profile is not None:
      raise CalibrationProtocolError(
        "Selected parent must retain its unprofiled training lineage"
      )
  elif (
    profile is None
    or profile["configured_profile"] != reset_profile()
    or profile["last_ppo_profile"] != reset_profile()
    or profile["profile_ppo_updates"]
    != {"legacy_reset": 2000, PROTOCOL["reset_profile_name"]: 500}
  ):
    raise CalibrationProtocolError(
      "Candidate must retain the selected 500-update reset-profile lineage"
    )
  return {
    "board_aware_training_state": copy.deepcopy(state),
    READINESS_KEY: readiness,
    PROFILE_KEY: profile,
  }


def main(argv: list[str] | None = None) -> int:
  args = parse_args(argv)
  for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "2")
  output = args.output_dir.resolve()
  output.mkdir(parents=True, exist_ok=False)
  started, cpu_started = time.perf_counter(), time.process_time()
  report = {
    "schema_version": 1,
    "protocol_version": args.protocol,
    "checkpoint_sha256": args.checkpoint_sha256,
    "protocol": dict(PROTOCOL),
    "role": args.role,
    "status": "failed",
    "ppo_updates": 0,
    "started_utc": datetime.now(timezone.utc).isoformat(),
    "errors": {"protocol": [], "configuration": [], "numerical": []},
    "work": {
      "global_controls": 0,
      "actor_forward_calls": 0,
      "actor_forward_rows": 0,
      "critic_forward_calls": 0,
      "scored_first_episode_rows": 0,
      "unscored_postreset_rows": 0,
      "physics_substeps": 0,
    },
  }
  report.update(new_protocol_metadata(args))
  env = raw = runner = collector = None
  before = after = None
  try:
    if sha256_file(args.checkpoint) != args.checkpoint_sha256:
      raise ValueError("Input checkpoint does not match its pinned SHA256")
    native_proof = load_protocol_proof(args)
    import torch
    from skateboard.tools.train_board_mount import (
      STAGES,
      configure_training_constraints,
      source_fingerprint,
    )

    import mjlab.tasks  # noqa: F401 -- task registration
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.pupper_skate.board_aware_objective import READINESS_KEY
    from mjlab.tasks.pupper_skate.board_ground_landing import (
      FOOT_MAX_NORM_M,
      ground_landing_objective,
    )
    from mjlab.tasks.pupper_skate.mdp import mount, mount_curriculum
    from mjlab.tasks.pupper_skate.mdp.mount_ground_landing import GroundLandingState
    from mjlab.tasks.pupper_skate.mdp.mount_readiness import (
      configure_readiness_objective,
      guard_measurements,
      mount_readiness_success,
    )
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    from mjlab.utils.torch import configure_torch_backends

    torch.set_num_threads(2)
    configure_torch_backends()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
      raise ValueError("Requested CUDA probe device is unavailable")
    task = STAGES["floor_free"]
    cfg, contract = configure_training_constraints(load_env_cfg(task), task)
    cfg, recipe = configure_readiness_objective(cfg, pose_lambda=2.0, gamma=0.99)
    cfg.scene.num_envs, cfg.seed = PROTOCOL["num_envs"], PROTOCOL["seed"]
    profile = configure_diagnostic_reset(cfg)
    agent = load_rl_cfg(task)
    agent.seed, agent.logger = PROTOCOL["seed"], "tensorboard"
    agent.mount_training_contract = contract
    agent.board_mount_readiness_objective = recipe
    agent.readiness_checkpoint_sha256 = args.checkpoint_sha256
    agent.board_mount_reset_profile = profile
    agent.board_mount_frozen_probe = True
    report.update(
      ground_landing_objective=ground_landing_objective(),
      diagnostic_readiness_objective=recipe,
      reset_profile=profile,
      source_sha256=source_fingerprint(),
      probe_source_sha256=sha256_file(Path(__file__)),
    )
    if cfg.decimation != 5 or cfg.sim.mujoco.timestep * cfg.decimation != 0.02:
      raise ValueError("Probe requires the selected 20 ms / five substeps protocol")

    class CachedObservationWrapper(RslRlVecEnvWrapper):
      def get_observations(self):
        self.last_observations = super().get_observations()
        return self.last_observations

    # Installed before constructing/wrapping the environment, including its
    # initial reset. The wrapper records the chosen labels, never resamples.
    with observe_reset_stages(mount_curriculum, cfg.scene.num_envs) as (stages, resets):
      raw = ManagerBasedRlEnv(cfg, device=args.device)
      env = CachedObservationWrapper(raw, clip_actions=agent.clip_actions)
      runner_cls = load_runner_cls(task)
      if runner_cls is None:
        raise ValueError("No native board-aware runner registered")
      runner = runner_cls(env, asdict(agent), None, args.device)
      loaded_infos = runner.load(str(args.checkpoint), load_cfg=None)
      native = runner.board_aware_training_infos()["board_aware_training_state"]
      optimizer = runner.alg.optimizer.state_dict()
      adam_steps = [float(state["step"]) for state in optimizer["state"].values()]
      if args.protocol == PROTOCOL_VERSION:
        validate_native_role(args.role, native, adam_steps, raw.common_step_counter)
      else:
        loaded_provenance, validated_proof = validate_rehearsal_native(
          args,
          loaded_infos,
          optimizer,
          raw.common_step_counter,
          runner.current_learning_iteration,
          native_proof,
        )
      report["native_state"] = {
        "actor_updates_completed": native["actor_updates_completed"],
        "bc_optimizer_steps_completed": native["bc_optimizer_steps_completed"],
        "optimizer_parameter_states": len(adam_steps),
        "adam_steps": [int(value) for value in adam_steps],
        "native_iteration": runner.current_learning_iteration,
        "common_step_counter": raw.common_step_counter,
      }
      if args.protocol == PROTOCOL_VERSION:
        report["loaded_training_provenance"] = validate_loaded_provenance(
          args.role, loaded_infos
        )
      else:
        report["loaded_training_provenance"] = loaded_provenance
        report["validated_native_proof"] = validated_proof
      loaded_objective = report["loaded_training_provenance"][READINESS_KEY][
        "configured_objective"
      ]
      report["native_readiness_objective"] = copy.deepcopy(loaded_objective)
      actual_labels = raw._board_mount_reset_stage.detach().cpu().numpy()
      if not np.array_equal(stages, actual_labels):
        raise CalibrationProtocolError(
          "Independent reset capture differs from sampler labels"
        )
      report["reset_stage_capture_verified"] = True
      if not np.all(resets == 1):
        raise CalibrationProtocolError(
          "Exactly one initial reset per world is required"
        )
      collector = AcquisitionCollector(stages, raw.step_dt)
      foot_state = GroundLandingState(raw)
      term = raw.termination_manager.get_term_cfg("mount_success").func
      if not isinstance(term, mount_readiness_success):
        raise ValueError("Probe must retain the original v1 readiness termination")
      observations = env.last_observations
      if observations["actor"].shape != (2048, 268) or observations["critic"].shape != (
        2048,
        113,
      ):
        raise ValueError("Native observation contract changed")
      runner.alg.eval_mode()
      before = frozen_components(runner)
      report["work"]["common_step_counter_before"] = raw.common_step_counter
      sim_start = raw._sim_step_counter
      original_compute = raw.termination_manager.compute

      def to_numpy(value):
        return value.detach().cpu().numpy()

      def capture_before_reset():
        done = original_compute()
        metrics = mount.mount_metrics(raw)
        require_finite_tensors(metrics, "pre-reset mount metrics")
        require_finite_tensors(
          guard_measurements(raw, metrics), "pre-reset readiness measurements"
        )
        for entity_name in ("robot", "board"):
          data = raw.scene[entity_name].data
          require_finite_tensors(
            {
              name: getattr(data, name)
              for name in (
                "joint_pos",
                "joint_vel",
                "root_link_pos_w",
                "root_link_quat_w",
                "root_link_lin_vel_w",
                "root_link_ang_vel_w",
              )
            },
            f"pre-reset {entity_name} state",
          )
        foot_state.update(raw, metrics)
        failed = mount._failed(raw)
        collector.update(
          stable=to_numpy(foot_state.physical_stable),
          guard=to_numpy(foot_state.guard_ready),
          current_failure=to_numpy(failed),
          foot_shaping=to_numpy(foot_state.shaping),
          both_within_10mm=to_numpy(
            foot_state.norm_errors.amax(dim=1) <= FOOT_MAX_NORM_M
          ),
          original_eligible=to_numpy(raw.termination_manager.get_term("mount_success")),
          done=to_numpy(done),
          timeout=to_numpy(raw.termination_manager.time_outs),
          errors_xy=to_numpy(foot_state.errors_xy),
          norm_errors=to_numpy(foot_state.norm_errors),
          foot_dwell=to_numpy(foot_state.foot_time),
          compatible_first_event=to_numpy(foot_state.compatible_first_event),
          ground_original_eligible=to_numpy(foot_state.original_eligible),
          physical_dwell=to_numpy(term.stable_time),
          guard_dwell=to_numpy(term.guard_time),
          failure_terms={
            name: to_numpy(raw.termination_manager.get_term(name))
            for name in raw.termination_manager.active_terms
            if name != "mount_success"
            and not raw.termination_manager.get_term_cfg(name).time_out
          },
        )
        # Only the observer's clocks reset here; the environment's original
        # automatic reset follows normally after reward computation.
        foot_state.reset(done.nonzero(as_tuple=False).squeeze(-1))
        return done

      raw.termination_manager.compute = capture_before_reset
      try:
        with torch.inference_mode():
          for _ in range(PROTOCOL["max_global_controls"]):
            if not collector.active.any():
              break
            require_finite_tensors(observations, "full inference observations")
            actions = sample_frozen_actions(runner, observations)
            # Count every inferred row even if validation or physics later
            # fails. Successful measurement rows remain separately observable.
            count_actor_batch(report["work"], collector.active)
            if not torch.isfinite(actions).all():
              raise CalibrationNumericalError(
                "Nonfinite stochastic actions in full batch"
              )
            observations, rewards, _, _ = env.step(actions)
            require_finite_tensors(observations, "returned full-batch observations")
            if not torch.isfinite(rewards).all():
              raise CalibrationNumericalError("Nonfinite rewards in full physics batch")
      finally:
        raw.termination_manager.compute = original_compute
        report["work"].update(
          global_controls=raw.common_step_counter
          - report["work"]["common_step_counter_before"],
          common_step_counter_after=raw.common_step_counter,
          physics_substeps=(raw._sim_step_counter - sim_start) * raw.num_envs,
        )
        report["successfully_measured_first_episode_rows"] = collector.scored_rows
      after = frozen_components(runner)
      validate_work(report["work"])
      if before != after:
        raise CalibrationProtocolError(
          "Frozen native learning state changed during probe"
        )
      if sha256_file(args.checkpoint) != args.checkpoint_sha256:
        raise CalibrationProtocolError("Input checkpoint changed during probe")
      report["status"] = "completed"
  except BaseException as exc:
    category = (
      "numerical"
      if isinstance(exc, CalibrationNumericalError)
      else "protocol"
      if isinstance(exc, CalibrationProtocolError)
      else "configuration"
    )
    report["errors"][category].append(f"{type(exc).__name__}: {exc}")
  finally:
    if runner is not None and before is not None and after is None:
      try:
        after = frozen_components(runner)
      except Exception as exc:
        report["errors"]["protocol"].append(f"Frozen-state proof failed: {exc}")
    report["frozen_state"] = {
      "before_sha256": state_digest(before) if before is not None else None,
      "after_sha256": state_digest(after) if after is not None else None,
      "before_components": before,
      "after_components": after,
      "unchanged": before is not None and before == after,
      "covered": [
        "actor_including_distribution_and_normalizer",
        "critic_including_normalizer",
        "optimizer_including_Adam_and_param_groups",
        "scheduler_learning_rate",
        "native_iteration_and_PPO_BC_lineage",
      ],
      "excludes": [
        "environment_common_step_counter",
        "sampling_RNG",
        "ephemeral_action_distribution_cache",
      ],
    }
    if collector is None:
      report["first_episodes"] = AcquisitionCollector(np.array([], dtype=int)).summary()
    else:
      report["first_episodes"] = collector.summary()
    try:
      if env is not None:
        env.close()
      elif raw is not None:
        raw.close()
    except Exception as exc:
      report["errors"]["protocol"].append(f"Environment close failed: {exc}")
      report["status"] = "failed"
    report["gate"] = probe_gate(
      report["first_episodes"], report["errors"], report["frozen_state"]["unchanged"]
    )
    report.update(
      wall_s=time.perf_counter() - started,
      process_cpu_s=time.process_time() - cpu_started,
      finished_utc=datetime.now(timezone.utc).isoformat(),
    )
    (output / "probe.json").write_text(
      json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
  print(
    json.dumps(
      {"status": report["status"], "gate": report["gate"], "output": str(output)}
    )
  )
  return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
  raise SystemExit(main())
