"""Collect one declared cohort through the unchanged native mount audit loop.

Import and --check are pure. Native work requires a separately selected study
registration and an external full-child supervisor; preparation selects no run.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
import time
from pathlib import Path
from typing import Any, cast

import numpy as np

PREFIX_SHA = "4cd814758e20d42fbde805020d4e1928fcd1ea71ec8c43f4be4b4586ab160e31"
POLICY_SHA = "6e4a87cfe0db24d0beaaeb1da6125bd3ab1762a85b1bd17606c23903d39a37a6"
NATIVE_SHA = "3abd1220d12755bb9755fd1b00e905b1548ed34a40355b3788ababee37e4a174"
PROOF_SHA = "498fcc615978c33986535af9fbd2baa07d46f370d482fc4aeb7921e53b380165"
PREFIX_CONTROLS, CONTROLS, DT, PHYSICS_DT = 328, 750, 0.02, 0.004
PHASES = {
  "0": "scripted_acquisition_0_287",
  "1": "scripted_bridge_288_327",
  "2": "learned_suffix_328_749",
}
FEEDBACK_VALIDATION_ULPS = 2


def require(condition, message):
  if not condition:
    raise ValueError(message)


def digest(path):
  h = hashlib.sha256()
  with Path(path).open("rb") as stream:
    for block in iter(lambda: stream.read(1 << 20), b""):
      h.update(block)
  return h.hexdigest()


def snapshot(value):
  if hasattr(value, "detach"):
    return value.detach().cpu().numpy().copy()
  return np.array(value, copy=True)


def safe_json(value):
  if isinstance(value, np.ndarray):
    return safe_json(value.tolist())
  if isinstance(value, np.generic):
    return safe_json(value.item())
  if isinstance(value, float) and not np.isfinite(value):
    return None
  if isinstance(value, dict):
    return {str(k): safe_json(v) for k, v in value.items()}
  if isinstance(value, (tuple, list)):
    return [safe_json(v) for v in value]
  return value


def write_json(path, value):
  Path(path).write_text(json.dumps(safe_json(value), indent=2, allow_nan=False) + "\n")


def declared_cohorts():
  return {
    "nominal_seed10": {
      "id": "nominal_seed10",
      "seed": 10,
      "nominal": True,
      "num_worlds": 1,
      "split_by_world_id": {"0": "positive_control"},
    },
    "randomized_seed20": {
      "id": "randomized_seed20",
      "seed": 20,
      "nominal": False,
      "num_worlds": 32,
      "split_by_world_id": {
        str(i): "train" if i < 24 else "heldout" for i in range(32)
      },
    },
    "randomized_seed21": {
      "id": "randomized_seed21",
      "seed": 21,
      "nominal": False,
      "num_worlds": 256,
      "split_by_world_id": {
        str(i): "train" if i < 192 else "heldout" for i in range(256)
      },
    },
  }


def resolve_input(registration_path, item):
  path = Path(item["path"])
  return path if path.is_absolute() else Path(registration_path).parent / path


def validate_registration(reg, registration_path, *, selected=False):
  require(reg["schema_version"] == 1, "Unsupported registration")
  cohorts = declared_cohorts()
  historical = {key: cohorts[key] for key in ("nominal_seed10", "randomized_seed20")}
  require(
    json.dumps(reg["cohorts"], sort_keys=True, allow_nan=False)
    in tuple(json.dumps(item, sort_keys=True) for item in (historical, cohorts)),
    "Cohort IDs/splits changed",
  )
  require(
    reg["protocol"]
    == {
      "stage": "board-floor-fixed",
      "prefix_controls": 328,
      "maximum_suffix_calls": 422,
      "controls": 750,
      "physics_steps": 3750,
      "home_hold_seconds": 0,
      "easier_start_fraction": 0,
      "optimizer_updates": 0,
      "native_audit_loop_unchanged": True,
      "instant_shell_stop": False,
      "qcross_handling": "native_audit_latch_and_whole_trajectory_rejection",
    },
    "Changed collection protocol",
  )
  paths = {}
  for key, item in reg["inputs"].items():
    path = resolve_input(registration_path, item).resolve()
    require(digest(path) == item["sha256"], "Changed input: " + key)
    paths[key] = path
  for key, expected in (
    ("trajectory", PREFIX_SHA),
    ("policy", POLICY_SHA),
    ("native_checkpoint", NATIVE_SHA),
    ("verification", PROOF_SHA),
  ):
    require(
      reg["inputs"][key]["sha256"] == expected,
      "Wrong actual500/prefix identity: " + key,
    )
  policy = json.loads(paths["policy"].read_text())
  state, skill = policy["board_aware_training_state"], policy["mount_skill"]
  require(
    policy["contract_version"] == 4
    and state["actor_updates_completed"] == 500
    and state["policy_stage"] == state["curriculum_stage"] == "one_foot_fixed"
    and state["source_checkpoint_sha256"] == NATIVE_SHA
    and skill["stage"] == "one_foot_fixed"
    and skill["full_floor_start"] is False,
    "Actual500 partial-stage provenance changed",
  )
  proof = json.loads(paths["verification"].read_text())
  require(
    proof["verification"] == "PASS"
    and proof["policy_sha256"] == POLICY_SHA
    and proof["checkpoint_sha256"] == NATIVE_SHA
    and len(proof["export_arrays_exactly_match_native"]) == 4
    and all(
      x["all_weights_and_biases_exact"]
      for x in proof["export_arrays_exactly_match_native"]
    ),
    "Native/export evidence changed",
  )
  source = json.loads(paths["source_manifest"].read_text())
  require(source["revision"] == reg["source_revision"], "Wrong source revision")
  repo = Path(reg["source_repo"]).resolve()
  for relative, expected in source["sha256"].items():
    require(digest(repo / relative) == expected, "Changed source: " + relative)
  require(paths["collector"] == Path(__file__).resolve(), "Wrong collector")
  if selected:
    execution = reg["execution"]
    require(
      execution["authorized"] is True and execution["state"] == "ROOT_SELECTED",
      "Collection not selected",
    )
    require(execution["selected_cohort"] in reg["cohorts"], "No selected cohort")
    require(
      execution["attempts"] == 1 and execution["automatic_retry"] is False,
      "One attempt only",
    )
    require(
      type(execution["full_child_wall_seconds"]) in (int, float)
      and np.isfinite(execution["full_child_wall_seconds"])
      and execution["full_child_wall_seconds"] > 0,
      "External complete-child budget not selected",
    )
    supervisor = execution["external_supervisor_registration"]
    require(
      isinstance(supervisor, dict) and set(supervisor) == {"path", "sha256"},
      "External supervisor file/hash binding required before collection",
    )
    declaration_path = resolve_input(registration_path, supervisor).resolve()
    require(
      digest(declaration_path) == supervisor["sha256"], "Changed supervisor declaration"
    )
    declaration = json.loads(declaration_path.read_text())
    expected = {
      "schema_version": 1,
      "kind": "board_mount_collection_supervisor",
      "collector_sha256": reg["inputs"]["collector"]["sha256"],
      "cohort_id": execution["selected_cohort"],
      "protocol": reg["protocol"],
      "full_child_wall_seconds": execution["full_child_wall_seconds"],
      "device": execution["device"],
      "cpu_threads": execution["cpu_threads"],
      "output": execution["output"],
      "attempts": 1,
      "automatic_retry": False,
    }
    require(
      all(declaration.get(k) == v for k, v in expected.items()),
      "Supervisor cohort/command/caps differ from selection",
    )
    require(Path(execution["output"]).is_absolute(), "Selected output must be absolute")
    require(
      type(execution["cpu_threads"]) is int and execution["cpu_threads"] > 0,
      "Invalid selected CPU thread count",
    )
    paths["external_supervisor_registration"] = declaration_path
    require(
      isinstance(execution["device"], str) and execution["device"].startswith("cuda:"),
      "This collector is a CUDA-physics study, not a Mac qualification",
    )
    if not reg["cohorts"][execution["selected_cohort"]]["nominal"]:
      require(
        "positive_control_manifest" in paths,
        "GPU nominal positive control must be bound first",
      )
      positive = json.loads(paths["positive_control_manifest"].read_text())
      require(
        positive.get("format") == "board_mount_demonstrations_v1"
        and positive.get("cohort") == declared_cohorts()["nominal_seed10"]
        and positive.get("capture_complete") is True
        and positive.get("error") is None
        and positive.get("input_and_source_hashes_unchanged") is True
        and positive.get("source_policy_sha256") == POLICY_SHA
        and positive.get("source_checkpoint_sha256") == NATIVE_SHA
        and positive.get("source_manifest_sha256")
        == reg["inputs"]["source_manifest"]["sha256"]
        and positive.get("source_bindings", {}).get("collector", {}).get("sha256")
        == reg["inputs"]["collector"]["sha256"]
        and positive.get("clock", {}).get("prefix_controls") == 328
        and positive.get("backend", {}).get("physics_device_actual")
        == execution["device"]
        and positive.get("archives", {}).get("eligible", {}).get("world_ids") == [0]
        and len(positive.get("outcomes", [])) == 1
        and positive["outcomes"][0].get("eligible") is True
        and positive["outcomes"][0].get("strict_physical_accepted") is True
        and positive["outcomes"][0].get("guard_pass") is True,
        "Bound nominal GPU positive control did not pass this source/protocol",
      )
  return paths, policy


def load_prefix(path):
  require(digest(path) == PREFIX_SHA, "Wrong frozen prefix")
  with np.load(path, allow_pickle=False) as data:
    times, targets = data["times"].copy(), data["joint_targets"].copy()
  require(
    times.ndim == 1
    and targets.shape == (len(times), 12)
    and times[0] == 0
    and times[-1] >= 6.56
    and np.isfinite(times).all()
    and np.isfinite(targets).all()
    and (np.diff(times) > 0).all(),
    "Invalid trajectory",
  )
  times.setflags(write=False)
  targets.setflags(write=False)
  return times, targets


def prefix_target(times, targets, index):
  require(type(index) is int and 0 <= index < PREFIX_CONTROLS, "Outside prefix")
  return np.array(
    [np.interp(index * DT, times, targets[:, j]) for j in range(12)], dtype=np.float32
  )


def source_phase(index):
  return 0 if index < 288 else 1 if index < 328 else 2


class VectorCapture:
  """Observe the original full-batch audit; never step/reset/observe on our own."""

  base_physics: int

  def __init__(self, audit, mount, cohort, times, targets, make_action):
    self.audit, self.mount, self.cohort = audit, mount, cohort
    self.times, self.targets, self.make_action = times, targets, make_action
    self.n = cohort["num_worlds"]
    self.raw = self.env = self.stats = None
    self.pending: dict[str, Any] | None = None
    self.last_metrics = {}
    self.previous_finished = np.zeros(self.n, dtype=bool)
    self.rows, self.reset_events = [], []
    self.initial_feedback = self.home = self.limits = None
    self.shell_names = {}
    self.policy_attempts = self.policy_completed = self.step_attempts = (
      self.step_completed
    ) = 0
    self.suffix_attempts = self.suffix_completed = self.suffix_active_rows = 0
    self.suffix_active_rows_completed = 0
    self.original_step = None

  def __enter__(self):
    self.original_load = self.audit._load_policy
    self.original_metrics = self.mount.mount_metrics
    self.original_reset = self.audit.reset_finished_envs

    def metrics(raw):
      result = self.original_metrics(raw)
      self.last_metrics[id(raw)] = result
      return result

    def reset(raw, ids):
      self.reset_events.append(
        {
          "after_control": self.step_completed,
          "world_ids": snapshot(ids).astype(int).tolist(),
        }
      )
      return self.original_reset(raw, ids)

    def load(*args, **kwargs):
      raw, env, suffix, dwell = self.original_load(*args, **kwargs)
      try:
        require(
          raw.num_envs == self.n and not raw.cfg.auto_reset,
          "Wrong batch/reset behavior",
        )
        require(
          abs(raw.step_dt - DT) < 1e-12
          and raw.cfg.decimation == 5
          and abs(raw.physics_dt - PHYSICS_DT) < 1e-12
          and dwell == 1.5,
          "Native clock/goal changed",
        )
        params = raw.cfg.events["reset_mount"].params
        require(
          params["curriculum_stage"] == "floor_fixed"
          and params["easier_start_fraction"] == 0,
          "Wrong floor distribution",
        )
        self.raw, self.env = raw, env
        self.base_physics = int(raw._sim_step_counter)
        self.home = snapshot(raw.scene["robot"].data.default_joint_pos).astype(
          np.float32
        )
        self.limits = snapshot(raw.scene["robot"].data.joint_pos_limits).astype(
          np.float32
        )
        self.original_step = env.step

        def step(action):
          require(
            self.step_completed < CONTROLS and self.pending is not None,
            "Step outside captured command",
          )
          require(
            int(raw._sim_step_counter) - self.base_physics + 5 <= 3750,
            "Physics cap reached",
          )
          cast(dict[str, Any], self.pending)["step_actions"] = snapshot(action).astype(
            np.float32
          )
          self.step_attempts += 1
          result = self.original_step(action)
          self.step_completed += 1
          return result

        env.step = step

        def policy(obs):
          index = self.policy_completed
          require(
            index < CONTROLS and self.pending is None, "Unfinished captured transition"
          )
          x = snapshot(obs["actor"]).astype(np.float32)
          require(x.shape == (self.n, 268), "Expected full cached [N,268] actor input")
          active = ~self.previous_finished.copy()
          self.policy_attempts += 1
          self.pending = {
            "obs": x,
            "active": active,
            "phase": np.full(self.n, source_phase(index), dtype=np.uint8),
          }
          if index < PREFIX_CONTROLS:
            action = self.make_action(
              raw, prefix_target(self.times, self.targets, index)
            )
          else:
            self.suffix_attempts += 1
            self.suffix_active_rows += int(active.sum())
            action = suffix(
              obs
            )  # Same cached object and full batch, including finished rows.
            self.suffix_completed += 1
            self.suffix_active_rows_completed += int(active.sum())
          self.pending["requested_actions"] = snapshot(action).astype(np.float32)
          require(
            self.pending["requested_actions"].shape == (self.n, 12),
            "Wrong action shape",
          )
          self.policy_completed += 1
          return action  # Native audit performs its existing finished-row zeroing.

        return raw, env, policy, dwell
      except BaseException:
        if self.original_step is not None:
          env.step = self.original_step
        env.close()
        raise

    self.mount.mount_metrics = metrics
    self.audit._load_policy = load
    self.audit.reset_finished_envs = reset
    return self

  def on_frame(self, raw, stats, index):
    require(
      raw is self.raw and index == self.step_completed and index == len(self.rows),
      "Unexpected callback index",
    )
    require(
      int(raw._sim_step_counter) - self.base_physics == index * 5,
      "Unexpected batch physics count",
    )
    self.stats = stats
    self.previous_finished = np.asarray(stats.finished, dtype=bool).copy()
    action = raw.action_manager.get_term("joint_pos")
    if index == 0:
      self.initial_feedback = snapshot(action.total_action).astype(np.float32)
      self.rows.append(None)  # Initial callback is not a training transition.
      return True
    require(
      self.pending is not None and self.policy_completed == index,
      "Missing policy transition",
    )
    metrics = self.last_metrics[id(raw)]
    robot = raw.scene["robot"]
    row = cast(dict[str, Any], self.pending)
    row.update(
      {
        "actions": snapshot(action.total_action).astype(np.float32),
        "issued_targets": snapshot(action._processed_actions).astype(np.float32),
        "q": snapshot(robot.data.joint_pos).astype(np.float32),
        "qd": snapshot(robot.data.joint_vel).astype(np.float32),
        "torques": snapshot(robot.data.actuator_force).astype(np.float32),
        "deck_support": snapshot(metrics["deck_contacts"]).astype(bool),
        "right_support": snapshot(metrics["ground_contacts"]).astype(bool),
        "stable": snapshot(metrics["stable"]).astype(bool),
        "shell_contact": snapshot(metrics["body_collision"]).astype(bool),
        "offset_error": snapshot(metrics["offset_error"]).astype(np.float32),
        "yaw_error": snapshot(metrics["yaw_error"]).astype(np.float32),
        "joint_rms": snapshot(metrics["joint_rms"]).astype(np.float32),
        "robot_speed": snapshot(metrics["robot_speed"]).astype(np.float32),
        "board_speed": snapshot(metrics["board_speed"]).astype(np.float32),
        "robot_angular_speed": snapshot(metrics["robot_angular_speed"]).astype(
          np.float32
        ),
        "board_angular_speed": snapshot(metrics["board_angular_speed"]).astype(
          np.float32
        ),
        "finished": np.asarray(stats.finished, dtype=bool).copy(),
        "failed": np.asarray(stats.failed, dtype=bool).copy(),
        "ready_ever": np.asarray(stats.ready_ever, dtype=bool).copy(),
        "false_ready_ever": np.asarray(stats.false_ready_ever, dtype=bool).copy(),
        "joint_limit_ever": np.asarray(stats.joint_limit_ever, dtype=bool).copy(),
        "elapsed": np.asarray(stats.elapsed, dtype=np.float64).copy(),
        "samples": np.asarray(stats.samples, dtype=np.int64).copy(),
        "saturated_samples": np.asarray(stats.saturated_samples, dtype=np.int64).copy(),
        "stable_dwell": np.asarray(stats.stable_dwell, dtype=np.float64).copy(),
        "goal_completed": np.isfinite(stats.completion_time),
        "completion_time_s": np.where(
          np.isfinite(stats.completion_time), stats.completion_time, -1.0
        ).astype(np.float64),
      }
    )
    for name in raw.termination_manager.active_terms:
      row["termination__" + name] = snapshot(
        raw.termination_manager.get_term(name)
      ).astype(bool)
    for name in ("mount_shell_on_deck", "mount_shell_on_ground"):
      sensor = raw.scene[name]
      require(
        sensor._cache_valid and sensor._cached_data is not None,
        "Shell cache unavailable",
      )
      data = sensor._cached_data
      names = list(sensor.primary_names)
      current, previous = (
        snapshot(data.current_contact_time),
        snapshot(data.last_contact_time),
      )
      require(
        current.shape == previous.shape == (self.n, len(names)),
        "Wrong cached timer shape",
      )
      self.shell_names[name] = names
      row[name + "__current_contact_time"] = current.astype(np.float32)
      row[name + "__last_contact_time"] = previous.astype(np.float32)
    self.rows.append(row)
    self.pending = None
    return True  # Original audit decides per-world termination and partial resets.

  def arrays(self):
    transitions = self.rows[1:]
    if not transitions:
      return {}
    keys = tuple(transitions[0])
    require(all(tuple(row) == keys for row in transitions), "Capture fields changed")
    return {key: np.stack([row[key] for row in transitions]) for key in keys}

  def __exit__(self, *args):
    self.audit._load_policy = self.original_load
    self.mount.mount_metrics = self.original_metrics
    self.audit.reset_finished_envs = self.original_reset
    if self.env is not None and self.original_step is not None:
      self.env.step = self.original_step


def trajectory_checks(arrays, initial_feedback, home, limits):
  """Per-world finite/continuity/issued-action checks, only active first episodes."""
  active = arrays["active"]
  t, n = active.shape
  result = []
  for world in range(n):
    mask = active[:, world]
    finite = all(
      np.isfinite(value[:, world][mask]).all()
      for value in arrays.values()
      if value.dtype.kind == "f"
    )
    expected_active = np.arange(t) < int(mask.sum())
    continuity = bool(np.array_equal(mask, expected_active))
    initial = bool(
      np.array_equal(
        arrays["obs"][0, world, 231:243].view(np.uint32),
        initial_feedback[world].view(np.uint32),
      )
      and np.array_equal(initial_feedback[world], np.zeros(12, dtype=np.float32))
    )
    for k in range(1, int(mask.sum())):
      continuity &= np.array_equal(
        arrays["obs"][k, world, :201].view(np.uint32),
        arrays["obs"][k - 1, world, 67:].view(np.uint32),
      )
      continuity &= np.array_equal(
        arrays["obs"][k, world, 231:243].view(np.uint32),
        arrays["actions"][k - 1, world].view(np.uint32),
      )
    expected_labels = (arrays["issued_targets"][:, world] - home[world]) / np.float32(
      0.75
    )
    expected = expected_labels[mask]
    actual = arrays["actions"][:, world][mask]
    error = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    spacing = np.spacing(np.abs(expected)).astype(np.float64)
    # Native labels are never changed. Independent CPU division may differ
    # from CUDA scalar division by rounding; history comparisons stay exact.
    feedback = bool(
      np.all(
        np.where(
          expected == 0, actual == 0, error <= FEEDBACK_VALIDATION_ULPS * spacing
        )
      )
    )
    in_limits = bool(
      np.all(arrays["issued_targets"][:, world][mask] >= limits[world, :, 0])
      and np.all(arrays["issued_targets"][:, world][mask] <= limits[world, :, 1])
    )
    result.append(
      {
        "finite": bool(finite),
        "history_continuity": bool(continuity),
        "initial_feedback_matches": initial,
        "issued_feedback_valid": feedback,
        "feedback_recompute_max_abs_error": float(np.max(error)) if error.size else 0.0,
        "issued_targets_in_limits": in_limits,
        "active_transitions": int(mask.sum()),
      }
    )
  return result


def classify_worlds(cohort, audit_result, stats, checks, capture_complete):
  outcomes = []
  for world, check in enumerate(checks):
    strict = bool(audit_result["strict_physical_accepted_per_trial"][world])
    guard = bool(stats.ready_ever[world] and not stats.false_ready_ever[world])
    reasons = []
    for ok, reason in (
      (capture_complete, "incomplete_capture"),
      (strict, "native_strict_physical"),
      (guard, "native_guard"),
      (check["active_transitions"] == 750, "not_750_first_episode_controls"),
      (abs(stats.elapsed[world] - 15.0) < 1e-7, "not_15_seconds"),
    ):
      if not ok:
        reasons.append(reason)
    reasons.extend(
      key
      for key in (
        "finite",
        "history_continuity",
        "initial_feedback_matches",
        "issued_feedback_valid",
        "issued_targets_in_limits",
      )
      if not check[key]
    )
    outcomes.append(
      {
        "world_id": world,
        "trajectory_id": f"{cohort['id']}_world{world:03d}",
        "split": cohort["split_by_world_id"][str(world)],
        "eligible": not reasons,
        "rejection_reasons": reasons,
        "strict_physical_accepted": strict,
        "guard_pass": guard,
        "retained_success": bool(audit_result["retained_success_per_trial"][world]),
        "finished": bool(stats.finished[world]),
        "failed": bool(stats.failed[world]),
        "ready_ever": bool(stats.ready_ever[world]),
        "false_ready_ever": bool(stats.false_ready_ever[world]),
        "joint_limit_ever": bool(stats.joint_limit_ever[world]),
        "torque_saturation_fraction": audit_result[
          "torque_saturated_fraction_per_trial"
        ][world],
        "observed_seconds": float(stats.elapsed[world]),
        **check,
      }
    )
  return outcomes


def save_archives(output, arrays, outcomes, initial_feedback):
  archives = {}
  for name, eligible in (("eligible", True), ("rejected", False)):
    ids = np.array(
      [x["world_id"] for x in outcomes if x["eligible"] is eligible], dtype=np.int64
    )
    payload = {key: value[:, ids] for key, value in arrays.items()}
    payload["world_ids"] = ids
    payload["initial_feedback"] = initial_feedback[ids]
    path = output / (name + ".npz")
    with path.open("xb") as stream:
      np.savez_compressed(stream, **payload)
    archives[name] = {
      "path": path.name,
      "sha256": digest(path),
      "world_ids": ids.tolist(),
    }
  return archives


def collect(reg, reg_path, output):
  paths, policy_document = validate_registration(reg, reg_path, selected=True)
  require(
    output.resolve() == Path(reg["execution"]["output"]).resolve(),
    "CLI output differs from selected supervisor output",
  )
  require(not output.exists(), "Fresh output required; no retry or overwrite")
  repo = Path(reg["source_repo"]).resolve()
  require(
    repo not in output.resolve().parents and output.resolve() != repo,
    "Collection output must be outside source",
  )
  require(
    all(output.resolve() not in path.parents for path in paths.values()),
    "Output cannot contain bound input",
  )
  registration_bytes = Path(reg_path).read_bytes()
  require(
    json.loads(registration_bytes) == reg,
    "Registration argument differs from frozen bytes",
  )
  output.mkdir(parents=True, exist_ok=False)
  (output / "registration.json").write_bytes(registration_bytes)
  (output / "supervisor_declaration.json").write_bytes(
    paths["external_supervisor_registration"].read_bytes()
  )
  times, targets = load_prefix(paths["trajectory"])
  cohort = reg["cohorts"][reg["execution"]["selected_cohort"]]
  sys.path.insert(0, str(repo / "src"))
  sys.path.insert(0, str(repo / "skateboard/tools"))
  import torch

  audit = importlib.import_module("mount_audit")
  mount = importlib.import_module("mjlab.tasks.pupper_skate.mdp.mount")
  require(
    Path(cast(str, audit.__file__)).resolve()
    == repo / "skateboard/tools/mount_audit.py",
    "Wrong audit",
  )
  device = reg["execution"]["device"]
  torch.set_num_threads(reg["execution"]["cpu_threads"])

  def make_action(raw, target):
    return (
      torch.as_tensor(target, dtype=torch.float32, device=raw.device)[None, :]
      - raw.scene["robot"].data.default_joint_pos
    ) / 0.75

  capture = VectorCapture(audit, mount, cohort, times, targets, make_action)
  started, cpu = time.perf_counter(), time.process_time()
  result, error = None, None
  bindings_error = None
  try:
    with capture:
      result = audit.run_audit(
        "board-floor-fixed",
        paths["policy"],
        cohort["num_worlds"],
        cohort["seed"],
        device,
        rider_policy=paths["rider"],
        criterion="combined",
        on_frame=capture.on_frame,
        nominal=cohort["nominal"],
        home_hold_seconds=0.0,
      )
  except BaseException as caught:
    error = repr(caught)
    raise
  finally:
    try:
      arrays = capture.arrays()
      write_json(output / "audit.json", result)
      try:
        require(
          Path(reg_path).read_bytes() == registration_bytes,
          "Registration bytes changed during collection",
        )
        validate_registration(reg, reg_path, selected=True)
      except BaseException as changed:
        bindings_error = repr(changed)
      complete = (
        error is None
        and result is not None
        and capture.pending is None
        and bindings_error is None
        and capture.step_completed == capture.policy_completed == len(capture.rows) - 1
      )
      if arrays:
        checks = trajectory_checks(
          arrays, capture.initial_feedback, capture.home, capture.limits
        )
        if result is not None:
          outcomes = classify_worlds(cohort, result, capture.stats, checks, complete)
        else:
          outcomes = [
            {
              "world_id": i,
              "trajectory_id": f"{cohort['id']}_world{i:03d}",
              "split": cohort["split_by_world_id"][str(i)],
              "eligible": False,
              "rejection_reasons": ["collection_exception"],
              **check,
            }
            for i, check in enumerate(checks)
          ]
        archives = save_archives(output, arrays, outcomes, capture.initial_feedback)
      else:
        outcomes, archives = [], {}
      manifest = {
        "schema_version": 1,
        "format": "board_mount_demonstrations_v1",
        "cohort": cohort,
        "registration": {
          "path": "registration.json",
          "sha256": hashlib.sha256(registration_bytes).hexdigest(),
        },
        "external_supervisor_registration": {
          "path": "supervisor_declaration.json",
          "sha256": reg["execution"]["external_supervisor_registration"]["sha256"],
        },
        "audit": {"path": "audit.json", "sha256": digest(output / "audit.json")},
        "clock": {
          "control_dt": DT,
          "physics_dt": PHYSICS_DT,
          "total_controls": CONTROLS,
          "prefix_controls": PREFIX_CONTROLS,
          "maximum_suffix_calls": 422,
          "phase_definitions": PHASES,
        },
        "home": policy_document["default_joint_pos"],
        "action_scale": 0.75,
        "joint_lower_limits": policy_document["joint_lower_limits"],
        "joint_upper_limits": policy_document["joint_upper_limits"],
        "source_checkpoint_sha256": NATIVE_SHA,
        "source_policy_sha256": POLICY_SHA,
        "source_policy_stage": "one_foot_fixed",
        "source_actor_updates_completed": 500,
        "source_revision": reg["source_revision"],
        "source_manifest_sha256": reg["inputs"]["source_manifest"]["sha256"],
        "trajectory_sha256": PREFIX_SHA,
        "verification_sha256": PROOF_SHA,
        "source_bindings": reg["inputs"],
        "archives": archives,
        "dataset_sha256": archives.get("eligible", {}).get("sha256"),
        "outcomes": outcomes,
        "eligible_archive_sha256": archives.get("eligible", {}).get("sha256"),
        "dataset_identity_note": "Producer dataset_sha256 identifies eligible.npz; BC loader hashes the complete manifest including rejected data and all bindings for training metadata.",
        "capture_complete": complete,
        "error": error,
        "bindings_error": bindings_error,
        "input_and_source_hashes_unchanged": bindings_error is None,
        "backend": {
          "physics_device_requested": device,
          "physics_device_actual": str(capture.raw.device)
          if capture.raw is not None
          else None,
          "torch_version": torch.__version__,
          "torch_cuda": torch.version.cuda,
          "actor": "unchanged native JSON loader: CPU NumPy float64 forward, output float32 on physics device",
          "Mac_or_other_backend_equivalence_claimed": False,
        },
        "accounting": {
          "policy_batch_attempts": capture.policy_attempts,
          "policy_batch_completed": capture.policy_completed,
          "suffix_batch_attempts": capture.suffix_attempts,
          "suffix_batch_completed": capture.suffix_completed,
          "suffix_rows_attempted": capture.suffix_attempts * capture.n,
          "suffix_rows_completed": capture.suffix_completed * capture.n,
          "suffix_active_first_episode_rows_attempted": capture.suffix_active_rows,
          "suffix_active_first_episode_rows_completed": capture.suffix_active_rows_completed,
          "prefix_batch_commands_completed": min(
            capture.policy_completed, PREFIX_CONTROLS
          ),
          "step_attempts": capture.step_attempts,
          "batch_controls": capture.step_completed,
          "batch_physics_steps": capture.step_completed * 5,
          "native_physics_counter_delta": int(capture.raw._sim_step_counter)
          - capture.base_physics
          if capture.raw is not None
          else 0,
          "interrupted_substep_completion_unknown": capture.step_attempts
          != capture.step_completed,
          "physics_counter_note": "Native counter increments before sim.step; interrupted substep completion is unknown. Completed-control-derived counts are separate.",
          "world_controls": capture.step_completed * capture.n,
          "world_physics_steps": capture.step_completed * capture.n * 5,
          "active_first_episode_controls": int(arrays["active"].sum()) if arrays else 0,
          "active_first_episode_physics_steps": int(arrays["active"].sum()) * 5
          if arrays
          else 0,
          "collection_body_wall_s": time.perf_counter() - started,
          "collection_body_cpu_s": time.process_time() - cpu,
          "complete_child_cost_source": "external selected supervisor; body timing excludes earlier imports/setup",
        },
        "native_partial_reset_events": capture.reset_events,
        "shell_geometry_names": capture.shell_names,
        "semantics": {
          "phase_is_actor_input": False,
          "extra_observations": 0,
          "extra_rng_calls": 0,
          "extra_resets": 0,
          "native_partial_resets_consume_shared_rng": True,
          "finished_rows_still_evaluated_then_zeroed_by_original_audit": True,
          "only_whole_eligible_first_episodes_enter_BC": True,
          "native_label_and_history_bytes_preserved": True,
          "independent_cpu_feedback_recompute_max_float32_ulps": FEEDBACK_VALIDATION_ULPS,
          "independent_cpu_feedback_recompute_zero_requires_exact_match": True,
          "transient_pre_goal_contact_is_not_an_extra_disqualifier": True,
          "full_learned_freeboard_controller_qualification": False,
        },
      }
      write_json(output / "manifest.json", manifest)
    except BaseException as finalization_error:
      failure_receipt = {
        "capture_complete": False,
        "original_rollout_error": error,
        "capture_finalization_error": repr(finalization_error),
        "all_trajectories_eligible": False,
        "policy_attempts": capture.policy_attempts,
        "policy_completed": capture.policy_completed,
        "step_attempts": capture.step_attempts,
        "step_completed": capture.step_completed,
        "partial_files_are_not_an_admitted_dataset": True,
      }
      try:
        write_json(output / "capture_failure.json", failure_receipt)
      except BaseException as receipt_error:
        print(
          json.dumps({**failure_receipt, "failure_receipt_error": repr(receipt_error)}),
          file=sys.stderr,
        )
      if error is None:
        raise
      # Preserve the original rollout exception already propagating.
  return manifest


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--registration", type=Path, required=True)
  parser.add_argument("--registration-sha256", required=True)
  parser.add_argument("--output", type=Path)
  parser.add_argument("--run", action="store_true")
  args = parser.parse_args(argv)
  require(digest(args.registration) == args.registration_sha256, "Registration changed")
  reg = json.loads(args.registration.read_text())
  if not args.run:
    validate_registration(reg, args.registration)
    print(
      json.dumps(
        {"preparation_valid": True, "native_calls": 0, "execution_selected": False}
      )
    )
    return 0
  require(args.output is not None, "Fresh output required")
  manifest = collect(reg, args.registration, args.output.resolve())
  return 0 if manifest["capture_complete"] else 1


if __name__ == "__main__":
  raise SystemExit(main())
