"""Bounded real-environment restoration check; no policy inference or learning.

Four worlds,24 controls each, one explicit subset reset. A subprocess watchdog
preserves errors and terminates only its own worker. This is an integration
check, never a learned mount-success evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast


def sha(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def select_probe_entries(meta: dict) -> dict:
  """Resolve source/phase identities rather than assuming the old eight-row bank."""
  if meta["contract"] == "caster_robust_entry_v1":
    return {"initial": [0, 3, 4, 7], "subset_rows": [1, 3], "subset_entries": [2, 6]}
  if meta["contract"] != "caster_robust_entry_v2":
    raise ValueError("Unsupported restoration probe bank")
  by_role: dict[str, set[str]] = {"nominal": set(), "prepared": set()}
  lookup = {}
  for index, entry in enumerate(meta["entries"]):
    by_role[entry["curriculum_profile"]].add(entry["source_name"])
    key = (entry["source_name"], entry["start_elapsed_s"])
    if key in lookup:
      raise ValueError("Duplicate probe source/start")
    lookup[key] = index
  if any(len(names) != 2 for names in by_role.values()):
    raise ValueError(
      "Selected probe requires two nominal and two prepared source worlds"
    )
  nominal, prepared = (sorted(by_role[role]) for role in ("nominal", "prepared"))
  sources = nominal + prepared
  return {
    "initial": [
      lookup[(name, seconds)]
      for name, seconds in zip(sources, (0, 0, 15, 15), strict=True)
    ],
    "subset_rows": [1, 3],
    "subset_entries": [lookup[(nominal[1], 3)], lookup[(prepared[1], 9)]],
    "source_worlds": sources,
    "initial_levels_s": [0, 0, 15, 15],
    "subset_levels_s": [3, 9],
  }


def audit_bank_source_rows(
  meta: dict, bank: dict, policy: dict, selection_path: Path
) -> dict:
  """Compare every saved row/model to its actual source; no forward or dynamics.

  This checks recorded geometry/state mapping. It does not recompute contacts or
  prove that every suffix is dynamically stable under a different controller.
  """
  import mujoco
  import numpy as np
  from skateboard.caster_mount.controller_runtime import yaw
  from skateboard.caster_mount.robust_entry import (
    MODEL_FIELDS,
    load_verified_source_report,
    physical_layout,
  )

  selection = json.loads(selection_path.read_text())
  if set(selection["sources"]) != set(meta["sources"]):
    raise ValueError("Source audit selection differs from bank")
  checked = []
  for name, selected in selection["sources"].items():
    directory = Path(selected["path"])
    report, _ = load_verified_source_report(
      directory,
      meta["source_policy_sha256"],
      successful_trajectory=True,
      expected_report_sha256=selected["report_sha256"],
    )
    source = meta["sources"][name]
    if source["source_report_sha256"] != selected["report_sha256"]:
      raise ValueError("Bank source report differs from selected source")
    for filename in ("trace.npz", "template_model.mjb", "model_fields.npz"):
      if source[f"source_{filename.replace('.', '_')}_sha256"] != sha(
        directory / filename
      ):
        raise ValueError("Bank artifact provenance differs from actual selected source")
    model = mujoco.MjModel.from_binary_path(str(directory / "template_model.mjb"))
    if physical_layout(model) != meta["layout"]:
      raise ValueError("Source invariant geometry/layout differs from bank")
    with np.load(directory / "trace.npz", allow_pickle=False) as z:
      trace = {key: z[key].copy() for key in z.files}
    with np.load(directory / "model_fields.npz", allow_pickle=False) as z:
      world = {
        key: np.asarray(z[key] if key in z else getattr(model, key), dtype=np.float32)
        for key in MODEL_FIELDS
      }
    origin = np.asarray(source["source_origin"], dtype=np.float32)
    latch = np.flatnonzero(
      np.isclose(trace["time_s"], report["timeline_s"]["circle"] + 2, atol=1e-9, rtol=0)
    )
    frame_zero = np.flatnonzero(
      np.isclose(
        trace["time_s"], report["timeline_s"]["mount_motion_start"], atol=1e-9, rtol=0
      )
    )
    if len(latch) != 1 or len(frame_zero) != 1:
      raise ValueError("Missing original source yaw/frame-zero boundary")
    yaw_offset = yaw(trace["qpos"][latch[0], 3:7]) - yaw(
      np.asarray(policy["motion"]["anchor_quat_wxyz"][0])
    )
    translation = np.r_[trace["qpos"][frame_zero[0], :2] - origin[:2], 0.0]
    for row, entry in enumerate(meta["entries"]):
      if entry["source_name"] != name:
        continue
      index = entry["source_trace_index"]
      if not np.isclose(
        trace["time_s"][index], entry["source_boundary_s"], atol=1e-9, rtol=0
      ):
        raise ValueError("Entry source time/index mismatch")
      qpos = trace["qpos"][index].copy()
      for address in (0, 19):
        qpos[address : address + 3] -= origin
      expected = {
        "qpos": qpos,
        "qvel": trace["qvel"][index],
        "joint_target": trace["joint_target"][index],
        "action_history": trace["faded_action"][[index, index - 1, index - 2]],
        "encoder_bias": trace["encoder_bias"][index],
        "yaw_offset": yaw_offset,
        "reference_translation": translation,
        "motor_history": trace["unlagged_physical_joint_target_substeps"][index, -9:],
        "start_control_tick": round(entry["start_elapsed_s"] * 52),
        **{f"model__{key}": value for key, value in world.items()},
      }
      for key, value in expected.items():
        if not np.array_equal(bank[key][row], np.asarray(value, dtype=bank[key].dtype)):
          raise ValueError(f"Recorded row{row} differs from source: {key}")
      checked.append(
        {
          "entry": row,
          "source": name,
          "start_elapsed_s": entry["start_elapsed_s"],
          "source_trace_index": index,
        }
      )
  if len(checked) != len(meta["entries"]):
    raise ValueError("Not every bank row was audited")
  return {
    "pass": True,
    "rows": len(checked),
    "sources": len(selection["sources"]),
    "selection_sha256": sha(selection_path),
    "entries": checked,
    "scope": "Exact recorded state/model and invariant geometry mapping; no forward, contacts recomputation, dynamics or NN",
  }


def run_worker(args: argparse.Namespace) -> int:
  started, cpu = time.monotonic(), time.process_time()
  report: dict[str, Any] = {
    "pass": False,
    "failure": None,
    "stage": "imports",
    "world_control_intervals": 0,
    "world_physics_steps": 0,
    "nn_calls": 0,
    "optimizer_steps": 0,
    "source_sha256": args.source_sha256,
  }
  records: list[dict] = []
  env = None

  def stop(signum, frame):
    del signum, frame
    raise RuntimeError("Selected restoration probe wall budget exhausted")

  signal.signal(signal.SIGTERM, stop)
  try:
    import numpy as np
    import torch

    torch.set_num_threads(4)
    from skateboard.caster_mount.controller_runtime import relative_orientation
    from skateboard.caster_mount.robust_entry import MODEL_FIELDS, read_robust_bank
    from skateboard.caster_mount.robust_env import configure_robust_env

    import mjlab.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    def array(value):
      return value.detach().cpu().numpy().copy()

    def close(actual, expected, name, atol: float = 2e-6, rtol: float = 0.0):
      actual, expected = np.asarray(actual), np.asarray(expected)
      if actual.shape != expected.shape or not np.allclose(
        actual, expected, atol=atol, rtol=rtol
      ):
        error = (
          None
          if actual.shape != expected.shape
          else float(np.max(abs(actual - expected)))
        )
        raise AssertionError(
          f"{name} mismatch: {actual.shape} vs {expected.shape}, max_error={error}"
        )
      return float(np.max(abs(actual - expected))) if actual.size else 0.0

    meta, bank = read_robust_bank(args.bank)
    policy = json.loads(args.policy.read_text())
    if sha(args.policy) != meta["source_policy_sha256"]:
      raise ValueError("Probe policy metadata differs from bank")
    default = np.asarray(policy["default_joint_pos"], dtype=np.float32)
    lower, upper = (
      np.asarray(policy[k], dtype=np.float32)
      for k in ("joint_lower_limits", "joint_upper_limits")
    )
    motion = {k: np.asarray(v, dtype=np.float32) for k, v in policy["motion"].items()}
    entry_plan = select_probe_entries(meta)
    selected = entry_plan["initial"].copy()
    if meta["contract"] == "caster_robust_entry_v2":
      if args.source_selection is None:
        raise ValueError("V2 restoration probe requires the selected source manifest")
      report["all_recorded_rows_audit"] = audit_bank_source_rows(
        meta, bank, policy, args.source_selection
      )
    report.update(
      bank_sha256=sha(args.bank),
      policy_sha256=sha(args.policy),
      initial_entries=selected.copy(),
      entry_plan=entry_plan,
      profile="four paired recorded worlds",
      threads=4,
    )
    cfg = load_env_cfg("Mjlab-Tracking-SkateMount-Caster1-Pupper-v3")
    report["base_configuration"] = "production load_env_cfg(TASK), play=False"
    cfg.scene.num_envs, cfg.seed = 4, 43
    report["configuration"] = configure_robust_env(cfg, args.bank)
    cfg.auto_reset = False
    report["manual_reset_for_probe"] = True
    report["stage"] = "construct_environment"
    with torch.inference_mode():
      env = cast(Any, ManagerBasedRlEnv(cfg=cfg, device="cpu"))
      cmd = env.command_manager.get_term("motion")
      cmd.set_entry_selector(
        lambda command, ids: torch.as_tensor(selected, device=command.device)[ids]
      )
      original_step = env.sim.step

      def counted_step():
        original_step()
        report["world_physics_steps"] += 4

      env.sim.step = counted_step
      report["stage"] = "initial_reset"
      obs, _ = env.reset()
      robot = env.scene["robot"]
      term = env.action_manager.get_term("joint_pos")
      group = robot._builtin_group._delayed_groups[0]
      report["maximum_observation_error"] = 0.0
      report["maximum_target_error"] = 0.0
      report["model_comparison"] = {}

      def check_observations(obs, label):
        actual = array(obs["actor"])
        expected = []
        for row, entry_id in enumerate(array(cmd.selected_entry_ids)):
          frame = int(array(cmd.time_steps)[row])
          expected.append(
            np.concatenate(
              (
                motion["joint_pos"][frame],
                motion["joint_vel"][frame],
                relative_orientation(
                  array(robot.data.root_link_quat_w)[row],
                  motion["anchor_quat_wxyz"][frame],
                  float(bank["yaw_offset"][entry_id]),
                ),
                array(robot.data.root_link_ang_vel_b)[row],
                array(robot.data.joint_pos_biased)[row] - default,
                array(robot.data.joint_vel)[row],
                array(env.action_manager.action)[row],
              )
            ).astype(np.float32)
          )
        error = close(actual, np.clip(np.asarray(expected), -100, 100), label)
        report["maximum_observation_error"] = max(
          report["maximum_observation_error"], error
        )

      def check_models():
        ids = array(cmd.selected_entry_ids)
        derived = {
          "actuator_acc0",
          "body_invweight0",
          "body_subtreemass",
          "dof_invweight0",
          "tendon_invweight0",
          "tendon_length0",
        }
        for name in MODEL_FIELDS:
          observed, expected = (
            array(getattr(env.sim.model, name)),
            bank[f"model__{name}"][ids],
          )
          error = close(
            observed,
            expected,
            f"model:{name}",
            atol=2e-6 if name in derived else 0,
            rtol=3e-4 if name in derived else 0,
          )
          report["model_comparison"][name] = {
            "max_abs_error": error,
            "recomputed": name in derived,
          }
        statistic = env.sim.wp_model.stat.meaninertia.numpy()
        if (
          statistic.shape != (4,)
          or not np.isfinite(statistic).all()
          or not (statistic > 0).all()
        ):
          raise AssertionError("Solver meaninertia must be positive finite per-world")
        report["per_world_meaninertia"] = statistic.tolist()

      def check_restored(rows):
        ids = array(cmd.selected_entry_ids)[rows]
        expected = bank["qpos"][ids].copy()
        origins = array(env.scene.env_origins)[rows]
        for address in (0, 19):
          expected[:, address : address + 3] += origins
        close(array(env.sim.data.qpos)[rows], expected, "restored qpos", atol=0)
        close(
          array(env.sim.data.qvel)[rows], bank["qvel"][ids], "restored qvel", atol=0
        )
        close(
          array(robot.data.encoder_bias)[rows],
          bank["encoder_bias"][ids],
          "restored bias",
          atol=0,
        )
        close(
          array(env.action_manager.action)[rows],
          bank["action_history"][ids, 0],
          "restored raw history",
          atol=0,
        )
        close(
          array(group.delay_buffer._buffer.buffer)[rows],
          bank["motor_history"][ids],
          "restored physical queue",
          atol=2e-6,
        )
        close(
          array(cmd.reference_control_ticks)[rows],
          bank["start_control_tick"][ids],
          "restored integer clock",
          atol=0,
        )
        close(
          array(env.sim.data.mocap_pos)[rows, :, 2],
          (origins[:, 2] - 0.01)[:, None],
          "submerged stop",
        )

      report["stage"] = "initial_models_observations"
      check_models()
      check_restored(np.arange(4))
      check_observations(obs, "initial69obs")
      report["stage"] = "target_clipping_bias"
      raw_before, processed_before = (
        term._raw_actions.clone(),
        term._processed_actions.clone(),
      )
      target_before = robot.data.joint_pos_target.clone()
      stress = torch.as_tensor(
        np.tile(np.array([-100.0, 100.0] * 6, dtype=np.float32), (4, 1)),
        device=env.device,
      )
      term.process_actions(stress)
      term.apply_actions()
      expected = np.clip(default[None] + 0.75 * array(stress), lower, upper)
      e1 = close(array(term._processed_actions), expected, "encoder clipping")
      e2 = close(
        array(robot.data.joint_pos_target),
        expected - array(robot.data.encoder_bias),
        "single bias subtraction",
      )
      report["maximum_target_error"] = max(e1, e2)
      term._raw_actions.copy_(raw_before)
      term._processed_actions.copy_(processed_before)
      robot.data.joint_pos_target.copy_(target_before)
      for step in range(24):
        report["stage"] = f"control_{step}"
        obs, _, terminated, truncated, _ = env.step(env.action_manager.action.clone())
        report["world_control_intervals"] += 4
        check_observations(obs, f"control{step}:69obs")
        records.append(
          {
            "qpos": array(env.sim.data.qpos),
            "qvel": array(env.sim.data.qvel),
            "reference_ticks": array(cmd.reference_control_ticks),
            "reference_frames": array(cmd.time_steps),
            "actor": array(obs["actor"]),
            "entries": array(cmd.selected_entry_ids),
          }
        )
        if (terminated | truncated).any():
          raise AssertionError(
            f"Held-action integration probe terminated at control{step}; not a neural-policy test"
          )
        if step == 11:
          report["stage"] = "subset_reset"
          live, reset = np.array([0, 2]), torch.tensor([1, 3], device=env.device)
          before = {
            "qpos": array(env.sim.data.qpos)[live],
            "qvel": array(env.sim.data.qvel)[live],
            "ticks": array(cmd.reference_control_ticks)[live],
            "actor": array(obs["actor"])[live],
            "queue": array(group.delay_buffer._buffer.buffer)[live],
            "meaninertia": env.sim.wp_model.stat.meaninertia.numpy()[live].copy(),
            **{
              name: array(getattr(env.sim.model, name))[live] for name in MODEL_FIELDS
            },
          }
          for row, entry_id in zip(
            entry_plan["subset_rows"], entry_plan["subset_entries"], strict=True
          ):
            selected[row] = entry_id
          obs, _ = env.reset(env_ids=reset)
          for key, value in {
            "qpos": array(env.sim.data.qpos)[live],
            "qvel": array(env.sim.data.qvel)[live],
            "ticks": array(cmd.reference_control_ticks)[live],
            "actor": array(obs["actor"])[live],
            "queue": array(group.delay_buffer._buffer.buffer)[live],
            "meaninertia": env.sim.wp_model.stat.meaninertia.numpy()[live].copy(),
            **{
              name: array(getattr(env.sim.model, name))[live] for name in MODEL_FIELDS
            },
          }.items():
            close(value, before[key], f"unaffected live rows:{key}", atol=0)
          check_restored(np.array([1, 3]))
          check_models()
          check_observations(obs, "subset69obs")
          report["subset_reset_live_rows_identical"] = True
      report["stage"] = "complete"
      report["pass"] = True
  except BaseException as exc:
    report["failure"] = {
      "type": type(exc).__name__,
      "message": str(exc),
      "traceback": traceback.format_exc(),
    }
  finally:
    report.update(
      wall_seconds=time.monotonic() - started,
      cpu_seconds=time.process_time() - cpu,
      scope="Integration validation only; recorded held actions, zero NN/optimizer, not mounting success",
    )
    if records:
      import numpy as np

      np.savez_compressed(
        args.output / "trace.npz",
        **cast(
          dict[str, Any], {k: np.asarray([r[k] for r in records]) for k in records[0]}
        ),
      )
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    if env is not None:
      env.close()
  return 0 if report["pass"] else 1


def main(argv=None):
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--bank", type=Path, required=True)
  p.add_argument("--policy", type=Path, required=True)
  p.add_argument("--output", type=Path, required=True)
  p.add_argument(
    "--source-selection",
    type=Path,
    help="Frozen source selection for the v2 all-row mapping audit",
  )
  p.add_argument("--worker", action="store_true")
  p.add_argument("--source-sha256", default="")
  args = p.parse_args(argv)
  if args.worker:
    return run_worker(args)
  args.output.mkdir(parents=True, exist_ok=False)
  start, epoch = time.monotonic(), time.time()
  before = resource.getrusage(resource.RUSAGE_CHILDREN)
  cmd = [
    sys.executable,
    str(Path(__file__).resolve()),
    "--worker",
    "--bank",
    str(args.bank.resolve()),
    "--policy",
    str(args.policy.resolve()),
    "--output",
    str(args.output.resolve()),
    "--source-sha256",
    sha(Path(__file__)),
  ]
  if args.source_selection is not None:
    cmd.extend(["--source-selection", str(args.source_selection.resolve())])
  record = {
    "command": cmd,
    "started_utc": datetime.now(timezone.utc).isoformat(),
    "wall_cap_s": 180,
    "maximum_world_controls": 96,
    "maximum_world_physics_steps": 960,
    "nn_calls": 0,
    "optimizer_steps": 0,
    "bank_sha256": sha(args.bank),
    "policy_sha256": sha(args.policy),
    "source_sha256": {
      name: sha(Path(__file__).with_name(name))
      for name in [
        "robust_restore_probe.py",
        "robust_entry.py",
        "robust_env.py",
        "robust_curriculum.py",
      ]
    },
  }
  if args.source_selection is not None:
    record["source_selection_sha256"] = sha(args.source_selection)
  (args.output / "protocol.json").write_text(json.dumps(record, indent=2) + "\n")
  timed_out = False
  with (args.output / "stdout.log").open("x") as log:
    child = subprocess.Popen(
      cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
    )
    print(
      json.dumps({"owned_pid": child.pid, "started_utc": record["started_utc"]}),
      flush=True,
    )
    try:
      code = child.wait(timeout=175)
    except subprocess.TimeoutExpired:
      timed_out = True
      os.killpg(child.pid, signal.SIGTERM)
      try:
        code = child.wait(timeout=5)
      except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        code = child.wait()
  after = resource.getrusage(resource.RUSAGE_CHILDREN)
  record.update(
    returncode=code,
    timed_out=timed_out,
    wall_seconds=time.monotonic() - start,
    utc_elapsed_seconds=time.time() - epoch,
    finished_utc=datetime.now(timezone.utc).isoformat(),
    child_cpu_seconds=after.ru_utime
    + after.ru_stime
    - before.ru_utime
    - before.ru_stime,
    maxrss_bytes=after.ru_maxrss,
  )
  (args.output / "process.json").write_text(json.dumps(record, indent=2) + "\n")
  print(
    json.dumps(
      {
        k: record[k]
        for k in ["returncode", "timed_out", "wall_seconds", "child_cpu_seconds"]
      }
    ),
    flush=True,
  )
  return code


if __name__ == "__main__":
  raise SystemExit(main())
