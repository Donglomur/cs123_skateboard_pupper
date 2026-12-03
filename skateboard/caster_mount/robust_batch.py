"""Checkpointed robustness pilot orchestration; no ML imports in the parent.

The optional root-authored selected-readouts.json contains an ordered ``cases``
list. Each item names ``name``, ``candidate_update``, ``profile``, ``seed``,
``max_seconds``, ``requires`` and explicit controller ``argv``. Paths in argv use
only {candidate_policy}, {walk_policy}, {ride_policy}, {motion}, {output} tokens.
A prepared case must require an earlier nominal case for that same candidate.
No evaluation is selected when this file is absent. This pilot does not expose
the protected seeds101..116. A later protected experiment needs its own selection.

An optional training-recipe.json selects goal_reverse_v2 explicitly. V2 requires
both a selected trainer dose and a matching explicit readout plan; neither is
inferred from the legacy pilot defaults.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import resource
import shutil
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

BASE_HASHES = {
  "aa0fbf5fad6d8c39791bdc4ff4032382786ae98cc76ffd8be8675ebff25b7872",
}
INPUTS = {
  "base": "inputs/base.pt",
  "anchors": "inputs/anchors.npz",
  "entry_bank": "inputs/robust_entry.npz",
  "base_policy": "inputs/base_policy.json",
  "public_base_policy": "skateboard/policies/skate_mount_caster_residual_v2_policy.json",
  "walk_policy": "inputs/default_policy.json",
  "ride_policy": "skateboard/policies/split_caster1_steer_v19_max0.3_policy.json",
  "motion": "src/mjlab/tasks/tracking/config/pupper/tricks/skate_mount.npz",
}
PINNED = {
  "base_policy": "176dd31ecd9d8c8211b3a9351dc18a3d7deae7c00c31cd690297f3da7e6fbbf2",
  "public_base_policy": "176dd31ecd9d8c8211b3a9351dc18a3d7deae7c00c31cd690297f3da7e6fbbf2",
  "walk_policy": "ecf3a4ab8ea392dccda64977faa29d813dadc0d6099ae3abff5f84cc57156712",
  "ride_policy": "d8e0d211a744dd1381434c07b41655f0a4525e6dfac7e3065a0da3b7e1d73f85",
  "motion": "77ff9aa2d128295c94914167ab014f9cb0a18bd92b2d11a7d0e2f42ab7d74855",
}


def digest(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, value) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  temporary = path.with_name(path.name + ".tmp")
  temporary.write_text(
    json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
  )
  temporary.replace(path)


def preserve(run: Path, durable: Path) -> None:
  hashes = {}
  for path in sorted(run.rglob("*")):
    if not path.is_file() or path.is_symlink() or path.name.endswith((".tmp", ".flag")):
      continue
    if path.name == "artifact_manifest.json":
      continue
    relative = path.relative_to(run)
    target = durable / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    value = digest(path)
    if not target.exists() or digest(target) != value:
      temporary = target.with_name(target.name + ".tmp")
      shutil.copyfile(path, temporary)
      temporary.replace(target)
    hashes[str(relative)] = value
  record = {"sha256": hashes, "qualified": False}
  atomic_json(run / "artifact_manifest.json", record)
  atomic_json(durable / "artifact_manifest.json", record)


def option(argv: list[str], flag: str) -> str:
  if argv.count(flag) != 1:
    raise ValueError(f"Readout requires exactly one {flag}")
  index = argv.index(flag)
  if index + 1 == len(argv):
    raise ValueError(f"Readout lacks value for {flag}")
  return argv[index + 1]


def validate_readout_options(argv: list[str]) -> None:
  """Reject argparse abbreviations/overrides before any selected physics runs."""
  values = {
    "--mount-policy",
    "--walk-policy",
    "--ride-policy",
    "--reference-motion",
    "--output",
    "--profile",
    "--seed",
    "--device",
    "--control-hz",
    "--walk-motion-seconds",
    "--walk-speed",
    "--walk-settle-seconds",
    "--board-start-x-offset",
    "--mount-final-hold-seconds",
    "--ride-seconds",
    "--ride-speed",
    "--max-control-steps",
    "--prepared-alpha",
  }
  switches = {"--skip-triangle", "--record-joint-margin"}
  seen = set()
  index = 0
  while index < len(argv):
    flag = argv[index]
    if flag in seen or flag not in values | switches:
      raise ValueError(
        f"Readout contains duplicate or unsupported exact option: {flag}"
      )
    seen.add(flag)
    index += 1
    if flag in values:
      if index == len(argv) or argv[index].startswith("--"):
        raise ValueError(f"Readout lacks a value for {flag}")
      index += 1


def selected_readouts(
  source: Path,
  *,
  training_recipe: str | None = None,
  checkpoints: tuple[int, ...] = (40, 56, 104, 200),
) -> list[dict]:
  path = source / "selected-readouts.json"
  if not path.exists():
    if training_recipe is not None:
      raise ValueError("v2 readout plan has not been selected")
    return []
  plan = json.loads(path.read_text())
  if plan.get("schema_version") != 1 or not isinstance(plan.get("cases"), list):
    raise ValueError("Invalid root-owned readout plan")
  if plan.get("recipe") != training_recipe:
    raise ValueError("Readout plan does not match the selected training recipe")
  if training_recipe is not None and not plan["cases"]:
    raise ValueError("v2 readout plan has not been selected")
  prior = {}
  for case in plan["cases"]:
    name = case["name"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in prior:
      raise ValueError("Readout names must be unique safe path components")
    if (
      type(case["candidate_update"]) is not int
      or case["candidate_update"] not in checkpoints
    ):
      raise ValueError("Readout must select a declared pilot checkpoint")
    profiles = (
      ("nominal", "prepared", "prepared_contracted")
      if training_recipe == "goal_reverse_v2"
      else ("nominal", "prepared")
    )
    if case["profile"] not in profiles:
      raise ValueError(
        "Readout profile is unsupported for the selected training recipe"
      )
    if type(case["seed"]) is not int or case["seed"] < 0 or 101 <= case["seed"] <= 116:
      raise ValueError("This pilot may not expose protected seeds101..116")
    if type(case["max_seconds"]) is not int or not 1 <= case["max_seconds"] <= 360:
      raise ValueError("Readout wall cap must be explicitly selected within360s")
    if not isinstance(case["requires"], list) or any(
      x not in prior for x in case["requires"]
    ):
      raise ValueError("Readout prerequisites must name earlier cases")
    if case["profile"] in ("prepared", "prepared_contracted") and not any(
      prior[x]["profile"] == "nominal"
      and prior[x]["candidate_update"] == case["candidate_update"]
      for x in case["requires"]
    ):
      raise ValueError(
        "Prepared readout requires a nominal pass for the same candidate"
      )
    argv = case["argv"]
    if not isinstance(argv, list) or not all(isinstance(x, str) for x in argv):
      raise ValueError("Readout argv must be an explicit string list")
    validate_readout_options(argv)
    if (
      training_recipe == "goal_reverse_v2"
      and case["profile"] == "nominal"
      and "--record-joint-margin" not in argv
    ):
      raise ValueError(
        "V2 nominal readout requires the selected520Hz joint-margin monitor"
      )
    required = {
      "--mount-policy": "{candidate_policy}",
      "--walk-policy": "{walk_policy}",
      "--ride-policy": "{ride_policy}",
      "--reference-motion": "{motion}",
      "--output": "{output}",
      "--profile": "prepared"
      if case["profile"] == "prepared_contracted"
      else case["profile"],
      "--seed": str(case["seed"]),
      "--device": "cuda:0",
      "--control-hz": "52",
    }
    for flag, expected in required.items():
      if option(argv, flag) != expected:
        raise ValueError(f"Readout {flag} differs from frozen selection")
    if case["profile"] == "prepared_contracted":
      alpha = case.get("prepared_alpha")
      if (
        type(alpha) not in (int, float)
        or not math.isfinite(alpha)
        or not 0 <= alpha < 1
      ):
        raise ValueError(
          "Contracted v2 readout requires explicit finite alpha in [0,1)"
        )
      if float(option(argv, "--prepared-alpha")) != alpha:
        raise ValueError("Readout --prepared-alpha differs from frozen selection")
    elif "prepared_alpha" in case or any(
      value.startswith("--prepared-alpha") for value in argv
    ):
      raise ValueError("Only contracted v2 readouts may select --prepared-alpha")
    if "--reference-mount" in argv or "--encoder-limit-teacher" in argv:
      raise ValueError("Readout must evaluate the learned candidate")
    expected_counts = case.get("expected_counts", {})
    if expected_counts and (
      set(expected_counts) != {"control_steps", "physics_steps", "policy_inferences"}
      or any(type(value) is not int or value <= 0 for value in expected_counts.values())
    ):
      raise ValueError("Readout expected counters must be positive selected integers")
    prior[name] = case
  return plan["cases"]


def selected_training_configuration(source: Path) -> dict | None:
  """Resolve explicit v2 selection without importing model or physics libraries."""
  path = source / "training-recipe.json"
  if not path.exists():
    return None
  if json.loads(path.read_text()) != {"recipe": "goal_reverse_v2"}:
    raise ValueError("Unknown or malformed explicit training recipe selection")
  from skateboard.caster_mount.robust_train import (
    selected_goal_reverse_v2_configuration,
  )

  config = selected_goal_reverse_v2_configuration()
  fields = {
    "max_updates",
    "critic_warmup_updates",
    "num_envs",
    "checkpoints",
    "max_seconds",
  }
  if not isinstance(config, dict) or not fields.issubset(config):
    raise ValueError("Selected v2 training configuration is incomplete")
  for key in ("max_updates", "num_envs"):
    if type(config[key]) is not int or config[key] <= 0:
      raise ValueError(f"Selected v2 {key} must be a positive integer")
  if config["max_updates"] < 2 or config["num_envs"] < 4:
    raise ValueError(
      "Selected v2 dose must include its mandatory4env/2update preflight"
    )
  warmup = config["critic_warmup_updates"]
  if type(warmup) is not int or not 0 <= warmup < config["max_updates"]:
    raise ValueError("Selected v2 critic warmup must leave an actor update")
  if warmup != 40:
    raise ValueError(
      "Selected v2 main critic warmup must match the trainer's40-update contract"
    )
  seconds = config["max_seconds"]
  if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
    raise ValueError("Selected v2 wall cap must be finite and positive")
  checkpoints = config["checkpoints"]
  if (
    not isinstance(checkpoints, (list, tuple))
    or not checkpoints
    or any(
      type(value) is not int or not 0 <= value <= config["max_updates"]
      for value in checkpoints
    )
    or list(checkpoints) != sorted(set(checkpoints))
    or checkpoints[0] != 0
    or checkpoints[-1] != config["max_updates"]
  ):
    raise ValueError(
      "Selected v2 checkpoint schedule must include initial and final updates"
    )
  return {**config, "checkpoints": list(checkpoints)}


def recipe(source: Path, archive_sha: str) -> dict:
  if not re.fullmatch(r"[0-9a-f]{64}", archive_sha):
    raise ValueError("Expected frozen source archive SHA256")
  config = selected_training_configuration(source)
  hashes = {name: digest(source / path) for name, path in INPUTS.items()}
  if hashes["base"] not in BASE_HASHES or any(
    hashes[k] != v for k, v in PINNED.items()
  ):
    raise ValueError("Qualified base/rider/walking/reference input changed")
  readouts = (
    selected_readouts(source)
    if config is None
    else selected_readouts(
      source,
      training_recipe="goal_reverse_v2",
      checkpoints=tuple(config["checkpoints"]),
    )
  )
  selected: dict = {
    "contract": "caster_robust_pilot_pipeline_v1",
    "archive_sha256": archive_sha,
    "inputs": hashes,
    "readouts": readouts,
    "preflight": {
      "envs": 4,
      "updates": 2,
      "critic_warmup_updates": 1,
      "max_seconds": 180,
    },
    "train": {
      "envs": 512,
      "updates": 200,
      "critic_warmup_updates": 40,
      "max_seconds": 1200,
    },
    "seed": 42,
    "fresh_physics_on_resume": True,
    "qualified": False,
  }
  if config is not None:
    selected.update(
      contract="caster_robust_pilot_pipeline_v2", recipe="goal_reverse_v2"
    )
    selected["preflight"].update(recipe="goal_reverse_v2", max_seconds=300)
    selected["train"] = {
      "recipe": "goal_reverse_v2",
      "envs": config["num_envs"],
      "updates": config["max_updates"],
      "critic_warmup_updates": config["critic_warmup_updates"],
      "max_seconds": config["max_seconds"],
      "checkpoints": config["checkpoints"],
    }
  return selected


class StopLatch:
  def __init__(self, path: Path):
    self.path = path
    self.child: subprocess.Popen[bytes] | None = None

  def request(self, *_args) -> None:
    self.path.touch()

  def requested(self) -> bool:
    return self.path.exists()


def invoke(
  command, output: Path, max_seconds: int, stop: StopLatch, *, train: bool, env: dict
) -> dict:
  before = resource.getrusage(resource.RUSAGE_CHILDREN)
  started = time.monotonic()
  code = 75
  if not stop.requested():
    with (output / "stdout_stderr.log").open("w") as log:
      stop.child = subprocess.Popen(
        command, stdout=log, stderr=subprocess.STDOUT, env=env
      )
      # The shared stop-file closes the fork/handler-installation race. Training
      # checks it before constructing physics and at every completed update.
      try:
        code = stop.child.wait(timeout=max_seconds + 30)
      except subprocess.TimeoutExpired:
        stop.child.kill()
        stop.child.wait()
        code = 2
      finally:
        stop.child = None
  after = resource.getrusage(resource.RUSAGE_CHILDREN)
  record = {
    "returncode": code,
    "wall_seconds": time.monotonic() - started,
    "child_cpu_seconds": after.ru_utime
    + after.ru_stime
    - before.ru_utime
    - before.ru_stime,
    "command": command,
  }
  # Persist known cost before parsing any potentially incomplete child output.
  atomic_json(output / "process.json", record)
  return record


def verified_complete(stage: Path, identity: str) -> dict | None:
  path = stage / "complete.json"
  if not path.exists():
    return None
  record = json.loads(path.read_text())
  if record["recipe_sha256"] != identity:
    raise ValueError("Completed stage recipe changed")
  attempt = stage / record["attempt"]
  if attempt.parent != stage or not re.fullmatch(r"attempt_[0-9]+", attempt.name):
    raise ValueError("Invalid completed attempt path")
  for name, value in record["artifacts"].items():
    if digest(attempt / name) != value:
      raise ValueError("Completed stage artifact changed")
  return record


def complete(stage: Path, output: Path, identity: str, **fields) -> dict:
  record = {
    "recipe_sha256": identity,
    "attempt": output.name,
    "artifacts": {
      str(p.relative_to(output)): digest(p) for p in output.rglob("*") if p.is_file()
    },
    **fields,
  }
  atomic_json(stage / "complete.json", record)
  return record


def new_attempt(stage: Path, *, resume: bool) -> Path:
  attempts = list(stage.glob("attempt_*"))
  if attempts and not resume:
    raise ValueError("Existing incomplete stage requires explicit resume")
  output = stage / f"attempt_{len(attempts) + 1:03d}"
  output.mkdir(parents=True, exist_ok=False)
  return output


def resume_stage(checkpoint: Path | None, run: Path, durable: Path) -> str | None:
  if checkpoint is None:
    return None
  checkpoint = checkpoint.resolve(strict=True)
  for root in (run.resolve(), durable.resolve()):
    if checkpoint.is_relative_to(root):
      relative = checkpoint.relative_to(root)
      if len(relative.parts) < 3 or relative.parts[0] not in ("preflight", "train"):
        raise ValueError("Resume checkpoint must belong to preflight or train")
      if checkpoint.name == "latest.pt":
        manifest_path = checkpoint.with_name("latest.json")
      elif re.fullmatch(r"model_[0-9]+\.pt", checkpoint.name):
        manifest_path = checkpoint.with_name(
          checkpoint.stem.replace("model_", "candidate_") + ".json"
        )
      else:
        raise ValueError("Resume checkpoint must be a native model_N.pt or latest.pt")
      manifest = json.loads(manifest_path.read_text())
      if manifest["checkpoint_sha256"] != digest(checkpoint):
        raise ValueError("Resume checkpoint differs from its completed manifest")
      return relative.parts[0]
  raise ValueError("Resume checkpoint is outside this owned run")


def candidate_policy(train_stage: Path, update: int, identity: str) -> Path:
  """Find retained checkpoints across preempted attempts without choosing weights."""
  candidates = []
  for manifest_path in sorted(
    train_stage.glob(f"attempt_*/training/candidate_{update}.json")
  ):
    launch = json.loads((manifest_path.parent.parent / "launch.json").read_text())
    if launch["recipe_sha256"] != identity:
      raise ValueError("Retained candidate belongs to another batch")
    manifest = json.loads(manifest_path.read_text())
    policy = manifest_path.parent / f"policy_{update}.json"
    native = manifest_path.parent / f"model_{update}.pt"
    if manifest["policy_sha256"] != digest(policy) or manifest[
      "checkpoint_sha256"
    ] != digest(native):
      raise ValueError("Retained candidate artifact changed")
    candidates.append(policy)
  if not candidates:
    raise ValueError(f"Selected readout checkpoint{update} is absent")
  if len({digest(path) for path in candidates}) != 1:
    raise ValueError(
      "Same completed-update label contains different actors; select a fresh batch"
    )
  return candidates[-1]


def train_argv(
  source: Path, output: Path, spec: dict, resume: Path | None
) -> list[str]:
  command = [sys.executable, str(source / "skateboard/caster_mount/robust_train.py")]
  for flag, key in (
    ("--base-checkpoint", "base"),
    ("--anchors", "anchors"),
    ("--entry-bank", "entry_bank"),
  ):
    command.extend((flag, str(source / INPUTS[key])))
  command.extend(
    (
      "--run-dir",
      str(output),
      "--num-envs",
      str(spec["envs"]),
      "--total-updates",
      str(spec["updates"]),
      "--seed",
      "42",
      "--critic-warmup-updates",
      str(spec["critic_warmup_updates"]),
      "--device",
      "cuda:0",
      "--max-seconds",
      str(spec["max_seconds"]),
    )
  )
  if spec.get("recipe") is not None:
    if spec["recipe"] != "goal_reverse_v2":
      raise ValueError("Unknown explicit child training recipe")
    command.extend(("--recipe", spec["recipe"]))
  if resume is not None:
    command.extend(("--resume", str(resume)))
  return command


def nominal_joint_margin_gate(report: dict) -> dict:
  """Validate recorded physics-step evidence without executing model code."""
  margin = report.get("joint_margin_physics")
  expected = {
    "contract": "caster_joint_margin_520hz_v1",
    "physics_hz": 520,
    "scope": "all_phases",
    "sampling": "post_integration_each_physics_step",
  }
  if not isinstance(margin, dict) or any(
    margin.get(key) != value for key, value in expected.items()
  ):
    raise ValueError("Missing or incompatible nominal520Hz joint-margin evidence")
  names = margin.get("joint_names")
  canonical = {
    f"leg_{end}_{side}_{joint}"
    for end in ("front", "back")
    for side in ("l", "r")
    for joint in (1, 2, 3)
  }
  if (
    not isinstance(names, list)
    or len(names) != 12
    or any(type(name) is not str for name in names)
    or set(names) != canonical
  ):
    raise ValueError("Nominal joint-margin evidence has unknown or duplicate joints")
  samples = margin.get("samples_per_trial")
  rows = margin.get("per_joint_minimum_margin_rad")
  overall = margin.get("minimum_margin_rad")
  finite = margin.get("finite_per_trial")
  if (
    not isinstance(samples, list)
    or len(samples) != 1
    or type(samples[0]) is not int
    or samples[0] < 0
    or samples[0] != report.get("physics_steps")
    or not isinstance(rows, list)
    or len(rows) != 1
    or not isinstance(rows[0], list)
    or len(rows[0]) != 12
    or not isinstance(overall, list)
    or len(overall) != 1
    or not isinstance(finite, list)
    or len(finite) != 1
    or type(finite[0]) is not bool
  ):
    raise ValueError("Malformed nominal joint-margin counts or per-trial shape")
  if finite[0]:
    if samples[0] == 0 or any(
      type(value) not in (int, float) or not math.isfinite(value)
      for value in [*rows[0], overall[0]]
    ):
      raise ValueError("Nominal joint-margin finite flag contradicts its samples")
    if not math.isclose(min(rows[0]), overall[0], rel_tol=0, abs_tol=1e-9):
      raise ValueError("Nominal joint-margin overall minimum contradicts its joints")
  elif any(value is not None for value in [*rows[0], overall[0]]):
    raise ValueError("Invalid nominal joint-margin samples must remain null")
  retained = {
    name: rows[0][names.index(name)] for name in ("leg_back_l_2", "leg_front_r_2")
  }
  return {
    "contract": expected["contract"],
    "scope": "all_phases",
    "minimum_required_rad": 0.005,
    "measured_minimum_rad": retained,
    "samples_per_trial": samples,
    "pass": finite[0]
    and samples[0] > 0
    and all(value >= 0.005 for value in retained.values()),
  }


def readout_report(
  output: Path,
  case: dict,
  policy: Path,
  code: int,
  source: Path,
  training_recipe: str | None = None,
) -> dict:
  report = json.loads((output / "report.json").read_text())
  expected = {
    "contract": "caster_controller_sequence_v2",
    "mount_kind": "learned_exported_policy",
    "profile": case["profile"],
    "seed": case["seed"],
    "control_hz": 52,
    "physics_hz": 520,
    "initialization_target_hz": 520,
    "policy_inference_hz": 52,
    "joint_measurement": "joint_pos_biased",
    "target_coordinates": "encoder_command_then_single_bias_subtraction_before_actuator_delay",
    "decimation": 10,
    "approach_required": True,
    "walk_command_duration_s": 1,
    "walk_command_mps": 0.1,
    "no_reset_after_initialization": True,
    "scripted_reference_evaluations": 0,
    "physics_substep_monitor_present": True,
  }
  if any(report.get(k) != v for k, v in expected.items()) or code not in (0, 1):
    raise ValueError("Readout runtime or contract failure")
  if report.get("failure") is not None or (code == 0) != (report.get("pass") is True):
    raise ValueError("Readout outcome/exit mismatch")
  contraction = report.get("prepared_contraction")
  if case["profile"] == "prepared_contracted":
    if (
      not isinstance(contraction, dict)
      or any(
        contraction.get(key) != value
        for key, value in {
          "contract": "caster_prepared_contraction_v1",
          "alpha": case["prepared_alpha"],
          "applied_before_first_reset": True,
          "state_transplant": False,
          "source_sha256": digest(
            source / "skateboard/caster_mount/prepared_contraction.py"
          ),
        }.items()
      )
      or report.get("base_profile") != "prepared"
    ):
      raise ValueError("Contracted readout provenance differs from selection")
  elif contraction is not None:
    raise ValueError("Uncontracted readout unexpectedly reduced prepared variation")
  for key in (
    "max_target_transport_error_rad",
    "max_physical_target_transport_error_rad",
  ):
    value = report.get(key)
    if (
      type(value) not in (int, float)
      or not math.isfinite(value)
      or not 0 <= value <= 2e-6
    ):
      raise ValueError("Readout target transport mismatch")
  initialization_updates = report.get("initialization_target_updates")
  if type(initialization_updates) is not int or initialization_updates < 0:
    raise ValueError("Invalid initialization target update count")
  if (
    report.get("triangle_hold") is not None
    or report["criteria"]["version"] != "caster_mount_physical_v1"
  ):
    raise ValueError("Readout physical criteria or controller route changed")
  for key, filename in (
    ("harness_source_sha256", "controller_sequence.py"),
    ("runtime_source_sha256", "controller_runtime.py"),
  ):
    if report.get(key) != digest(source / "skateboard/caster_mount" / filename):
      raise ValueError("Readout controller source mismatch")
  expected_hashes = {
    "mount": digest(policy),
    "walk": PINNED["walk_policy"],
    "ride": PINNED["ride_policy"],
  }
  if any(
    report["policies"][key]["sha256"] != value for key, value in expected_hashes.items()
  ):
    raise ValueError("Readout policy identity mismatch")
  for name in ("trace.npz", "template_model.mjb", "model_fields.npz"):
    if digest(output / name) != report["artifacts"][name]["sha256"]:
      raise ValueError("Readout artifact changed")
  if code == 0 and not (
    report.get("learned_goal_pass") is True
    and report.get("approach_pass") is True
    and report["terminal_hold"]["pass"] is True
    and report.get("physical_stop") is None
  ):
    raise ValueError("Readout lacks complete learned controller endpoint")
  if code == 0:
    if initialization_updates != 3120:
      raise ValueError("Passing readout lacks complete 520Hz initialization")
    for key in (
      "joint_limit_ever",
      "shell_collision_ever",
      "tipped_ever",
      "reset_ever",
      "nonfinite_ever",
    ):
      if report.get(key) != [False]:
        raise ValueError(f"Contradictory physical pass: {key}")
  if code == 0 and any(
    report.get(key) != value for key, value in case.get("expected_counts", {}).items()
  ):
    raise ValueError("Passing readout did not complete the selected workload")
  if training_recipe == "goal_reverse_v2" and case["profile"] == "nominal":
    gate = nominal_joint_margin_gate(report)
    return {
      **report,
      "selected_readout_pass": report["pass"] is True and gate["pass"],
      "nominal_joint_margin_gate": gate,
    }
  return report


def run(args, stop: StopLatch) -> int:
  selected = recipe(args.source, args.archive_sha256)
  identity = hashlib.sha256(json.dumps(selected, sort_keys=True).encode()).hexdigest()
  batch_path = args.run / "batch.json"
  if batch_path.exists():
    if (
      args.resume is None
      or json.loads(batch_path.read_text())["recipe_sha256"] != identity
    ):
      raise ValueError("Resume requires the identical frozen batch recipe")
  elif args.resume is not None:
    raise ValueError("Cannot resume a run without its batch identity")
  else:
    atomic_json(batch_path, {"recipe_sha256": identity, "recipe": selected})
  resume_kind = resume_stage(args.resume, args.run, args.durable)
  if resume_kind == "preflight" and any((args.run / "train").glob("attempt_*")):
    raise ValueError("Main training already started; resume its native checkpoint")
  if (
    resume_kind == "train"
    and verified_complete(args.run / "preflight", identity) is None
  ):
    raise ValueError("Main resume requires the completed preflight receipt")
  for name in ("preflight", "train"):
    stage = args.run / name
    record = verified_complete(stage, identity)
    if stop.requested():
      return 75
    if record is None:
      output = new_attempt(stage, resume=args.resume is not None)
      resume = args.resume if name == resume_kind else None
      training = output / "training"
      command = train_argv(args.source, training, selected[name], resume)
      command.extend(("--stop-file", str(stop.path)))
      atomic_json(
        output / "launch.json",
        {
          "command": command,
          "recipe_sha256": identity,
          "resume_sha256": digest(resume) if resume else None,
          "fresh_physics": True,
        },
      )
      preserve(args.run, args.durable)
      environment = os.environ.copy()
      environment["CASTER_DURABLE_CHECKPOINT_DIR"] = str(
        args.durable / training.relative_to(args.run)
      )
      process = invoke(
        command,
        output,
        selected[name]["max_seconds"],
        stop,
        train=True,
        env=environment,
      )
      preserve(args.run, args.durable)
      if process["returncode"] == 75 or stop.requested():
        return 75
      result = json.loads((training / "result.json").read_text())
      if (
        process["returncode"] != 0
        or result.get("state") != "completed"
        or result.get("completed_updates") != selected[name]["updates"]
      ):
        raise RuntimeError(f"{name} did not complete its selected workload")
      for filename in (
        f"model_{selected[name]['updates']}.pt",
        f"policy_{selected[name]['updates']}.json",
        f"candidate_{selected[name]['updates']}.json",
        "latest.pt",
        "latest.json",
      ):
        if not (training / filename).is_file():
          raise ValueError(f"{name} is missing {filename}")
      record = complete(stage, output, identity, result_state=result["state"])
      preserve(args.run, args.durable)
  outcomes = {}
  for case in selected["readouts"]:
    if stop.requested():
      return 75
    stage = args.run / "readouts" / case["name"]
    cached = verified_complete(stage, identity)
    if cached is not None:
      outcomes[case["name"]] = cached["strict_pass"]
      continue
    if any(not outcomes.get(name, False) for name in case["requires"]):
      atomic_json(
        stage / "skipped.json", {"reason": "selected prerequisite failed", "case": case}
      )
      outcomes[case["name"]] = False
      continue
    output = new_attempt(stage, resume=args.resume is not None)
    policy = candidate_policy(args.run / "train", case["candidate_update"], identity)
    replacements = {
      "{candidate_policy}": str(policy),
      "{output}": str(output),
      **{
        "{" + key + "}": str(args.source / INPUTS[key])
        for key in ("walk_policy", "ride_policy", "motion")
      },
    }
    argv = [replacements.get(value, value) for value in case["argv"]]
    command = [
      sys.executable,
      str(Path(__file__).resolve()),
      "--readout-worker",
      "--max-seconds",
      str(case["max_seconds"]),
      "--stop-file",
      str(stop.path),
      "--",
      *argv,
    ]
    atomic_json(
      output / "exposure.json",
      {
        "case": case,
        "recipe_sha256": identity,
        "candidate_sha256": digest(policy),
        "command": command,
        "started_unix": time.time(),
      },
    )
    preserve(args.run, args.durable)
    process = invoke(
      command, output, case["max_seconds"], stop, train=False, env=os.environ.copy()
    )
    preserve(args.run, args.durable)
    if process["returncode"] == 75:
      return 75
    report = readout_report(
      output, case, policy, process["returncode"], args.source, selected.get("recipe")
    )
    record = complete(
      stage,
      output,
      identity,
      strict_pass=report.get("selected_readout_pass", report["pass"]) is True,
      **(
        {"nominal_joint_margin_gate": report["nominal_joint_margin_gate"]}
        if "nominal_joint_margin_gate" in report
        else {}
      ),
      controller_counts={
        key: report.get(key)
        for key in ("control_steps", "physics_steps", "policy_inferences")
      },
    )
    outcomes[case["name"]] = record["strict_pass"]
    preserve(args.run, args.durable)
  atomic_json(
    args.run / "readouts_summary.json",
    {"selected": len(selected["readouts"]), "outcomes": outcomes, "qualified": False},
  )
  return 75 if stop.requested() else (0 if all(outcomes.values()) else 1)


def readout_worker(seconds: int, argv: list[str], stop_file: Path | None) -> int:
  for signum in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
    signal.signal(signum, signal.SIG_IGN)
  if stop_file is not None and stop_file.exists():
    return 75

  def timeout(*_args):
    raise TimeoutError("Selected readout wall cap reached")

  signal.signal(signal.SIGALRM, timeout)
  signal.alarm(seconds)
  try:
    import torch

    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    if not torch.cuda.is_available():
      raise RuntimeError("Readout requires its allocated GPU")
    from skateboard.caster_mount.controller_sequence import main

    return main(argv)
  finally:
    signal.alarm(0)


def main(argv=None) -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--source", type=Path)
  parser.add_argument("--archive-sha256")
  parser.add_argument("--run", type=Path)
  parser.add_argument("--durable", type=Path)
  parser.add_argument("--stop-file", type=Path)
  parser.add_argument("--resume", type=Path)
  parser.add_argument("--readout-worker", action="store_true")
  parser.add_argument("--max-seconds", type=int)
  args, remainder = parser.parse_known_args(argv)
  if args.readout_worker:
    return readout_worker(
      args.max_seconds,
      remainder[1:] if remainder[:1] == ["--"] else remainder,
      args.stop_file,
    )
  if remainder or any(
    getattr(args, key) is None
    for key in ("source", "archive_sha256", "run", "durable", "stop_file")
  ):
    parser.error("Batch requires source/archive-sha256/run/durable/stop-file")
  stop = StopLatch(args.stop_file)
  for signum in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
    signal.signal(signum, stop.request)
  started = time.monotonic()
  code, error = 2, None
  try:
    code = run(args, stop)
    return code
  except BaseException:
    error = traceback.format_exc()
    print(error, file=sys.stderr, flush=True)
    return 2
  finally:
    job = os.environ.get("SLURM_JOB_ID", "local_unsubmitted")
    atomic_json(
      args.run / "allocations" / job / "result.json",
      {
        "exit_code": code,
        "wall_seconds": time.monotonic() - started,
        "traceback": error,
        "checkpointed_stop_requested": stop.requested(),
        "qualified": False,
      },
    )
    preserve(args.run, args.durable)


if __name__ == "__main__":
  raise SystemExit(main())
