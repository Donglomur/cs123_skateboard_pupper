"""Explicit, single-job hybrid demonstrations -> actor BC -> ordinary PPO setup.

The check command is stdlib-only and compatible with the host's Python 3.6.
Prepare runs only in the allocated container. Every child has a selected budget;
there are no retries, trajectory filtering, automatic stage changes or resumes.
"""

import argparse
import copy
import hashlib
import importlib.util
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
from pathlib import Path, PurePosixPath
from typing import Any, Dict

NATIVE_SHA = "3abd1220d12755bb9755fd1b00e905b1548ed34a40355b3788ababee37e4a174"
POLICY_SHA = "6e4a87cfe0db24d0beaaeb1da6125bd3ab1762a85b1bd17606c23903d39a37a6"
PREFIX_SHA = "4cd814758e20d42fbde805020d4e1928fcd1ea71ec8c43f4be4b4586ab160e31"
PROOF_SHA = "498fcc615978c33986535af9fbd2baa07d46f370d482fc4aeb7921e53b380165"
PRESERVED_SHA = "b222afb93f35ec1d3de192177b4dfc235624b8de17e46411249db92418bf734f"
GPU_FEATURES = (
  "GPU_SKU:RTX_3090|GPU_SKU:A40|GPU_SKU:L40S|GPU_SKU:A100_PCIE|"
  "GPU_SKU:A100_SXM4|GPU_SKU:H100_SXM5|GPU_SKU:H200_SXM5"
)


class BootstrapEligibilityFailure(ValueError):
  """A completed, valid collection missed a predeclared scientific gate."""


def require(condition, message):
  if not condition:
    raise ValueError(message)


def sha256(path):
  value = hashlib.sha256()
  with Path(path).open("rb") as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b""):
      value.update(block)
  return value.hexdigest()


def unique_keys(pairs):
  result = {}
  for key, value in pairs:
    require(key not in result, "Duplicate JSON key: " + key)
    result[key] = value
  return result


def read_json(path):
  return json.loads(
    Path(path).read_text(),
    object_pairs_hook=unique_keys,
    parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
  )


def write_json(path, value):
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  temporary = path.with_suffix(path.suffix + ".tmp")
  temporary.write_text(
    json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
  )
  temporary.replace(path)


def same(actual, expected, message):
  require(
    json.dumps(actual, sort_keys=True, allow_nan=False)
    == json.dumps(expected, sort_keys=True, allow_nan=False),
    message,
  )


def positive(value, name, maximum=None):
  require(
    type(value) is int and value > 0 and (maximum is None or value <= maximum),
    "Invalid positive integer: " + name,
  )


def validate_config(config):
  same(
    sorted(config),
    sorted(
      (
        "schema_version",
        "study_id",
        "stage",
        "resources",
        "collection",
        "bc",
        "ppo",
        "audits",
        "max_durable_bootstrap_bytes",
        "max_phase_log_bytes",
        "assets",
      )
    ),
    "Unknown/missing config field",
  )
  same(config["schema_version"], 1, "Wrong config version")
  require(
    isinstance(config["study_id"], str)
    and re.fullmatch(r"[a-zA-Z0-9_-]+", config["study_id"]),
    "Missing explicit study ID",
  )
  same(
    config["stage"], "floor_fixed", "Bootstrap is only the selected fixed-floor study"
  )
  same(
    config["resources"],
    dict(gpus=1, cpus=4, memory_gb=16, wall_seconds=3600, gpu_constraint=GPU_FEATURES),
    "Resource selection differs from the reviewed 60-minute study",
  )
  collection = config["collection"]
  require(
    type(collection.get("random_seed")) is int
    and type(collection.get("random_worlds")) is int,
    "Collection seed/size must be explicit integers",
  )
  profiles = {(20, 32): 24, (21, 256): 192}
  profile = (collection["random_seed"], collection["random_worlds"])
  require(
    profile in profiles, "Unsupported collection profile; only32/seed20 or256/seed21"
  )
  split = profiles[profile]
  fixed = dict(
    nominal_seed=10,
    nominal_worlds=1,
    random_seed=profile[0],
    random_worlds=profile[1],
    train_world_ids=list(range(split)),
    heldout_world_ids=list(range(split, profile[1])),
    controls=750,
    physics_steps=3750,
    prefix_controls=328,
    device="cuda:0",
  )
  variable = (
    "nominal_wall_seconds",
    "random_wall_seconds",
    "min_eligible_train",
    "min_eligible_heldout",
    "cpu_threads",
  )
  same(
    sorted(collection),
    sorted(list(fixed) + list(variable)),
    "Missing collection selections",
  )
  same(
    {key: collection[key] for key in fixed}, fixed, "Collection protocol/split changed"
  )
  for key in variable:
    positive(collection[key], key)
  require(
    collection["min_eligible_train"] <= split
    and collection["min_eligible_heldout"] <= profile[1] - split
    and collection["cpu_threads"] <= 4,
    "Eligibility/thread selection exceeds the cohort/allocation",
  )
  bc = config["bc"]
  same(
    sorted(bc),
    sorted(
      (
        "steps",
        "batch_size_per_group",
        "learning_rate",
        "seed",
        "threads",
        "device",
        "wall_seconds",
      )
    ),
    "Missing BC fitting selection",
  )
  for key in ("steps", "batch_size_per_group", "threads", "wall_seconds"):
    positive(bc[key], "bc." + key)
  require(
    type(bc["seed"]) is int
    and 0 <= bc["seed"] < 2**32
    and bc["seed"] not in (1001, 1002, 1003)
    and bc["threads"] <= 4
    and bc["device"] == "cuda:0",
    "Invalid BC seed/device/threads",
  )
  require(
    type(bc["learning_rate"]) in (int, float)
    and math.isfinite(bc["learning_rate"])
    and bc["learning_rate"] > 0,
    "BC learning rate must be explicitly finite and positive",
  )
  for value in (
    collection["nominal_wall_seconds"],
    collection["random_wall_seconds"],
    bc["wall_seconds"],
  ):
    require(
      5 < value <= config["resources"]["wall_seconds"],
      "Child cap must leave cleanup time",
    )
  same(
    config["ppo"],
    dict(
      additional_updates=500,
      num_envs=2048,
      num_steps_per_env=32,
      seed=10,
      easier_start_fraction=0.2,
      save_interval=10,
    ),
    "PPO recipe changed",
  )
  same(
    config["audits"],
    dict(random_worlds=64, nominal_worlds=1, seed=10, criterion="physical"),
    "Audit protocol changed",
  )
  positive(config["max_durable_bootstrap_bytes"], "max_durable_bootstrap_bytes")
  positive(config["max_phase_log_bytes"], "max_phase_log_bytes")
  require(config["max_phase_log_bytes"] >= 2, "Log budget must retain head and tail")
  same(
    sorted(config["assets"]),
    sorted(("collector", "collection_template", "trajectory", "verification", "rider")),
    "Missing packaged asset",
  )
  for value in config["assets"].values():
    require(isinstance(value, str), "Packaged asset needs an explicit relative path")
    path = PurePosixPath(value)
    require(
      not path.is_absolute()
      and ".." not in path.parts
      and "\\" not in value
      and str(path) == value
      and value not in ("", "."),
      "Unsafe packaged asset path",
    )
  return config


def checked(path, expected):
  path = Path(path)
  require(
    path.is_file() and not path.is_symlink(), "Missing/symlink input: " + str(path)
  )
  require(
    re.fullmatch(r"[0-9a-f]{64}", expected) is not None and sha256(path) == expected,
    "Input SHA-256 mismatch: " + str(path),
  )
  return path


def check(args):
  config_path = checked(args.config, args.config_sha256)
  config = validate_config(read_json(config_path))
  same(args.checkpoint_sha256, NATIVE_SHA, "Must use unchanged actual500 native input")
  same(
    args.policy_sha256,
    POLICY_SHA,
    "Must use canonical actual500 JSON, never target-context re-export",
  )
  checked(args.checkpoint, NATIVE_SHA)
  checked(args.policy, POLICY_SHA)
  require(
    re.fullmatch(r"[0-9a-f]{64}", args.source_archive_sha256),
    "Source archive SHA required",
  )
  source = Path(args.source).resolve(strict=True)
  manifest = read_json(source / "source-manifest.json")
  require(
    isinstance(manifest.get("revision"), str) and manifest["revision"],
    "Source revision missing",
  )
  require(
    isinstance(manifest.get("sha256"), dict) and manifest["sha256"],
    "Exhaustive source map missing",
  )
  required = list(config["assets"].values()) + [
    "skateboard/tools/board_bootstrap_pipeline.py",
    "skateboard/tools/initialize_board_mount_bc.py",
    "skateboard/tools/board_mount_bc_data.py",
    "src/mjlab/tasks/pupper_skate/board_aware_provenance.py",
  ]
  for name in required:
    require(
      name in manifest["sha256"],
      "Bootstrap source/asset absent from immutable manifest: " + name,
    )
    path = source / name
    require(source in path.resolve(strict=True).parents, "Source path escaped package")
    checked(path, manifest["sha256"][name])
  checked(source / config["assets"]["trajectory"], PREFIX_SHA)
  checked(source / config["assets"]["verification"], PROOF_SHA)
  template = read_json(source / config["assets"]["collection_template"])
  for nominal in (True, False):
    cohort = declared_cohort(nominal, config["collection"])
    same(
      template["cohorts"].get(cohort["id"]),
      cohort,
      "Packaged collector template lacks selected profile",
    )
  require(
    sha256(Path(__file__))
    == manifest["sha256"]["skateboard/tools/board_bootstrap_pipeline.py"],
    "Wrong bootstrap driver",
  )
  for name in (args.run_dir, args.durable_dir):
    path = Path(name)
    require(
      path.is_absolute()
      and path.is_dir()
      and path.resolve() != source
      and source not in path.resolve().parents,
      "Output must be outside immutable source",
    )
  return config, source, manifest


def copy_exact(source, target, expected):
  checked(source, expected)
  target = Path(target)
  require(
    not target.exists(), "Refusing existing immutable phase input: " + str(target)
  )
  target.parent.mkdir(parents=True, exist_ok=True)
  temporary = target.with_suffix(target.suffix + ".tmp")
  shutil.copyfile(str(source), str(temporary))
  checked(temporary, expected)
  checked(source, expected)
  temporary.replace(target)


def archive_bulk(run, durable, limit):
  """Copy completed phase artifacts once; bulk bytes are not small report bytes."""
  run, durable = Path(run), Path(durable)
  root = run / "bootstrap"
  files = []
  if root.exists():
    for path in sorted(root.rglob("*")):
      require(not path.is_symlink(), "Symlink in bootstrap artifacts")
      if path.is_file() and not path.name.endswith(".tmp"):
        require(
          path.suffix in (".json", ".npz", ".pt", ".log"),
          "Unexpected bulk artifact: " + str(path),
        )
        files.append(path)
  total = sum(path.stat().st_size for path in files)
  require(total <= limit, "Bootstrap artifact budget exceeded; dependent work stopped")
  hashes, pending = {}, []
  for path in files:
    relative = str(path.relative_to(run))
    target = durable / relative
    require(
      not target.is_symlink() and durable.resolve() in target.resolve().parents,
      "Bulk destination escaped durable directory",
    )
    digest = sha256(path)
    if target.exists():
      checked(target, digest)
    else:
      pending.append((path, target, digest))
    hashes[relative] = digest
  new_bytes = sum(path.stat().st_size for path, _, _ in pending)
  require(
    shutil.disk_usage(str(durable)).free >= new_bytes + 16 * 1024**2,
    "Insufficient durable space for phase archival",
  )
  for path, target, digest in pending:
    copy_exact(path, target, digest)
  record: Dict[str, Any] = dict(
    schema_version=1,
    sha256=hashes,
    total_bytes=total,
    limit_bytes=limit,
    scope="Bootstrap phase artifacts, including NPZ/native inputs; separate from the 64 MiB report cap",
  )
  write_json(run / "bootstrap-artifacts.json", record)
  return record


def _group_exists(pid):
  try:
    os.killpg(pid, 0)
    return True
  except ProcessLookupError:
    return False


def _stop_group(process, deadline):
  if _group_exists(process.pid):
    os.killpg(process.pid, signal.SIGTERM)
  try:
    process.wait(timeout=max(0.001, min(2, deadline - time.monotonic())))
  except subprocess.TimeoutExpired:
    pass
  if _group_exists(process.pid):
    os.killpg(process.pid, signal.SIGKILL)
  process.wait(timeout=max(0.001, deadline - time.monotonic()))
  while _group_exists(process.pid) and time.monotonic() < deadline:
    time.sleep(0.025)
  require(
    not _group_exists(process.pid), "Child process group remains after cleanup deadline"
  )


def snapshot_log(log, target, limit):
  """One immutable bounded snapshot, after the owned child group has stopped."""
  require(not target.exists(), "Refusing to replace a prior phase log snapshot")
  target.parent.mkdir(parents=True, exist_ok=True)
  size = log.stat().st_size
  with log.open("rb") as source, target.open("xb") as output:
    if size <= limit:
      shutil.copyfileobj(source, output)
    else:
      head = limit // 2
      output.write(source.read(head))
      source.seek(size - (limit - head))
      output.write(source.read(limit - head))
  return dict(
    source_bytes=size,
    source_sha256=sha256(log),
    snapshot_bytes=target.stat().st_size,
    snapshot_sha256=sha256(target),
    truncated=size > limit,
    format="unchanged complete log"
    if size <= limit
    else "concatenated byte head and tail",
    limit_bytes=limit,
  )


def run_child(command, seconds, phase, run, log_bytes):
  """One process group, whole-child timing, five seconds reserved for cleanup."""
  started = time.monotonic()
  before = resource.getrusage(resource.RUSAGE_CHILDREN)
  deadline = started + seconds
  record: Dict[str, Any] = dict(
    phase=phase,
    command=command,
    cap_seconds=seconds,
    attempts=1,
    automatic_retry=False,
    returncode=None,
    status="starting",
  )
  process = None
  previous = {}
  failure = None

  def interrupted(signum, _frame):
    raise RuntimeError("Bootstrap child interrupted by signal " + str(signum))

  log = Path(run) / "bootstrap-logs" / (phase + ".log")
  log.parent.mkdir(parents=True, exist_ok=True)
  try:
    for signum in (signal.SIGTERM, signal.SIGINT):
      previous[signum] = signal.signal(signum, interrupted)
    with log.open("x") as stream:
      process = subprocess.Popen(
        command, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True
      )
      record["pid"] = process.pid
      record["returncode"] = process.wait(
        timeout=max(0.001, deadline - time.monotonic() - 5)
      )
      require(record["returncode"] == 0, "Bootstrap child failed: " + phase)
      require(
        not _group_exists(process.pid), "Child left descendants after exiting: " + phase
      )
      record["status"] = "completed"
  except BaseException as error:
    failure = error
    record.update(status="failed", error=repr(error))
  finally:
    # A repeated scheduler signal must not interrupt TERM/KILL cleanup halfway.
    for signum in previous:
      signal.signal(signum, signal.SIG_IGN)
    try:
      if process is not None and (process.poll() is None or _group_exists(process.pid)):
        _stop_group(process, deadline)
    except BaseException as cleanup_error:
      record["cleanup_error"] = repr(cleanup_error)
      failure = failure or cleanup_error
    elapsed = time.monotonic() - started
    if elapsed > seconds and failure is None:
      failure = RuntimeError("Complete child exceeded its selected wall cap")
      record.update(status="failed", error=repr(failure))
    try:
      group_stopped = process is not None and not _group_exists(process.pid)
      record["owned_process_group_stopped"] = group_stopped
      if process is not None and not group_stopped:
        record["log_snapshot_skipped"] = (
          "Owned process group remains; raw log may still change"
        )
      elif log.is_file():
        record["log_snapshot"] = snapshot_log(
          log, Path(run) / "bootstrap/logs" / (phase + ".log"), log_bytes
        )
    except BaseException as log_error:
      record["log_archive_error"] = repr(log_error)
      failure = failure or log_error
    for signum, handler in previous.items():
      signal.signal(signum, handler)
    if failure is not None:
      record["status"] = "failed"
      record.setdefault("error", repr(failure))
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    record.update(
      full_child_wall_seconds=elapsed,
      wall_cap_exceeded=elapsed > seconds,
      reaped_child_cpu_seconds=(after.ru_utime + after.ru_stime)
      - (before.ru_utime + before.ru_stime),
      cost_scope="Child process group including imports and cleanup; RUSAGE records reaped children",
      log=str(log),
      complete=failure is None,
    )
    write_json(Path(run) / "bootstrap/supervision" / (phase + ".json"), record)
  if failure is not None:
    raise failure
  return record


def declared_cohort(nominal, collection) -> Dict[str, Any]:
  return (
    dict(
      id="nominal_seed10",
      seed=10,
      nominal=True,
      num_worlds=1,
      split_by_world_id={"0": "positive_control"},
    )
    if nominal
    else dict(
      id={(20, 32): "randomized_seed20", (21, 256): "randomized_seed21"}[
        (collection["random_seed"], collection["random_worlds"])
      ],
      seed=collection["random_seed"],
      nominal=False,
      num_worlds=collection["random_worlds"],
      split_by_world_id={
        str(i): "train" if i in collection["train_world_ids"] else "heldout"
        for i in range(collection["random_worlds"])
      },
    )
  )


def validate_collection(path, nominal, config):
  record = read_json(path)
  cohort = declared_cohort(nominal, config["collection"])
  same(record["cohort"], cohort, "Collector cohort/split mismatch")
  require(
    record.get("capture_complete") is True
    and record.get("error") is None
    and record.get("input_and_source_hashes_unchanged") is True,
    "Collection incomplete or inputs changed",
  )
  same(
    record.get("source_checkpoint_sha256"),
    NATIVE_SHA,
    "Collector used wrong native source",
  )
  same(
    record.get("source_policy_sha256"),
    POLICY_SHA,
    "Collector used wrong canonical JSON",
  )
  require(
    record.get("backend", {}).get("physics_device_actual") == "cuda:0",
    "Wrong collector physics device",
  )
  outcomes = record.get("outcomes", [])
  same(
    [row["world_id"] for row in outcomes],
    list(range(cohort["num_worlds"])),
    "Missing/duplicate collector worlds",
  )
  eligible = []
  for row in outcomes:
    same(
      row["split"],
      cohort["split_by_world_id"][str(row["world_id"])],
      "Changed predeclared world split",
    )
    require(type(row.get("eligible")) is bool, "Missing eligibility result")
    require(row.get("finite") is True, "Nonfinite collection trajectory")
    if row["eligible"]:
      require(
        row.get("strict_physical_accepted") is True
        and row.get("guard_pass") is True
        and row.get("active_transitions") == 750
        and type(row.get("observed_seconds")) in (int, float)
        and math.isfinite(row["observed_seconds"])
        and abs(row["observed_seconds"] - 15.0) < 1e-7
        and row.get("rejection_reasons") == [],
        "Partial/failed trajectory marked eligible",
      )
      eligible.append(row["world_id"])
  for key, expected_ids in (
    ("eligible", eligible),
    ("rejected", [i for i in range(cohort["num_worlds"]) if i not in eligible]),
  ):
    item = record["archives"][key]
    same(
      item["world_ids"],
      expected_ids,
      "Archive membership differs from whole-world eligibility",
    )
    same(item["path"], key + ".npz", "Dataset archives must be portable sibling files")
    checked(Path(path).parent / item["path"], item["sha256"])
  if nominal:
    if eligible != [0]:
      raise BootstrapEligibilityFailure(
        "GPU nominal hybrid positive control failed strict physical/guard retention"
      )
  else:
    if (
      sum(i in config["collection"]["train_world_ids"] for i in eligible)
      < config["collection"]["min_eligible_train"]
      or sum(i in config["collection"]["heldout_world_ids"] for i in eligible)
      < config["collection"]["min_eligible_heldout"]
    ):
      raise BootstrapEligibilityFailure(
        "Too few eligible predeclared train/held-out trajectories"
      )
  return record


def make_registration(context, nominal):
  args, config, source, source_manifest = context
  run = Path(args.run_dir)
  root = run / "bootstrap"
  assets = config["assets"]
  template = read_json(source / assets["collection_template"])
  cohort = declared_cohort(nominal, config["collection"])
  phase = "nominal" if nominal else "randomized"
  seconds = config["collection"][
    "nominal_wall_seconds" if nominal else "random_wall_seconds"
  ]
  output = root / phase
  declaration = dict(
    schema_version=1,
    kind="board_mount_collection_supervisor",
    collector_sha256=sha256(source / assets["collector"]),
    cohort_id=cohort["id"],
    protocol=template["protocol"],
    full_child_wall_seconds=seconds,
    device="cuda:0",
    cpu_threads=config["collection"]["cpu_threads"],
    output=str(output),
    attempts=1,
    automatic_retry=False,
    pipeline_sha256=sha256(Path(__file__)),
    config_sha256=args.config_sha256,
    source_archive_sha256=args.source_archive_sha256,
  )
  supervisor_path = root / "registrations" / (phase + "-supervisor.json")
  write_json(supervisor_path, declaration)
  paths = dict(
    trajectory=source / assets["trajectory"],
    policy=root / "canonical/policy.json",
    native_checkpoint=root / "canonical/model_498.pt",
    verification=source / assets["verification"],
    source_manifest=root / "source-binding.json",
    rider=source / assets["rider"],
    collector=source / assets["collector"],
  )
  if not nominal:
    paths["positive_control_manifest"] = root / "nominal/manifest.json"
  registration = copy.deepcopy(template)
  registration.update(
    source_repo=str(source),
    source_revision=source_manifest["revision"],
    inputs={
      key: dict(path=str(path), sha256=sha256(path)) for key, path in paths.items()
    },
    execution=dict(
      authorized=True,
      state="ROOT_SELECTED",
      selected_cohort=cohort["id"],
      attempts=1,
      automatic_retry=False,
      full_child_wall_seconds=seconds,
      external_supervisor_registration=dict(
        path=str(supervisor_path), sha256=sha256(supervisor_path)
      ),
      device="cuda:0",
      cpu_threads=config["collection"]["cpu_threads"],
      output=str(output),
    ),
  )
  registration.pop("study_selection_pending", None)
  registration["qualification_scope"] = (
    "Selected hybrid demonstration study; no learned mounting qualification"
  )
  path = root / "registrations" / (phase + ".json")
  write_json(path, registration)
  digest = sha256(path)
  command = [
    sys.executable,
    "-B",
    str(source / assets["collector"]),
    "--registration",
    str(path),
    "--registration-sha256",
    digest,
    "--output",
    str(output),
    "--run",
  ]
  checked(path, digest)
  return command, seconds


def validate_bc(root, config):
  report = read_json(root / "bc/report.json")
  bc = config["bc"]
  expected = dict(
    status="behavior_cloned_candidate_unaudited",
    ppo_updates_this_run=0,
    source_ppo_updates=500,
    physics_steps=0,
    bc_optimizer_steps=bc["steps"],
    training_sample_presentations=2 * bc["steps"] * bc["batch_size_per_group"],
    batch_size_per_group=bc["batch_size_per_group"],
    source_checkpoint_sha256=NATIVE_SHA,
    source_policy_sha256=POLICY_SHA,
    optimizer_policy="preserve_all_ppo_optimizer_state",
    preserved_native_state_sha256=PRESERVED_SHA,
  )
  same(
    {key: report.get(key) for key in expected},
    expected,
    "BC admission/export/state-preservation failure",
  )
  same(
    report.get("configuration"),
    dict(
      steps=bc["steps"],
      batch_size=bc["batch_size_per_group"],
      learning_rate=bc["learning_rate"],
      seed=bc["seed"],
      threads=bc["threads"],
      device=bc["device"],
      loss="equal_prefix_suffix_mean_action_mse",
    ),
    "BC executed a different fitting configuration",
  )
  require(
    type(report.get("export_max_abs_error")) in (int, float)
    and math.isfinite(report["export_max_abs_error"])
    and report["export_max_abs_error"] < 1e-3,
    "BC native/export parity failed",
  )
  checked(root / "bc/model_bc.pt", report["checkpoint_sha256"])
  checked(root / "bc/policy.json", report["policy_sha256"])
  checked(root / "randomized/manifest.json", report["dataset_manifest_sha256"])
  dataset = read_json(root / "randomized/manifest.json")
  dataset_sha = hashlib.sha256(
    json.dumps(dataset, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
  ).hexdigest()
  same(
    report["dataset_sha256"],
    dataset_sha,
    "BC canonical dataset-manifest identity changed",
  )
  same(
    dataset["dataset_sha256"],
    dataset["archives"]["eligible"]["sha256"],
    "Producer eligible archive identity disagrees with its manifest",
  )
  for name in ("eligible", "rejected"):
    item = dataset["archives"][name]
    same(item["path"], name + ".npz", "Dataset archive must be a portable sibling")
    checked(root / "randomized" / item["path"], item["sha256"])
  state = report["training_state"]
  require(
    state["actor_updates_completed"] == 500
    and state["actor_updates_since_load"] == 0
    and state["bc_optimizer_steps_completed"] == bc["steps"]
    and state["policy_stage"] == state["curriculum_stage"] == "one_foot_fixed"
    and state["last_update_method"] == "behavioral_cloning",
    "BC incorrectly promoted PPO counts/stage",
  )
  return report


def completed_collection_receipts(run, phase):
  """Fail closed unless every expected collection child finished without writers."""
  run = Path(run)
  expected = {"nominal"} if phase == "nominal" else {"nominal", "randomized"}
  if phase not in ("nominal", "randomized"):
    return False
  try:
    if any(
      path.exists() or path.is_symlink()
      for path in (run / "bootstrap/bc", run / "train", run / "bootstrap-logs/bc.log")
    ):
      return False
    folder = run / "bootstrap/supervision"
    if {path.stem for path in folder.glob("*.json")} != expected:
      return False
    config = validate_config(read_json(run / "bootstrap/config.json"))
    for name in expected:
      path = folder / (name + ".json")
      if path.is_symlink():
        return False
      receipt = read_json(path)
      if not isinstance(receipt, dict):
        return False
      cap = config["collection"][
        "nominal_wall_seconds" if name == "nominal" else "random_wall_seconds"
      ]
      if not (
        receipt.get("phase") == name
        and receipt.get("status") == "completed"
        and receipt.get("complete") is True
        and receipt.get("owned_process_group_stopped") is True
        and type(receipt.get("returncode")) is int
        and receipt["returncode"] == 0
        and type(receipt.get("attempts")) is int
        and receipt["attempts"] == 1
        and receipt.get("automatic_retry") is False
        and receipt.get("wall_cap_exceeded") is False
        and type(receipt.get("cap_seconds")) is int
        and receipt["cap_seconds"] == cap
        and type(receipt.get("full_child_wall_seconds")) in (int, float)
        and 0 <= receipt["full_child_wall_seconds"] <= cap
        and math.isfinite(receipt["full_child_wall_seconds"])
        and not any(
          key in receipt
          for key in (
            "error",
            "cleanup_error",
            "log_archive_error",
            "log_snapshot_skipped",
          )
        )
      ):
        return False
    return True
  except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
    return False


def cache_release_ready(run, config_sha, archive_sha):
  """Only a typed, fully supervised eligibility stop can release this run's lock."""
  try:
    if any(
      type(value) is not str or not re.fullmatch(r"[0-9a-f]{64}", value)
      for value in (config_sha, archive_sha)
    ):
      return False
    run = Path(run)
    checked(run / "bootstrap/config.json", config_sha)
    status = read_json(run / "bootstrap-status.json")
    if not isinstance(status, dict):
      return False
    if not (
      status.get("state") == "eligibility_failed"
      and status.get("failure_kind") == "eligibility_gate"
      and status.get("cache_writers_stopped") is True
      and status.get("config_sha256") == config_sha
      and status.get("source_archive_sha256") == archive_sha
      and status.get("canonical_checkpoint_sha256") == NATIVE_SHA
      and status.get("canonical_policy_sha256") == POLICY_SHA
      and "archive_error" not in status
    ):
      return False
    return completed_collection_receipts(run, status.get("phase"))
  except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
    return False


def prepare(args):
  config, source, manifest = check(args)
  run, durable = Path(args.run_dir), Path(args.durable_dir)
  root = run / "bootstrap"
  require(not root.exists(), "Fresh bootstrap output required; no automatic resume")
  root.mkdir()
  status = dict(
    schema_version=1,
    state="running",
    phase="canonical_copy",
    study_id=config["study_id"],
    config_sha256=args.config_sha256,
    source_archive_sha256=args.source_archive_sha256,
    canonical_checkpoint_sha256=NATIVE_SHA,
    canonical_policy_sha256=POLICY_SHA,
    automatic_retry=False,
    automatic_stage_advancement=False,
    qualified=False,
  )
  write_json(run / "bootstrap-status.json", status)
  try:
    copy_exact(args.config, root / "config.json", args.config_sha256)
    copy_exact(args.checkpoint, root / "canonical/model_498.pt", NATIVE_SHA)
    copy_exact(args.policy, root / "canonical/policy.json", POLICY_SHA)
    write_json(
      root / "source-binding.json",
      dict(revision=manifest["revision"], sha256=manifest["sha256"]),
    )
    archive_bulk(run, durable, config["max_durable_bootstrap_bytes"])
    controls = {}
    for nominal in (True, False):
      phase = "nominal" if nominal else "randomized"
      status.update(phase=phase)
      write_json(run / "bootstrap-status.json", status)
      command, seconds = make_registration((args, config, source, manifest), nominal)
      try:
        run_child(command, seconds, phase, run, config["max_phase_log_bytes"])
      finally:
        archive_bulk(run, durable, config["max_durable_bootstrap_bytes"])
      controls[phase] = validate_collection(
        root / phase / "manifest.json", nominal, config
      )
    status.update(phase="behavioral_cloning")
    write_json(run / "bootstrap-status.json", status)
    bc = config["bc"]
    command = [
      sys.executable,
      "-m",
      "skateboard.tools.initialize_board_mount_bc",
      "--checkpoint",
      str(root / "canonical/model_498.pt"),
      "--checkpoint-sha256",
      NATIVE_SHA,
      "--policy",
      str(root / "canonical/policy.json"),
      "--policy-sha256",
      POLICY_SHA,
      "--dataset-manifest",
      str(root / "randomized/manifest.json"),
      "--dataset-manifest-sha256",
      sha256(root / "randomized/manifest.json"),
      "--fit",
      "--output-dir",
      str(root / "bc"),
      "--steps",
      str(bc["steps"]),
      "--batch-size",
      str(bc["batch_size_per_group"]),
      "--learning-rate",
      str(bc["learning_rate"]),
      "--seed",
      str(bc["seed"]),
      "--threads",
      str(bc["threads"]),
      "--device",
      bc["device"],
    ]
    try:
      run_child(command, bc["wall_seconds"], "bc", run, config["max_phase_log_bytes"])
    finally:
      archive_bulk(run, durable, config["max_durable_bootstrap_bytes"])
    report = validate_bc(root, config)
    checked(root / "canonical/model_498.pt", NATIVE_SHA)
    checked(root / "canonical/policy.json", POLICY_SHA)
    result = dict(
      schema_version=1,
      checkpoint=str(root / "bc/model_bc.pt"),
      checkpoint_sha256=report["checkpoint_sha256"],
      policy=str(root / "bc/policy.json"),
      policy_sha256=report["policy_sha256"],
      bc_optimizer_steps=bc["steps"],
      ppo_updates_completed=500,
      additional_ppo_updates_requested=config["ppo"]["additional_updates"],
      eligible_train_worlds=[
        row["world_id"]
        for row in controls["randomized"]["outcomes"]
        if row["eligible"] and row["split"] == "train"
      ],
      eligible_heldout_worlds=[
        row["world_id"]
        for row in controls["randomized"]["outcomes"]
        if row["eligible"] and row["split"] == "heldout"
      ],
      collection_accounting={
        key: value["accounting"] for key, value in controls.items()
      },
      training_sample_presentations=report["training_sample_presentations"],
      offline_reconstruction=report["offline_reconstruction"],
      teacher_actions_in_ppo=False,
      qualified=False,
      next="BC-only native audits; physical FAIL is diagnostic, runtime/admission failures stop",
    )
    write_json(run / "bootstrap-result.json", result)
    status.update(state="bc_ready_for_audits", phase="complete")
  except BootstrapEligibilityFailure as error:
    stopped = completed_collection_receipts(run, status["phase"])
    status.update(
      state="eligibility_failed" if stopped else "failed",
      failure_kind="eligibility_gate",
      cache_writers_stopped=stopped,
      error=repr(error),
    )
    raise
  except BaseException as error:
    status.update(state="failed", error=repr(error))
    raise
  finally:
    existing_error = sys.exc_info()[0] is not None
    try:
      archive_bulk(run, durable, config["max_durable_bootstrap_bytes"])
    except BaseException as archive_error:
      status.update(state="artifact_archive_failed", archive_error=repr(archive_error))
      write_json(run / "bootstrap-status.json", status)
      if not existing_error:
        raise
    write_json(run / "bootstrap-status.json", status)


def verify_ppo_states(before, after, config, checkpoint_sha):
  require(
    before["actor_updates_completed"] == 500
    and before["policy_stage"] == "one_foot_fixed"
    and before["last_update_method"] == "behavioral_cloning",
    "Wrong BC native input",
  )
  require(
    after["actor_updates_completed"]
    == before["actor_updates_completed"] + config["ppo"]["additional_updates"]
    and after["actor_updates_since_load"] == config["ppo"]["additional_updates"]
    and after["source_checkpoint_sha256"] == checkpoint_sha
    and after["policy_stage"] == after["curriculum_stage"] == "floor_fixed"
    and after["last_update_method"] == "ppo",
    "Actual native PPO count/stage/lineage mismatch",
  )
  require(
    after["bc_optimizer_steps_completed"]
    == before["bc_optimizer_steps_completed"]
    == config["bc"]["steps"]
    and after["bc_optimizer_steps_since_load"] == 0
    and after["supervised_initialization"] == before["supervised_initialization"],
    "PPO changed BC accounting/provenance",
  )


def verify_ppo(args):
  run = Path(args.run_dir)
  config_path = run / "bootstrap/config.json"
  checked(config_path, read_json(run / "bootstrap-status.json")["config_sha256"])
  config = validate_config(read_json(config_path))
  before_report = validate_bc(run / "bootstrap", config)
  training = read_json(run / "train/run.json")
  require(
    training["status"] == "trained_unaudited"
    and training["learning_iterations_requested"] == 500
    and training["checkpoint_input_sha256"] == before_report["checkpoint_sha256"],
    "PPO did not load the admitted BC checkpoint for the selected workload",
  )
  checkpoint = checked(training["checkpoint_output"], training["checkpoint_sha256"])
  require(
    checkpoint.resolve().parent == (run / "train").resolve(),
    "PPO checkpoint escaped training output",
  )
  checked(run / "train/policy.json", training["policy_sha256"])
  import torch  # Only this post-training command uses tensors; check/prepare imports stay pure.

  before = torch.load(
    run / "bootstrap/bc/model_bc.pt", map_location="cpu", weights_only=True
  )
  after = torch.load(checkpoint, map_location="cpu", weights_only=True)
  source = Path(__file__).resolve().parents[2]
  spec = importlib.util.spec_from_file_location(
    "bootstrap_provenance",
    source / "src/mjlab/tasks/pupper_skate/board_aware_provenance.py",
  )
  if spec is None or spec.loader is None:
    raise ImportError("Missing pure board-aware provenance validator")
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  old = module.validate_board_training_state(
    before["infos"]["board_aware_training_state"]
  )
  new = module.validate_board_training_state(
    after["infos"]["board_aware_training_state"]
  )
  verify_ppo_states(old, new, config, before_report["checkpoint_sha256"])
  exported = module.validate_board_training_state(
    read_json(run / "train/policy.json")["board_aware_training_state"]
  )
  for key in (
    "actor_updates_completed",
    "bc_optimizer_steps_completed",
    "supervised_initialization",
    "policy_stage",
  ):
    same(exported[key], new[key], "Final JSON/native provenance differs: " + key)
  write_json(
    run / "bootstrap/ppo-verification.json",
    dict(
      native_training_state=new,
      checkpoint_sha256=training["checkpoint_sha256"],
      actual_additional_ppo_updates=config["ppo"]["additional_updates"],
      bc_optimizer_steps=config["bc"]["steps"],
      verification="PASS",
      teacher_actions_in_ppo=False,
    ),
  )
  archive_bulk(run, args.durable_dir, config["max_durable_bootstrap_bytes"])


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "mode", choices=("check", "prepare", "verify-ppo", "cache-release-check")
  )
  for flag in (
    "config",
    "config-sha256",
    "source",
    "source-archive-sha256",
    "checkpoint",
    "checkpoint-sha256",
    "policy",
    "policy-sha256",
  ):
    parser.add_argument("--" + flag)
  parser.add_argument("--run-dir", required=True)
  parser.add_argument("--durable-dir", required=True)
  args = parser.parse_args(argv)
  if args.mode == "cache-release-check":
    return (
      0
      if cache_release_ready(
        args.run_dir, args.config_sha256, args.source_archive_sha256
      )
      else 1
    )
  if args.mode == "verify-ppo":
    verify_ppo(args)
  else:
    for name in (
      "config",
      "config_sha256",
      "source",
      "source_archive_sha256",
      "checkpoint",
      "checkpoint_sha256",
      "policy",
      "policy_sha256",
    ):
      if not getattr(args, name):
        parser.error("Missing explicit --" + name.replace("_", "-"))
    if args.mode == "check":
      check(args)
      print(json.dumps(dict(bootstrap_configuration_valid=True, native_calls=0)))
    else:
      prepare(args)
  return 0


if __name__ == "__main__":
  sys.exit(main())
