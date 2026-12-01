"""Portable host bridge to the selected companion C++ board-aware controller.

Import, Bridge construction and probe are stdlib-only and read-only. Compilation
is explicit through build, or lazy on control/math use. Cache output is external
to source trees. No ROS, simulation, sensor or motor operation occurs here.
"""

from __future__ import annotations

import ctypes as ct
import fcntl
import hashlib
import json
import math
import os
import platform
import re
import shutil
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path


class _LazyNumpy:
  def __getattr__(self, name):
    import numpy

    return getattr(numpy, name)


np = _LazyNumpy()
SOURCE = Path(__file__).resolve().with_name("bridge.cpp")
PACKAGE_ROOT = Path(__file__).resolve().parents[3]
ABI_VERSION = 3


class Policy(IntEnum):
  HOLD = 0
  MOUNT = 1
  RIDER = 2
  FAULT = 3


class Stage(IntEnum):
  MOUNTING = 0
  READY = 1
  BLENDING = 2
  RIDING = 3
  FAULT = 4


class BoardBridgeError(RuntimeError):
  pass


class _Input(ct.Structure):
  _fields_ = [
    ("angular_velocity_body", ct.c_float * 3),
    ("projected_gravity_body", ct.c_float * 3),
    ("joint_position_relative_home", ct.c_float * 12),
    ("joint_velocity", ct.c_float * 12),
    ("deck_position_body", ct.c_float * 3),
    ("deck_rotation_columns", ct.c_float * 6),
    ("foot_positions_body", ct.c_float * 12),
    ("support_flags", ct.c_float * 4),
    ("requested_commands", ct.c_float * 3),
    ("board_stamp_s", ct.c_double),
    ("contact_stamp_s", ct.c_double),
    ("board_valid", ct.c_int),
    ("contact_valid", ct.c_int),
    ("tilt_rad", ct.c_double),
    ("angular_speed_rad_s", ct.c_double),
    ("max_joint_speed_rad_s", ct.c_double),
    ("max_pose_error_rad", ct.c_double),
    ("imu_age_s", ct.c_double),
    ("joy_age_s", ct.c_double),
  ]


@dataclass
class BoardAwareInput:
  """One existing measured sample, including explicit guard and freshness data.

  Angular/joint velocities are UNSCALED. Board/foot geometry is already in the
  robot body frame. NaN/Inf are passed unchanged for the C++ helper to reject.
  This transport performs shape conversion only; it does not sample sensors.
  """

  angular_velocity_body: object
  projected_gravity_body: object
  joint_position_relative_home: object
  joint_velocity: object
  deck_position_body: object
  deck_rotation_columns: object
  foot_positions_body: object
  support_flags: object
  board_stamp_s: float
  contact_stamp_s: float
  tilt_rad: float
  angular_speed_rad_s: float
  max_joint_speed_rad_s: float
  max_pose_error_rad: float
  imu_age_s: float
  joy_age_s: float
  board_valid: bool = True
  contact_valid: bool = True
  requested_commands: object = field(default_factory=lambda: np.zeros(3, np.float32))

  def _as_c(self):
    result = _Input()
    for name, size in (
      ("angular_velocity_body", 3),
      ("projected_gravity_body", 3),
      ("joint_position_relative_home", 12),
      ("joint_velocity", 12),
      ("deck_position_body", 3),
      ("deck_rotation_columns", 6),
      ("foot_positions_body", 12),
      ("support_flags", 4),
      ("requested_commands", 3),
    ):
      values = np.asarray(getattr(self, name), dtype=np.float32)
      if values.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},)")
      setattr(result, name, (ct.c_float * size)(*values))
    for name in (
      "board_stamp_s",
      "contact_stamp_s",
      "tilt_rad",
      "angular_speed_rad_s",
      "max_joint_speed_rad_s",
      "max_pose_error_rad",
      "imu_age_s",
      "joy_age_s",
    ):
      setattr(result, name, float(getattr(self, name)))
    result.board_valid, result.contact_valid = (
      bool(self.board_valid),
      bool(self.contact_valid),
    )
    return result


class _Snapshot(ct.Structure):
  _fields_ = [
    ("policy", ct.c_int),
    ("stage", ct.c_int),
    ("commands_armed", ct.c_int),
    ("target_ready", ct.c_int),
    ("switched_this_step", ct.c_int),
    ("applied_target", ct.c_float * 12),
    ("pending_target", ct.c_float * 12),
    ("fade_fraction", ct.c_float),
    ("blend_fraction", ct.c_double),
    ("first_inference_time", ct.c_double),
    ("fault_reason", ct.c_char_p),
    ("yaw_hold_enabled", ct.c_int),
    ("yaw_hold_active", ct.c_int),
    ("yaw_source_valid", ct.c_int),
    ("yaw_diagnostics_committed", ct.c_int),
    ("yaw_error_rad", ct.c_double),
    ("yaw_filtered_error_rad", ct.c_double),
    ("yaw_preslew_command_rad_s", ct.c_double),
    ("yaw_command_rad_s", ct.c_double),
    ("yaw_source_age_s", ct.c_double),
    ("yaw_committed_filtered_error_rad", ct.c_double),
    ("yaw_committed_command_rad_s", ct.c_double),
    ("effective_commands", ct.c_float * 3),
  ]


def _error(lib):
  reason = lib.ba_last_error()
  raise BoardBridgeError(reason.decode() if reason else "board-aware C ABI failure")


def _vector(values, dtype):
  result = np.ascontiguousarray(values, dtype=dtype)
  if result.shape != (12,):
    raise ValueError("joint vector must have shape (12,)")
  return result


def _fp(values):
  return values.ctypes.data_as(ct.POINTER(ct.c_float))


def _dp(values):
  return values.ctypes.data_as(ct.POINTER(ct.c_double))


class BoardAwareControl:
  """Thin ownership wrapper around C++ prepare/complete/commit_applied.

  prepare selects HOLD/MOUNT/RIDER/FAULT and exposes the selected history.
  complete stages twelve physical targets. The caller writes all targets,
  then calls commit_applied exactly once; feedback is committed only there.
  Full exported policy-contract validation belongs to the calling driver.
  """

  def __init__(
    self,
    bridge,
    home,
    lower,
    upper,
    rider_default,
    rider_scale,
    *,
    hold_s=2.0,
    fade_s=2.0,
    auto_handoff=False,
    board_relative_yaw_hold=False,
  ):
    self._handle = None
    self._library = bridge._lib()
    arrays = [
      _vector(value, np.float64)
      for value in (home, lower, upper, rider_default, rider_scale)
    ]
    self._handle = self._library.ba_create(
      *[_dp(value) for value in arrays],
      hold_s,
      fade_s,
      bool(auto_handoff),
      bool(board_relative_yaw_hold),
    )
    if not self._handle:
      _error(self._library)

  def _alive(self):
    if not self._handle:
      raise BoardBridgeError("board-aware control is closed")
    return self._handle

  def activate(self, now, measured_target, sample):
    target, value = _vector(measured_target, np.float32), sample._as_c()
    if not self._library.ba_activate(self._alive(), now, _fp(target), ct.byref(value)):
      _error(self._library)

  def activate_prepared(self, now, actual_measured_q, previous_issued_target, sample):
    """Keep a proven prior command while validating real measured q separately.

    The caller owns committed-target provenance and latches transport exceptions.
    No fallback, target clipping, or replacement of sensor features occurs here.
    """
    measured = _vector(actual_measured_q, np.float32)
    target = _vector(previous_issued_target, np.float32)
    value = sample._as_c()
    if not self._library.ba_activate_prepared(
      self._alive(), now, _fp(measured), _fp(target), ct.byref(value)
    ):
      _error(self._library)

  def prepare(
    self,
    now,
    sample,
    *,
    confirm_button=False,
    sticks_neutral=True,
    emergency_stop=False,
  ):
    value = sample._as_c()
    result = self._library.ba_prepare(
      self._alive(),
      now,
      ct.byref(value),
      confirm_button,
      sticks_neutral,
      emergency_stop,
    )
    if result < 0:
      _error(self._library)
    return Policy(result)

  def deactivate(self):
    if not self._library.ba_deactivate(self._alive()):
      _error(self._library)

  def complete(self, raw):
    action, result = _vector(raw, np.float32), np.empty(12, np.float32)
    if not self._library.ba_complete(self._alive(), _fp(action), _fp(result)):
      _error(self._library)
    return result

  def commit_applied(self):
    if not self._library.ba_commit_applied(self._alive()):
      _error(self._library)

  def fail(self, reason):
    if not self._library.ba_fail(self._alive(), str(reason).encode()):
      _error(self._library)

  def snapshot(self):
    value = _Snapshot()
    if not self._library.ba_snapshot(self._alive(), ct.byref(value)):
      _error(self._library)
    return {
      "policy": Policy(value.policy),
      "stage": Stage(value.stage),
      "commands_armed": bool(value.commands_armed),
      "target_ready": bool(value.target_ready),
      "switched_this_step": bool(value.switched_this_step),
      "applied_target": np.asarray(value.applied_target, dtype=np.float32).copy(),
      "pending_target": np.asarray(value.pending_target, dtype=np.float32).copy()
      if value.target_ready
      else None,
      "fade_fraction": float(value.fade_fraction),
      "blend_fraction": value.blend_fraction,
      "first_inference_time": value.first_inference_time
      if math.isfinite(value.first_inference_time)
      else None,
      "fault_reason": value.fault_reason.decode() if value.fault_reason else "",
      "yaw_hold_enabled": bool(value.yaw_hold_enabled),
      "yaw_hold_active": bool(value.yaw_hold_active),
      "yaw_source_valid": bool(value.yaw_source_valid),
      "yaw_diagnostics_committed": bool(value.yaw_diagnostics_committed),
      "yaw_error_rad": value.yaw_error_rad
      if math.isfinite(value.yaw_error_rad)
      else None,
      "yaw_filtered_error_rad": value.yaw_filtered_error_rad,
      "yaw_preslew_command_rad_s": value.yaw_preslew_command_rad_s,
      "yaw_command_rad_s": value.yaw_command_rad_s,
      "yaw_source_age_s": value.yaw_source_age_s
      if math.isfinite(value.yaw_source_age_s)
      else None,
      "yaw_committed_filtered_error_rad": value.yaw_committed_filtered_error_rad,
      "yaw_committed_command_rad_s": value.yaw_committed_command_rad_s,
      "effective_commands": np.asarray(
        value.effective_commands, dtype=np.float32
      ).copy(),
    }

  def _history(self, rider):
    count = self._library.ba_history_size(self._alive(), rider)
    if count < 0:
      _error(self._library)
    if count == 0:
      return np.empty((0, 48 if rider else 67), np.float32)
    expected = 960 if rider else 268
    if count != expected:
      raise BoardBridgeError("unexpected C++ history size")
    shape = (20, 48) if rider else (4, 67)
    result = np.empty(shape, np.float32)
    if not self._library.ba_history(self._alive(), rider, _fp(result), result.size):
      _error(self._library)
    return result

  def mount_history(self):
    return self._history(False)

  def rider_history(self):
    return self._history(True)

  def close(self):
    if getattr(self, "_handle", None):
      self._library.ba_destroy(self._handle)
      self._handle = None

  def __enter__(self):
    return self

  def __exit__(self, *_):
    self.close()

  def __del__(self):
    self.close()


def _hash(path):
  digest = hashlib.sha256()
  with path.open("rb") as stream:
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
      digest.update(chunk)
  return digest.hexdigest()


def _canonical(value):
  return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


class Bridge:
  """One selected companion source tree and an external content-addressed cache.

  probe never creates files, invokes a compiler, or loads the shared library.
  A Bridge pins its loaded code; use a new instance after changing sources.
  Individual control objects must be used sequentially by their owner.
  """

  def __init__(self, deploy_repo, cache_dir=None, compiler="c++"):
    self.deploy_repo = Path(deploy_repo).expanduser().resolve()
    self.source_dir = self.deploy_repo / "src"
    default_cache = (
      Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
      / "pupper-board-handoff"
    )
    self.cache_dir = (
      Path(default_cache if cache_dir is None else cache_dir).expanduser().resolve()
    )
    self.compiler = os.fspath(compiler)
    self._loaded = None
    self._loaded_key = None
    self._built_key = None
    self._built_sha256 = None
    self._loaded_sha256 = None
    self._compiler_digests = {}
    self._validate_cache_location()

  def _validate_cache_location(self):
    # Resolve again before each operation so a changed symlink cannot make
    # the cache write into either selected source tree.
    cache = self.cache_dir.resolve()
    for root in (self.deploy_repo.resolve(), PACKAGE_ROOT.resolve()):
      if cache == root or root in cache.parents:
        raise BoardBridgeError(f"cache_dir must be outside source trees: {root}")
    return cache

  def _sources(self):
    source_dir = self.source_dir.resolve()
    header = source_dir / "mount_board_aware.hpp"
    if not header.is_file():
      raise BoardBridgeError(
        f"missing companion header: {header}; install the board-aware companion changes first"
      )
    paths, pending = {"bridge.cpp": SOURCE}, [header]
    visited = set()
    while pending:
      path = pending.pop().resolve()
      if path in visited:
        continue
      visited.add(path)
      if not path.is_relative_to(source_dir):
        raise BoardBridgeError(f"companion include escapes src: {path}")
      if not path.is_file():
        raise BoardBridgeError(f"missing companion include: {path}")
      paths["deploy/src/" + path.relative_to(source_dir).as_posix()] = path
      for include in re.findall(
        r'^\s*#include\s+"([^"]+)"', path.read_text(), re.MULTILINE
      ):
        local = path.parent / include
        pending.append(local if local.is_file() else source_dir / include)
    return dict(sorted(paths.items()))

  def _compiler_identity(self):
    selected = shutil.which(os.path.expanduser(self.compiler))
    if selected is None:
      return {"requested": self.compiler, "available": False}
    # Preserve argv[0]: clang++ may symlink to clang, whose driver behavior
    # changes when called under its resolved basename.
    executable = Path(os.path.abspath(selected))
    identity = {
      "requested": self.compiler,
      "available": True,
      "executable": str(executable),
      "resolved_executable": str(executable.resolve()),
      "sha256": self._compiler_hash(executable),
    }
    # Apple's /usr/bin/c++ can dispatch through the selected developer dir.
    # Inspect that selection and the underlying compiler without running it.
    if platform.system() == "Darwin":
      selector = Path("/var/db/xcode_select_link")
      selected_dir = os.environ.get("DEVELOPER_DIR")
      if selected_dir is None and selector.exists():
        selected_dir = str(selector.resolve())
      identity["developer_dir"] = selected_dir
      if selected_dir:
        developer = Path(selected_dir).expanduser().resolve()
        for candidate in (
          developer / "Toolchains/XcodeDefault.xctoolchain/usr/bin/clang++",
          developer / "usr/bin/clang++",
        ):
          if candidate.is_file():
            identity["underlying_executable"] = str(candidate.resolve())
            identity["underlying_sha256"] = self._compiler_hash(candidate)
            break
    return identity

  def _compiler_hash(self, path):
    path = path.resolve()
    stat = path.stat()
    signature = (
      stat.st_dev,
      stat.st_ino,
      stat.st_size,
      stat.st_mtime_ns,
      stat.st_ctime_ns,
    )
    cached = self._compiler_digests.get(path)
    if cached is None or cached[0] != signature:
      cached = (signature, _hash(path))
      self._compiler_digests[path] = cached
    return cached[1]

  def _identity(self):
    paths = self._sources()
    mode = "-dynamiclib" if platform.system() == "Darwin" else "-shared"
    flags = [
      "-std=c++17",
      "-O2",
      "-Wall",
      "-Wextra",
      "-Werror",
      "-fPIC",
      "-fvisibility=hidden",
      mode,
    ]
    identity = {
      "format_version": 1,
      "abi_version": ABI_VERSION,
      "source_hashes": {name: _hash(path) for name, path in paths.items()},
      "compiler": self._compiler_identity(),
      "flags": flags,
      "platform": {
        "system": platform.system(),
        "machine": platform.machine(),
        "release": platform.release(),
      },
      "build_environment": {
        key: os.environ.get(key)
        for key in (
          "SDKROOT",
          "MACOSX_DEPLOYMENT_TARGET",
          "DEVELOPER_DIR",
          "CPATH",
          "CPLUS_INCLUDE_PATH",
          "LIBRARY_PATH",
        )
      },
    }
    return identity, paths

  @staticmethod
  def _cache_valid(directory, identity, library):
    try:
      metadata = json.loads((directory / "manifest.json").read_text())
      return (
        metadata["abi_version"] == ABI_VERSION
        and metadata["identity"] == identity
        and library.is_file()
        and not library.is_symlink()
        and metadata["library_sha256"] == _hash(library)
      )
    except (OSError, ValueError, KeyError, TypeError):
      return False

  def probe(self):
    """Return read-only source/compiler/cache evidence; no mkdir or compile."""
    cache = self._validate_cache_location()
    identity, paths = self._identity()
    key = hashlib.sha256(_canonical(identity)).hexdigest()
    directory = cache / key
    if directory.is_symlink() or directory.resolve().parent != cache:
      raise BoardBridgeError("cache entry must remain directly inside cache_dir")
    name = "bridge.dylib" if platform.system() == "Darwin" else "bridge.so"
    library = directory / name
    valid = self._cache_valid(directory, identity, library)
    return {
      "abi_version": ABI_VERSION,
      "deploy_repo": str(self.deploy_repo),
      "cache_dir": str(cache),
      "cache_key": key,
      "library_path": str(library),
      "manifest_path": str(directory / "manifest.json"),
      "compiler_available": identity["compiler"]["available"],
      "cache_valid": valid,
      "build_needed": not valid,
      "library_sha256": _hash(library) if valid else None,
      "source_hashes": identity["source_hashes"],
      "source_paths": {name: str(path) for name, path in paths.items()},
      "identity": identity,
    }

  def build(self, timeout_s=None):
    """Build externally with a deadline covering lock wait and compiler work.

    TimeoutError leaves no newly published artifact. A timed-out compiler
    and its children are killed; previously valid cache entries are kept.
    """
    started = time.monotonic()
    if timeout_s is not None and (
      not math.isfinite(float(timeout_s)) or float(timeout_s) <= 0
    ):
      raise TimeoutError("board-aware bridge build budget exhausted")
    deadline = None if timeout_s is None else started + float(timeout_s)

    def remaining(stage):
      if deadline is None:
        return None
      left = deadline - time.monotonic()
      if left <= 0:
        raise TimeoutError("board-aware bridge build timed out during " + stage)
      return left

    before = self.probe()
    remaining("source/compiler probe")
    if not before["compiler_available"]:
      raise BoardBridgeError(f"compiler not found: {self.compiler}")
    cache, key = Path(before["cache_dir"]), before["cache_key"]
    cache.mkdir(parents=True, exist_ok=True)
    lock_path = cache / ("." + key + ".lock")
    with lock_path.open("a+b") as lock:
      while True:
        left = remaining("cache lock wait")
        try:
          fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
          break
        except BlockingIOError:
          time.sleep(0.05 if left is None else min(0.05, left))
      current = self.probe()
      remaining("cache validation")
      if current["cache_key"] != key:
        raise BoardBridgeError(
          "bridge sources or compiler changed during build; retry with a fresh Bridge"
        )
      library = Path(current["library_path"])
      if current["cache_valid"]:
        self._built_key = key
        self._built_sha256 = current["library_sha256"]
        return library
      with tempfile.TemporaryDirectory(
        prefix=".build-" + key[:12] + "-", dir=cache
      ) as temporary:
        staged = Path(temporary)
        staged_library = staged / library.name
        command = [
          current["identity"]["compiler"]["executable"],
          *current["identity"]["flags"],
          "-I",
          str(self.source_dir),
          str(SOURCE),
          "-o",
          str(staged_library),
        ]
        remaining("compiler startup")
        process = subprocess.Popen(
          command,
          stdout=subprocess.PIPE,
          stderr=subprocess.PIPE,
          text=True,
          start_new_session=True,
        )
        try:
          _, stderr = process.communicate(timeout=remaining("compilation"))
        except BaseException as error:
          try:
            os.killpg(process.pid, signal.SIGKILL)
          except ProcessLookupError:
            pass
          process.communicate()
          if isinstance(error, subprocess.TimeoutExpired):
            raise TimeoutError(
              "board-aware bridge build timed out during compilation"
            ) from error
          raise
        if process.returncode:
          raise BoardBridgeError("board-aware bridge compile failed:\n" + stderr)
        if self.probe()["cache_key"] != key:
          raise BoardBridgeError(
            "bridge sources or compiler changed while compiling; artifact discarded"
          )
        remaining("compiled artifact verification")
        metadata = {
          "abi_version": ABI_VERSION,
          "identity": current["identity"],
          "source_paths": current["source_paths"],
          "deploy_repo": str(self.deploy_repo),
          "command": command,
          "library_sha256": _hash(staged_library),
        }
        staged_manifest = staged / "manifest.json"
        staged_manifest.write_text(json.dumps(metadata, indent=2) + "\n")
        remaining("cache publication")
        library.parent.mkdir(exist_ok=True)
        os.replace(staged_library, library)
        os.replace(staged_manifest, library.parent / "manifest.json")
      self._built_key = key
      self._built_sha256 = metadata["library_sha256"]
      return library

  def _lib(self):
    evidence = self.probe()
    if self._loaded is not None and self._loaded_key != evidence["cache_key"]:
      raise BoardBridgeError("sources changed after loading; create a new Bridge")
    if self._built_key is not None and self._built_key != evidence["cache_key"]:
      raise BoardBridgeError(
        "sources changed after build; explicitly rebuild with a fresh Bridge"
      )
    if (
      self._loaded_sha256 is not None
      and self._loaded_sha256 != evidence["library_sha256"]
    ):
      raise BoardBridgeError("loaded cache artifact changed; create a new Bridge")
    if (
      self._built_sha256 is not None
      and self._built_sha256 != evidence["library_sha256"]
    ):
      raise BoardBridgeError(
        "cache artifact changed after build; explicit build is required"
      )
    if evidence["cache_valid"]:
      path = Path(evidence["library_path"])
    elif self._built_key is not None or self._loaded is not None:
      raise BoardBridgeError(
        "cache changed after build; explicit build is required before loading"
      )
    else:
      path = self.build()
    if self._loaded is None:
      loaded_sha256 = _hash(path)
      if self._built_sha256 is not None and loaded_sha256 != self._built_sha256:
        raise BoardBridgeError("cache artifact changed before loading")
      lib = ct.CDLL(str(path))
      # Reject old or unrelated native contracts before looking up any symbol
      # whose argument or result layout changed. ABI 2 was a separate rejected
      # alignment experiment and is not a yaw-hold controller.
      try:
        abi_version = lib.ba_abi_version
      except AttributeError as error:
        raise BoardBridgeError("board bridge is missing its ABI version") from error
      abi_version.argtypes, abi_version.restype = [], ct.c_uint32
      actual_version = abi_version()
      if actual_version != ABI_VERSION:
        raise BoardBridgeError(
          f"board bridge ABI mismatch: expected {ABI_VERSION}, got {actual_version}"
        )
      pointer, integer, double = ct.c_void_p, ct.c_int, ct.c_double
      fp, dp, ip = ct.POINTER(ct.c_float), ct.POINTER(double), ct.POINTER(_Input)
      signatures = {
        "ba_input_size": ([], ct.c_size_t),
        "ba_snapshot_size": ([], ct.c_size_t),
        "ba_last_error": ([], ct.c_char_p),
        "ba_make_frame": ([ip, fp, fp], integer),
        "ba_compose_target": ([fp, dp, dp, dp, fp], integer),
        "ba_effective_action": ([fp, dp, fp], integer),
        "ba_create": ([dp] * 5 + [double, double, integer, integer], pointer),
        "ba_destroy": ([pointer], None),
        "ba_deactivate": ([pointer], integer),
        "ba_activate": ([pointer, double, fp, ip], integer),
        "ba_activate_prepared": ([pointer, double, fp, fp, ip], integer),
        "ba_prepare": ([pointer, double, ip, integer, integer, integer], integer),
        "ba_complete": ([pointer, fp, fp], integer),
        "ba_commit_applied": ([pointer], integer),
        "ba_fail": ([pointer, ct.c_char_p], integer),
        "ba_history": ([pointer, integer, fp, ct.c_size_t], integer),
        "ba_history_size": ([pointer, integer], integer),
        "ba_snapshot": ([pointer, ct.POINTER(_Snapshot)], integer),
      }
      for name, (arguments, result) in signatures.items():
        try:
          function = getattr(lib, name)
        except AttributeError as error:
          raise BoardBridgeError(
            f"board bridge is missing required ABI symbol: {name}"
          ) from error
        function.argtypes, function.restype = arguments, result
      if lib.ba_input_size() != ct.sizeof(
        _Input
      ) or lib.ba_snapshot_size() != ct.sizeof(_Snapshot):
        raise BoardBridgeError("C/Python board transport layout size mismatch")
      self._loaded, self._loaded_key, self._loaded_sha256 = (
        lib,
        path.parent.name,
        loaded_sha256,
      )
    return self._loaded

  def create_control(
    self,
    home,
    lower,
    upper,
    rider_default,
    rider_scale,
    *,
    hold_s=2.0,
    fade_s=2.0,
    auto_handoff=False,
    board_relative_yaw_hold=False,
  ):
    return BoardAwareControl(
      self,
      home,
      lower,
      upper,
      rider_default,
      rider_scale,
      hold_s=hold_s,
      fade_s=fade_s,
      auto_handoff=auto_handoff,
      board_relative_yaw_hold=board_relative_yaw_hold,
    )

  def make_board_aware_frame(self, sample, previous_action):
    """Actual encoder; controller lifecycle and board timestamps are separate."""
    lib, value = self._lib(), sample._as_c()
    previous = _vector(previous_action, np.float32)
    result = np.empty(67, np.float32)
    if not lib.ba_make_frame(ct.byref(value), _fp(previous), _fp(result)):
      _error(lib)
    return result

  def compose_board_aware_target(self, raw, home, lower, upper):
    lib, action = self._lib(), _vector(raw, np.float32)
    defaults, lo, hi = [_vector(values, np.float64) for values in (home, lower, upper)]
    result = np.empty(12, np.float32)
    if not lib.ba_compose_target(
      _fp(action), _dp(defaults), _dp(lo), _dp(hi), _fp(result)
    ):
      _error(lib)
    return result

  def board_aware_effective_action(self, issued_target, home):
    lib = self._lib()
    target, defaults = _vector(issued_target, np.float32), _vector(home, np.float64)
    result = np.empty(12, np.float32)
    if not lib.ba_effective_action(_fp(target), _dp(defaults), _fp(result)):
      _error(lib)
    return result
