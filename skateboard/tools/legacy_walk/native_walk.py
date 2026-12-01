"""Persistent pinned native evaluator; contains no walking control or physics."""

from __future__ import annotations

import ctypes
import hashlib
import json
import sys
import threading
from pathlib import Path

import numpy as np
from skateboard.tools.legacy_walk.contract import POLICY_SHA256, LegacyWalkPolicy

from .native_package import (
  EIGEN_TREE,
  RTNEURAL_TREE,
  _validate_process,
  load_source_bundle,
  read_json,
  safe_file,
  sha,
  validate_build_report,
  verify_admitted_backend,
)


def sha256(path):
  return sha(path)


class NativeWalkEvaluator:
  """One owned, parsed float model; exact legacy forward(document,(1,720)) API.

  The caller supplies the binary hash from its reviewed build receipt and the
  source-manifest hash from its new registration. No model fallback exists.
  Instances belong to their construction thread and must be closed explicitly
  or with a context manager. The same object is reused for the whole episode.
  """

  def __init__(
    self,
    policy_path,
    library_path,
    *,
    expected_library_sha256,
    binding_manifest_path,
    expected_binding_manifest_sha256,
  ):
    verified = verify_admitted_backend(binding_manifest_path, policy_path)
    if (
      Path(library_path).resolve() != verified.library_path
      or expected_library_sha256 != verified.library_sha256
      or expected_binding_manifest_sha256 != verified.manifest_sha256
    ):
      raise ValueError("native walking admission differs from the preflight snapshot")
    self._open(
      policy_path,
      verified.library_path,
      verified.library_sha256,
      verified.manifest_sha256,
    )

  @classmethod
  def _for_setup_candidate(cls, policy_path, library_path, build_report_path):
    """Private golden-worker path; no runtime/controller fallback uses this.

    A just-built candidate has no admission receipt yet. Its pinned source,
    exact build profile and complete bounded build proof are checked before
    loading; only setup's golden worker may use this path to earn admission.
    """
    bundle = load_source_bundle()
    report_path = Path(build_report_path).resolve()
    report = read_json(report_path)
    validate_build_report(bundle, report)
    _validate_process(
      read_json(safe_file(report_path.parent, "build_process.json")), 120
    )
    expected_path = safe_file(report_path.parent, report["library"]["path"])
    if Path(library_path).resolve() != expected_path:
      raise ValueError("setup candidate library differs from the bounded build")
    instance = cls.__new__(cls)
    instance._open(
      policy_path, expected_path, report["library"]["sha256"], sha(report_path)
    )
    return instance

  def _open(self, policy_path, library_path, expected_library_sha256, manifest_sha256):
    self._handle = 0
    self._closed = True
    self._failed = False
    self._thread = threading.get_ident()
    self._library = None
    self._final_stats = None
    if sys.byteorder != "little":
      raise RuntimeError(
        "selected native walking reference requires little-endian float32"
      )
    bundle = load_source_bundle()
    expected_metadata = read_json(safe_file(bundle.root, "reference_metadata.json"))
    self.source_manifest_sha256 = bundle.digest
    raw = Path(policy_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != POLICY_SHA256:
      raise ValueError("native walking policy hash mismatch")
    # Reuse the frozen contract rather than duplicate metadata/history rules.
    self.policy = LegacyWalkPolicy(raw)
    library_path = Path(library_path).resolve()
    if sha256(library_path) != expected_library_sha256:
      raise ValueError("native walking library hash mismatch")
    self.library_sha256 = expected_library_sha256
    self.binding_manifest_sha256 = manifest_sha256
    library = ctypes.CDLL(str(library_path))
    error_pointer = ctypes.POINTER(ctypes.c_char)
    float_pointer = ctypes.POINTER(ctypes.c_float)
    uint64_pointer = ctypes.POINTER(ctypes.c_uint64)
    library.walk_native_abi_version.argtypes = []
    library.walk_native_abi_version.restype = ctypes.c_uint32
    library.walk_native_create.argtypes = [
      ctypes.c_void_p,
      ctypes.c_size_t,
      uint64_pointer,
      error_pointer,
      ctypes.c_size_t,
    ]
    library.walk_native_create.restype = ctypes.c_int
    library.walk_native_forward.argtypes = [
      ctypes.c_uint64,
      float_pointer,
      ctypes.c_size_t,
      float_pointer,
      ctypes.c_size_t,
      error_pointer,
      ctypes.c_size_t,
    ]
    library.walk_native_forward.restype = ctypes.c_int
    library.walk_native_stats.argtypes = [
      ctypes.c_uint64,
      uint64_pointer,
      uint64_pointer,
      error_pointer,
      ctypes.c_size_t,
    ]
    library.walk_native_stats.restype = ctypes.c_int
    library.walk_native_destroy.argtypes = [
      ctypes.c_uint64,
      error_pointer,
      ctypes.c_size_t,
    ]
    library.walk_native_destroy.restype = ctypes.c_int
    library.walk_native_metadata.argtypes = [error_pointer, ctypes.c_size_t]
    library.walk_native_metadata.restype = ctypes.c_int
    if library.walk_native_abi_version() != 1:
      raise ValueError("unsupported native walking ABI")
    metadata = ctypes.create_string_buffer(16384)
    if library.walk_native_metadata(metadata, len(metadata)) != 0:
      raise RuntimeError("cannot read native walking build metadata")
    self.metadata = json.loads(metadata.value)
    if self.metadata != expected_metadata:
      raise ValueError(
        "native walking ABI/compiler/arithmetic metadata differs from the exact reference"
      )
    if (
      self.metadata["eigen_version"] != [3, 4, 90]
      or self.metadata["rtneural_tree"] != RTNEURAL_TREE
      or self.metadata["eigen_tree"] != EIGEN_TREE
    ):
      raise ValueError("native walking runtime dependency metadata mismatch")
    if self.metadata["backend"] != "eigen" or self.metadata["scalar"] != "float32":
      raise ValueError("native walking runtime backend mismatch")
    if (
      self.metadata["input_size"] != 720
      or self.metadata["output_size"] != 12
      or self.metadata["alignment_bytes"] != 16
      or self.metadata["eigen_default_matrix_is_row_major"] is not False
    ):
      raise ValueError("native walking runtime shape/alignment/storage mismatch")
    self._library = library
    error = ctypes.create_string_buffer(2048)
    handle = ctypes.c_uint64()
    payload = ctypes.create_string_buffer(raw, len(raw))
    status = library.walk_native_create(
      payload, len(raw), ctypes.byref(handle), error, len(error)
    )
    if status != 0 or handle.value == 0:
      raise RuntimeError(
        "native walking model creation failed: " + error.value.decode(errors="replace")
      )
    self._handle = handle.value
    self._closed = False

  def _require_owner(self):
    if threading.get_ident() != self._thread:
      raise RuntimeError("native walking evaluator belongs to another thread")

  def _require_open(self):
    self._require_owner()
    if self._closed or self._failed or self._handle == 0:
      raise RuntimeError("native walking evaluator is closed or failed")

  def stats(self):
    self._require_owner()
    if self._closed:
      if self._final_stats is None:
        raise RuntimeError("native walking evaluator has no model statistics")
      return dict(self._final_stats)
    started, completed = ctypes.c_uint64(), ctypes.c_uint64()
    error = ctypes.create_string_buffer(2048)
    status = self._library.walk_native_stats(
      self._handle, ctypes.byref(started), ctypes.byref(completed), error, len(error)
    )
    if status != 0:
      raise RuntimeError(
        "native walking stats failed: " + error.value.decode(errors="replace")
      )
    return {
      "calls_started": started.value,
      "calls_completed": completed.value,
      "model_loads": 1,
    }

  def forward(self, document, batch):
    self._require_open()
    if document is not self.policy.document:
      raise ValueError("native evaluator requires its bound pinned policy document")
    if (
      not isinstance(batch, np.ndarray)
      or batch.shape != (1, 720)
      or batch.dtype != np.dtype(np.float32)
      or not batch.flags.c_contiguous
    ):
      raise ValueError("native walking input must be contiguous float32 shape(1,720)")
    if not np.isfinite(batch).all() or np.any(np.abs(batch) > np.float32(100)):
      raise ValueError("native walking input must be finite and clipped to[-100,100]")
    output = np.empty((1, 12), dtype=np.float32)
    error = ctypes.create_string_buffer(2048)
    status = self._library.walk_native_forward(
      self._handle,
      batch.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
      batch.size,
      output.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
      output.size,
      error,
      len(error),
    )
    if status != 0:
      self._failed = True
      raise RuntimeError(
        "native walking inference failed: " + error.value.decode(errors="replace")
      )
    if not np.isfinite(output).all() or np.any(np.abs(output) > np.float32(1)):
      self._failed = True
      raise RuntimeError("native walking output is not finite and tanh bounded")
    return output

  def close(self):
    self._require_owner()
    if self._closed:
      return
    self._final_stats = self.stats()
    error = ctypes.create_string_buffer(2048)
    status = self._library.walk_native_destroy(self._handle, error, len(error))
    self._handle = 0
    self._closed = True
    if status != 0:
      raise RuntimeError(
        "native walking close failed: " + error.value.decode(errors="replace")
      )

  def __enter__(self):
    self._require_open()
    return self

  def __exit__(self, *_exception):
    self.close()
