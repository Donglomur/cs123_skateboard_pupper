"""Pure vector ports and saved-data arithmetic; no NN, native imports or physics."""

import builtins
import hashlib
import importlib
import importlib.util
import json
import sys
from collections import Counter
from contextlib import contextmanager
from importlib.abc import MetaPathFinder
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import cast

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "skateboard/data/board_bootstrap"
COLLECTOR_PATH = ROOT / "skateboard/tools/collect_mount_demonstrations.py"
FORBIDDEN = {"torch", "mujoco", "mujoco_warp", "mjlab", "warp"}
BOOLEAN_CHECKS = (
  "finite",
  "history_continuity",
  "initial_feedback_matches",
  "issued_feedback_valid",
  "issued_targets_in_limits",
)


@contextmanager
def deny_native_imports():
  """Block new native imports without changing import hooks or cached modules."""

  class NativeImportBlocker(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
      if fullname.split(".")[0] in FORBIDDEN:
        raise AssertionError("Native import forbidden in pure tests: " + fullname)
      return None

  finder = NativeImportBlocker()
  sys.meta_path.insert(0, finder)
  try:
    yield
  finally:
    sys.meta_path.remove(finder)


def load_collector():
  spec = importlib.util.spec_from_file_location(
    "vector_collector_under_test", COLLECTOR_PATH
  )
  assert spec is not None and spec.loader is not None
  module = importlib.util.module_from_spec(spec)
  sentinel = object()
  previous = sys.modules.get(spec.name, sentinel)
  with deny_native_imports():
    try:
      sys.modules[spec.name] = module
      spec.loader.exec_module(module)
    finally:
      if previous is sentinel:
        sys.modules.pop(spec.name, None)
      else:
        sys.modules[spec.name] = cast(ModuleType, previous)
  return module


collector = load_collector()
PRODUCTION_IDENTITIES = {
  "PREFIX_SHA": "4cd814758e20d42fbde805020d4e1928fcd1ea71ec8c43f4be4b4586ab160e31",
  "POLICY_SHA": "6e4a87cfe0db24d0beaaeb1da6125bd3ab1762a85b1bd17606c23903d39a37a6",
  "NATIVE_SHA": "3abd1220d12755bb9755fd1b00e905b1548ed34a40355b3788ababee37e4a174",
  "PROOF_SHA": "498fcc615978c33986535af9fbd2baa07d46f370d482fc4aeb7921e53b380165",
}


@pytest.fixture(autouse=True)
def scoped_native_import_guard():
  original_import = builtins.__import__
  original_import_module = importlib.import_module
  original_meta_path = tuple(sys.meta_path)
  with deny_native_imports():
    yield
  assert builtins.__import__ is original_import
  assert importlib.import_module is original_import_module
  assert tuple(sys.meta_path) == original_meta_path


def bytes_equal(actual, expected):
  actual, expected = np.asarray(actual), np.asarray(expected)
  assert actual.dtype == expected.dtype
  assert actual.shape == expected.shape
  assert actual.tobytes() == expected.tobytes()


@pytest.fixture
def prefix():
  return collector.load_prefix(ASSETS / "composed_scale06_bridge08.npz")


def forbidden(*args, **kwargs):
  raise AssertionError("Collector requested an extra observation/reset/physics call")


class CachedSensor:
  def __init__(self, n):
    self.primary_names = ["shell_left", "shell_right"]
    self._cache_valid = True
    self._cached_data = SimpleNamespace(
      current_contact_time=np.zeros((n, 2), dtype=np.float32),
      last_contact_time=np.zeros((n, 2), dtype=np.float32),
    )

  @property
  def data(self):
    raise AssertionError("Collector must copy the existing cache without .data")

  update = reset = forbidden


def fake_vector_case(prefix, *, fail_suffix=False, fail_step=None):
  """Two independent array worlds; this deliberately implements no dynamics."""
  n = 2
  calls = Counter()
  home = np.tile(np.linspace(-0.2, 0.2, 12, dtype=np.float32), (n, 1))
  limits = np.tile(np.array([-1.0, 1.0], dtype=np.float32), (n, 12, 1))
  joint = SimpleNamespace(
    default_joint_pos=home,
    joint_pos_limits=limits,
    joint_pos=home.copy(),
    joint_vel=np.zeros((n, 12), dtype=np.float32),
    actuator_force=np.zeros((n, 12), dtype=np.float32),
  )
  action_term = SimpleNamespace(
    _processed_actions=home.copy(), total_action=np.zeros((n, 12), dtype=np.float32)
  )
  actor = np.zeros((n, 268), dtype=np.float32)
  for world in range(n):
    frame = np.zeros(67, dtype=np.float32)
    frame[0] = world + 1
    actor[world] = np.tile(frame, 4)
  cached = {"actor": actor}
  motor_history = np.zeros((n, 3), dtype=np.int64)
  pending_reset = np.zeros(n, dtype=bool)
  metrics = {
    "deck_contacts": np.ones((n, 2), dtype=bool),
    "ground_contacts": np.ones((n, 2), dtype=bool),
    "stable": np.ones(n, dtype=bool),
    "body_collision": np.zeros(n, dtype=bool),
    "offset_error": np.zeros((n, 2), dtype=np.float32),
  }
  for key in (
    "yaw_error",
    "joint_rms",
    "robot_speed",
    "board_speed",
    "robot_angular_speed",
    "board_angular_speed",
  ):
    metrics[key] = np.zeros(n, dtype=np.float32)
  terms = {
    name: np.zeros(n, dtype=bool)
    for name in ("mount_body_on_deck", "mount_body_on_ground", "time_out")
  }
  raw = SimpleNamespace(
    num_envs=n,
    cfg=SimpleNamespace(
      auto_reset=False,
      decimation=5,
      events={
        "reset_mount": SimpleNamespace(
          params={
            "curriculum_stage": "floor_fixed",
            "easier_start_fraction": 0,
          }
        )
      },
    ),
    step_dt=0.02,
    physics_dt=0.004,
    _sim_step_counter=17,
    scene={
      "robot": SimpleNamespace(data=joint),
      "mount_shell_on_deck": CachedSensor(n),
      "mount_shell_on_ground": CachedSensor(n),
    },
    action_manager=SimpleNamespace(get_term=lambda name: action_term),
    termination_manager=SimpleNamespace(
      active_terms=list(terms), get_term=lambda name: terms[name]
    ),
    sim=SimpleNamespace(step=forbidden, forward=forbidden, sense=forbidden),
    observation_manager=SimpleNamespace(compute=forbidden, reset=forbidden),
    reset=forbidden,
    get_observations=forbidden,
  )
  stats = SimpleNamespace(
    finished=np.zeros(n, dtype=bool),
    failed=np.zeros(n, dtype=bool),
    ready_ever=np.zeros(n, dtype=bool),
    false_ready_ever=np.zeros(n, dtype=bool),
    joint_limit_ever=np.zeros(n, dtype=bool),
    samples=np.zeros(n, dtype=np.int64),
    saturated_samples=np.zeros(n, dtype=np.int64),
    elapsed=np.zeros(n),
    stable_dwell=np.zeros(n),
    max_stable_dwell=np.zeros(n),
    guard_dwell=np.zeros(n),
    completion_time=np.full(n, np.nan),
  )
  mount = SimpleNamespace()

  def measure(observed_raw):
    assert observed_raw is raw
    calls["metrics"] += 1
    return metrics

  mount.mount_metrics = measure
  suffix_inputs, prefix_targets, reset_records = [], [], []
  suffix_buffer = np.array([[3.0] * 12, [-0.375] * 12], dtype=np.float32)

  def suffix(obs):
    calls["suffix"] += 1
    assert obs is cached and obs["actor"] is actor
    suffix_inputs.append((id(obs), id(obs["actor"]), obs["actor"].shape))
    if fail_suffix:
      raise RuntimeError("fake suffix failure")
    suffix_buffer[:] = [[3.0] * 12, [-0.375] * 12]
    return suffix_buffer

  def get_observations():
    calls["observations"] += 1
    mount.mount_metrics(raw)
    return cached

  def step(action):
    calls["step"] += 1
    tick = calls["step"]
    if tick == fail_step:
      raise RuntimeError("fake step failure")
    assert action.shape == (n, 12)
    action_term._processed_actions[:] = np.clip(
      action * np.float32(0.75) + home, limits[..., 0], limits[..., 1]
    )
    action_term.total_action[:] = (action_term._processed_actions - home) / np.float32(
      0.75
    )
    joint.joint_pos[:] = action_term._processed_actions
    joint.joint_vel.fill(0)
    joint.actuator_force.fill(0)
    raw._sim_step_counter += 5
    motor_history[:, :-1] = motor_history[:, 1:]
    motor_history[:, -1] = tick
    for world in range(n):
      newest = np.zeros(67, dtype=np.float32)
      newest[0] = world + 1
      newest[1] = tick
      newest[30:42] = action_term.total_action[world]
      if pending_reset[world]:
        actor[world] = np.tile(newest, 4)
        pending_reset[world] = False
      else:
        actor[world, :201] = actor[world, 67:].copy()
        actor[world, 201:] = newest
    for mask in terms.values():
      mask.fill(False)
    done = np.array([tick in (10, 20, 330, 500, 700), tick == 750], dtype=bool)
    terms["mount_body_on_deck"][0] = done[0]
    terms["time_out"][1] = done[1]
    metrics["body_collision"][:] = terms["mount_body_on_deck"]
    return cached, np.zeros(n), done, {}

  def close():
    calls["close"] += 1

  env = SimpleNamespace(
    get_observations=get_observations, step=step, close=close, reset=forbidden
  )

  def load(*args, **kwargs):
    calls["load"] += 1
    return raw, env, suffix, 1.5

  def reset_finished(observed_raw, ids):
    assert observed_raw is raw
    calls["reset"] += 1
    calls["native_rng_rows"] += len(ids)
    survivor_obs, survivor_motor = actor[1].copy(), motor_history[1].copy()
    reset_records.append((calls["step"], ids.copy()))
    pending_reset[ids] = True
    action_term.total_action[ids] = 0
    joint.joint_pos[ids] = home[ids]
    motor_history[ids] = 0
    bytes_equal(actor[1], survivor_obs)
    bytes_equal(motor_history[1], survivor_motor)

  def make_action(observed_raw, target):
    assert observed_raw is raw
    prefix_targets.append(target.copy())
    return (target[None, :] - home) / np.float32(0.75)

  audit = SimpleNamespace(_load_policy=load, reset_finished_envs=reset_finished)
  cohort = {
    "id": "pure_two_worlds",
    "num_worlds": 2,
    "split_by_world_id": {"0": "train", "1": "heldout"},
  }
  capture = collector.VectorCapture(audit, mount, cohort, *prefix, make_action)
  return SimpleNamespace(
    raw=raw,
    env=env,
    audit=audit,
    mount=mount,
    capture=capture,
    stats=stats,
    cached=cached,
    actor=actor,
    home=home,
    limits=limits,
    action=action_term,
    calls=calls,
    terms=terms,
    motor_history=motor_history,
    metrics=metrics,
    suffix_inputs=suffix_inputs,
    prefix_targets=prefix_targets,
    suffix_buffer=suffix_buffer,
    reset_records=reset_records,
    originals=(load, measure, reset_finished, step),
  )


def run_fake_audit(case, controls=750):
  """The ordering under test mirrors native audit ports without importing it."""
  raw, env, policy, _ = case.audit._load_policy()
  try:
    obs = env.get_observations()
    assert case.capture.on_frame(raw, case.stats, 0)
    for index in range(controls):
      active_before = ~case.stats.finished.copy()
      action = policy(obs)
      action[case.stats.finished] = 0.0
      next_obs, _, done, _ = env.step(action)
      assert next_obs is obs and next_obs["actor"] is obs["actor"]
      obs = next_obs
      case.mount.mount_metrics(raw)
      case.stats.samples[active_before] += 1
      case.stats.elapsed[active_before] += 0.02
      case.stats.failed |= active_before & case.terms["mount_body_on_deck"]
      case.stats.finished |= active_before & done
      case.stats.ready_ever |= active_before & (case.stats.samples >= 75)
      case.stats.stable_dwell[active_before] += 0.02
      case.stats.max_stable_dwell = np.maximum(
        case.stats.max_stable_dwell, case.stats.stable_dwell
      )
      complete = (
        active_before
        & np.isnan(case.stats.completion_time)
        & (case.stats.samples >= 75)
      )
      case.stats.completion_time[complete] = case.stats.elapsed[complete]
      assert case.capture.on_frame(raw, case.stats, index + 1)
      if case.stats.finished.all():
        break
      ids = np.flatnonzero(done)
      if len(ids):
        case.audit.reset_finished_envs(raw, ids)
    return policy
  finally:
    env.close()


def assert_hooks_restored(case):
  load, metrics, reset, step = case.originals
  assert case.audit._load_policy is load
  assert case.mount.mount_metrics is metrics
  assert case.audit.reset_finished_envs is reset
  assert case.env.step is step


def test_native_import_guard_blocks_new_private_root_without_touching_cache(
  monkeypatch,
):
  private_name = "unit_forbidden_collector_module"
  assert private_name not in sys.modules
  torch_was_cached = "torch" in sys.modules
  cached_torch = sys.modules.get("torch")
  monkeypatch.setitem(globals(), "FORBIDDEN", FORBIDDEN | {private_name})
  for name in (private_name, private_name + ".child"):
    with pytest.raises(AssertionError, match="Native import forbidden"):
      builtins.__import__(name)
    with pytest.raises(AssertionError, match="Native import forbidden"):
      importlib.import_module(name)
  assert private_name not in sys.modules
  assert ("torch" in sys.modules) == torch_was_cached
  assert sys.modules.get("torch") is cached_torch


def test_nested_import_guard_restores_hooks_after_exception():
  before = (builtins.__import__, importlib.import_module, tuple(sys.meta_path))
  with pytest.raises(RuntimeError, match="unit exception"):
    with deny_native_imports():
      raise RuntimeError("unit exception")
  assert (builtins.__import__, importlib.import_module, tuple(sys.meta_path)) == before


def test_collector_loading_preserves_cached_peer_modules_and_import_hooks(monkeypatch):
  torch_was_cached = "torch" in sys.modules
  cached_torch = sys.modules.get("torch")
  cached_peer = ModuleType("unit_collector_peer")
  old_collector = ModuleType("vector_collector_under_test")
  monkeypatch.setitem(sys.modules, "unit_collector_peer", cached_peer)
  monkeypatch.setitem(globals(), "FORBIDDEN", FORBIDDEN | {"unit_collector_peer"})
  monkeypatch.setitem(sys.modules, "vector_collector_under_test", old_collector)
  before = (builtins.__import__, importlib.import_module, tuple(sys.meta_path))
  loaded = load_collector()
  assert loaded.PREFIX_SHA == PRODUCTION_IDENTITIES["PREFIX_SHA"]
  assert (builtins.__import__, importlib.import_module, tuple(sys.meta_path)) == before
  assert ("torch" in sys.modules) == torch_was_cached
  assert sys.modules.get("torch") is cached_torch
  assert sys.modules["vector_collector_under_test"] is old_collector
  assert importlib.import_module("unit_collector_peer") is cached_peer


def test_packaged_assets_and_production_constants_bind_canonical500():
  for name, expected in PRODUCTION_IDENTITIES.items():
    assert getattr(collector, name) == expected
  prefix_path = ASSETS / "composed_scale06_bridge08.npz"
  proof_path = ASSETS / "canonical500_verification.json"
  assert collector.digest(prefix_path) == PRODUCTION_IDENTITIES["PREFIX_SHA"]
  assert collector.digest(proof_path) == PRODUCTION_IDENTITIES["PROOF_SHA"]
  proof = json.loads(proof_path.read_text())
  assert proof["verification"] == "PASS"
  assert proof["policy_sha256"] == PRODUCTION_IDENTITIES["POLICY_SHA"]
  assert proof["checkpoint_sha256"] == PRODUCTION_IDENTITIES["NATIVE_SHA"]
  assert proof["native_training_state"]["actor_updates_completed"] == 500
  assert proof["native_training_state"]["policy_stage"] == "one_foot_fixed"
  assert len(proof["export_arrays_exactly_match_native"]) == 4
  assert all(
    layer["all_weights_and_biases_exact"]
    for layer in proof["export_arrays_exactly_match_native"]
  )
  template = json.loads((ASSETS / "collection.template.json").read_text())
  for key, expected_path in (
    ("trajectory", prefix_path),
    ("verification", proof_path),
    ("collector", COLLECTOR_PATH),
  ):
    binding = template["inputs"][key]
    assert not Path(binding["path"]).is_absolute()
    resolved = (ASSETS / binding["path"]).resolve()
    assert resolved == expected_path.resolve()
    assert collector.digest(resolved) == binding["sha256"]


def test_predeclared_split_does_not_reassign_after_outcomes():
  cohorts = collector.declared_cohorts()
  randomized = cohorts["randomized_seed20"]
  assert randomized["seed"] == 20 and randomized["nominal"] is False
  assert randomized["num_worlds"] == 32
  assert [
    i for i in range(32) if randomized["split_by_world_id"][str(i)] == "train"
  ] == list(range(24))
  assert [
    i for i in range(32) if randomized["split_by_world_id"][str(i)] == "heldout"
  ] == list(range(24, 32))
  assert cohorts["nominal_seed10"] == {
    "id": "nominal_seed10",
    "seed": 10,
    "nominal": True,
    "num_worlds": 1,
    "split_by_world_id": {"0": "positive_control"},
  }
  randomized["split_by_world_id"]["0"] = "heldout"
  assert (
    collector.declared_cohorts()["randomized_seed20"]["split_by_world_id"]["0"]
    == "train"
  )


def test_expanded_cohort_has_exact_seed_cardinality_and_predeclared_split():
  cohorts = collector.declared_cohorts()
  assert set(cohorts) == {"nominal_seed10", "randomized_seed20", "randomized_seed21"}
  assert cohorts["randomized_seed21"] == {
    "id": "randomized_seed21",
    "seed": 21,
    "nominal": False,
    "num_worlds": 256,
    "split_by_world_id": {
      **dict.fromkeys(map(str, range(192)), "train"),
      **dict.fromkeys(map(str, range(192, 256)), "heldout"),
    },
  }
  cohorts["randomized_seed21"]["split_by_world_id"]["191"] = "heldout"
  assert (
    collector.declared_cohorts()["randomized_seed21"]["split_by_world_id"]["191"]
    == "train"
  )


def test_all_328_prefix_commands_match_recorded_v3(prefix):
  # Recorded v3 frames SHA 1b64051e408d42f3c9b2cffaac5301720674e92426adfa3a1b89bc617782fd27.
  # This digest binds all recorded commands, without requiring the old run files.
  home = np.asarray(
    [
      0.25999999046325684,
      0.0,
      -0.5199999809265137,
      -0.25999999046325684,
      0.0,
      0.5199999809265137,
    ]
    * 2,
    dtype=np.float32,
  )[None]
  lower = np.asarray(
    [
      -1.2200000286102295,
      -0.41999998688697815,
      -2.7899999618530273,
      -2.509999990463257,
      -3.140000104904175,
      -0.7099999785423279,
    ]
    * 2,
    dtype=np.float32,
  )[None]
  upper = np.asarray(
    [
      2.509999990463257,
      3.140000104904175,
      0.7099999785423279,
      1.2200000286102295,
      0.41999998688697815,
      2.7899999618530273,
    ]
    * 2,
    dtype=np.float32,
  )[None]
  payload = bytearray()
  for index in range(328):
    target = collector.prefix_target(*prefix, index)[None]
    request = (target - home) / np.float32(0.75)
    issued = np.clip(request * np.float32(0.75) + home, lower, upper)
    feedback = (issued - home) / np.float32(0.75)
    for actual in (request, issued, feedback):
      payload.extend(actual.astype("<f4", copy=False).tobytes())
  assert len(payload) == 47232
  assert (
    hashlib.sha256(payload).hexdigest()
    == "87832ee79e27b31e0a3670a5ec598397bab11ac97cd3afc03f8f59f222a43789"
  )
  assert not prefix[0].flags.writeable and not prefix[1].flags.writeable
  for index in (-1, 328, True):
    with pytest.raises(ValueError, match="Outside prefix"):
      collector.prefix_target(*prefix, index)


def test_vector_finished_worlds_preserve_cached_batch_and_shared_clock(prefix):
  case = fake_vector_case(prefix)
  with case.capture:
    policy = run_fake_audit(case)
    with pytest.raises(ValueError, match="Unfinished captured transition"):
      policy(case.cached)
  assert_hooks_restored(case)
  arrays = case.capture.arrays()
  assert case.calls["load"] == case.calls["observations"] == case.calls["close"] == 1
  assert case.calls["step"] == 750 and case.calls["metrics"] == 751
  assert case.raw._sim_step_counter == 17 + 3750
  assert case.capture.policy_attempts == case.capture.policy_completed == 750
  assert case.capture.step_attempts == case.capture.step_completed == 750
  assert case.capture.suffix_attempts == case.capture.suffix_completed == 422
  assert case.capture.suffix_completed * 2 == 844
  assert case.capture.suffix_active_rows == 422
  assert case.capture.suffix_active_rows_completed == 422
  assert len(case.suffix_inputs) == 422
  assert set(case.suffix_inputs) == {(id(case.cached), id(case.actor), (2, 268))}
  assert len(case.prefix_targets) == 328
  for index, target in enumerate(case.prefix_targets):
    bytes_equal(target, collector.prefix_target(*prefix, index))
  np.testing.assert_array_equal(arrays["active"][:, 0], np.arange(750) < 10)
  assert arrays["active"][9, 0] and arrays["finished"][9, 0]
  assert not arrays["active"][10, 0]
  assert arrays["active"][:, 1].all()
  assert arrays["obs"].shape == (750, 2, 268)
  for world in range(2):
    np.testing.assert_array_equal(
      arrays["phase"][:, world], [0] * 288 + [1] * 40 + [2] * 422
    )
  np.testing.assert_array_equal(arrays["requested_actions"][328:, 0], 3.0)
  np.testing.assert_array_equal(arrays["step_actions"][10:, 0], 0.0)
  np.testing.assert_array_equal(arrays["actions"][10:, 0], 0.0)
  assert case.calls["reset"] == case.calls["native_rng_rows"] == 5
  assert case.capture.reset_events == [
    {"after_control": tick, "world_ids": [0]} for tick in (10, 20, 330, 500, 700)
  ]
  np.testing.assert_array_equal(case.motor_history[1], [748, 749, 750])
  checks = collector.trajectory_checks(
    arrays, case.capture.initial_feedback, case.home, case.limits
  )
  assert [check["active_transitions"] for check in checks] == [10, 750]
  assert all(all(check[key] for key in BOOLEAN_CHECKS) for check in checks)
  saved = arrays["requested_actions"][328].copy()
  case.suffix_buffer.fill(99)
  case.actor.fill(-99)
  bytes_equal(arrays["requested_actions"][328], saved)


def test_loader_validation_failure_closes_once_and_restores_hooks(prefix):
  case = fake_vector_case(prefix)
  case.raw.num_envs = 3
  with pytest.raises(ValueError, match="Wrong batch"):
    with case.capture:
      case.audit._load_policy()
  assert_hooks_restored(case)
  assert case.calls["load"] == case.calls["close"] == 1
  assert case.calls["step"] == case.calls["suffix"] == 0


@pytest.mark.parametrize("failure", ["suffix", "step"])
def test_partial_failure_preserves_attempts_without_fabricating_rows(prefix, failure):
  case = fake_vector_case(
    prefix, fail_suffix=failure == "suffix", fail_step=5 if failure == "step" else None
  )
  with pytest.raises(RuntimeError, match="fake " + failure + " failure"):
    with case.capture:
      run_fake_audit(case)
  assert_hooks_restored(case)
  assert case.calls["close"] == 1 and case.capture.pending is not None
  if failure == "suffix":
    assert case.capture.suffix_attempts == 1 and case.capture.suffix_completed == 0
    assert (
      case.capture.suffix_active_rows == 1
      and case.capture.suffix_active_rows_completed == 0
    )
    assert case.capture.policy_attempts == 329 and case.capture.policy_completed == 328
    assert case.capture.step_completed == 328
  else:
    assert case.capture.step_attempts == 5 and case.capture.step_completed == 4
    assert case.capture.policy_completed == 5
  assert case.capture.arrays()["obs"].shape[0] == case.capture.step_completed


def synthetic_trajectories(t=750, n=2):
  home = np.tile(np.linspace(-0.2, 0.2, 12, dtype=np.float32), (n, 1))
  limits = np.tile(np.array([-1.0, 1.0], dtype=np.float32), (n, 12, 1))
  initial = np.zeros((n, 12), dtype=np.float32)
  targets = np.broadcast_to(home, (t, n, 12)).copy()
  labels = np.zeros((t, n, 12), dtype=np.float32)
  obs = np.zeros((t, n, 268), dtype=np.float32)
  for world in range(n):
    history = np.zeros((4, 67), dtype=np.float32)
    history[:, 0] = world + 1
    for step in range(t):
      obs[step, world] = history.reshape(-1)
      history[:-1] = history[1:].copy()
      history[-1, 1] = step + 1
      history[-1, 30:42] = labels[step, world]
  arrays = {
    "obs": obs,
    "actions": labels,
    "issued_targets": targets,
    "phase": np.broadcast_to(
      np.asarray([collector.source_phase(i) for i in range(t)], dtype=np.uint8)[
        :, None
      ],
      (t, n),
    ).copy(),
    "active": np.ones((t, n), dtype=bool),
  }
  return arrays, initial, home, limits


@pytest.mark.parametrize(
  "defect,expected",
  [
    ("gap", "history_continuity"),
    ("overlap", "history_continuity"),
    ("feedback", "history_continuity"),
    ("initial", "initial_feedback_matches"),
    ("nonfinite", "finite"),
    ("issued_label", "issued_feedback_valid"),
    ("target_limit", "issued_targets_in_limits"),
  ],
)
def test_trajectory_checks_detect_active_row_corruption(defect, expected):
  arrays, initial, home, limits = synthetic_trajectories(t=10)
  if defect == "gap":
    arrays["active"][3, 0] = False
  elif defect == "overlap":
    arrays["obs"][3, 0, 0] += np.float32(0.25)
  elif defect == "feedback":
    arrays["obs"][3, 0, 231] += np.float32(0.25)
  elif defect == "initial":
    arrays["obs"][0, 0, 231] = np.float32(-0.0)
  elif defect == "nonfinite":
    arrays["obs"][3, 0, 10] = np.nan
  elif defect == "issued_label":
    arrays["actions"][3, 0, 0] += np.float32(0.25)
  else:
    arrays["issued_targets"][3, 0, 0] = np.float32(1.01)
    arrays["actions"][3, 0, 0] = (np.float32(1.01) - home[0, 0]) / np.float32(0.75)
  checks = collector.trajectory_checks(arrays, initial, home, limits)
  assert checks[0][expected] is False
  assert all(checks[1][key] for key in BOOLEAN_CHECKS)


@pytest.mark.parametrize("ulps,accepted", [(0, True), (1, True), (2, True), (3, False)])
def test_feedback_cpu_recompute_tolerance_preserves_native_labels(ulps, accepted):
  arrays, initial, home, limits = synthetic_trajectories(t=1)
  arrays["issued_targets"][0, 0, 0] = home[0, 0] + np.float32(0.25)
  expected = (arrays["issued_targets"][0, 0, 0] - home[0, 0]) / np.float32(0.75)
  actual = expected
  for _ in range(ulps):
    actual = np.nextafter(actual, np.float32(np.inf), dtype=np.float32)
  arrays["actions"][0, 0, 0] = actual
  before = {key: value.copy() for key, value in arrays.items()}
  check = collector.trajectory_checks(arrays, initial, home, limits)[0]
  assert check["issued_feedback_valid"] is accepted
  assert check["history_continuity"] and check["initial_feedback_matches"]
  assert check["feedback_recompute_max_abs_error"] == abs(
    float(actual) - float(expected)
  )
  for key, value in arrays.items():
    bytes_equal(value, before[key])


def test_zero_expected_feedback_does_not_admit_subnormal_nonzero():
  arrays, initial, home, limits = synthetic_trajectories(t=1)
  arrays["actions"][0, 0, 0] = np.nextafter(np.float32(0), np.float32(1))
  check = collector.trajectory_checks(arrays, initial, home, limits)[0]
  assert check["issued_feedback_valid"] is False


def test_inactive_post_reset_data_cannot_rescue_or_poison_original_episode():
  arrays, initial, home, limits = synthetic_trajectories(t=750)
  arrays["active"][10:, 0] = False
  arrays["obs"][10:, 0] = np.nan
  arrays["actions"][10:, 0] = np.nan
  checks = collector.trajectory_checks(arrays, initial, home, limits)
  assert checks[0]["finite"] and checks[0]["history_continuity"]
  assert checks[0]["active_transitions"] == 10
  assert checks[1]["active_transitions"] == 750


def passing_classification_inputs(cohort_id="randomized_seed20"):
  cohort = collector.declared_cohorts()[cohort_id]
  n = cohort["num_worlds"]
  stats = SimpleNamespace(
    ready_ever=np.ones(n, dtype=bool),
    false_ready_ever=np.zeros(n, dtype=bool),
    elapsed=np.full(n, 15.0),
    finished=np.ones(n, dtype=bool),
    failed=np.zeros(n, dtype=bool),
    joint_limit_ever=np.zeros(n, dtype=bool),
  )
  audit = {
    "strict_physical_accepted_per_trial": [True] * n,
    "retained_success_per_trial": [True] * n,
    "torque_saturated_fraction_per_trial": [0.0] * n,
    "guard_verdict": "FAIL",
  }  # A cohort result must not replace per-world gating.
  checks = [
    {
      "finite": True,
      "history_continuity": True,
      "initial_feedback_matches": True,
      "issued_feedback_valid": True,
      "issued_targets_in_limits": True,
      "active_transitions": 750,
    }
    for _ in range(n)
  ]
  return cohort, audit, stats, checks


def test_whole_world_eligibility_preserves_declared_split_and_late_guard_failure():
  cohort, audit, stats, checks = passing_classification_inputs()
  audit["strict_physical_accepted_per_trial"][0] = False
  stats.false_ready_ever[1] = True
  stats.ready_ever[2] = False
  checks[3]["active_transitions"] = 749
  checks[4]["finite"] = False
  stats.elapsed[5] = 14.98
  outcomes = collector.classify_worlds(cohort, audit, stats, checks, True)
  assert [row["world_id"] for row in outcomes if not row["eligible"]] == list(range(6))
  assert outcomes[1]["rejection_reasons"] == ["native_guard"]
  assert "not_750_first_episode_controls" in outcomes[3]["rejection_reasons"]
  assert outcomes[24]["split"] == "heldout" and outcomes[24]["eligible"]
  assert outcomes[23]["split"] == "train"
  assert [row["world_id"] for row in outcomes] == list(range(32))
  assert all(
    not row["eligible"]
    for row in collector.classify_worlds(cohort, audit, stats, checks, False)
  )


def test_expanded_admission_keeps_whole_worlds_and_split_boundary_on_failure():
  # Only O(256) metadata: no trajectory arrays, policy calls or physics.
  cohort, audit, stats, checks = passing_classification_inputs("randomized_seed21")
  assert all(
    row["eligible"]
    for row in collector.classify_worlds(cohort, audit, stats, checks, True)
  )
  audit["strict_physical_accepted_per_trial"][0] = False
  checks[191]["issued_feedback_valid"] = False
  checks[192]["active_transitions"] = 749
  checks[255]["history_continuity"] = False
  outcomes = collector.classify_worlds(cohort, audit, stats, checks, True)
  assert len(outcomes) == 256
  assert [row["world_id"] for row in outcomes] == list(range(256))
  assert [row["world_id"] for row in outcomes if not row["eligible"]] == [
    0,
    191,
    192,
    255,
  ]
  assert outcomes[191]["rejection_reasons"] == ["issued_feedback_valid"]
  assert outcomes[192]["rejection_reasons"] == ["not_750_first_episode_controls"]
  assert outcomes[255]["rejection_reasons"] == ["history_continuity"]
  assert [row["split"] for row in outcomes] == ["train"] * 192 + ["heldout"] * 64
  assert outcomes[255]["trajectory_id"] == "randomized_seed21_world255"


def test_archives_keep_rejected_worlds_and_do_not_crop_or_renumber(tmp_path):
  arrays, initial, _, _ = synthetic_trajectories(n=4)
  arrays["active"][10:, 0] = False
  arrays["active"][400:, 3] = False
  outcomes = [{"world_id": i, "eligible": i in (1, 2)} for i in range(4)]
  archives = collector.save_archives(tmp_path, arrays, outcomes, initial)
  for name, expected_ids in (("eligible", [1, 2]), ("rejected", [0, 3])):
    spec = archives[name]
    assert spec["world_ids"] == expected_ids
    path = tmp_path / spec["path"]
    assert collector.digest(path) == spec["sha256"]
    with np.load(path, allow_pickle=False) as data:
      np.testing.assert_array_equal(data["world_ids"], expected_ids)
      assert data["obs"].shape == (750, 2, 268)
      for key, value in arrays.items():
        bytes_equal(data[key], value[:, expected_ids])
      bytes_equal(data["initial_feedback"], initial[expected_ids])
  with pytest.raises(FileExistsError):
    collector.save_archives(tmp_path, arrays, outcomes, initial)


def test_empty_eligible_partition_preserves_failure_evidence(tmp_path):
  arrays, initial, _, _ = synthetic_trajectories(t=8)
  outcomes = [{"world_id": i, "eligible": False} for i in range(2)]
  archives = collector.save_archives(tmp_path, arrays, outcomes, initial)
  with np.load(tmp_path / archives["eligible"]["path"], allow_pickle=False) as data:
    assert data["world_ids"].shape == (0,) and data["obs"].shape == (8, 0, 268)
  with np.load(tmp_path / archives["rejected"]["path"], allow_pickle=False) as data:
    bytes_equal(data["obs"], arrays["obs"])


@pytest.fixture
def registration(tmp_path, monkeypatch):
  """Explicit non-executable fixtures; real admission identities are tested separately."""
  reg = json.loads((ASSETS / "collection.template.json").read_text())
  native_path = tmp_path / "synthetic-not-a-native-checkpoint.bin"
  native_path.write_bytes(b"Unit fixture only: this is not a model checkpoint.")
  native_sha = collector.digest(native_path)
  policy_path = tmp_path / "synthetic-not-a-policy.json"
  policy = {
    "unit_fixture": "No learned arrays; not executable training evidence",
    "contract_version": 4,
    "board_aware_training_state": {
      "actor_updates_completed": 500,
      "policy_stage": "one_foot_fixed",
      "curriculum_stage": "one_foot_fixed",
      "source_checkpoint_sha256": native_sha,
    },
    "mount_skill": {"stage": "one_foot_fixed", "full_floor_start": False},
    "default_joint_pos": [0.0] * 12,
  }
  policy_path.write_text(json.dumps(policy, indent=2) + "\n")
  policy_sha = collector.digest(policy_path)
  proof_path = tmp_path / "synthetic-not-a-verification.json"
  proof = {
    "unit_fixture": "Synthetic schema fixture; no native verification performed",
    "verification": "PASS",
    "policy_sha256": policy_sha,
    "checkpoint_sha256": native_sha,
    "export_arrays_exactly_match_native": [
      {"all_weights_and_biases_exact": True} for _ in range(4)
    ],
  }
  proof_path.write_text(json.dumps(proof, indent=2) + "\n")
  proof_sha = collector.digest(proof_path)
  source_root = tmp_path / "synthetic-source"
  source_root.mkdir()
  source_file = source_root / "fixture.py"
  source_file.write_text("# A source identity fixture; never imported.\n")
  source_manifest_path = tmp_path / "synthetic-source-manifest.json"
  source_manifest_path.write_text(
    json.dumps(
      {
        "revision": "synthetic-test-revision",
        "sha256": {"fixture.py": collector.digest(source_file)},
      }
    )
    + "\n"
  )
  rider_path = tmp_path / "synthetic-rider.json"
  rider_path.write_text(json.dumps({"default_joint_pos": [0.0] * 12}) + "\n")
  files = {
    "trajectory": ASSETS / "composed_scale06_bridge08.npz",
    "policy": policy_path,
    "native_checkpoint": native_path,
    "verification": proof_path,
    "source_manifest": source_manifest_path,
    "rider": rider_path,
    "collector": COLLECTOR_PATH,
  }
  reg["inputs"] = {
    key: {"path": str(path), "sha256": collector.digest(path)}
    for key, path in files.items()
  }
  reg["source_repo"] = str(source_root)
  reg["source_revision"] = "synthetic-test-revision"
  for name, value in (
    ("POLICY_SHA", policy_sha),
    ("NATIVE_SHA", native_sha),
    ("PROOF_SHA", proof_sha),
  ):
    monkeypatch.setattr(collector, name, value)
  path = tmp_path / "synthetic-registration.json"
  path.write_text(json.dumps(reg, indent=2) + "\n")
  return path, reg


def test_synthetic_registration_validates_without_native_import_or_execution(
  registration, tmp_path
):
  path, reg = registration
  paths, policy = collector.validate_registration(reg, path)
  assert paths["collector"] == COLLECTOR_PATH.resolve()
  assert policy["board_aware_training_state"]["actor_updates_completed"] == 500
  assert reg["execution"]["authorized"] is False
  output = tmp_path / "must_not_be_created"
  with pytest.raises(ValueError, match="Collection not selected"):
    collector.collect(reg, path, output)
  assert not output.exists()


@pytest.mark.parametrize(
  "mutation",
  [
    "seed",
    "cardinality",
    "nominal",
    "id",
    "split_boundary",
    "missing_world",
    "extra_world",
    "extra_field",
    "missing_nominal",
    "missing_legacy_randomized",
  ],
)
def test_changed_or_partial_expanded_cohort_map_is_rejected(registration, mutation):
  path, reg = registration
  cohorts = reg["cohorts"]
  expanded = cohorts["randomized_seed21"]
  if mutation == "seed":
    expanded["seed"] = 22
  elif mutation == "cardinality":
    expanded["num_worlds"] = 255
  elif mutation == "nominal":
    expanded["nominal"] = True
  elif mutation == "id":
    expanded["id"] = "randomized_seed22"
  elif mutation == "split_boundary":
    expanded["split_by_world_id"]["192"] = "train"
  elif mutation == "missing_world":
    del expanded["split_by_world_id"]["255"]
  elif mutation == "extra_world":
    expanded["split_by_world_id"]["256"] = "heldout"
  elif mutation == "extra_field":
    expanded["replenish_failures"] = True
  elif mutation == "missing_nominal":
    del cohorts["nominal_seed10"]
  else:
    del cohorts["randomized_seed20"]
  with pytest.raises(ValueError, match="Cohort IDs/splits changed"):
    collector.validate_registration(reg, path)


@pytest.mark.parametrize(
  "cohort_id,field,alias",
  [
    ("randomized_seed21", "nominal", 0),
    ("nominal_seed10", "nominal", 1),
    ("randomized_seed21", "seed", 21.0),
    ("randomized_seed21", "num_worlds", 256.0),
  ],
)
def test_cohort_map_rejects_python_equal_json_type_aliases(
  registration, cohort_id, field, alias
):
  path, reg = registration
  expected = reg["cohorts"][cohort_id][field]
  assert alias == expected and type(alias) is not type(expected)
  reg["cohorts"][cohort_id][field] = alias
  with pytest.raises(ValueError, match="Cohort IDs/splits changed"):
    collector.validate_registration(reg, path)


@pytest.mark.parametrize(
  "artifact", ["trajectory", "policy", "native_checkpoint", "verification"]
)
def test_rehashed_replacement_cannot_launder_frozen_teacher_identity(
  registration, tmp_path, artifact
):
  path, reg = registration
  forged = tmp_path / (artifact + ".data")
  forged.write_bytes(b"a different artifact, with its own correct hash")
  reg["inputs"][artifact] = {"path": str(forged), "sha256": collector.digest(forged)}
  with pytest.raises(ValueError, match="Wrong actual500/prefix identity"):
    collector.validate_registration(reg, path)


@pytest.mark.parametrize("field", ["split", "prefix", "qcross", "shell_stop"])
def test_changed_split_or_stopping_protocol_is_rejected(registration, field):
  path, reg = registration
  if field == "split":
    reg["cohorts"]["randomized_seed20"]["split_by_world_id"]["24"] = "train"
  elif field == "prefix":
    reg["protocol"]["prefix_controls"] = 288
  elif field == "qcross":
    reg["protocol"]["qcross_handling"] = "stop_entire_batch"
  else:
    reg["protocol"]["instant_shell_stop"] = True
  with pytest.raises(ValueError, match="changed|Changed"):
    collector.validate_registration(reg, path)


def test_source_revision_binding_rejects_relabel(registration):
  path, reg = registration
  reg["source_revision"] = "0" * 40
  with pytest.raises(ValueError, match="Wrong source revision"):
    collector.validate_registration(reg, path)


@pytest.fixture
def synthetic_selected_declaration(registration, tmp_path):
  """Unit-test declarations only; no actual authorization or executed supervisor."""
  _, reg = registration
  reg_path = tmp_path / "unit-selected-registration.json"
  declaration_path = tmp_path / "unit-supervisor.json"
  output = tmp_path / "must_remain_absent"
  reg["execution"] = {
    "authorized": True,
    "state": "ROOT_SELECTED",
    "selected_cohort": "nominal_seed10",
    "attempts": 1,
    "automatic_retry": False,
    "full_child_wall_seconds": 300,
    "device": "cuda:0",
    "cpu_threads": 4,
    "output": str(output),
    "external_supervisor_registration": None,
  }
  declaration = {
    "schema_version": 1,
    "kind": "board_mount_collection_supervisor",
    "collector_sha256": reg["inputs"]["collector"]["sha256"],
    "cohort_id": "nominal_seed10",
    "protocol": json.loads(json.dumps(reg["protocol"])),
    "full_child_wall_seconds": 300,
    "device": "cuda:0",
    "cpu_threads": 4,
    "output": str(output),
    "attempts": 1,
    "automatic_retry": False,
  }
  declaration_path.write_text(json.dumps(declaration, indent=2) + "\n")
  reg["execution"]["external_supervisor_registration"] = {
    "path": declaration_path.name,
    "sha256": collector.digest(declaration_path),
  }
  reg_path.write_text(json.dumps(reg, indent=2) + "\n")
  return SimpleNamespace(
    reg=reg,
    path=reg_path,
    declaration=declaration,
    declaration_path=declaration_path,
    output=output,
  )


def rebind_unit_supervisor(case):
  case.declaration_path.write_text(json.dumps(case.declaration, indent=2) + "\n")
  case.reg["execution"]["external_supervisor_registration"]["sha256"] = (
    collector.digest(case.declaration_path)
  )
  case.path.write_text(json.dumps(case.reg, indent=2) + "\n")


@pytest.mark.parametrize("expanded", [False, True])
def test_matching_external_supervisor_validates_old_and_expanded_maps(
  synthetic_selected_declaration, expanded
):
  case = synthetic_selected_declaration
  if not expanded:
    del case.reg["cohorts"]["randomized_seed21"]
  assert set(case.reg["cohorts"]) == (
    {"nominal_seed10", "randomized_seed20", "randomized_seed21"}
    if expanded
    else {"nominal_seed10", "randomized_seed20"}
  )
  rebind_unit_supervisor(case)
  paths, _ = collector.validate_registration(case.reg, case.path, selected=True)
  assert paths["external_supervisor_registration"] == case.declaration_path
  assert case.reg["execution"]["device"] == "cuda:0"
  assert not case.output.exists()


def test_expanded_selection_must_be_declared_in_historical_registration(
  synthetic_selected_declaration,
):
  case = synthetic_selected_declaration
  del case.reg["cohorts"]["randomized_seed21"]
  case.reg["execution"]["selected_cohort"] = "randomized_seed21"
  case.declaration["cohort_id"] = "randomized_seed21"
  rebind_unit_supervisor(case)
  with pytest.raises(ValueError, match="No selected cohort"):
    collector.validate_registration(case.reg, case.path, selected=True)
  assert not case.output.exists()


@pytest.mark.parametrize("invalid_budget", [True, float("inf"), float("nan")])
def test_selected_budget_rejects_bool_and_nonfinite_before_supervisor_read(
  synthetic_selected_declaration, invalid_budget
):
  case = synthetic_selected_declaration
  case.reg["execution"]["full_child_wall_seconds"] = invalid_budget
  case.declaration_path.unlink()  # The budget check must precede reading this file.
  with pytest.raises(ValueError, match="External complete-child budget not selected"):
    collector.validate_registration(case.reg, case.path, selected=True)
  assert not case.output.exists()


@pytest.mark.parametrize("mutation", ["content_bytes", "claimed_hash"])
def test_supervisor_file_hash_binding_rejects_mutation(
  synthetic_selected_declaration, mutation
):
  case = synthetic_selected_declaration
  if mutation == "content_bytes":
    with case.declaration_path.open("ab") as stream:
      stream.write(b"\n")
  else:
    case.reg["execution"]["external_supervisor_registration"]["sha256"] = "0" * 64
  with pytest.raises(ValueError, match="Changed supervisor declaration"):
    collector.validate_registration(case.reg, case.path, selected=True)
  assert not case.output.exists()


@pytest.mark.parametrize(
  "field,replacement",
  [
    ("schema_version", 2),
    ("kind", "different_supervisor_kind"),
    ("collector_sha256", "0" * 64),
    ("cohort_id", "randomized_seed20"),
    ("full_child_wall_seconds", 301),
    ("device", "cuda:1"),
    ("cpu_threads", 5),
    ("output", "/unit-test-different-output-not-created"),
    ("attempts", 2),
    ("automatic_retry", True),
    ("protocol", "different_protocol"),
  ],
)
def test_rehashed_supervisor_cannot_change_selected_command_or_caps(
  synthetic_selected_declaration, field, replacement
):
  case = synthetic_selected_declaration
  case.declaration[field] = replacement
  rebind_unit_supervisor(case)
  with pytest.raises(ValueError, match="Supervisor cohort/command/caps differ"):
    collector.validate_registration(case.reg, case.path, selected=True)
  assert not case.output.exists()


@pytest.mark.parametrize("cohort_id", ["randomized_seed20", "randomized_seed21"])
def test_randomized_selection_requires_bound_positive_control(
  synthetic_selected_declaration, cohort_id
):
  case = synthetic_selected_declaration
  case.reg["execution"]["selected_cohort"] = cohort_id
  case.declaration["cohort_id"] = cohort_id
  rebind_unit_supervisor(case)
  assert "positive_control_manifest" not in case.reg["inputs"]
  with pytest.raises(
    ValueError, match="GPU nominal positive control must be bound first"
  ):
    collector.validate_registration(case.reg, case.path, selected=True)
  assert not case.output.exists()


@pytest.mark.parametrize("wrong_cohort", [False, True])
def test_expanded_selection_requires_matching_bound_nominal_metadata(
  synthetic_selected_declaration, tmp_path, wrong_cohort
):
  case = synthetic_selected_declaration
  case.reg["execution"]["selected_cohort"] = "randomized_seed21"
  case.declaration["cohort_id"] = "randomized_seed21"
  positive = {
    "unit_fixture": "Synthetic admission metadata only; no GPU run or data exists",
    "format": "board_mount_demonstrations_v1",
    "cohort": collector.declared_cohorts()[
      "randomized_seed20" if wrong_cohort else "nominal_seed10"
    ],
    "capture_complete": True,
    "error": None,
    "input_and_source_hashes_unchanged": True,
    "source_policy_sha256": collector.POLICY_SHA,
    "source_checkpoint_sha256": collector.NATIVE_SHA,
    "source_manifest_sha256": case.reg["inputs"]["source_manifest"]["sha256"],
    "source_bindings": {"collector": case.reg["inputs"]["collector"].copy()},
    "clock": {"prefix_controls": 328},
    "backend": {"physics_device_actual": "cuda:0"},
    "archives": {"eligible": {"world_ids": [0]}},
    "outcomes": [
      {"eligible": True, "strict_physical_accepted": True, "guard_pass": True}
    ],
  }
  positive_path = tmp_path / "synthetic-not-an-executed-positive-control.json"
  positive_path.write_text(json.dumps(positive, indent=2) + "\n")
  case.reg["inputs"]["positive_control_manifest"] = {
    "path": positive_path.name,
    "sha256": collector.digest(positive_path),
  }
  rebind_unit_supervisor(case)
  if wrong_cohort:
    with pytest.raises(
      ValueError, match="Bound nominal GPU positive control did not pass"
    ):
      collector.validate_registration(case.reg, case.path, selected=True)
  else:
    paths, _ = collector.validate_registration(case.reg, case.path, selected=True)
    assert paths["positive_control_manifest"] == positive_path
  assert not case.output.exists()
