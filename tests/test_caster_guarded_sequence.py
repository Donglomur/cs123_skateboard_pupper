"""Bind actual C++ decisions to the real router without inference or physics."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from skateboard.caster_mount.controller_runtime import ButtonRouter, Sensors
from skateboard.caster_mount.guard_plan import build_guard_plan
from skateboard.caster_mount.guarded_sequence import (
  EXPECTED_EDGES,
  checked_router_type,
  load_selected_plan,
  main,
  validate_physical_report,
  validate_plan,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def guard_plan(tmp_path_factory):
  return build_guard_plan(
    archive=ROOT
    / "skateboard/caster_mount/deployment_guard/caster_mount_button_guard_overlay.tar.gz",
    output=tmp_path_factory.mktemp("guarded-sequence") / "plan.json",
  )


def make_router(plan, base=ButtonRouter):
  instances: list[Any] = []
  router_type = checked_router_type(base, plan, instances)
  # Activation metadata only; no callable actor, weights, or environment exists.
  policy = SimpleNamespace(history=1, width=69, components=[], sha256="test-only")
  router = router_type(policy, policy, policy)
  measured = Sensors(
    q=np.zeros(12),
    qd=np.zeros(12),
    quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
    ang_vel_b=np.zeros(3),
  )
  return router, measured


def update_until(router, sensors, stop):
  for tick in range(len(router.guard_trace), stop):
    buttons = {EXPECTED_EDGES[tick]} if tick in EXPECTED_EDGES else set()
    router.update(tick / 52, sensors, buttons)


def test_cpp_plan_controls_actual_router_and_consumes_early_square(guard_plan):
  router, sensors = make_router(guard_plan)
  update_until(router, sensors, 1560)
  assert router.mode == "mount"
  early = router.guard_trace[1508:1534]
  assert all(row["raw_buttons"] == ["square"] for row in early)
  assert all(row["accepted_buttons"] == [] for row in early)
  assert all(row["actual_mode_after"] == "mount" for row in early)
  assert [event["button"] for event in router.events] == ["x", "circle"]
  router.update(30.0, sensors, {"square"})
  assert router.mode == "ride"
  update_until(router, sensors, 2289)
  assert router.stopped
  assert [event["button"] for event in router.events] == [
    "x",
    "circle",
    "square",
    "stop",
  ]
  assert all(row["matched"] for row in router.guard_trace)


def test_actual_mode_drift_fails_before_forwarding(guard_plan):
  router, sensors = make_router(guard_plan)
  update_until(router, sensors, 10)
  router.mode = "mount"
  with pytest.raises(RuntimeError, match="confirmation input"):
    router.update(10 / 52, sensors, set())
  assert router.guard_trace[-1]["matched"] is False
  assert [event["button"] for event in router.events] == ["x"]


def test_acknowledgement_assumption_must_match_real_router(guard_plan):
  class RejectSquare(ButtonRouter):
    def update(self, t, sensors, buttons):
      if "square" not in buttons:
        super().update(t, sensors, buttons)

  router, sensors = make_router(guard_plan, RejectSquare)
  update_until(router, sensors, 1560)
  with pytest.raises(RuntimeError, match="acknowledged switch"):
    router.update(30.0, sensors, {"square"})
  assert router.mode == "mount"
  assert not router.guard_trace[-1]["matched"]


def test_old_harness_square_at_22_seconds_is_rejected(guard_plan):
  router, sensors = make_router(guard_plan)
  update_until(router, sensors, 1508)
  with pytest.raises(RuntimeError, match="Harness button schedule"):
    router.update(29.0, sensors, {"square"})
  assert router.mode == "mount"


def test_skipped_control_cannot_be_replayed(guard_plan):
  router, sensors = make_router(guard_plan)
  with pytest.raises(RuntimeError, match="skipped, repeated or mistimed"):
    router.update(1 / 52, sensors, {"x"})


def test_changed_cpp_result_is_rejected_before_routing(guard_plan):
  altered = copy.deepcopy(guard_plan)
  altered["rows"][1508]["accepted_buttons"] = ["square"]
  with pytest.raises(ValueError):
    validate_plan(altered)


def test_confirmation_input_must_match_the_actual_route(guard_plan):
  altered = copy.deepcopy(guard_plan)
  assert altered["rows"][370]["list_confirmation_modes"] == ["mount"]
  altered["rows"][370]["list_confirmation_modes"] = ["walk"]
  # Preserve the structural digest to exercise semantic mode correspondence.
  altered["provenance"]["rows_sha256"] = hashlib.sha256(
    json.dumps(
      altered["rows"], sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
  ).hexdigest()
  with pytest.raises(ValueError, match="ListControllers inputs"):
    make_router(altered)


def test_plan_requires_separately_selected_artifact_hash(guard_plan, tmp_path):
  path = tmp_path / "plan.json"
  contents = json.dumps(guard_plan).encode()
  path.write_bytes(contents)
  selected = hashlib.sha256(contents).hexdigest()
  assert load_selected_plan(path, selected) == guard_plan
  # Even a structurally valid file with unchanged decisions must match the
  # exact artifact selected in the external experiment recipe.
  path.write_bytes(contents + b"\n")
  with pytest.raises(ValueError, match="separately selected"):
    load_selected_plan(path, selected)


def test_physical_failure_still_fails_despite_matching_guard(guard_plan):
  router, sensors = make_router(guard_plan)
  update_until(router, sensors, 2289)
  # A report-shaped unit fixture, not a measured simulation result.
  report = {
    "pass": False,
    "learned_goal_pass": False,
    "control_steps": 2288,
    "physics_steps": 22880,
    "policy_inferences": 1976,
    "buttons": router.events,
  }
  assert (
    "Independent physical full-sequence qualification failed"
    in validate_physical_report(report, router)
  )
  report["pass"] = report["learned_goal_pass"] = True
  assert validate_physical_report(report, router) == []
  report["control_steps"] = 2236
  assert "Physical report has unexpected control_steps" in validate_physical_report(
    report, router
  )


def test_wrapper_restores_harness_binding_after_failure(
  guard_plan, tmp_path, monkeypatch
):
  from skateboard.caster_mount import controller_sequence

  original = controller_sequence.ButtonRouter
  plan_path = tmp_path / "plan.json"
  plan_bytes = json.dumps(guard_plan).encode()
  plan_path.write_bytes(plan_bytes)
  policy_path = tmp_path / "metadata_only.json"
  policy_path.write_text(
    json.dumps(
      {
        "in_shape": [None, 69],
        "observation_history": 1,
        "trick": {"frames": 751, "fps": 50},
      }
    )
  )
  output = tmp_path / "output"

  def fail_before_environment(_argv):
    assert controller_sequence.ButtonRouter is not original
    raise RuntimeError("Injected before any environment or inference")

  monkeypatch.setattr(controller_sequence, "main", fail_before_environment)
  result = main(
    [
      "--guard-plan",
      str(plan_path),
      "--guard-plan-sha256",
      hashlib.sha256(plan_bytes).hexdigest(),
      "--mount-policy",
      str(policy_path),
      "--walk-policy",
      "unused.json",
      "--output",
      str(output),
      "--walk-motion-seconds",
      "1",
      "--mount-final-hold-seconds",
      "4",
      "--max-control-steps",
      "2288",
    ]
  )
  assert result == 1
  assert controller_sequence.ButtonRouter is original
  report = json.loads((output / "guarded_report.json").read_text())
  assert report["pass"] is False
  assert report["mode_correspondence_controls"] == 0
  assert any(
    "Injected before any environment" in reason for reason in report["failure_reasons"]
  )
