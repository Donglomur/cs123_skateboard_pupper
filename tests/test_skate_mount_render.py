"""Selected first-episode recording semantics, without an OpenGL context."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

TOOLS = Path(__file__).parent.parent / "skateboard" / "tools"
SPEC = importlib.util.spec_from_file_location("render_mount", TOOLS / "render_mount.py")
assert SPEC is not None and SPEC.loader is not None
rm = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(TOOLS))
try:
  SPEC.loader.exec_module(rm)
finally:
  sys.path.pop(0)


@pytest.fixture
def cli_paths(tmp_path):
  policy, rider = tmp_path / "policy.json", tmp_path / "rider.json"
  policy.write_text("{}")
  rider.write_text("{}")
  return [
    "--policy",
    str(policy),
    "--rider-policy",
    str(rider),
    "--output",
    str(tmp_path / "video.mp4"),
  ]


@pytest.mark.parametrize(
  "selection", [("--env-index", "-1"), ("--env-index", "1"), ("--num-envs", "0")]
)
def test_cli_rejects_out_of_bounds_trial_before_simulation(cli_paths, selection):
  with pytest.raises(SystemExit) as error:
    rm.parse_args(cli_paths + list(selection))
  assert error.value.code == 2


def test_cli_accepts_last_trial_in_explicit_batch(cli_paths):
  args = rm.parse_args(cli_paths + ["--num-envs", "8", "--env-index", "7"])
  assert (args.num_envs, args.env_index) == (8, 7)
  assert args.nominal is False
  assert args.home_hold_seconds == 0.0


@pytest.mark.parametrize("duration", ["-0.01", "nan", "inf", "-inf"])
def test_cli_rejects_invalid_home_hold_before_simulation(cli_paths, duration):
  with pytest.raises(SystemExit) as error:
    rm.parse_args(cli_paths + ["--home-hold-seconds=" + duration])
  assert error.value.code == 2


def test_cli_accepts_explicit_zero_home_hold(cli_paths):
  args = rm.parse_args(cli_paths + ["--home-hold-seconds", "0"])
  assert args.home_hold_seconds == 0.0


def test_cli_accepts_distinct_reference_stage(cli_paths):
  args = rm.parse_args(cli_paths + ["--stage", "mount-reference"])
  assert rm.mount_audit.TASKS[args.stage] == "Mjlab-SkateSplit-MountReference-Pupper-v3"


def test_sidecar_may_not_overwrite_exported_policy(cli_paths, tmp_path):
  with pytest.raises(SystemExit) as error:
    rm.parse_args(cli_paths + ["--output", str(tmp_path / "policy.mp4")])
  assert error.value.code == 2
  assert (tmp_path / "policy.json").read_text() == "{}"


@pytest.fixture
def fake_rollout(monkeypatch):
  stats = rm.mount_audit.FirstEpisodeAudit(2, 0.02)
  metrics = {
    "stable": np.zeros(2, dtype=bool),
    "deck_contacts": np.zeros((2, 2), dtype=bool),
    "ground_contacts": np.ones((2, 2), dtype=bool),
  }
  terms = {"fell_over": np.zeros(2, dtype=bool)}
  raw = SimpleNamespace(
    step_dt=0.02,
    sim=SimpleNamespace(data=None),
    termination_manager=SimpleNamespace(
      active_terms=list(terms), get_term=terms.__getitem__
    ),
  )
  frames, stills, resources = [], {}, {"renderer_closed": False, "writer_closed": False}

  class Renderer:
    def update(self, data):
      pass

    def render(self):
      return np.full((8, 8, 3), len(frames), dtype=np.uint8)

    def close(self):
      resources["renderer_closed"] = True

  class Writer:
    def append_data(self, frame):
      frames.append(frame.copy())

    def close(self):
      resources["writer_closed"] = True

  monkeypatch.setattr(rm, "_make_renderer", lambda raw, index: Renderer())
  monkeypatch.setattr(rm, "_make_writer", lambda path, fps: Writer())
  monkeypatch.setattr(rm, "_metrics", lambda raw: metrics)
  monkeypatch.setattr(rm, "_annotate", lambda frame, state, index: frame)
  monkeypatch.setattr(
    rm, "_write_image", lambda path, frame: stills.update({path: frame.copy()})
  )
  return SimpleNamespace(
    raw=raw,
    stats=stats,
    terms=terms,
    metrics=metrics,
    frames=frames,
    stills=stills,
    resources=resources,
  )


def test_records_initial_and_terminal_frame_without_showing_a_reset(
  tmp_path, fake_rollout
):
  f = fake_rollout
  recorder = rm.FirstEpisodeVideo(tmp_path / "clip.mp4", env_index=1)
  assert recorder(f.raw, f.stats, 0)
  # Another world ending must not end this selected world's movie.
  f.stats.finished[0] = True
  f.stats.elapsed[1] = 0.02
  assert recorder(f.raw, f.stats, 1)
  # The real terminal state must be rendered before the callback stops rollout.
  f.stats.elapsed[1] = 0.04
  f.stats.finished[1] = True
  f.stats.failed[1] = True
  f.terms["fell_over"][1] = True
  assert not recorder(f.raw, f.stats, 2)
  # Even if invoked with a pristine reset, it cannot append that misleading image.
  f.stats.finished[:] = False
  f.stats.failed[:] = False
  assert not recorder(f.raw, f.stats, 3)
  recorder.close()
  assert recorder.frame_count == 3
  assert recorder.last_state["elapsed_s"] == 0.04
  assert recorder.last_state["failed"]
  assert recorder.last_state["terminations"] == ["fell_over"]
  assert np.all(f.stills[recorder.initial_still] == 0)
  assert np.all(f.stills[recorder.final_still] == 2)
  assert all(f.resources.values())


def test_callback_refuses_missing_initial_state(tmp_path, fake_rollout):
  recorder = rm.FirstEpisodeVideo(tmp_path / "clip.mp4", 0)
  with pytest.raises(ValueError, match="initial state"):
    recorder(fake_rollout.raw, fake_rollout.stats, 1)
  assert recorder.frame_count == 0


def test_reference_phase_is_recorded_without_advancing_it(fake_rollout, monkeypatch):
  f = fake_rollout
  clock = {"reference_tick": [0, 751], "reference_index": [0, 750]}
  monkeypatch.setattr(rm.mount_audit, "reference_clock_state", lambda _: clock)
  state = rm._selected_state(f.raw, f.stats, 1, 0)
  assert state["reference_tick"] == 751 and state["reference_index"] == 750
  assert any("Reference tick 751" in line for line in rm._annotation_lines(state, 1))
  assert clock == {"reference_tick": [0, 751], "reference_index": [0, 750]}


def test_sidecar_keeps_failed_selected_outcome_and_partial_batch_scope(
  cli_paths, fake_rollout, monkeypatch, tmp_path
):
  f = fake_rollout

  def run_audit(stage, policy, num_envs, seed, device, rider, *, on_frame):
    assert (num_envs, seed, device) == (2, 23, "cpu")
    assert on_frame(f.raw, f.stats, 0)
    f.stats.finished[1] = True
    f.stats.failed[1] = True
    f.stats.elapsed[1] = 0.02
    f.terms["fell_over"][1] = True
    assert not on_frame(f.raw, f.stats, 1)
    return {"unfinished_trials": 1, "verdict": "FAIL"}

  monkeypatch.setattr(rm.mount_audit, "run_audit", run_audit)
  assert (
    rm.main(
      cli_paths
      + [
        "--num-envs",
        "2",
        "--env-index",
        "1",
        "--seed",
        "23",
        "--device",
        "cpu",
      ]
    )
    == 0
  )
  report = json.loads((tmp_path / "video.json").read_text())
  assert report["selected_outcome"]["failed"]
  assert not report["selected_outcome"]["goal_completed"]
  assert report["audit_at_video_stop"]["unfinished_trials"] == 1
  assert len(report["policy_sha256"]) == 64
  assert report["handoff"] == "not_evaluated"
  assert "--num-envs 2" in report["reproduce_command"]
  assert "--env-index 1" in report["reproduce_command"]
  assert "--seed 23" in report["reproduce_command"]
  assert "--nominal" not in report["reproduce_command"]
  assert "--home-hold-seconds" not in report["reproduce_command"]
  assert report["entry_diagnostic"] is False
  assert report["policy_activated"] is True
  assert report["video_clock_origin"] == "policy_activation"


def _entry_protocol(nominal, hold_seconds, *, aborted=False):
  return {
    "nominal": nominal,
    "home_hold_seconds": hold_seconds,
    "scope": "diagnostic_entry_conditions",
    "policy_horizon_s": 15.0,
    "video_clock_origin": "pre_activation_failure" if aborted else "policy_activation",
    "home_hold": {
      "requested_seconds": hold_seconds,
      "actual_seconds": 0.02 if aborted else hold_seconds,
      "completed": not aborted,
      "status": "aborted"
      if aborted
      else "completed"
      if hold_seconds
      else "not_requested",
      "failed_trials": 1 if aborted else 0,
      "unattempted_trials": 1 if aborted else 0,
      "history_seed": "measured_home_hold" if hold_seconds and not aborted else None,
    },
  }


@pytest.mark.parametrize(
  "options,expected",
  [
    (["--nominal"], {"nominal": True}),
    (["--home-hold-seconds", "1.25"], {"home_hold_seconds": 1.25}),
    (
      ["--nominal", "--home-hold-seconds", "1"],
      {"nominal": True, "home_hold_seconds": 1.0},
    ),
  ],
)
def test_entry_options_forwarded_and_diagnostic_scope_preserved(
  cli_paths, fake_rollout, monkeypatch, tmp_path, options, expected
):
  f = fake_rollout
  entry = _entry_protocol(
    expected.get("nominal", False), expected.get("home_hold_seconds", 0.0)
  )

  def run_audit(stage, policy, num_envs, seed, device, rider, *, on_frame, **kwargs):
    assert kwargs == expected
    f.stats.entry_protocol = entry
    assert on_frame(f.raw, f.stats, 0)
    f.stats.finished[0] = True
    f.stats.elapsed[0] = 0.02
    assert not on_frame(f.raw, f.stats, 1)
    return {"entry_protocol": entry, "verdict": "FAIL"}

  monkeypatch.setattr(rm.mount_audit, "run_audit", run_audit)
  assert rm.main(cli_paths + ["--device", "cpu"] + options) == 0
  report = json.loads((tmp_path / "video.json").read_text())
  assert report["entry_protocol"] == entry
  assert report["entry_diagnostic"] is True
  assert report["policy_activated"] is True
  assert report["video_clock_origin"] == "policy_activation"
  assert report["video_scope"] == "first_policy_episode_from_activation"
  assert report["selected_outcome"]["entry_scope"] == entry["scope"]
  assert report["selected_outcome"]["policy_activated"] is True
  assert report["selected_outcome"]["entry_aborted"] is False
  assert "ENTRY DIAGNOSTIC" in report["entry_note"]
  lines = rm._annotation_lines(report["selected_outcome"], 0)
  assert lines[0].startswith("ENTRY DIAGNOSTIC:")
  if expected.get("nominal"):
    assert "--nominal" in report["reproduce_command"]
  if expected.get("home_hold_seconds"):
    assert (
      "--home-hold-seconds " + str(expected["home_hold_seconds"])
      in report["reproduce_command"]
    )
    assert "omitted" in report["entry_note"]
    assert "not controller fade" in lines[-1]


def test_explicit_zero_hold_preserves_default_audit_call_seam(
  cli_paths, fake_rollout, monkeypatch
):
  f = fake_rollout

  def run_audit(stage, policy, num_envs, seed, device, rider, *, on_frame):
    f.stats.finished[0] = True
    on_frame(f.raw, f.stats, 0)
    return {"verdict": "FAIL"}

  monkeypatch.setattr(rm.mount_audit, "run_audit", run_audit)
  assert rm.main(cli_paths + ["--device", "cpu", "--home-hold-seconds", "0"]) == 0


def test_aborted_hold_records_unattempted_selected_world_without_activation(
  cli_paths, fake_rollout, monkeypatch, tmp_path
):
  f = fake_rollout
  entry = _entry_protocol(False, 1.0, aborted=True)

  def run_audit(stage, policy, num_envs, seed, device, rider, *, on_frame, **kwargs):
    assert kwargs == {"home_hold_seconds": 1.0}
    f.stats.entry_protocol = entry
    f.stats.failed[0] = True
    f.stats.finished[0] = True
    # Env 1 survives the failed batch entry check and is never activated.
    assert not f.stats.failed[1] and not f.stats.finished[1]
    assert not on_frame(f.raw, f.stats, 0)
    assert not on_frame(f.raw, f.stats, 1)
    return {"entry_protocol": entry, "verdict": "FAIL", "unfinished_trials": 1}

  monkeypatch.setattr(rm.mount_audit, "run_audit", run_audit)
  assert (
    rm.main(
      cli_paths
      + [
        "--device",
        "cpu",
        "--num-envs",
        "2",
        "--env-index",
        "1",
        "--home-hold-seconds",
        "1",
      ]
    )
    == 0
  )
  report = json.loads((tmp_path / "video.json").read_text())
  assert report["frame_count"] == 1
  assert report["entry_protocol"] == entry
  assert report["policy_activated"] is False
  assert report["video_clock_origin"] == "pre_activation_failure"
  assert report["video_scope"] == "pre_activation_failure_only"
  selected = report["selected_outcome"]
  assert selected["policy_activated"] is False
  assert selected["entry_aborted"] is True
  assert selected["elapsed_s"] == 0.0
  assert selected["failed"] is False
  assert selected["finished"] is False
  lines = rm._annotation_lines(selected, 1)
  assert any("ENTRY ABORTED" in line for line in lines)
  assert any("Policy NOT ACTIVATED" in line for line in lines)
  assert not any("RUNNING" in line or "first episode" in line for line in lines)
  assert all(f.resources.values())


def test_changed_checkpoint_cannot_receive_validated_video_provenance(
  cli_paths, fake_rollout, monkeypatch, tmp_path
):
  f = fake_rollout

  def run_audit(stage, policy, num_envs, seed, device, rider, *, on_frame):
    on_frame(f.raw, f.stats, 0)
    policy.write_text('{"new_weights": true}')
    return {"verdict": "FAIL"}

  monkeypatch.setattr(rm.mount_audit, "run_audit", run_audit)
  with pytest.raises(RuntimeError, match="Policy changed during recording"):
    rm.main(cli_paths + ["--device", "cpu"])
  assert not (tmp_path / "video.json").exists()
  assert all(f.resources.values())
