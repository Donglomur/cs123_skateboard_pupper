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
