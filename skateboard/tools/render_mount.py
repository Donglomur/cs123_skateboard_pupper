"""Record one reproducible first mounting attempt using the audit's rollout.

Run from the repository root, for example:
  FORCE_CPU=1 uv run python skateboard/tools/render_mount.py --stage mount \\
    --policy path/to/policy.json --output out/mount.mp4 --seed 42 --device cpu

To reproduce a particular batched audit trial, match its stage, policy, seed,
device and --num-envs, then select --env-index. The initial state and the actual
terminal state are recorded; the selected environment is never shown after a
reset. The accompanying JSON identifies the policy by SHA256 and records the
selected outcome. Other trials can remain unfinished when this video ends, so
its partial batch report is not a complete policy qualification. No transfer to
the rider is performed. Optional nominal/HOME-settled entry diagnostics are
labeled separately. A successful HOME hold precedes the video: its clock starts
at policy activation. This hold does not reproduce the controller's fade-in.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import shlex
import sys
from pathlib import Path
from typing import Any

import numpy as np

if __package__:
  from . import mount_audit
else:
  import mount_audit


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
  parser.add_argument("--stage", choices=mount_audit.TASKS, default="mount")
  parser.add_argument("--policy", required=True, type=Path)
  parser.add_argument("--output", required=True, type=Path)
  parser.add_argument("--num-envs", type=int, default=1)
  parser.add_argument("--env-index", type=int, default=0)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--device", default="auto", help="auto, cpu, or cuda:N")
  parser.add_argument(
    "--nominal", action="store_true", help="Record a labeled nominal-entry diagnostic"
  )
  parser.add_argument(
    "--home-hold-seconds",
    type=float,
    default=0.0,
    help="Diagnostic HOME hold before activation; omitted from video, not controller fade",
  )
  parser.add_argument(
    "--rider-policy",
    type=Path,
    default=mount_audit.DEFAULT_RIDER,
    help="JSON pose reference for the audit guard; no rider handoff is executed",
  )
  args = parser.parse_args(argv)
  if args.num_envs < 1:
    parser.error("--num-envs must be positive")
  if not math.isfinite(args.home_hold_seconds) or args.home_hold_seconds < 0:
    parser.error("--home-hold-seconds must be finite and nonnegative")
  if not 0 <= args.env_index < args.num_envs:
    parser.error("--env-index must be between zero and --num-envs minus one")
  if args.output.suffix.lower() != ".mp4":
    parser.error("--output must end with .mp4")
  if args.policy.suffix not in (".pt", ".json") or not args.policy.is_file():
    parser.error("--policy must be an existing .pt checkpoint or .json export")
  if args.rider_policy.suffix != ".json" or not args.rider_policy.is_file():
    parser.error("--rider-policy must be an existing JSON export")
  if args.output.with_suffix(".json").resolve() in (
    args.policy.resolve(),
    args.rider_policy.resolve(),
  ):
    parser.error(
      "the video JSON sidecar would overwrite a policy; choose another --output"
    )
  device = args.device
  if device not in ("auto", "cpu") and not (
    device.startswith("cuda:") and device[5:].isdigit()
  ):
    parser.error("--device must be auto, cpu, or cuda:N")
  return args


def _array(value: Any) -> np.ndarray:
  if hasattr(value, "detach"):
    value = value.detach().cpu().numpy()
  return np.asarray(value).copy()


def _metrics(raw: Any) -> dict[str, Any]:
  from mjlab.tasks.pupper_skate.mdp.mount import mount_metrics

  return mount_metrics(raw)


def _make_renderer(raw: Any, env_index: int):
  from mjlab.viewer.offscreen_renderer import OffscreenRenderer
  from mjlab.viewer.viewer_config import ViewerConfig

  robot = _array(raw.scene["robot"].data.root_link_pos_w)[env_index]
  board = _array(raw.scene["board"].data.root_link_pos_w)[env_index]
  centre = (robot + board) / 2
  centre[2] = max(float(centre[2]), 0.12)
  cfg = ViewerConfig(
    width=960,
    height=540,
    azimuth=45.0,
    elevation=-27.0,
    distance=1.2,
    lookat=(float(centre[0]), float(centre[1]), float(centre[2])),
    origin_type=ViewerConfig.OriginType.WORLD,
    env_idx=env_index,
    max_extra_envs=0,
  )
  # OffscreenRenderer synchronizes randomized fields into its host MjModel.
  # Give it a private model so visualization cannot change simulation defaults.
  renderer = OffscreenRenderer(
    model=copy.deepcopy(raw.sim.mj_model),
    cfg=cfg,
    scene=raw.scene,
    sim_model=raw.sim.model,
    expanded_fields=raw.sim.expanded_fields,
  )
  try:
    renderer.initialize()
  except BaseException:
    renderer.close()
    raise
  return renderer


def _make_writer(path: Path, fps: float):
  import imageio.v2 as imageio

  return imageio.get_writer(path, fps=fps, codec="libx264", macro_block_size=1)


def _write_image(path: Path, frame: np.ndarray) -> None:
  import imageio.v2 as imageio

  imageio.imwrite(path, frame)


def _selected_state(raw: Any, stats: Any, env_index: int, step: int) -> dict[str, Any]:
  metrics = _metrics(raw)
  completion = float(stats.completion_time[env_index])
  entry = getattr(stats, "entry_protocol", {})
  hold = entry.get("home_hold", {})
  entry_aborted = hold.get("status") == "aborted"
  reference = mount_audit.reference_clock_state(raw)
  terminations = [
    name
    for name in raw.termination_manager.active_terms
    if bool(_array(raw.termination_manager.get_term(name))[env_index])
  ]
  return {
    "step": step,
    "elapsed_s": float(stats.elapsed[env_index]),
    "finished": bool(stats.finished[env_index]),
    "failed": bool(stats.failed[env_index]),
    "entry_aborted": entry_aborted,
    "policy_activated": not entry_aborted,
    "entry_scope": entry.get("scope", "standard_reset_benchmark"),
    "video_clock_origin": entry.get("video_clock_origin", "policy_activation"),
    "nominal": bool(entry.get("nominal", False)),
    "home_hold_seconds": float(entry.get("home_hold_seconds", 0.0)),
    "reference_tick": reference["reference_tick"][env_index]
    if reference is not None
    else None,
    "reference_index": reference["reference_index"][env_index]
    if reference is not None
    else None,
    "goal_completed": math.isfinite(completion),
    "goal_completion_time_s": completion if math.isfinite(completion) else None,
    "stable_now": bool(_array(metrics["stable"])[env_index]),
    "stable_dwell_s": float(stats.stable_dwell[env_index]),
    "required_goal_dwell_s": float(stats.goal_dwell_s),
    "deck_contacts": _array(metrics["deck_contacts"])[env_index].astype(bool).tolist(),
    "ground_contacts": _array(metrics["ground_contacts"])[env_index]
    .astype(bool)
    .tolist(),
    "proxy_ever_ready": bool(stats.ready_ever[env_index]),
    "proxy_ever_false_ready": bool(stats.false_ready_ever[env_index]),
    "joint_limit_exceeded": bool(stats.joint_limit_ever[env_index]),
    "terminations": terminations,
  }


def _annotation_lines(state: dict[str, Any], env_index: int) -> tuple[str, ...]:
  def contacts(name):
    return "/".join("1" if flag else "0" for flag in state[name])

  status = (
    "ENTRY ABORTED"
    if state.get("entry_aborted", False)
    else "FAILED"
    if state["failed"]
    else "FINISHED"
    if state["finished"]
    else "RUNNING"
  )
  terminal = ", ".join(state["terminations"]) or "none"
  episode_label = (
    "entry check only" if state.get("entry_aborted", False) else "first episode"
  )
  lines = (
    f"Env {env_index} | t={state['elapsed_s']:.2f}s | {status} | "
    f"goal reached: {state['goal_completed']} | {episode_label}",
    f"Deck F/B {contacts('deck_contacts')} | ground F/B {contacts('ground_contacts')} | "
    f"stable dwell {state['stable_dwell_s']:.2f}/{state['required_goal_dwell_s']:.2f}s",
    f"Termination: {terminal} | rider handoff NOT EVALUATED",
  )
  entry_labels = []
  if state.get("nominal", False):
    entry_labels.append("nominal")
  hold_seconds = state.get("home_hold_seconds", 0.0)
  if hold_seconds > 0:
    entry_labels.append(f"HOME hold {hold_seconds:.2f} s")
  if entry_labels:
    lines = ("ENTRY DIAGNOSTIC: " + ", ".join(entry_labels), *lines)
  if state.get("entry_aborted", False):
    lines += ("Policy NOT ACTIVATED; pre-activation failure frame only",)
  if hold_seconds > 0:
    clock = (
      "pre-activation failure"
      if state.get("entry_aborted", False)
      else "policy activation"
    )
    lines += (f"Clock: {clock}; HOME hold omitted; not controller fade",)
  if state.get("reference_tick") is not None:
    lines += (
      f"Reference tick {state['reference_tick']} | table index {state['reference_index']} | "
      "clock begins at policy activation",
    )
  return lines


def _annotate(frame: np.ndarray, state: dict[str, Any], env_index: int) -> np.ndarray:
  from PIL import Image, ImageDraw, ImageFont

  lines = _annotation_lines(state, env_index)
  # A separate footer keeps the complete robot/board image visible.
  canvas = Image.new(
    "RGB", (frame.shape[1], frame.shape[0] + 12 + 26 * len(lines)), (12, 16, 21)
  )
  canvas.paste(Image.fromarray(frame), (0, 0))
  draw = ImageDraw.Draw(canvas)
  try:
    font = ImageFont.load_default(size=17)
  except TypeError:  # Pillow <10.1 does not accept a font size.
    font = ImageFont.load_default()

  for line, text in enumerate(lines):
    draw.text(
      (12, frame.shape[0] + 7 + 26 * line), text, font=font, fill=(235, 239, 244)
    )
  return np.asarray(canvas).copy()


class FirstEpisodeVideo:
  """Stream the chosen trial, including its initial and last pre-reset frames."""

  def __init__(self, output: Path, env_index: int):
    self.output = output
    self.env_index = env_index
    self.renderer = None
    self.writer = None
    self.frame_count = 0
    self.fps: float | None = None
    self.last_state: dict[str, Any] | None = None
    self.last_frame: np.ndarray | None = None
    self.stopped = False
    self.initial_still = output.with_name(f"{output.stem}_initial.png")
    self.final_still = output.with_name(f"{output.stem}_final.png")

  def __call__(self, raw: Any, stats: Any, step: int) -> bool:
    if self.stopped:
      return False
    if self.renderer is None:
      if step != 0:
        raise ValueError("Video callback must receive the initial state at step zero")
      if not 0 <= self.env_index < stats.num_envs:
        raise ValueError("Selected environment is outside the rollout batch")
      self.output.parent.mkdir(parents=True, exist_ok=True)
      self.renderer = _make_renderer(raw, self.env_index)
      fps = 1.0 / float(raw.step_dt)
      self.fps = fps
      self.writer = _make_writer(self.output, fps)
    self.last_state = _selected_state(raw, stats, self.env_index, step)
    self.renderer.update(raw.sim.data)
    frame = _annotate(self.renderer.render(), self.last_state, self.env_index)
    assert self.writer is not None
    self.writer.append_data(frame)
    if self.frame_count == 0:
      _write_image(self.initial_still, frame)
    self.last_frame = frame.copy()
    self.frame_count += 1
    self.stopped = self.last_state["entry_aborted"] or bool(
      stats.finished[self.env_index]
    )
    return not self.stopped

  def close(self) -> None:
    try:
      if self.writer is not None:
        self.writer.close()
        self.writer = None
      if self.last_frame is not None:
        _write_image(self.final_still, self.last_frame)
    finally:
      if self.renderer is not None:
        self.renderer.close()
        self.renderer = None


def main(argv: list[str] | None = None) -> int:
  args = parse_args(argv)
  policy_hash = hashlib.sha256(args.policy.read_bytes()).hexdigest()
  import torch

  device = args.device
  if device == "auto":
    device = (
      "cuda:0" if torch.cuda.is_available() and os.getenv("FORCE_CPU") != "1" else "cpu"
    )
  recorder = FirstEpisodeVideo(args.output, args.env_index)
  entry_options: dict[str, Any] = {}
  if args.nominal:
    entry_options["nominal"] = True
  if args.home_hold_seconds > 0:
    entry_options["home_hold_seconds"] = args.home_hold_seconds
  try:
    audit = mount_audit.run_audit(
      args.stage,
      args.policy,
      args.num_envs,
      args.seed,
      device,
      args.rider_policy,
      on_frame=recorder,
      **entry_options,
    )
  finally:
    recorder.close()
  if hashlib.sha256(args.policy.read_bytes()).hexdigest() != policy_hash:
    raise RuntimeError(
      "Policy changed during recording; this clip has no verified checkpoint "
      "provenance. Repeat with a frozen policy file."
    )
  command = [
    sys.executable,
    str(Path(__file__).resolve()),
    "--stage",
    args.stage,
    "--policy",
    str(args.policy.resolve()),
    "--output",
    str(args.output.resolve()),
    "--num-envs",
    str(args.num_envs),
    "--seed",
    str(args.seed),
    "--env-index",
    str(args.env_index),
    "--device",
    device,
    "--rider-policy",
    str(args.rider_policy.resolve()),
  ]
  if args.nominal:
    command.append("--nominal")
  if args.home_hold_seconds > 0:
    command.extend(["--home-hold-seconds", str(args.home_hold_seconds)])
  entry_protocol = audit.get("entry_protocol", {})
  entry_aborted = entry_protocol.get("home_hold", {}).get("status") == "aborted"
  report = {
    "task": mount_audit.TASKS[args.stage],
    "stage": args.stage,
    "policy": str(args.policy.resolve()),
    "policy_sha256": policy_hash,
    "rider_policy": str(args.rider_policy.resolve()),
    "seed": args.seed,
    "num_envs": args.num_envs,
    "env_index": args.env_index,
    "device": device,
    "fps": recorder.fps,
    "frame_count": recorder.frame_count,
    "initial_still": str(recorder.initial_still.resolve()),
    "final_still": str(recorder.final_still.resolve()),
    "selected_outcome": recorder.last_state,
    "entry_protocol": entry_protocol,
    "mount_reference": entry_protocol.get("mount_reference"),
    "entry_diagnostic": bool(args.nominal or args.home_hold_seconds > 0),
    "policy_activated": not entry_aborted,
    "video_clock_origin": entry_protocol.get("video_clock_origin", "policy_activation"),
    "video_scope": (
      "pre_activation_failure_only"
      if entry_aborted
      else "first_policy_episode_from_activation"
    ),
    "entry_note": (
      "ENTRY DIAGNOSTIC: pre-activation HOME hold is omitted from the video; "
      "this does not reproduce controller fade-in."
      if args.home_hold_seconds > 0
      else "ENTRY DIAGNOSTIC: nominal entry; not the randomized reset benchmark."
      if args.nominal
      else "Standard randomized reset benchmark."
    ),
    "audit_at_video_stop": audit,
    "batch_report_scope": "partial if other trials are unfinished when selected trial ends",
    "handoff": "not_evaluated",
    "reproduce_command": shlex.join(command),
  }
  sidecar = args.output.with_suffix(".json")
  sidecar.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
  frame_scope = "pre-activation failure" if entry_aborted else "first-episode"
  print(
    f"Recorded {args.output}: {recorder.frame_count} {frame_scope} frames; details {sidecar}"
  )
  # A recording of a failed attempt is a successful rendering operation.
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
