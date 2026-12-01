"""Persistent startup-profile regressions; stdlib parsing only, no runtime loads."""

import ast
import unittest
from dataclasses import replace
from pathlib import Path

from skateboard.tools.board_handoff import cli
from skateboard.tools.board_handoff.settings import FADE_20MS_PROFILE, RunConfig

ROOT = Path(__file__).resolve().parents[1]


class StartupProfileTests(unittest.TestCase):
  def config(self):
    return RunConfig(
      ROOT,
      Path("/unused/deploy"),
      None,
      Path("/unused/rider.json"),
      Path("/unused/output"),
      Path("/unused/cache"),
    )

  def test_closed_profiles_preserve_default_and_hold_only(self):
    for mode in ("nominal", "walking", "walking-preparation"):
      self.assertEqual(replace(self.config(), entry_mode=mode).mount_fade_s, 2.0)
    for mode in ("nominal", "walking"):
      self.assertEqual(
        replace(
          self.config(), entry_mode=mode, startup_profile=FADE_20MS_PROFILE
        ).mount_fade_s,
        0.02,
      )
    for config in (
      replace(self.config(), startup_profile="unknown"),
      replace(
        self.config(),
        startup_profile=FADE_20MS_PROFILE,
        entry_mode="walking-preparation",
      ),
    ):
      with self.assertRaises(ValueError):
        _ = config.mount_fade_s

  def test_cli_routes_explicit_nominal_and_full_walking_profile(self):
    base = [
      "--deploy-repo",
      "/unused/deploy",
      "--rider",
      "/unused/rider.json",
      "--output",
      "/unused/output",
      "--check",
    ]
    walk = [
      "--walk-policy",
      "/unused/walk.json",
      "--walk-library",
      "/unused/library",
      "--walk-manifest",
      "/unused/admission.json",
    ]
    for mode in ("nominal", "walking"):
      argv = base + [
        "--mount",
        "/unused/mount.json",
        "--entry-mode",
        mode,
        "--startup-profile",
        FADE_20MS_PROFILE,
      ]
      config, check = cli.parse_config(argv + (walk if mode == "walking" else []))
      self.assertTrue(check)
      self.assertEqual(config.entry_mode, mode)
      self.assertEqual(config.mount_fade_s, 0.02)
    with self.assertRaisesRegex(ValueError, "outside full mount"):
      cli.parse_config(
        base
        + walk
        + [
          "--entry-mode",
          "walking-preparation",
          "--startup-profile",
          FADE_20MS_PROFILE,
        ]
      )

  def test_cli_rejects_unknown_profile(self):
    with self.assertRaises(SystemExit):
      cli.parse_config(
        [
          "--deploy-repo",
          "/unused/deploy",
          "--mount",
          "/unused/mount.json",
          "--rider",
          "/unused/rider.json",
          "--output",
          "/unused/output",
          "--check",
          "--startup-profile",
          "unknown",
        ]
      )

  def test_both_actor_routes_use_profile_and_hold_port_keeps_two_seconds(self):
    for relative in (
      "skateboard/tools/board_handoff/runtime.py",
      "skateboard/tools/teleop_mount/native_entry.py",
    ):
      tree = ast.parse((ROOT / relative).read_text())
      calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "BoardAwareHandoffActor"
      ]
      self.assertEqual(len(calls), 1)
      fade = next(k.value for k in calls[0].keywords if k.arg == "fade_s")
      self.assertIsInstance(fade, ast.Attribute)
      self.assertEqual(ast.unparse(fade), "config.mount_fade_s")
    tree = ast.parse(
      (ROOT / "skateboard/tools/teleop_mount/native_entry.py").read_text()
    )
    hold = next(
      n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "CppHoldPort"
    )
    fades = [
      k.value
      for n in ast.walk(hold)
      if isinstance(n, ast.Call)
      for k in n.keywords
      if k.arg == "fade_s"
    ]
    self.assertEqual(len(fades), 1)
    self.assertEqual(ast.literal_eval(fades[0]), 2.0)
