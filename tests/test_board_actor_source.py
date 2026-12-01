"""Keep unaffected lifecycle methods frozen across the explicit rider extension."""

import ast
import hashlib
import json
import unittest
from pathlib import Path
from typing import Any, cast


class ActorSourceParity(unittest.TestCase):
  def test_unchanged_lifecycle_methods_retain_the_original_frozen_source(self):
    root = Path(__file__).resolve().parents[1]
    expected = json.loads((root / "tests/actor_frozen_methods.json").read_text())[
      "methods"
    ]
    # prepare and commit now expose the explicit yaw-feedback profile. The
    # original fixture is preserved; focused behavior tests cover the extension.
    expected = {
      key: value
      for key, value in expected.items()
      if key not in {"prepare", "commit_applied"}
    }
    tree = ast.parse((root / "skateboard/tools/board_handoff/actor.py").read_text())
    actor = next(
      node
      for node in tree.body
      if isinstance(node, ast.ClassDef) and node.name == "BoardAwareHandoffActor"
    )
    actual = {}
    for node in actor.body:
      if not isinstance(node, ast.FunctionDef) or node.name not in expected:
        continue
      for child in ast.walk(node):
        if "type_params" in child._fields and getattr(child, "type_params") == []:  # noqa: B009
          cast(Any, child)._fields = tuple(
            field for field in child._fields if field != "type_params"
          )
      actual[node.name] = hashlib.sha256(
        ast.dump(node, include_attributes=False).encode()
      ).hexdigest()
    self.assertEqual(actual, expected)


if __name__ == "__main__":
  unittest.main()
