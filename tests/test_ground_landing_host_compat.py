"""Host 3.6 syntax/API regressions; no model, simulator or scheduler execution.

These run on the local test Python. Grammar checking alone does not reject a
future feature unavailable in 3.6, so that original failure is checked explicitly.
Root additionally runs the frozen helper's safe --help on Sherlock's actual 3.6.
"""

import ast
from pathlib import Path
import re
import subprocess
import sys

import pytest
import test_ground_landing_study_launcher as study


ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / study.STUDY


def host_heredocs(path):
  lines = path.read_text().splitlines()
  index = 0
  while index < len(lines):
    marker = re.search(r"<<'([A-Z_]+)'", lines[index])
    if marker is None:
      index += 1
      continue
    start = index
    while start > 0 and lines[start - 1].rstrip().endswith('\\'):
      start -= 1
    command = '\n'.join(lines[start:index + 1])
    end = index + 1
    while lines[end] != marker.group(1):
      end += 1
    if re.search(r'\bpython3\b', command):
      yield '\n'.join(lines[index + 1:end]) + '\n'
    index = end + 1


def assert_host36(source):
  tree = ast.parse(source, feature_version=(3, 6))
  for node in ast.walk(tree):
    if isinstance(node, ast.ImportFrom) and node.module == '__future__':
      assert all(alias.name != 'annotations' for alias in node.names), 'annotations future requires Python 3.7'
    # Host helpers intentionally have no runtime-evaluated annotation syntax.
    assert not isinstance(node, ast.AnnAssign), 'Host annotations require explicit compatibility review'
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
      assert node.returns is None and all(arg.annotation is None for arg in node.args.args)
    if isinstance(node, (ast.Import, ast.ImportFrom)):
      names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else [node.module]
      assert not set(names) & {'dataclasses', 'contextvars', 'tomllib', 'importlib.metadata'}
    if isinstance(node, ast.Call):
      keywords = {keyword.arg for keyword in node.keywords}
      # None of these newer APIs is needed by the current host implementation.
      assert not keywords & {'capture_output', 'text', 'missing_ok', 'strict_timestamps', 'dirs_exist_ok', 'pipesize', 'process_group'}
      if isinstance(node.func, ast.Attribute):
        assert node.func.attr not in {'removeprefix', 'removesuffix', 'is_relative_to', 'with_stem', 'is_junction'}


def test_all_host_python_blocks_support_36_grammar_and_reviewed_apis():
  blocks = [list(host_heredocs(DIRECTORY / name)) for name in ('submit.sh', 'batch.sbatch')]
  assert [len(values) for values in blocks] == [1, 19]
  for source in [*(code for values in blocks for code in values), (DIRECTORY / 'study_runtime.py').read_text()]:
    assert_host36(source)


def test_compatibility_check_rejects_original_failure_on_modern_python():
  with pytest.raises(AssertionError, match='requires Python 3.7'):
    assert_host36('from __future__ import annotations\n')


def test_safe_help_imports_complete_helper_without_calibration(tmp_path):
  result = subprocess.run([sys.executable, str(DIRECTORY / 'study_runtime.py'), '--help'], cwd=tmp_path, capture_output=True, text=True)
  assert result.returncode == 0, result.stderr
  assert 'Python 3.6+ stdlib only' in result.stdout
  assert not list(tmp_path.iterdir())


def test_host_probe_precedes_gpu_cache_smoke_and_calibration():
  source = (DIRECTORY / 'batch.sbatch').read_text()
  phases = ['board_step=source_verification', 'board_step=host_runtime_check', 'board_step=gpu_preflight', 'board_step=warp_cache_acquire', 'board_step=smoke_test', 'board_step=calibration\n']
  positions = [source.index(phase) for phase in phases]
  assert positions == sorted(positions)
  assert '"host-runtime-help.txt"' in source


@pytest.fixture
def shell(tmp_path):
  return study.shell.__wrapped__(tmp_path)


def test_bad_host_helper_stops_before_any_container_or_cache(shell):
  relative = str(study.STUDY / 'study_runtime.py')
  shell['files'][relative] = b'raise RuntimeError("synthetic host import failure")\n'
  study.h._pack(shell)
  submitted = study.submit(shell)
  assert submitted.returncode == 0, submitted.stderr
  args = study.arguments(shell)
  result = study.batch(shell, args)
  assert result.returncode != 0
  assert not study.h._calls(shell, 'apptainer')
  run, durable = map(Path, args[-2:])
  assert not (run / 'warp-cache.json').exists()
  assert not (run / 'input_audit.json').exists()
  import json
  status = json.loads((durable / 'status.json').read_text())
  assert status['step'] == 'host_runtime_check'
  assert status['status'] == 'failed'
  assert (durable / 'host-runtime-help.txt').is_file()
