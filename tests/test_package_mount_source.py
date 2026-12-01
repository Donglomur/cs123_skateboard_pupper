"""Source packaging checks using tiny temporary Git repositories, without simulation."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

MODULE = (
  Path(__file__).resolve().parents[1] / "skateboard/tools/package_mount_source.py"
)


@pytest.fixture(scope="module")
def packager():
  spec = importlib.util.spec_from_file_location(
    "package_mount_source_under_test", MODULE
  )
  assert spec is not None and spec.loader is not None
  module = importlib.util.module_from_spec(spec)
  sys.modules[spec.name] = module
  spec.loader.exec_module(module)
  return module


def _git(root, *arguments):
  return subprocess.run(
    [
      "git",
      "-c",
      "core.hooksPath=/dev/null",
      "-c",
      "commit.gpgsign=false",
      "-C",
      str(root),
      *arguments,
    ],
    check=True,
    capture_output=True,
    text=True,
  )


@pytest.fixture
def source_repo(tmp_path):
  root = tmp_path / "source repo;literal$"
  root.mkdir()
  _git(root, "init", "-q")
  _git(root, "config", "user.name", "Packaging test")
  _git(root, "config", "user.email", "packaging-test@example.invalid")
  (root / "src").mkdir()
  (root / "assets").mkdir()
  (root / "src/robot.py").write_text("VALUE = 'tracked'\n")
  (root / "assets/deck.stl").write_bytes(b"solid tiny-board\nendsolid\n")
  (root / ".gitignore").write_text("*.cache\nignored.txt\n")
  _git(root, "add", ".")
  _git(root, "commit", "-qm", "Tiny fixture")
  return root


def _destination(source):
  return source.parent / "new snapshot;literal$.v1"


def _outputs(destination):
  return (
    destination,
    Path(str(destination) + ".tar.gz"),
    Path(str(destination) + ".tar.gz.json"),
  )


def _assert_unpublished(destination):
  assert all(
    not path.exists() and not path.is_symlink() for path in _outputs(destination)
  )


def _assert_manifest_and_archive(destination, expected):
  manifest = json.loads((destination / "source-manifest.json").read_text())
  hashes = manifest["sha256"]
  assert set(hashes) == set(expected)
  for name, content in expected.items():
    path = destination / name
    assert path.is_file() and not path.is_symlink()
    assert path.read_bytes() == content
    assert hashes[name] == hashlib.sha256(content).hexdigest()
  with tarfile.open(_outputs(destination)[1], "r:gz") as archive:
    files = {
      member.name.removeprefix("./"): member
      for member in archive.getmembers()
      if member.isfile()
    }
    assert set(files) == set(expected) | {"source-manifest.json"}
    assert all(
      not member.issym() and not member.islnk() for member in archive.getmembers()
    )
    for name, content in expected.items():
      reader = archive.extractfile(files[name])
      assert reader is not None and reader.read() == content
  receipt = json.loads(_outputs(destination)[2].read_text())
  archive_path = _outputs(destination)[1]
  assert receipt["source_snapshot"] == str(destination.resolve())
  assert receipt["files"] == len(expected)
  assert receipt["archive"] == str(archive_path.resolve())
  assert receipt["archive_bytes"] == archive_path.stat().st_size
  assert (
    receipt["archive_sha256"] == hashlib.sha256(archive_path.read_bytes()).hexdigest()
  )
  assert (
    receipt["source_manifest_sha256"]
    == hashlib.sha256((destination / "source-manifest.json").read_bytes()).hexdigest()
  )
  assert receipt["receipt"] == str(_outputs(destination)[2].resolve())
  assert receipt["include_untracked"] is manifest["include_untracked"]


def _tracked_bytes(source):
  return {
    name: (source / name).read_bytes()
    for name in (".gitignore", "src/robot.py", "assets/deck.stl")
  }


def test_default_packages_dirty_tracked_bytes_without_untracked_or_git_metadata(
  packager, source_repo
):
  (source_repo / "src/robot.py").write_text("VALUE = 'working tree'\n")
  (source_repo / "untracked.txt").write_text("excluded\n")
  (source_repo / "ignored.txt").write_text("excluded\n")
  expected = _tracked_bytes(source_repo)
  before = _git(source_repo, "status", "--porcelain").stdout
  destination = _destination(source_repo)
  result = packager.package_source(source_repo, destination)
  assert result == json.loads(_outputs(destination)[2].read_text())
  _assert_manifest_and_archive(destination, expected)
  assert not (destination / ".git").exists()
  assert _git(source_repo, "status", "--porcelain").stdout == before


def test_optional_untracked_files_still_respect_git_ignores(packager, source_repo):
  (source_repo / "new.txt").write_bytes(b"include me\n")
  (source_repo / "ignored.txt").write_text("excluded\n")
  (source_repo / "assets/build.cache").write_text("excluded\n")
  destination = _destination(source_repo)
  expected = _tracked_bytes(source_repo) | {"new.txt": b"include me\n"}
  packager.package_source(source_repo, destination, include_untracked=True)
  _assert_manifest_and_archive(destination, expected)


def test_internal_file_symlinks_are_materialized(packager, source_repo):
  (source_repo / "src/deck-link.stl").symlink_to("../assets/deck.stl")
  _git(source_repo, "add", "src/deck-link.stl")
  destination = _destination(source_repo)
  expected = _tracked_bytes(source_repo) | {
    "src/deck-link.stl": (source_repo / "assets/deck.stl").read_bytes()
  }
  packager.package_source(source_repo, destination)
  _assert_manifest_and_archive(destination, expected)
  assert (source_repo / "src/deck-link.stl").is_symlink()
  manifest = json.loads((destination / "source-manifest.json").read_text())
  assert manifest["materialized_symlinks"] == {
    "src/deck-link.stl": "../assets/deck.stl"
  }


@pytest.mark.parametrize("kind", ["external", "dangling", "directory"])
def test_invalid_symlink_targets_publish_nothing(packager, source_repo, kind):
  link = source_repo / "src/link"
  if kind == "external":
    target = source_repo.parent / "external.txt"
    target.write_text("outside source\n")
    link.symlink_to(target)
  elif kind == "dangling":
    link.symlink_to("missing.txt")
  else:
    link.symlink_to("../assets", target_is_directory=True)
  _git(source_repo, "add", "src/link")
  destination = _destination(source_repo)
  with pytest.raises((ValueError, RuntimeError, OSError)):
    packager.package_source(source_repo, destination)
  _assert_unpublished(destination)


@pytest.mark.parametrize("kind", ["missing", "directory"])
def test_missing_or_nonfile_tracked_entries_publish_nothing(
  packager, source_repo, kind
):
  tracked = source_repo / "src/robot.py"
  tracked.unlink()
  if kind == "directory":
    tracked.mkdir()
  destination = _destination(source_repo)
  with pytest.raises((ValueError, RuntimeError, OSError)):
    packager.package_source(source_repo, destination)
  _assert_unpublished(destination)


@pytest.mark.parametrize("untracked", [False, True])
def test_source_manifest_name_is_reserved(packager, source_repo, untracked):
  (source_repo / "source-manifest.json").write_text('{"sha256": {}}\n')
  if not untracked:
    _git(source_repo, "add", "source-manifest.json")
  destination = _destination(source_repo)
  with pytest.raises((ValueError, RuntimeError, OSError)):
    packager.package_source(source_repo, destination, include_untracked=untracked)
  _assert_unpublished(destination)


@pytest.mark.parametrize("which", [0, 1, 2])
@pytest.mark.parametrize("kind", ["file", "directory", "dangling_link"])
def test_existing_output_is_never_overwritten(packager, source_repo, which, kind):
  destination = _destination(source_repo)
  occupied = _outputs(destination)[which]
  if kind == "file":
    occupied.write_bytes(b"preserve existing output")
  elif kind == "directory":
    occupied.mkdir()
    (occupied / "marker").write_bytes(b"preserve existing output")
  else:
    occupied.symlink_to("missing-existing-target")
  with pytest.raises((ValueError, RuntimeError, OSError)):
    packager.package_source(source_repo, destination)
  if kind == "file":
    assert occupied.read_bytes() == b"preserve existing output"
  elif kind == "directory":
    assert (occupied / "marker").read_bytes() == b"preserve existing output"
  else:
    assert occupied.is_symlink() and os.readlink(occupied) == "missing-existing-target"
  assert all(
    not output.exists() and not output.is_symlink()
    for index, output in enumerate(_outputs(destination))
    if index != which
  )


@pytest.mark.parametrize("relationship", ["inside", "ancestor", "symlink_inside"])
def test_output_must_not_overlap_source(packager, source_repo, relationship):
  if relationship == "inside":
    destination = source_repo / "snapshot"
  elif relationship == "ancestor":
    destination = source_repo.parent
  else:
    alias = source_repo.parent / "source-alias"
    alias.symlink_to(source_repo, target_is_directory=True)
    destination = alias / "snapshot"
  original = _tracked_bytes(source_repo)
  with pytest.raises((ValueError, RuntimeError, OSError)):
    packager.package_source(source_repo, destination)
  assert _tracked_bytes(source_repo) == original
  assert not Path(str(destination) + ".tar.gz").exists()
  assert not Path(str(destination) + ".tar.gz.json").exists()
  if relationship != "ancestor":
    assert not destination.exists()


@pytest.mark.parametrize(
  "mutation", ["bytes", "tracked_membership", "untracked_membership", "symlink_target"]
)
def test_source_changes_during_copy_prevent_publication(
  packager, source_repo, monkeypatch, mutation
):
  if mutation == "symlink_target":
    (source_repo / "src/twin.py").write_bytes(
      (source_repo / "src/robot.py").read_bytes()
    )
    (source_repo / "src/link.py").symlink_to("robot.py")
    _git(source_repo, "add", "src/twin.py", "src/link.py")
  original_copy = packager.copy_file
  changed = False

  def copy_then_change(source, target):
    nonlocal changed
    original_copy(source, target)
    if changed:
      return
    changed = True
    if mutation == "bytes":
      (source_repo / "src/robot.py").write_text("VALUE = 'changed during copy'\n")
    elif mutation in ("tracked_membership", "untracked_membership"):
      (source_repo / "added.txt").write_text("added during copy\n")
      if mutation == "tracked_membership":
        _git(source_repo, "add", "added.txt")
    else:
      link = source_repo / "src/link.py"
      link.unlink()
      link.symlink_to("twin.py")

  monkeypatch.setattr(packager, "copy_file", copy_then_change)
  destination = _destination(source_repo)
  with pytest.raises((ValueError, RuntimeError, OSError)):
    packager.package_source(
      source_repo, destination, include_untracked=mutation == "untracked_membership"
    )
  assert changed
  _assert_unpublished(destination)


def test_copy_failure_cleans_up_unpublished_outputs(packager, source_repo, monkeypatch):
  def fail_copy(source, target):
    target.write_bytes(b"partial copy")
    raise OSError("simulated disk error")

  monkeypatch.setattr(packager, "copy_file", fail_copy)
  destination = _destination(source_repo)
  with pytest.raises(OSError, match="simulated disk error"):
    packager.package_source(source_repo, destination)
  _assert_unpublished(destination)


@pytest.mark.parametrize("failed_link", [1, 2])
def test_publication_failure_removes_only_own_partial_outputs(
  packager, source_repo, monkeypatch, failed_link
):
  original_link = packager.os.link
  count = 0

  def fail_one_link(source, target, *args, **kwargs):
    nonlocal count
    count += 1
    if count == failed_link:
      raise OSError("simulated publication failure")
    return original_link(source, target, *args, **kwargs)

  monkeypatch.setattr(packager.os, "link", fail_one_link)
  destination = _destination(source_repo)
  original = _tracked_bytes(source_repo)
  with pytest.raises(OSError, match="simulated publication failure"):
    packager.package_source(source_repo, destination)
  assert count == failed_link
  assert _tracked_bytes(source_repo) == original
  _assert_unpublished(destination)


@pytest.mark.parametrize("which", [0, 1, 2])
def test_concurrently_created_output_is_preserved_without_publication(
  packager, source_repo, monkeypatch, which
):
  destination = _destination(source_repo)
  occupied = _outputs(destination)[which]
  original_copy = packager.copy_file
  changed = False

  def copy_then_occupy(source, target):
    nonlocal changed
    original_copy(source, target)
    if not changed:
      changed = True
      occupied.write_bytes(b"other writer's output")

  monkeypatch.setattr(packager, "copy_file", copy_then_occupy)
  with pytest.raises((ValueError, RuntimeError, OSError)):
    packager.package_source(source_repo, destination)
  assert changed and occupied.read_bytes() == b"other writer's output"
  assert all(
    not output.exists() and not output.is_symlink()
    for index, output in enumerate(_outputs(destination))
    if index != which
  )


def test_equal_content_indirect_symlink_retarget_is_detected(
  packager, source_repo, monkeypatch
):
  (source_repo / "src/twin.py").write_bytes((source_repo / "src/robot.py").read_bytes())
  (source_repo / "src/intermediate.py").symlink_to("robot.py")
  (source_repo / "src/link.py").symlink_to("intermediate.py")
  _git(source_repo, "add", "src/link.py", "src/twin.py")
  original_copy = packager.copy_file
  changed = False

  def copy_then_retarget(source, target):
    nonlocal changed
    original_copy(source, target)
    if not changed:
      changed = True
      intermediate = source_repo / "src/intermediate.py"
      intermediate.unlink()
      intermediate.symlink_to("twin.py")

  monkeypatch.setattr(packager, "copy_file", copy_then_retarget)
  destination = _destination(source_repo)
  with pytest.raises((ValueError, RuntimeError, OSError)):
    packager.package_source(source_repo, destination)
  assert changed
  _assert_unpublished(destination)


@pytest.mark.parametrize("include_untracked", [False, True])
def test_excluded_workspace_changes_do_not_invalidate_selected_snapshot(
  packager, source_repo, monkeypatch, include_untracked
):
  original_copy = packager.copy_file
  changed = False

  def copy_then_change_excluded(source, target):
    nonlocal changed
    original_copy(source, target)
    if not changed:
      changed = True
      (source_repo / "ignored.txt").write_text("ignored churn\n")
      if not include_untracked:
        (source_repo / "untracked.txt").write_text("unselected churn\n")

  monkeypatch.setattr(packager, "copy_file", copy_then_change_excluded)
  destination = _destination(source_repo)
  expected = _tracked_bytes(source_repo)
  packager.package_source(source_repo, destination, include_untracked=include_untracked)
  assert changed
  _assert_manifest_and_archive(destination, expected)


def test_cli_packages_without_simulator_dependencies(source_repo):
  destination = _destination(source_repo)
  result = subprocess.run(
    [
      sys.executable,
      "-I",
      str(MODULE),
      "--source",
      str(source_repo),
      "--destination",
      str(destination),
    ],
    text=True,
    capture_output=True,
    check=False,
  )
  assert result.returncode == 0, (result.stdout, result.stderr)
  _assert_manifest_and_archive(destination, _tracked_bytes(source_repo))
