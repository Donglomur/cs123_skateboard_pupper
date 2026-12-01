#!/usr/bin/env python3
"""Package a verified Git working tree for the board-mount Slurm runner.

Uses only Python's standard library and Git. Tracked working-tree files are
included by default; --include-untracked also includes nonignored untracked
files. No Git state is changed and no scheduler or training command is run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath


def digest(path: Path) -> str:
  result = hashlib.sha256()
  with path.open("rb") as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b""):
      result.update(block)
  return result.hexdigest()


def git(source: Path, *arguments: str) -> bytes:
  return subprocess.check_output(["git", *arguments], cwd=source)


def repository_state(source: Path, include_untracked: bool) -> tuple:
  arguments = ["ls-files", "--cached", "-z"]
  if include_untracked:
    arguments += ["--others", "--exclude-standard"]
  names = tuple(sorted(set(git(source, *arguments).decode("utf-8").split("\0")) - {""}))
  if not names:
    raise ValueError("No selected source files")
  for name in names:
    relative = PurePosixPath(name)
    if (
      relative.is_absolute()
      or ".." in relative.parts
      or relative.as_posix() != name
      or "\\" in name
      or name == "source-manifest.json"
    ):
      raise ValueError(f"Unsupported or reserved source path: {name!r}")
  revision = subprocess.run(
    ["git", "rev-parse", "--verify", "HEAD"],
    cwd=source,
    capture_output=True,
    check=False,
  )
  status = git(
    source,
    "status",
    "--porcelain=v1",
    "-z",
    "--untracked-files=all" if include_untracked else "--untracked-files=no",
  )
  return (
    names,
    revision.stdout.decode().strip() if revision.returncode == 0 else None,
    status,
  )


def stat_signature(path: Path, *, follow_symlinks: bool = True) -> tuple[int, ...]:
  value = path.stat() if follow_symlinks else path.lstat()
  return (
    value.st_dev,
    value.st_ino,
    value.st_mode,
    value.st_size,
    value.st_mtime_ns,
    value.st_ctime_ns,
  )


@dataclass(frozen=True)
class SourceFile:
  sha256: str
  link_target: str | None
  resolved_name: str
  entry_stat: tuple[int, ...]
  target_stat: tuple[int, ...]


def describe_file(source: Path, name: str) -> SourceFile:
  path = source / name
  try:
    entry_before = stat_signature(path, follow_symlinks=False)
    resolved = path.resolve(strict=True)
    relative = resolved.relative_to(source)
    if not resolved.is_file():
      raise ValueError(f"Selected source is not an ordinary file: {name}")
    link = os.readlink(path) if path.is_symlink() else None
    target_before = stat_signature(resolved)
    sha = digest(resolved)
    if (
      entry_before != stat_signature(path, follow_symlinks=False)
      or target_before != stat_signature(resolved)
      or resolved != path.resolve(strict=True)
      or link != (os.readlink(path) if path.is_symlink() else None)
    ):
      raise RuntimeError(f"Source changed while reading: {name}")
    return SourceFile(sha, link, relative.as_posix(), entry_before, target_before)
  except (OSError, ValueError) as exc:
    raise ValueError(f"Missing, external, or non-file source: {name}") from exc


def copy_file(source: Path, target: Path) -> None:
  """Materialize an already checked source file, including internal file links."""
  shutil.copy2(source, target, follow_symlinks=True)


def output_paths(destination: Path) -> tuple[Path, Path, Path]:
  return (
    destination,
    Path(str(destination) + ".tar.gz"),
    Path(str(destination) + ".tar.gz.json"),
  )


def package_source(
  source: Path, destination: Path, *, include_untracked: bool = False
) -> dict:
  source = source.resolve(strict=True)
  root = Path(git(source, "rev-parse", "--show-toplevel").decode().strip()).resolve()
  if root != source:
    raise ValueError("--source must name the Git working-tree root")
  # Inspect the lexical paths first, so dangling output links are also refused.
  destination = Path(os.path.abspath(destination))
  if any(os.path.lexists(path) for path in output_paths(destination)):
    raise FileExistsError(
      "Choose a new immutable snapshot name; an output already exists"
    )
  destination = destination.resolve()
  outputs = output_paths(destination)
  for path in outputs:
    if path == source or source in path.parents or path in source.parents:
      raise ValueError("Source and output paths must not overlap")
    if any(character in str(path) for character in (":", ",", "\n")):
      raise ValueError(
        "Output paths must omit colon, comma and newline for the Slurm runner"
      )
    if os.path.lexists(path):
      raise FileExistsError(
        "Choose a new immutable snapshot name; an output already exists"
      )
  initial_state = repository_state(source, include_untracked)
  names, revision, status = initial_state
  initial_files = {name: describe_file(source, name) for name in names}
  destination.parent.mkdir(parents=True, exist_ok=True)
  published: list[Path] = []
  with tempfile.TemporaryDirectory(
    prefix=f".{destination.name}.pack-", dir=destination.parent
  ) as work:
    temporary = Path(work)
    snapshot = temporary / "snapshot"
    snapshot.mkdir()
    for name, record in initial_files.items():
      target = snapshot / name
      target.parent.mkdir(parents=True, exist_ok=True)
      copy_file(source / name, target)
      if target.is_symlink() or digest(target) != record.sha256:
        raise RuntimeError(f"Source changed while copying: {name}")
    manifest = {
      "created_utc": datetime.now(timezone.utc).isoformat(),
      "source": str(source),
      "revision": revision,
      "working_tree_status": status.decode("utf-8").rstrip("\0").split("\0")
      if status
      else [],
      "working_tree_status_format": "git status --porcelain=v1 -z records",
      "include_untracked": include_untracked,
      "scope": (
        "Tracked and nonignored untracked working-tree files"
        if include_untracked
        else "Tracked working-tree files"
      )
      + "; internal file symlinks materialized",
      "materialized_symlinks": {
        name: record.link_target
        for name, record in initial_files.items()
        if record.link_target is not None
      },
      "packaging_script_sha256": digest(Path(__file__)),
      "sha256": {name: record.sha256 for name, record in initial_files.items()},
    }
    manifest_path = snapshot / "source-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    archive = temporary / "source.tar.gz"
    with tarfile.open(archive, "w:gz", dereference=True) as output:
      for name in (*names, "source-manifest.json"):
        output.add(snapshot / name, arcname=name, recursive=False)
    if repository_state(source, include_untracked) != initial_state:
      raise RuntimeError(
        "Repository file membership or Git state changed during packaging"
      )
    for name, record in initial_files.items():
      if describe_file(source, name) != record:
        raise RuntimeError(f"Source changed during packaging: {name}")
    result = {
      "source_snapshot": str(outputs[0]),
      "files": len(names),
      "archive": str(outputs[1]),
      "archive_sha256": digest(archive),
      "archive_bytes": archive.stat().st_size,
      "source_manifest_sha256": digest(manifest_path),
      "receipt": str(outputs[2]),
      "include_untracked": include_untracked,
    }
    receipt = temporary / "receipt.json"
    receipt.write_text(json.dumps(result, indent=2) + "\n")
    # Reserve a fresh directory exclusively. Publish the receipt last: it marks
    # completion. Hard links create new archive/receipt names without overwrites.
    try:
      if any(os.path.lexists(path) for path in outputs):
        raise FileExistsError(
          "An output appeared during packaging; nothing overwritten"
        )
      destination.mkdir()
      published.append(destination)
      for child in snapshot.iterdir():
        shutil.move(str(child), str(destination / child.name))
      os.link(archive, outputs[1])
      published.append(outputs[1])
      os.link(receipt, outputs[2])
      published.append(outputs[2])
    except BaseException:
      for path in reversed(published):
        if path.is_dir():
          shutil.rmtree(path)
        else:
          path.unlink()
      raise
  return result


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--source", required=True, type=Path, help="Git working-tree root"
  )
  parser.add_argument(
    "--destination",
    required=True,
    type=Path,
    help="New snapshot directory outside the source",
  )
  parser.add_argument(
    "--include-untracked",
    action="store_true",
    help="Also include nonignored untracked files deliberately",
  )
  args = parser.parse_args()
  result = package_source(
    args.source, args.destination, include_untracked=args.include_untracked
  )
  print(json.dumps(result, indent=2))


if __name__ == "__main__":
  main()
