"""Actual C++ adapter event-plan checks; no learned policy or physics executes."""

import copy
import hashlib
import json
from pathlib import Path

import pytest
from skateboard.caster_mount import guard_plan
from skateboard.caster_mount.guard_plan import (
  ADAPTER_SHA256,
  ARCHIVE_SHA256,
  CLOCK_ORIGINAL,
  CLOCK_REPLACEMENT,
  EXPECTED_EVENTS,
  _bind_clock,
  _read_archive,
  _reconstruct_adapter,
  build_guard_plan,
  validate_guard_plan,
)

ARCHIVE = (
  Path(__file__).parents[1]
  / "skateboard/caster_mount/deployment_guard/caster_mount_button_guard_overlay.tar.gz"
)


@pytest.fixture(scope="module")
def compiled_plan(tmp_path_factory):
  output = tmp_path_factory.mktemp("guard-plan") / "plan.json"
  plan = build_guard_plan(archive=ARCHIVE, output=output)
  assert json.loads(output.read_text()) == plan
  return plan


def test_cpp_accepts_only_full_requested_route(compiled_plan):
  plan = compiled_plan
  validate_guard_plan(plan)
  assert plan["accepted_events"] == EXPECTED_EVENTS
  assert plan["route_matches_expected"]
  assert (plan["control_steps"], len(plan["rows"])) == (2288, 2289)
  assert plan["expected_policy_inferences"] == 1976
  rows = plan["rows"]
  assert rows[0]["mode_before"] == "off"
  assert rows[0]["mode_after"] == "walk"
  assert rows[364]["mode_before"] == "walk"
  assert rows[364]["mode_after"] == "mount"
  assert rows[1560]["mode_before"] == "mount"
  assert rows[1560]["mode_after"] == "ride"
  assert rows[2288]["mode_before"] == "ride"
  assert rows[2288]["mode_after"] == "off"


def test_actual_adapter_rejects_early_held_square_then_accepts_fresh_edge(
  compiled_plan,
):
  rows = compiled_plan["rows"]
  assert rows[1508]["time_s"] == 29
  assert not rows[1508]["ride_eligible_before_joy"]
  held = rows[1508:1534]
  assert all(row["raw_buttons"] == ["square"] for row in held)
  assert all(row["accepted_buttons"] == [] for row in held)
  assert any(row["ride_eligible_before_joy"] for row in held)
  assert all(row["mode_after"] == "mount" for row in rows[1508:1560])
  assert rows[1534]["raw_buttons"] == []
  assert rows[1560]["time_s"] == 30
  assert rows[1560]["ride_eligible_before_joy"]
  assert rows[1560]["accepted_buttons"] == ["square"]


def test_confirmation_uses_routed_mode_after_ack_on_next_timer_poll(compiled_plan):
  rows = compiled_plan["rows"]
  assert rows[364]["accepted_buttons"] == ["circle"]
  assert rows[364]["list_confirmation_modes"] == ["walk"]
  first_mount = next(row for row in rows if row["list_confirmation_modes"] == ["mount"])
  assert first_mount["tick"] == 370
  assert first_mount["list_confirmation_times"] == [370 / 52]
  assert compiled_plan["provenance"]["circle_confirmation_delay_seconds"] == 6 / 52
  assert not rows[1515]["ride_eligible_before_joy"]
  assert rows[1516]["ride_eligible_before_joy"]


def test_clock_binding_preserves_every_other_published_byte(compiled_plan):
  adapter, manifest = _reconstruct_adapter(_read_archive(ARCHIVE))
  transformed, binding = _bind_clock(adapter)
  assert adapter.count(CLOCK_ORIGINAL.encode()) == 1
  assert transformed == adapter.replace(
    CLOCK_ORIGINAL.encode(), CLOCK_REPLACEMENT.encode(), 1
  )
  assert hashlib.sha256(adapter).hexdigest() == ADAPTER_SHA256
  assert compiled_plan["provenance"]["clock_binding"] == binding
  assert (
    compiled_plan["provenance"]["published_header_sha256"]
    == manifest["header"]["sha256"]
  )
  assert not binding["private_guard_timestamp_writes"]
  assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() == ARCHIVE_SHA256


@pytest.mark.parametrize("adapter", [b"no clock", (CLOCK_ORIGINAL * 2).encode()])
def test_clock_binding_requires_exactly_one_known_body(adapter):
  with pytest.raises(ValueError, match="exactly one"):
    _bind_clock(adapter)


def test_corrupt_archive_is_rejected_before_compiling(tmp_path, monkeypatch):
  archive = tmp_path / "corrupt.tar.gz"
  archive.write_bytes(ARCHIVE.read_bytes() + b"changed")
  monkeypatch.setattr(
    "skateboard.caster_mount.guard_plan.subprocess.run",
    lambda *args, **kwargs: pytest.fail("must reject before any compiler call"),
  )
  output = tmp_path / "plan.json"
  with pytest.raises(ValueError, match="archive SHA256"):
    build_guard_plan(archive=archive, output=output)
  assert not output.exists()


def test_existing_plan_is_preserved(tmp_path):
  output = tmp_path / "plan.json"
  output.write_text("preserve this evidence")
  with pytest.raises(FileExistsError):
    build_guard_plan(archive=ARCHIVE, output=output)
  assert output.read_text() == "preserve this evidence"


@pytest.mark.parametrize("change", ["archive", "clock", "row", "events"])
def test_saved_transcript_tampering_fails_validation(compiled_plan, change):
  plan = copy.deepcopy(compiled_plan)
  if change == "archive":
    plan["provenance"]["archive_sha256"] = "0" * 64
  elif change == "clock":
    plan["provenance"]["clock_binding"]["occurrences"] = 2
  elif change == "row":
    plan["rows"][1508]["ride_eligible_before_joy"] = True
  else:
    plan["accepted_events"][2]["tick"] = 1508
  with pytest.raises(ValueError):
    validate_guard_plan(plan)


@pytest.mark.parametrize(
  "field",
  [
    "driver_sha256",
    "plan_generator_sha256",
    "published_manifest_sha256",
    "published_header_sha256",
  ],
)
def test_well_formed_but_wrong_source_digest_is_rejected(compiled_plan, field):
  plan = copy.deepcopy(compiled_plan)
  plan["provenance"][field] = "0" * 64
  with pytest.raises(ValueError, match=field):
    validate_guard_plan(plan)


@pytest.mark.parametrize(
  "field", ["clock_binding", "published_upstream_source", "fake_ros_sha256"]
)
def test_nested_sources_are_compared_to_published_bytes(compiled_plan, field):
  plan = copy.deepcopy(compiled_plan)
  entry = plan["provenance"][field]
  if field == "clock_binding":
    entry["transformed_adapter_sha256"] = "0" * 64
  elif field == "published_upstream_source":
    entry["sha256"] = "0" * 64
  else:
    entry[next(iter(entry))] = "0" * 64
  with pytest.raises(ValueError, match=field):
    validate_guard_plan(plan)


@pytest.mark.parametrize(
  "filename,field",
  [
    ("guard_plan.py", "plan_generator_sha256"),
    ("guard_plan_driver.cpp", "driver_sha256"),
  ],
)
def test_stale_plan_rejected_after_current_source_changes(
  compiled_plan, monkeypatch, filename, field
):
  validate_guard_plan(compiled_plan)
  target = Path(guard_plan.__file__).with_name(filename)
  original_read = Path.read_bytes

  def modified_read(path):
    data = original_read(path)
    return (
      data + b"\n// source changed after plan generation\n" if path == target else data
    )

  # Model changed current source without editing any repository file or running
  # another compilation. The already-generated plan must cease to validate.
  with monkeypatch.context() as context:
    context.setattr(Path, "read_bytes", modified_read)
    with pytest.raises(ValueError, match=field):
      validate_guard_plan(compiled_plan)
  validate_guard_plan(compiled_plan)


def test_plan_validation_never_executes_compiler_or_driver(compiled_plan, monkeypatch):
  monkeypatch.setattr(
    guard_plan.subprocess,
    "run",
    lambda *args, **kwargs: pytest.fail("provenance validation must be read-only"),
  )
  validate_guard_plan(compiled_plan)
