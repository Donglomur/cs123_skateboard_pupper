"""Controller contract checks; no dynamics or learned-policy qualification.

Expected behavior follows the deployed C++ controller and the documented
triangle configuration, rather than the old custom mount/handoff ABI.
"""

import json
import math
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from skateboard.caster_mount.controller_runtime import (
  V19_SHA256,
  ButtonRouter,
  Controller,
  ExportedPolicy,
  ScriptedReferenceMount,
  Sensors,
  gait_reference,
  relative_orientation,
)

GAIT_COMPONENTS = (
  ("base_ang_vel", 3),
  ("projected_gravity", 3),
  ("command", 3),
  ("desired_world_z", 3),
  ("joint_pos_rel", 12),
  ("last_action", 12),
  ("gait_reference", 12),
)


def test_scripted_reference_is_not_network_inference(policy_factory):
  path = (
    Path(__file__).parents[1]
    / "src/mjlab/tasks/tracking/config/pupper/tricks/skate_mount.npz"
  )
  p = ScriptedReferenceMount(path, policy_factory())
  c = Controller(cast(Any, p))
  s = sensors()
  c.activate(0.0, s)
  first = c.step(4.0, s, np.zeros(3))
  last = c.step(22.0, s, np.zeros(3))
  np.testing.assert_allclose(
    first.target, np.clip(p.motion["joint_pos"][0], p.lower, p.upper), atol=1e-7
  )
  np.testing.assert_allclose(
    last.target, np.clip(p.motion["joint_pos"][-1], p.lower, p.upper), atol=1e-7
  )
  assert not first.inference and not last.inference
  assert p.data["kind"] == "scripted_reference_not_learned"


TRICK_COMPONENTS = (
  ("motion_command", 24),
  ("motion_anchor_ori_b", 6),
  ("base_ang_vel", 3),
  ("joint_pos_rel", 12),
  ("joint_vel_rel", 12),
  ("last_action", 12),
)


def yaw_quat(a):
  return np.array([math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)])


def sensors(*, q=0.5, heading=0.0, gyro=(0.0, 0.0, 0.0)):
  return Sensors(np.full(12, q), np.zeros(12), yaw_quat(heading), np.array(gyro))


@pytest.fixture
def policy_factory(tmp_path):
  def make(*, trick=False, action=0.0, history=3, heading_hold=False, name="policy"):
    components = TRICK_COMPONENTS if trick else GAIT_COMPONENTS
    history = 1 if trick else history
    width = sum(n for _, n in components)
    d = {
      "default_joint_pos": [0.2] * 12,
      "joint_lower_limits": [-1.0] * 12,
      "joint_upper_limits": [1.0] * 12,
      "kp": 5.5,
      "kd": 0.25,
      "action_scale": 0.75,
      "in_shape": [None, width * history],
      "obs_spec": {
        "frame_order": "newest_first",
        "history": history,
        "components": [{"name": n, "size": w} for n, w in components],
      },
      "layers": [
        {
          "type": "dense",
          "activation": "",
          "weights": [np.zeros((width * history, 12)).tolist(), [action] * 12],
        }
      ],
    }
    if trick:
      d["trick"] = {"name": "test", "fps": 50}
      d["motion"] = {
        "joint_pos": [[i / 100] * 12 for i in range(751)],
        "joint_vel": [[0.5] * 12 for _ in range(751)],
        "anchor_quat_wxyz": [[1.0, 0.0, 0.0, 0.0]] * 751,
      }
    else:
      d["command_clip"] = {"vx": [-1.5, 1.5], "vy": [-0.5, 0.5], "wz": [-0.6, 0.6]}
      d["gait_reference"] = {
        "n_samples": 4,
        "frequency": 1.0,
        "blend_speed": 0.1,
        "gallop_speed": 0.5,
        "gallop_freq_mult": 2.0,
        "dir_threshold": 0.05,
        "trot_table": [[i / 10] * 12 for i in range(4)],
        "gallop_table": [[i / 5] * 12 for i in range(4)],
      }
    if heading_hold:
      d["heading_hold"] = {
        "kp": 1.0,
        "clip": 0.1,
        "yaw_threshold": 0.1,
        "walk_threshold": 0.05,
      }
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(d))
    return ExportedPolicy(path)

  return make


def test_init_and_fade_have_distinct_gains_and_target_rules(policy_factory):
  p = policy_factory(action=0.8)
  c = Controller(p)
  s = sensors(q=0.6)
  c.activate(10.0, s)
  start, middle, fade_start, fade_middle, active = [
    c.step(t, s, np.zeros(3)) for t in (10.0, 11.0, 12.0, 13.0, 14.0)
  ]
  np.testing.assert_allclose(start.target, 0.6)
  np.testing.assert_allclose(middle.target, 0.4)
  assert middle.kp == 7.5 and middle.kd == 0.25 and not middle.inference
  np.testing.assert_allclose(fade_start.target, 0.2)
  assert fade_start.kp == 5.5 and fade_start.fade == 0 and fade_start.inference
  np.testing.assert_allclose(fade_middle.target, 0.5)
  np.testing.assert_allclose(active.target, 0.8)
  assert active.stage == "active" and active.fade == 1


def test_motion_begins_after_fade_and_never_wraps(policy_factory):
  c = Controller(policy_factory(trick=True))
  s = sensors()
  c.activate(7.0, s)
  frames = [
    c.step(t, s, np.zeros(3)).motion_frame
    for t in (9.0, 10.0, 11.0, 11.02, 25.98, 26.0, 100.0)
  ]
  assert frames == [0, 0, 0, 1, 749, 750, 750]
  # Absolute reference q, not q-default, is what the tracker observes.
  np.testing.assert_allclose(c.history[0, :12], 7.5)


def test_relative_orientation_uses_row_major_first_two_columns():
  actual = relative_orientation(yaw_quat(math.pi / 2), yaw_quat(0), 0.0)
  np.testing.assert_allclose(actual, [0, 1, -1, 0, 0, 0], atol=1e-12)
  aligned = relative_orientation(yaw_quat(0.7), yaw_quat(0.2), 0.5)
  np.testing.assert_allclose(aligned, [1, 0, 0, 1, 0, 0], atol=1e-12)


def test_trick_yaw_anchor_is_captured_after_init_once(policy_factory):
  c = Controller(policy_factory(trick=True))
  c.activate(0, sensors(heading=0.2))
  c.step(1.0, sensors(heading=0.4), np.zeros(3))
  assert c.yaw_offset is None
  c.step(2.0, sensors(heading=0.5), np.zeros(3))
  assert c.yaw_offset == pytest.approx(0.5)
  c.step(3.0, sensors(heading=0.6), np.zeros(3))
  assert c.yaw_offset == pytest.approx(0.5)
  np.testing.assert_allclose(
    c.history[0, 24:30],
    [math.cos(0.1), math.sin(0.1), -math.sin(0.1), math.cos(0.1), 0, 0],
    atol=1e-6,
  )


def test_history_starts_with_only_gravity_and_keeps_newest_first(policy_factory):
  c = Controller(policy_factory())
  expected = np.zeros((3, 48))
  expected[:, 5] = -1
  np.testing.assert_array_equal(c.history, expected)
  c.activate(0.0, sensors())
  c.step(2.0, sensors(gyro=(1, 2, 3)), np.zeros(3))
  c.step(2.02, sensors(gyro=(4, 5, 6)), np.zeros(3))
  np.testing.assert_array_equal(c.history[0, :3], [4, 5, 6])
  np.testing.assert_array_equal(c.history[2, :3], [1, 2, 3])


def test_previous_action_is_faded_raw_output_even_when_target_clips(policy_factory):
  c = Controller(policy_factory(action=3.0))
  s = sensors()
  c.activate(0, s)
  out = c.step(3.0, s, np.zeros(3))
  np.testing.assert_allclose(out.target, 1.0)
  np.testing.assert_allclose(out.applied_action, 1.5)
  c.step(3.02, s, np.zeros(3))
  # v19's last_action offsets are 24..35. Reconstructing it from the clipped
  # target would produce (1-.2)/.75, which is a different observation.
  np.testing.assert_allclose(c.history[0, 24:36], 1.5)


def test_gait_clock_advances_during_fade(policy_factory):
  c = Controller(policy_factory())
  s = sensors()
  c.activate(0.0, s)
  out = c.step(2.25, s, np.array([0.3, 0, 0]))
  assert out.fade == pytest.approx(0.125)
  # At .25 s the four-sample 1Hz table is exactly at row1=.1, default=.2.
  np.testing.assert_allclose(c.history[0, 36:48], -0.1, atol=1e-7)


def test_buttons_need_release_and_stop_latches(policy_factory):
  walk = policy_factory(name="walk")
  mount = policy_factory(trick=True, name="mount")
  ride = policy_factory(name="ride")
  r = ButtonRouter(walk, mount, ride)
  s = sensors()
  r.update(0.0, s, {"x"})
  old = r.current
  r.update(1.0, s, {"x"})
  assert r.current is old and len(r.events) == 1
  r.update(2.0, s, set())
  r.update(3.0, s, {"circle"})
  assert r.current is not None
  assert r.mode == "mount" and r.current.started == 3.0
  r.update(4.0, s, {"stop", "square"})
  out = r.step(4.0, s, np.array([0.3, 0, 0]))
  assert out.stage == "stop" and out.kp == 0 and out.kd == 0.1
  np.testing.assert_array_equal(out.target, np.zeros(12))
  r.update(5.0, s, set())
  r.update(6.0, s, {"square"})
  assert r.mode == "mount" and r.stopped


def test_simultaneous_mode_buttons_are_rejected(policy_factory):
  p = policy_factory()
  r = ButtonRouter(p, p, p)
  with pytest.raises(ValueError, match="Simultaneous"):
    r.update(0, sensors(), {"circle", "square"})


def test_triangle_uses_v19_pose_and_documented_slow_fade(policy_factory):
  p = policy_factory(action=2.0)
  r = ButtonRouter(p, p, p)
  s = sensors(q=0.6)
  r.update(0.0, s, {"triangle"})
  mid = r.step(2.5, s, np.zeros(3))
  np.testing.assert_allclose(mid.target, 0.4)
  assert mid.kp == 5.5 and mid.kd == 0.25
  out = r.step(6.0, s, np.zeros(3))
  assert r.mode == "hold" and out.fade == pytest.approx(1e-6)
  np.testing.assert_allclose(out.target, 0.2 + 1.5e-6, atol=3e-8)


def test_heading_hold_releases_and_recaptures_on_command_edges(policy_factory):
  c = Controller(policy_factory(heading_hold=True))
  c.activate(0.0, sensors())
  straight = np.array([0.3, 0, 0])
  assert c.step(4.0, sensors(heading=0.4), straight).command[2] == pytest.approx(0)
  assert c.step(4.02, sensors(heading=0.43), straight).command[2] == pytest.approx(
    -0.03
  )
  assert c.step(4.04, sensors(heading=0.9), straight).command[2] == pytest.approx(-0.1)
  assert c.step(4.06, sensors(heading=0.9), np.array([0.3, 0, 0.2])).command[
    2
  ] == pytest.approx(0.2)
  assert c.step(4.08, sensors(heading=1.0), straight).command[2] == pytest.approx(0)
  assert c.step(4.10, sensors(heading=1.1), np.zeros(3)).command[2] == pytest.approx(0)


def test_heading_hold_matches_cpp_positive_pi_convention(policy_factory):
  c = Controller(policy_factory(heading_hold=True))
  c.activate(0.0, sensors())
  straight = np.array([0.3, 0, 0])
  c.step(4.0, sensors(heading=math.pi), straight)
  # command_filter.hpp wrap_to_pi maps positive odd pi to +pi, negative to -pi.
  assert c.step(4.02, sensors(heading=0.0), straight).command[2] == pytest.approx(0.1)


def test_walk_clips_before_heading_and_reference(policy_factory):
  c = Controller(policy_factory(), walking=True)
  c.activate(0, sensors())
  out = c.step(4, sensors(), np.array([2.0, -0.8, 0.9]))
  np.testing.assert_allclose(out.command, [0.49, -0.5, 0.6], atol=1e-7)
  out = c.step(4.02, sensors(), np.array([-2.0, 0.0, 0.0]))
  assert out.command[0] == pytest.approx(-0.3)


def test_post_init_tilt_stops_but_init_matches_controller_no_tilt_check(policy_factory):
  c = Controller(policy_factory())
  s = Sensors(np.zeros(12), np.zeros(12), np.array([0.0, 1.0, 0.0, 0.0]), np.zeros(3))
  c.activate(0.0, s)
  assert c.step(1.0, s, np.zeros(3)).stage == "init"
  assert c.step(2.0, s, np.zeros(3)).stage == "stop"


@pytest.mark.parametrize(
  "t,command",
  [
    (0.0, [0.3, 0.0, 0.0]),
    (0.179, [0.3, 0.0, 0.2]),
    (1.999, [0.3, 0.0, -0.2]),
    (3.21, [-0.3, 0.0, 0.0]),
    (1000.123, [0.0, 0.0, -0.5]),
    (0.789, [0.0, 0.03, 0.01]),
    (12.3, [0.0, 0.0, 0.0]),
  ],
)
def test_real_v19_gait_matches_training_export_reference(t, command):
  from mjlab.tasks.pupper_gait.export import reference_offset_numpy

  root = Path(__file__).resolve().parents[1]
  p = ExportedPolicy(
    root / "skateboard/policies/split_caster1_steer_v19_max0.3_policy.json",
    expected_sha=V19_SHA256,
  )
  vx, vy, wz = command
  expected = reference_offset_numpy(
    p.gait, p.default, np.array([t]), np.array([vx]), np.array([vy]), np.array([wz])
  )[0]
  np.testing.assert_allclose(
    gait_reference(p.gait, p.default, t, np.array(command)), expected, atol=1e-12
  )
