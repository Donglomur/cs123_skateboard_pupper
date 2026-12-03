"""Controller target transport through real action methods, without dynamics or NN."""

from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from skateboard.caster_mount.controller_runtime import Controller, Sensors
from skateboard.caster_mount.controller_sequence import (
  SubstepTargetDriver,
  read_controller_sensors,
)

from mjlab.envs.mdp.actions.actions import JointPositionActionCfg
from mjlab.managers.action_manager import ActionManager
from mjlab.utils.buffers import DelayBuffer


class NoInferencePolicy:
  history = 2
  width = 27
  components = [("projected_gravity", 3), ("joint_pos_rel", 12), ("last_action", 12)]
  default = np.linspace(-0.3, 0.4, 12, dtype=np.float32)

  def __call__(self, _observation):
    raise AssertionError("Initialization/substeps must never invoke a policy")


def fixture():
  # A permuted action order and mixed bias signs catch double subtraction and
  # confusing simulator joint order with the actor's observation/action order.
  joint_ids = torch.tensor([2, 0, 1, 5, 3, 4, 8, 6, 7, 11, 9, 10])
  bias = torch.tensor([[0.03, -0.02, 0.01, -0.04, 0.02, -0.01] * 2])
  true_q = torch.linspace(-0.1, 0.2, 12).reshape(1, 12)
  defaults = torch.zeros(1, 12)
  defaults[:, joint_ids] = torch.as_tensor(NoInferencePolicy.default)
  data = SimpleNamespace(
    encoder_bias=bias,
    default_joint_pos=defaults,
    joint_pos_target=torch.zeros(1, 12),
  )
  robot = SimpleNamespace(data=data)
  robot.find_joints_by_actuator_names = lambda _: (
    joint_ids.tolist(),
    [f"joint{i}" for i in range(12)],
  )

  def set_joint_position_target(value, *, joint_ids):
    data.joint_pos_target[:, joint_ids] = value

  robot.set_joint_position_target = Mock(side_effect=set_joint_position_target)
  env = SimpleNamespace(device="cpu", num_envs=1, scene={"robot": robot})
  env.action_manager = ActionManager(
    {
      "joint_pos": JointPositionActionCfg(
        entity_name="robot",
        actuator_names=(".*",),
        scale=0.75,
      )
    },
    cast(Any, env),
  )
  term = env.action_manager.get_term("joint_pos")
  manager = env.action_manager
  manager._action.fill_(0.11)
  manager._prev_action.fill_(0.22)
  manager._prev_prev_action.fill_(0.33)
  cast(Any, manager).process_action = Mock(wraps=manager.process_action)
  cast(Any, manager).apply_action = Mock(wraps=manager.apply_action)
  cast(Any, term).process_actions = Mock(wraps=term.process_actions)

  controller = Controller(cast(Any, NoInferencePolicy()))
  measured = Sensors(
    q=(true_q + bias)[:, joint_ids].numpy()[0],
    qd=np.zeros(12),
    quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
    ang_vel_b=np.zeros(3),
  )
  controller.activate(0.0, measured)
  router = SimpleNamespace(current=controller)
  driver = SubstepTargetDriver(env, router, term, robot, joint_ids, 520, 10)
  delay = DelayBuffer(min_lag=8, max_lag=8, batch_size=1, device="cpu")
  return SimpleNamespace(
    env=env,
    robot=robot,
    term=term,
    controller=controller,
    driver=driver,
    delay=delay,
    joint_ids=joint_ids,
    true_q=true_q,
  )


def begin_interval(f, time_s, result):
  f.driver.begin(time_s, result)
  # Equivalent to env.step's single policy-action processing, without an env.
  target = torch.as_tensor(result.target[None], dtype=torch.float32)
  f.env.action_manager.process_action((target - f.term.offset) / f.term.scale)


def apply_interval(f):
  for substep in range(10):
    f.env.action_manager.apply_action()
    # The driver must not advance the queue. This append models the existing
    # scene write after apply_action, not a new extra write inside the driver.
    assert f.delay._buffer._num_pushes.item() == substep
    f.delay.append(f.robot.data.joint_pos_target[:, f.joint_ids])
    f.delay.compute()
  return f.driver.finish()


def test_initialization_output_is_pure_and_never_runs_actor():
  f = fixture()
  controller = f.controller
  controller.previous[:] = np.linspace(-1, 1, 12)
  controller.heading_target = 0.7
  controller.yaw_offset = -0.3
  before = {
    key: value.copy() if isinstance(value, np.ndarray) else value
    for key, value in vars(controller).items()
  }
  for time_s in (0.0, 9 / 520, 1.0, 1039 / 520):
    result = controller.initialization_output(time_s)
    expected = controller.initial_q * (1 - time_s / 2) + controller.policy.default * (
      time_s / 2
    )
    np.testing.assert_allclose(result.target, expected, atol=1e-7)
    assert result.stage == "init" and not result.inference
    assert (result.kp, result.kd, result.motion_frame) == (7.5, 0.25, -1)
  assert controller.initialization_output(2.0) is None
  assert controller.initialization_output(3.0) is None
  for key, value in before.items():
    if isinstance(value, np.ndarray):
      np.testing.assert_array_equal(getattr(controller, key), value)
    else:
      assert getattr(controller, key) == value


def test_ten_initialization_targets_preserve_bias_history_and_queue_cadence():
  f = fixture()
  manager = f.env.action_manager
  begin_interval(f, 0.0, f.controller.initialization_output(0.0))
  history = [
    value.clone()
    for value in (manager._action, manager._prev_action, manager._prev_prev_action)
  ]
  actor_history = f.controller.history.copy()
  report = apply_interval(f)

  fractions = np.arange(10)[:, None] / (520 * 2)
  expected = (
    1 - fractions
  ) * f.controller.initial_q + fractions * f.controller.policy.default
  np.testing.assert_allclose(report["commanded"], expected, atol=1e-7)
  assert len(np.unique(report["commanded"], axis=0)) == 10
  np.testing.assert_allclose(
    report["physical"][0], f.true_q[:, f.joint_ids].numpy()[0], atol=1e-7
  )
  expected_physical = expected - f.robot.data.encoder_bias[:, f.joint_ids].numpy()
  np.testing.assert_allclose(report["physical"], expected_physical, atol=1e-7)
  assert report["encoder_error"] <= 2e-6 and report["physical_error"] <= 2e-6
  assert manager.process_action.call_count == 1
  assert f.driver.original_apply.call_count == 10
  assert f.term.process_actions.call_count == 11  # initial policy write plus10 ramps
  assert f.robot.set_joint_position_target.call_count == 10
  assert f.delay._buffer._num_pushes.item() == 10
  assert f.delay._step_count.item() == 10
  assert f.delay._buffer._pointer == 0  # 10 appends into lag8's9 slots
  for actual, saved in zip(
    (manager._action, manager._prev_action, manager._prev_prev_action),
    history,
    strict=True,
  ):
    torch.testing.assert_close(actual, saved)
  np.testing.assert_array_equal(f.controller.history, actor_history)


def test_sensor_reader_captures_biased_q_and_initial_target_returns_to_true_q():
  f = fixture()
  data = f.robot.data
  data.joint_pos = f.true_q
  data.joint_pos_biased = f.true_q + data.encoder_bias
  data.joint_vel = torch.linspace(-1.2, 0.9, 12).reshape(1, 12)
  data.root_link_quat_w = torch.tensor([[0.9238795, 0.0, 0.0, 0.3826834]])
  data.root_link_ang_vel_b = torch.tensor([[0.15, -0.25, 0.35]])
  measured = read_controller_sensors(f.robot, f.joint_ids)
  np.testing.assert_array_equal(measured.q, data.joint_pos_biased[0, f.joint_ids])
  assert not np.array_equal(measured.q, data.joint_pos[0, f.joint_ids])
  np.testing.assert_array_equal(measured.qd, data.joint_vel[0, f.joint_ids])
  np.testing.assert_array_equal(measured.quat_wxyz, data.root_link_quat_w[0])
  np.testing.assert_array_equal(measured.ang_vel_b, data.root_link_ang_vel_b[0])

  controller = Controller(cast(Any, NoInferencePolicy()))
  controller.activate(0.0, measured)
  f.driver.router.current = controller
  np.testing.assert_array_equal(controller.initial_q, measured.q)
  begin_interval(f, 0.0, controller.initialization_output(0.0))
  report = apply_interval(f)
  np.testing.assert_array_equal(report["commanded"][0], measured.q)
  np.testing.assert_allclose(
    report["physical"][0],
    f.true_q[0, f.joint_ids],
    atol=1e-7,
  )


@pytest.mark.parametrize("stage", ["fade", "active"])
def test_noninitialization_holds_target_without_reprocessing_or_inference(stage):
  f = fixture()
  result = replace(
    f.controller.initialization_output(0.0),
    target=np.linspace(0.1, 0.5, 12, dtype=np.float32),
    stage=stage,
  )
  f.controller.initialization_output = Mock(
    side_effect=AssertionError("Unexpected ramp")
  )
  begin_interval(f, 2.0, result)
  report = apply_interval(f)
  np.testing.assert_allclose(
    report["commanded"], np.repeat(result.target[None], 10, axis=0)
  )
  assert f.term.process_actions.call_count == 1
  assert f.env.action_manager.process_action.call_count == 1
  assert f.driver.original_apply.call_count == 10
  f.controller.initialization_output.assert_not_called()


@pytest.mark.parametrize("fault", ["encoder", "physical"])
def test_transport_fault_is_detected(fault):
  f = fixture()
  result = replace(f.controller.initialization_output(0.0), stage="active")
  begin_interval(f, 2.0, result)
  if fault == "encoder":
    f.term._processed_actions += 0.01
    message = "issued encoder target"
  else:
    # Model accidentally subtracting signed encoder bias twice.
    def wrong_transport(value, *, joint_ids):
      f.robot.data.joint_pos_target[:, joint_ids] = (
        value - f.robot.data.encoder_bias[:, joint_ids]
      )

    f.robot.set_joint_position_target.side_effect = wrong_transport
    message = "minus signed encoder bias"
  for _ in range(10):
    f.env.action_manager.apply_action()
  with pytest.raises(RuntimeError, match=message):
    f.driver.finish()


@pytest.mark.parametrize("fault", ["encoder", "physical"])
def test_nonfinite_transport_is_rejected(fault):
  f = fixture()
  result = replace(f.controller.initialization_output(0.0), stage="active")
  begin_interval(f, 2.0, result)
  if fault == "encoder":
    f.term._processed_actions[0, 0] = float("nan")
    message = "issued encoder target"
  else:

    def nonfinite_transport(value, *, joint_ids):
      f.robot.data.joint_pos_target[:, joint_ids] = value
      f.robot.data.joint_pos_target[0, joint_ids[0]] = float("nan")

    f.robot.set_joint_position_target.side_effect = nonfinite_transport
    message = "minus signed encoder bias"
  for _ in range(10):
    f.env.action_manager.apply_action()
  with pytest.raises(RuntimeError, match=message):
    f.driver.finish()


def test_incomplete_or_extra_substeps_fail_explicitly():
  f = fixture()
  result = f.controller.initialization_output(0.0)
  with pytest.raises(RuntimeError, match="outside a controller interval"):
    f.env.action_manager.apply_action()
  begin_interval(f, 0.0, result)
  f.env.action_manager.apply_action()
  with pytest.raises(RuntimeError, match="every physics substep"):
    f.driver.finish()
  with pytest.raises(RuntimeError, match="Previous controller interval"):
    f.driver.begin(10 / 520, result)
  for _ in range(9):
    f.env.action_manager.apply_action()
  f.driver.finish()
  with pytest.raises(RuntimeError, match="outside a controller interval"):
    f.env.action_manager.apply_action()


def test_unaligned_initialization_boundary_is_rejected():
  f = fixture()
  time_s = 2 - 1 / 520
  begin_interval(f, time_s, f.controller.initialization_output(time_s))
  f.env.action_manager.apply_action()
  with pytest.raises(RuntimeError, match="boundary is not aligned"):
    f.env.action_manager.apply_action()
