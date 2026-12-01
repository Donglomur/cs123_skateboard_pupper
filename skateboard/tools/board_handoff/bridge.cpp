// Host-only C ABI. Control/history semantics live in the selected companion header.
#include <mount_board_aware.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>

namespace {
thread_local std::string last_error;
using neural_controller::BoardAwareControl;
using neural_controller::BoardAwareInput;
using Joints = std::array<double, 12>;
using Targets = std::array<float, 12>;

template <typename T, std::size_t N>
std::array<T, N> array_from(const T *data) {
  if (!data) throw std::invalid_argument("null input array");
  std::array<T, N> result{};
  std::copy_n(data, N, result.begin());
  return result;
}

BoardAwareControl &control(void *handle) {
  if (!handle) throw std::invalid_argument("null board-aware control");
  return *static_cast<BoardAwareControl *>(handle);
}

template <typename Function, typename Result>
Result protect(Function &&function, Result failed) noexcept {
  try {
    last_error.clear();
    return function();
  } catch (const std::exception &error) {
    last_error = error.what();
  } catch (...) {
    last_error = "unknown C++ board-aware exception";
  }
  return failed;
}
}  // namespace

#pragma GCC visibility push(default)
extern "C" {
// Typed transport deliberately preserves NaN/Inf for actual C++ rejection tests.
// It contains unscaled measured features; no feature/control math occurs here.
struct BoardBridgeInput {
  float angular_velocity_body[3];
  float projected_gravity_body[3];
  float joint_position_relative_home[12];
  float joint_velocity[12];
  float deck_position_body[3];
  float deck_rotation_columns[6];
  float foot_positions_body[12];
  float support_flags[4];
  float requested_commands[3];
  double board_stamp_s;
  double contact_stamp_s;
  int board_valid;
  int contact_valid;
  double tilt_rad;
  double angular_speed_rad_s;
  double max_joint_speed_rad_s;
  double max_pose_error_rad;
  double imu_age_s;
  double joy_age_s;
};

struct BoardBridgeSnapshot {
  int policy;
  int stage;
  int commands_armed;
  int target_ready;
  int switched_this_step;
  float applied_target[12];
  float pending_target[12];
  float fade_fraction;
  double blend_fraction;
  double first_inference_time;
  const char *fault_reason;
  int yaw_hold_enabled;
  int yaw_hold_active;
  int yaw_source_valid;
  int yaw_diagnostics_committed;
  double yaw_error_rad;
  double yaw_filtered_error_rad;
  double yaw_preslew_command_rad_s;
  double yaw_command_rad_s;
  double yaw_source_age_s;
  double yaw_committed_filtered_error_rad;
  double yaw_committed_command_rad_s;
  float effective_commands[3];
};

std::uint32_t ba_abi_version() noexcept { return 3; }
std::size_t ba_snapshot_size() noexcept { return sizeof(BoardBridgeSnapshot); }
std::size_t ba_input_size() noexcept { return sizeof(BoardBridgeInput); }
const char *ba_last_error() noexcept { return last_error.c_str(); }

static BoardAwareInput decode_input(const BoardBridgeInput *value) {
  if (!value) throw std::invalid_argument("null board-aware input");
  BoardAwareInput input;
  input.angular_velocity_body = array_from<float, 3>(value->angular_velocity_body);
  input.projected_gravity_body = array_from<float, 3>(value->projected_gravity_body);
  input.joint_position_relative_home = array_from<float, 12>(value->joint_position_relative_home);
  input.joint_velocity = array_from<float, 12>(value->joint_velocity);
  input.deck_position_body = array_from<float, 3>(value->deck_position_body);
  input.deck_rotation_columns = array_from<float, 6>(value->deck_rotation_columns);
  input.foot_positions_body = array_from<float, 12>(value->foot_positions_body);
  input.support_flags = array_from<float, 4>(value->support_flags);
  input.requested_commands = array_from<float, 3>(value->requested_commands);
  input.board_stamp_s = value->board_stamp_s;
  input.contact_stamp_s = value->contact_stamp_s;
  input.board_valid = value->board_valid != 0;
  input.contact_valid = value->contact_valid != 0;
  input.proprio = {value->tilt_rad, value->angular_speed_rad_s,
                  value->max_joint_speed_rad_s, value->max_pose_error_rad,
                  value->imu_age_s, value->joy_age_s};
  return input;
}

int ba_make_frame(const BoardBridgeInput *input, const float *previous_action,
                  float *output) noexcept {
  return protect([&]() {
    if (!output) throw std::invalid_argument("null frame output");
    const auto frame = neural_controller::make_board_aware_frame(
        decode_input(input), array_from<float, 12>(previous_action));
    std::copy(frame.begin(), frame.end(), output);
    return 1;
  }, 0);
}

int ba_compose_target(const float *action, const double *home, const double *lower,
                      const double *upper, float *output) noexcept {
  return protect([&]() {
    if (!output) throw std::invalid_argument("null target output");
    const auto target = neural_controller::compose_board_aware_target(
        array_from<float, 12>(action), array_from<double, 12>(home),
        array_from<double, 12>(lower), array_from<double, 12>(upper));
    std::copy(target.begin(), target.end(), output);
    return 1;
  }, 0);
}

int ba_effective_action(const float *target, const double *home, float *output) noexcept {
  return protect([&]() {
    if (!output) throw std::invalid_argument("null action output");
    const auto action = neural_controller::board_aware_effective_action(
        array_from<float, 12>(target), array_from<double, 12>(home));
    std::copy(action.begin(), action.end(), output);
    return 1;
  }, 0);
}

void *ba_create(const double *home, const double *lower, const double *upper,
                const double *rider_default, const double *rider_scale,
                double hold_s, double fade_s, int automatic, int board_relative_yaw_hold) noexcept {
  return protect([&]() -> void * {
    neural_controller::BoardAwareMapping mapping;
    mapping.home = array_from<double, 12>(home);
    mapping.lower = array_from<double, 12>(lower);
    mapping.upper = array_from<double, 12>(upper);
    mapping.rider_default = array_from<double, 12>(rider_default);
    mapping.rider_scale = array_from<double, 12>(rider_scale);
    neural_controller::BoardAwareControlConfig config;
    config.hold_s = hold_s;
    config.fade_s = fade_s;
    config.handoff.auto_handoff = automatic != 0;
    config.board_relative_yaw_hold = board_relative_yaw_hold != 0;
    return new BoardAwareControl(mapping, config);
  }, static_cast<void *>(nullptr));
}

void ba_destroy(void *handle) noexcept { delete static_cast<BoardAwareControl *>(handle); }

int ba_deactivate(void *handle) noexcept {
  return protect([&]() { control(handle).deactivate(); return 1; }, 0);
}

int ba_activate(void *handle, double now, const float *measured_target,
                const BoardBridgeInput *input) noexcept {
  return protect([&]() {
    control(handle).activate(now, array_from<float, 12>(measured_target), decode_input(input));
    return 1;
  }, 0);
}

int ba_activate_prepared(void *handle, double now, const float *actual_measured_q,
                         const float *previous_issued_target,
                         const BoardBridgeInput *input) noexcept {
  return protect([&]() {
    control(handle).activate_prepared(now, array_from<float, 12>(actual_measured_q),
        array_from<float, 12>(previous_issued_target), decode_input(input));
    return 1;
  }, 0);
}

int ba_prepare(void *handle, double now, const BoardBridgeInput *input,
               int confirm, int neutral, int estop) noexcept {
  return protect([&]() {
    return static_cast<int>(control(handle).prepare(now, decode_input(input),
        confirm != 0, neutral != 0, estop != 0));
  }, -1);
}

int ba_complete(void *handle, const float *raw, float *output) noexcept {
  return protect([&]() {
    if (!output) throw std::invalid_argument("null target output");
    const auto target = control(handle).complete(array_from<float, 12>(raw));
    std::copy(target.begin(), target.end(), output);
    return 1;
  }, 0);
}

int ba_commit_applied(void *handle) noexcept {
  return protect([&]() { control(handle).commit_applied(); return 1; }, 0);
}

int ba_fail(void *handle, const char *reason) noexcept {
  return protect([&]() {
    if (!reason) throw std::invalid_argument("null fault reason");
    control(handle).fail(reason);
    return 1;
  }, 0);
}

int ba_history(void *handle, int rider, float *output, std::size_t count) noexcept {
  return protect([&]() {
    if (!output) throw std::invalid_argument("null history output");
    if (rider) {
      const auto &history = control(handle).rider_history();
      if (count != history.size()) throw std::invalid_argument("rider history size mismatch");
      std::copy(history.begin(), history.end(), output);
    } else {
      const auto &history = control(handle).mount_history();
      if (count != history.size()) throw std::invalid_argument("mount history size mismatch");
      std::copy(history.begin(), history.end(), output);
    }
    return 1;
  }, 0);
}

int ba_history_size(void *handle, int rider) noexcept {
  return protect([&]() {
    return static_cast<int>(rider ? control(handle).rider_history().size()
                                  : control(handle).mount_history().size());
  }, -1);
}

int ba_snapshot(void *handle, BoardBridgeSnapshot *output) noexcept {
  return protect([&]() {
    if (!output) throw std::invalid_argument("null snapshot output");
    const auto &value = control(handle);
    *output = {};
    output->policy = static_cast<int>(value.policy());
    output->stage = static_cast<int>(value.stage());
    output->commands_armed = value.commands_armed();
    output->target_ready = value.target_ready();
    output->switched_this_step = value.switched_this_step();
    std::copy(value.applied_target().begin(), value.applied_target().end(), output->applied_target);
    if (value.target_ready())
      std::copy(value.pending_target().begin(), value.pending_target().end(), output->pending_target);
    output->fade_fraction = value.fade_fraction();
    output->blend_fraction = value.blend_fraction();
    output->first_inference_time = value.first_inference_time();
    output->fault_reason = value.fault_reason().c_str();
    output->yaw_hold_enabled = value.yaw_hold_enabled();
    output->yaw_hold_active = value.yaw_hold_active();
    output->yaw_source_valid = value.yaw_source_valid();
    output->yaw_diagnostics_committed = value.yaw_diagnostics_committed();
    output->yaw_error_rad = value.yaw_error_rad();
    output->yaw_filtered_error_rad = value.yaw_filtered_error_rad();
    output->yaw_preslew_command_rad_s = value.yaw_preslew_command_rad_s();
    output->yaw_command_rad_s = value.yaw_command_rad_s();
    output->yaw_source_age_s = value.yaw_source_age_s();
    output->yaw_committed_filtered_error_rad = value.yaw_committed_filtered_error_rad();
    output->yaw_committed_command_rad_s = value.yaw_committed_command_rad_s();
    std::copy(value.effective_commands().begin(), value.effective_commands().end(),
              output->effective_commands);
    return 1;
  }, 0);
}
}  // extern "C"
#pragma GCC visibility pop
