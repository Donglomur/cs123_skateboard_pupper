// Test-only deterministic driver for the exact published joystick adapter.
// The generated adapter differs only in its bound clock function. No private
// guard state is written. Fake controller mode changes only when an emitted
// switch request is routed, before its successful synthetic acknowledgement.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "controller_manager_msgs/srv/list_controllers.hpp"
#include "controller_manager_msgs/srv/switch_controller.hpp"
#include "sensor_msgs/msg/joy.hpp"
#include "std_msgs/msg/empty.hpp"

namespace guard_plan_clock {
double simulated_time_s = 0.0;
double now_seconds() { return simulated_time_s; }
}  // namespace guard_plan_clock

// Access exposes existing callback/transport objects without rewriting their
// behavior. Standard headers have already been included above.
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wkeyword-macro"
#endif
#define private public
#ifdef __clang__
#pragma clang diagnostic pop
#endif
#define main published_guard_main
#include GUARD_ADAPTER_SOURCE
#undef main
#undef private

namespace {
const std::string kWalk = "neural_controller_default";
const std::string kMount = "neural_controller_three_legged";
const std::string kRide = "neural_controller_student";

std::string mode(const std::string& controller) {
  if (controller.empty()) return "off";
  if (controller == kWalk) return "walk";
  if (controller == kMount) return "mount";
  if (controller == kRide) return "ride";
  throw std::runtime_error("Unexpected routed controller");
}

std::string button(const std::string& controller) {
  if (controller == kWalk) return "x";
  if (controller == kMount) return "circle";
  if (controller == kRide) return "square";
  throw std::runtime_error("Unexpected activation request");
}

void strings(const std::vector<std::string>& values) {
  std::cout << '[';
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i) std::cout << ',';
    std::cout << std::quoted(values[i]);
  }
  std::cout << ']';
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2) throw std::runtime_error("Expected minimum_seconds");
    const double minimum = std::stod(argv[1]);
    if (!std::isfinite(minimum) || minimum <= 0.0)
      throw std::runtime_error("Invalid minimum_seconds");
    rclcpp::test_parameters<bool>()["mount_guard_enabled"] = true;
    rclcpp::test_parameters<double>()["mount_guard_minimum_seconds"] = minimum;
    rclcpp::test_parameters<std::vector<long>>()["switch_button_indices"] = {0, 1, 2, 3};
    rclcpp::test_parameters<std::vector<std::string>>()["controller_names"] = {
        kWalk, kMount, "neural_controller", kRide};
    EStopController node;
    std::string active_controller;
    std::size_t routed_switches = 0, replied_lists = 0, stop_publications = 0;
    int prior_timer_bucket = -1;
    std::cout << std::setprecision(17);
    for (int tick = 0; tick <= 2288; ++tick) {
      const double time_s = tick / 52.0;
      guard_plan_clock::simulated_time_s = time_s;
      const std::string before = mode(active_controller);
      std::vector<double> confirmations;
      std::vector<std::string> confirmed_modes;
      // Poll at the first control tick at/after each 100ms timer boundary.
      // Integer arithmetic avoids accumulated floating-point scheduling drift.
      const int timer_bucket = tick * 10 / 52;
      if (timer_bucket != prior_timer_bucket) {
        node.timer_->callback();
        prior_timer_bucket = timer_bucket;
      }
      while (replied_lists < node.list_client_->requests.size()) {
        EStopController::List::Response response;
        if (!active_controller.empty())
          response.controller.push_back({active_controller, "active"});
        node.list_client_->respond(replied_lists++, response);
        confirmations.push_back(time_s);
        confirmed_modes.push_back(mode(active_controller));
      }
      const bool eligible_before_joy = node.guard_->allow_ride(time_s);
      auto joy = std::make_shared<sensor_msgs::msg::Joy>();
      joy->buttons.resize(13, 0);
      std::vector<std::string> raw;
      if (tick == 0) { joy->buttons[0] = 1; raw.push_back("x"); }
      if (tick == 364) { joy->buttons[1] = 1; raw.push_back("circle"); }
      if ((tick >= 1508 && tick <= 1533) || tick == 1560) {
        joy->buttons[3] = 1;
        raw.push_back("square");
      }
      if (tick == 2288) { joy->buttons[12] = 1; raw.push_back("stop"); }
      node.joy_sub_->callback(joy);
      std::vector<std::string> accepted;
      if (node.estop_pub_->published.size() != stop_publications) {
        accepted.push_back("stop");
        active_controller.clear();
        stop_publications = node.estop_pub_->published.size();
      }
      while (routed_switches < node.switch_client_->requests.size()) {
        const auto request = node.switch_client_->requests[routed_switches];
        if (request->activate_controllers.empty()) {
          if (accepted.empty() || accepted.back() != "stop")
            throw std::runtime_error("Deactivation lacks a preceding stop publication");
          active_controller.clear();
        } else {
          if (request->activate_controllers.size() != 1)
            throw std::runtime_error("Ambiguous activation request");
          active_controller = request->activate_controllers.front();
          accepted.push_back(button(active_controller));
        }
        // The simulated route is applied before ACK; confirmation still waits
        // for the next actual adapter timer/ListControllers callback.
        node.switch_client_->respond(routed_switches++, {true});
      }
      std::cout << "{\"tick\":" << tick << ",\"time_s\":" << time_s
                << ",\"raw_buttons\":";
      strings(raw);
      std::cout << ",\"mode_before\":" << std::quoted(before)
                << ",\"mode_after\":" << std::quoted(mode(active_controller))
                << ",\"accepted_buttons\":";
      strings(accepted);
      std::cout << ",\"list_confirmation_times\":[";
      for (std::size_t i = 0; i < confirmations.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << confirmations[i];
      }
      std::cout << "],\"list_confirmation_modes\":";
      strings(confirmed_modes);
      std::cout << ",\"ride_eligible_before_joy\":"
                << (eligible_before_joy ? "true" : "false") << "}\n";
    }
  } catch (const std::exception& error) {
    std::cerr << "Guard plan failed: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
