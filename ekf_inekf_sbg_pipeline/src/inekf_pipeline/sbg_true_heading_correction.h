#ifndef CPP_TESTS_SBG_TRUE_HEADING_CORRECTION_H
#define CPP_TESTS_SBG_TRUE_HEADING_CORRECTION_H

#include <memory>
#include <mutex>
#include <queue>

#include <Eigen/Dense>

#include "drift/filter/inekf/inekf.h"
#include "drift/state/robot_state.h"

namespace sbg {

struct TrueHeadingMeasurement {
  uint64_t seq;
  double stamp;
  double true_heading_deg;
  double heading_accuracy_deg;
};

using TrueHeadingMeasurementPtr = std::shared_ptr<TrueHeadingMeasurement>;
using TrueHeadingQueue = std::queue<TrueHeadingMeasurementPtr>;
using TrueHeadingQueuePtr = std::shared_ptr<TrueHeadingQueue>;

class TrueHeadingCorrection {
 public:
  TrueHeadingCorrection(
      TrueHeadingQueuePtr sensor_data_buffer_ptr,
      std::shared_ptr<std::mutex> sensor_data_buffer_mutex_ptr,
      filter::inekf::ErrorType error_type,
      double default_heading_std_deg,
      double correction_time_threshold,
      double heading_offset_deg = 0.0);

  bool Correct(state::RobotState& state);

 private:
  double targetYawEnu(double true_heading_deg) const;

  TrueHeadingQueuePtr sensor_data_buffer_ptr_;
  std::shared_ptr<std::mutex> sensor_data_buffer_mutex_ptr_;
  filter::inekf::ErrorType error_type_;
  double default_heading_std_rad_;
  double correction_time_threshold_;
  double heading_offset_deg_;
};

}  // namespace sbg

#endif
