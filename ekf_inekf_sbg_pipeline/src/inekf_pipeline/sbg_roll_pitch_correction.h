#ifndef CPP_TESTS_SBG_ROLL_PITCH_CORRECTION_H
#define CPP_TESTS_SBG_ROLL_PITCH_CORRECTION_H

#include <memory>
#include <mutex>
#include <queue>

#include <Eigen/Dense>

#include "drift/filter/inekf/inekf.h"
#include "drift/state/robot_state.h"

namespace sbg {

struct RollPitchMeasurement {
  uint64_t seq;
  double stamp;
  double roll_rad;
  double pitch_rad;
  double std_rad;
};

using RollPitchMeasurementPtr = std::shared_ptr<RollPitchMeasurement>;
using RollPitchQueue = std::queue<RollPitchMeasurementPtr>;
using RollPitchQueuePtr = std::shared_ptr<RollPitchQueue>;

class RollPitchCorrection {
 public:
  RollPitchCorrection(RollPitchQueuePtr queue,
                      std::shared_ptr<std::mutex> mutex,
                      double correction_time_threshold);

  bool Correct(state::RobotState& state);

 private:
  RollPitchQueuePtr queue_;
  std::shared_ptr<std::mutex> mutex_;
  double correction_time_threshold_;
};

}  // namespace sbg

#endif
