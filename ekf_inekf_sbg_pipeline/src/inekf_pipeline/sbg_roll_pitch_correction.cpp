#include "sbg_roll_pitch_correction.h"

#include <cmath>

#include "drift/math/lie_group.h"

namespace sbg {
namespace {
constexpr double kPi = 3.14159265358979323846;

double wrapAngle(double angle) {
  while (angle > kPi) angle -= 2.0 * kPi;
  while (angle < -kPi) angle += 2.0 * kPi;
  return angle;
}

Eigen::Vector3d rotationToRpy(const Eigen::Matrix3d& rotation) {
  return Eigen::Vector3d(
      std::atan2(rotation(2, 1), rotation(2, 2)),
      std::asin(std::max(-1.0, std::min(1.0, -rotation(2, 0)))),
      std::atan2(rotation(1, 0), rotation(0, 0)));
}
}  // namespace

RollPitchCorrection::RollPitchCorrection(
    RollPitchQueuePtr queue,
    std::shared_ptr<std::mutex> mutex,
    double correction_time_threshold)
    : queue_(queue),
      mutex_(mutex),
      correction_time_threshold_(correction_time_threshold) {}

bool RollPitchCorrection::Correct(state::RobotState& state) {
  std::lock_guard<std::mutex> lock(*mutex_);
  if (queue_->empty()) return false;

  auto measurement = queue_->front();
  double time_difference =
      measurement->stamp - state.get_propagate_time();
  if (time_difference >= 0.0) return false;

  queue_->pop();
  while (time_difference < -correction_time_threshold_) {
    if (queue_->empty()) return false;
    measurement = queue_->front();
    queue_->pop();
    time_difference = measurement->stamp - state.get_propagate_time();
  }

  const Eigen::Matrix3d current_rotation = state.get_rotation();
  const Eigen::Vector3d rpy = rotationToRpy(current_rotation);
  const Eigen::Matrix3d target_rotation =
      (Eigen::AngleAxisd(rpy.z(), Eigen::Vector3d::UnitZ()) *
       Eigen::AngleAxisd(measurement->pitch_rad, Eigen::Vector3d::UnitY()) *
       Eigen::AngleAxisd(measurement->roll_rad, Eigen::Vector3d::UnitX()))
          .toRotationMatrix();
  const Eigen::AngleAxisd rotation_error(target_rotation * current_rotation.transpose());
  const Eigen::Vector3d residual = rotation_error.axis() * rotation_error.angle();

  Eigen::MatrixXd P = state.get_P();
  const int dimension = state.dimP();
  const int theta_dimension = state.dimTheta();
  Eigen::MatrixXd H = Eigen::MatrixXd::Zero(3, dimension);
  H.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity();
  Eigen::Matrix3d N = Eigen::Matrix3d::Zero();
  N(0, 0) = measurement->std_rad * measurement->std_rad;
  N(1, 1) = measurement->std_rad * measurement->std_rad;
  N(2, 2) = 1.0e6;
  const Eigen::MatrixXd PHT = P * H.transpose();
  const Eigen::MatrixXd K = PHT * (H * PHT + N).inverse();
  const Eigen::VectorXd delta = K * residual;

  const Eigen::MatrixXd delta_state =
      math::lie_group::Exp_SEK3(delta.head(dimension - theta_dimension));
  state.set_X(delta_state * state.get_X());

  const Eigen::MatrixXd identity =
      Eigen::MatrixXd::Identity(dimension, dimension);
  const Eigen::MatrixXd ikh = identity - K * H;
  Eigen::MatrixXd updated_covariance =
      ikh * P * ikh.transpose() + K * N * K.transpose();
  state.set_P(0.5 * (updated_covariance + updated_covariance.transpose()));
  return true;
}

}  // namespace sbg
