#include "sbg_true_heading_correction.h"

#include <cmath>

namespace sbg {

namespace {
constexpr double kDegToRad = 3.14159265358979323846 / 180.0;
constexpr double kPi = 3.14159265358979323846;

double wrapAngle(double angle) {
  while (angle > kPi) {
    angle -= 2.0 * kPi;
  }
  while (angle < -kPi) {
    angle += 2.0 * kPi;
  }
  return angle;
}
}

TrueHeadingCorrection::TrueHeadingCorrection(
    TrueHeadingQueuePtr sensor_data_buffer_ptr,
    std::shared_ptr<std::mutex> sensor_data_buffer_mutex_ptr,
    filter::inekf::ErrorType error_type,
    double default_heading_std_deg,
    double correction_time_threshold,
    double heading_offset_deg)
    : sensor_data_buffer_ptr_(sensor_data_buffer_ptr),
      sensor_data_buffer_mutex_ptr_(sensor_data_buffer_mutex_ptr),
      error_type_(error_type),
      default_heading_std_rad_(default_heading_std_deg * kDegToRad),
      correction_time_threshold_(correction_time_threshold),
      heading_offset_deg_(heading_offset_deg) {
}

double TrueHeadingCorrection::targetYawEnu(double true_heading_deg) const {
  const double heading_rad = true_heading_deg * kDegToRad;
  return wrapAngle(0.5 * kPi - heading_rad);
}

bool TrueHeadingCorrection::Correct(state::RobotState& state) {
  sensor_data_buffer_mutex_ptr_->lock();
  if (sensor_data_buffer_ptr_->empty()) {
    sensor_data_buffer_mutex_ptr_->unlock();
    return false;
  }

  TrueHeadingMeasurementPtr measured_heading = sensor_data_buffer_ptr_->front();
  double t_diff = measured_heading->stamp - state.get_propagate_time();
  if (t_diff >= 0) {
    sensor_data_buffer_mutex_ptr_->unlock();
    return false;
  }

  sensor_data_buffer_ptr_->pop();
  sensor_data_buffer_mutex_ptr_->unlock();
  while (t_diff < -correction_time_threshold_) {
    sensor_data_buffer_mutex_ptr_->lock();
    if (sensor_data_buffer_ptr_->empty()) {
      sensor_data_buffer_mutex_ptr_->unlock();
      return false;
    }
    measured_heading = sensor_data_buffer_ptr_->front();
    sensor_data_buffer_ptr_->pop();
    sensor_data_buffer_mutex_ptr_->unlock();
    t_diff = measured_heading->stamp - state.get_propagate_time();
  }

  const Eigen::Matrix3d R = state.get_rotation();
  const double current_yaw = std::atan2(R(1, 0), R(0, 0));
  const double target_yaw =
      targetYawEnu(measured_heading->true_heading_deg + heading_offset_deg_);
  const double yaw_residual = wrapAngle(target_yaw - current_yaw);
  const double sigma =
      measured_heading->heading_accuracy_deg > 0.0
          ? measured_heading->heading_accuracy_deg * kDegToRad
          : default_heading_std_rad_;

  Eigen::MatrixXd P = state.get_P();
  const int dim_p = state.dimP();
  const int dim_theta = state.dimTheta();
  Eigen::MatrixXd H = Eigen::MatrixXd::Zero(1, dim_p);
  H(0, 2) = 1.0;
  const double measurement_variance = sigma * sigma;
  Eigen::MatrixXd N(1, 1);
  N(0, 0) = measurement_variance;
  const Eigen::MatrixXd PHT = P * H.transpose();
  const Eigen::MatrixXd S = H * PHT + N;
  const Eigen::MatrixXd K = PHT * S.inverse();
  const Eigen::VectorXd delta = K * Eigen::VectorXd::Constant(1, yaw_residual);

  const Eigen::MatrixXd dX =
      math::lie_group::Exp_SEK3(delta.head(dim_p - dim_theta));
  state.set_X(dX * state.get_X());
  // Bias means remain fixed when enable_imu_bias_update is false.

  const Eigen::MatrixXd I = Eigen::MatrixXd::Identity(dim_p, dim_p);
  const Eigen::MatrixXd IKH = I - K * H;
  Eigen::MatrixXd P_new = IKH * P * IKH.transpose() + K * N * K.transpose();
  P_new = 0.5 * (P_new + P_new.transpose());
  state.set_P(P_new);

  return true;
}

}  // namespace sbg
