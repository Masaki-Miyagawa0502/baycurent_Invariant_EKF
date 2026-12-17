#include <algorithm>
#include <cmath>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <limits>

#include <Eigen/Dense>

#include "drift/filter/inekf/correction/position_correction.h"
#include "drift/filter/inekf/propagation/imu_propagation.h"
#include "drift/measurement/imu.h"
#include "drift/measurement/odom.h"
#include "drift/state/robot_state.h"
#include "drift/utils/type_def.h"
#include "sbg_true_heading_correction.h"
#include "sbg_roll_pitch_correction.h"
#include "yaml-cpp/yaml.h"

namespace {
constexpr double kPi = 3.14159265358979323846;
constexpr double kDegToRad = kPi / 180.0;
// Use the same stationary time window when IMU input is resampled.
constexpr double kInitialGravityDurationS = 1.25;

struct ImuRow {
  uint64_t seq;
  double stamp;
  double wx;
  double wy;
  double wz;
  double ax;
  double ay;
  double az;
};

struct OdomRow {
  uint64_t seq;
  double stamp;
  double x;
  double y;
  double z;
  double std_x;
  double std_y;
  double std_z;
};

struct HeadingRow {
  uint64_t seq;
  double stamp;
  double true_heading_deg;
  double heading_acc_deg;
};

struct InitialStateRow {
  double stamp;
  Eigen::Vector3d position;
  Eigen::Vector3d velocity;
  Eigen::Quaterniond rotation;
};

struct RollPitchRow {
  uint64_t seq;
  double stamp;
  double roll_rad;
  double pitch_rad;
  double std_rad;
};

struct LstmCorrectionRow {
  double stamp;
  Eigen::Vector3d position_delta;
  Eigen::Vector3d velocity_delta;
  bool body_frd;
};

struct FusedCorrections {
  std::vector<OdomRow> gnss;
  std::vector<LstmCorrectionRow> lstm;
};

struct OracleYawRow { double stamp; double yaw_rad; };
struct OracleAttitudeRow {
  double stamp;
  Eigen::Quaterniond rotation;
};

std::vector<std::string> split_csv_line(const std::string& line);

std::vector<OracleYawRow> read_oracle_yaw_csv(const std::string& path) {
  std::ifstream input(path);
  if (!input) throw std::runtime_error("Failed to open oracle yaw CSV: " + path);
  std::string line;
  std::getline(input, line);
  if (!line.empty() && line.back() == '\r') line.pop_back();
  if (line != "stamp,yaw_enu_rad")
    throw std::runtime_error("Oracle yaw CSV header must be stamp,yaw_enu_rad");
  std::vector<OracleYawRow> rows;
  while (std::getline(input, line)) {
    if (line.empty()) continue;
    const auto fields = split_csv_line(line);
    if (fields.size() != 2) throw std::runtime_error("Invalid oracle yaw row");
    const OracleYawRow row{std::stod(fields[0]), std::stod(fields[1])};
    if (!std::isfinite(row.stamp) || !std::isfinite(row.yaw_rad) ||
        (!rows.empty() && row.stamp <= rows.back().stamp))
      throw std::runtime_error("Oracle yaw stamps must be finite and increasing");
    rows.push_back(row);
  }
  if (rows.size() < 2) throw std::runtime_error("Oracle yaw CSV needs >=2 rows");
  return rows;
}

std::vector<OracleAttitudeRow> read_oracle_attitude_csv(const std::string& path) {
  std::ifstream input(path);
  if (!input) throw std::runtime_error("Failed to open oracle attitude CSV: " + path);
  std::string line;
  std::getline(input, line);
  if (!line.empty() && line.back() == '\r') line.pop_back();
  if (line != "stamp,qw,qx,qy,qz")
    throw std::runtime_error("Oracle attitude CSV header must be stamp,qw,qx,qy,qz");
  std::vector<OracleAttitudeRow> rows;
  while (std::getline(input, line)) {
    if (line.empty()) continue;
    const auto fields = split_csv_line(line);
    if (fields.size() != 5) throw std::runtime_error("Invalid oracle attitude row");
    OracleAttitudeRow row{std::stod(fields[0]),
                          Eigen::Quaterniond(std::stod(fields[1]), std::stod(fields[2]),
                                             std::stod(fields[3]), std::stod(fields[4]))};
    const double norm = row.rotation.norm();
    if (!std::isfinite(row.stamp) || !row.rotation.coeffs().allFinite() ||
        std::abs(norm - 1.0) > 1e-4 ||
        (!rows.empty() && row.stamp <= rows.back().stamp))
      throw std::runtime_error("Oracle attitude rows must be unit quaternions and increasing");
    row.rotation.normalize();
    rows.push_back(row);
  }
  if (rows.size() < 2) throw std::runtime_error("Oracle attitude CSV needs >=2 rows");
  return rows;
}

std::vector<std::string> split_csv_line(const std::string& line) {
  std::vector<std::string> fields;
  std::stringstream stream(line);
  std::string field;
  while (std::getline(stream, field, ',')) {
    fields.push_back(field);
  }
  return fields;
}

std::vector<ImuRow> read_imu_csv(const std::string& path) {
  std::ifstream input(path);
  if (!input.is_open()) {
    throw std::runtime_error("Failed to open IMU CSV: " + path);
  }
  std::vector<ImuRow> rows;
  std::string line;
  std::getline(input, line);
  while (std::getline(input, line)) {
    if (line.empty()) {
      continue;
    }
    const auto fields = split_csv_line(line);
    rows.push_back({
        static_cast<uint64_t>(std::stoull(fields[0])),
        std::stod(fields[1]),
        std::stod(fields[2]),
        std::stod(fields[3]),
        std::stod(fields[4]),
        std::stod(fields[5]),
        std::stod(fields[6]),
        std::stod(fields[7]),
    });
  }
  return rows;
}

InitialStateRow read_initial_state_csv(const std::string& path) {
  std::ifstream input(path);
  if (!input.is_open()) {
    throw std::runtime_error("Failed to open initial state CSV: " + path);
  }
  std::string line;
  std::getline(input, line);
  if (!line.empty() && line.back() == '\r') line.pop_back();
  if (line != "stamp,x,y,z,vx,vy,vz,qw,qx,qy,qz" ||
      !std::getline(input, line)) {
    throw std::runtime_error("Unexpected initial state CSV format");
  }
  const auto fields = split_csv_line(line);
  if (fields.size() != 11) {
    throw std::runtime_error("Initial state row must have 11 columns");
  }
  InitialStateRow row{std::stod(fields[0]),
                      Eigen::Vector3d(std::stod(fields[1]), std::stod(fields[2]),
                                      std::stod(fields[3])),
                      Eigen::Vector3d(std::stod(fields[4]), std::stod(fields[5]),
                                      std::stod(fields[6])),
                      Eigen::Quaterniond(std::stod(fields[7]), std::stod(fields[8]),
                                         std::stod(fields[9]), std::stod(fields[10]))};
  if (!std::isfinite(row.stamp) || !row.position.allFinite() ||
      !row.velocity.allFinite() || !row.rotation.coeffs().allFinite() ||
      row.rotation.norm() < 1e-12) {
    throw std::runtime_error("Invalid initial state values");
  }
  return row;
}

std::vector<OdomRow> read_odom_csv(const std::string& path) {
  std::ifstream input(path);
  if (!input.is_open()) {
    throw std::runtime_error("Failed to open odom CSV: " + path);
  }
  std::vector<OdomRow> rows;
  std::string line;
  std::getline(input, line);
  while (std::getline(input, line)) {
    if (line.empty()) {
      continue;
    }
    const auto fields = split_csv_line(line);
    const double fallback_std = std::numeric_limits<double>::quiet_NaN();
    rows.push_back({
        static_cast<uint64_t>(std::stoull(fields[0])),
        std::stod(fields[1]),
        std::stod(fields[2]),
        std::stod(fields[3]),
        std::stod(fields[4]),
        fields.size() > 5 ? std::stod(fields[5]) : fallback_std,
        fields.size() > 6 ? std::stod(fields[6]) : fallback_std,
        fields.size() > 7 ? std::stod(fields[7]) : fallback_std,
    });
  }
  return rows;
}

FusedCorrections read_fused_corrections_csv(const std::string& path) {
  std::ifstream input(path);
  if (!input.is_open()) {
    throw std::runtime_error("Failed to open fused corrections CSV: " + path);
  }
  std::string line;
  std::getline(input, line);
  if (!line.empty() && line.back() == '\r') line.pop_back();
  if (line != "source,stamp,seq,x,y,z,std_x,std_y,std_z,"
              "dp_e,dp_n,dp_u,dv_e,dv_n,dv_u") {
    throw std::runtime_error("Unexpected fused corrections CSV header");
  }
  FusedCorrections result;
  double previous_stamp = -std::numeric_limits<double>::infinity();
  while (std::getline(input, line)) {
    if (line.empty()) continue;
    const auto fields = split_csv_line(line);
    if (fields.size() != 15) {
      throw std::runtime_error("Fused correction row must have 15 columns");
    }
    const double stamp = std::stod(fields[1]);
    if (!std::isfinite(stamp) || stamp <= previous_stamp) {
      throw std::runtime_error("Fused correction stamps must increase");
    }
    previous_stamp = stamp;
    if (fields[0] == "GNSS") {
      const OdomRow row{static_cast<uint64_t>(std::stoull(fields[2])), stamp,
                        std::stod(fields[3]), std::stod(fields[4]),
                        std::stod(fields[5]), std::stod(fields[6]),
                        std::stod(fields[7]), std::stod(fields[8])};
      if (!std::isfinite(row.x) || !std::isfinite(row.y) ||
          !std::isfinite(row.z) || !std::isfinite(row.std_x) ||
          !std::isfinite(row.std_y) || !std::isfinite(row.std_z) ||
          row.std_x <= 0 || row.std_y <= 0 || row.std_z <= 0) {
        throw std::runtime_error("Non-finite GNSS fused correction");
      }
      result.gnss.push_back(row);
    } else if (fields[0] == "LSTM" || fields[0] == "LSTM_FRD") {
      const Eigen::Vector3d dp(std::stod(fields[9]), std::stod(fields[10]),
                               std::stod(fields[11]));
      const Eigen::Vector3d dv(std::stod(fields[12]), std::stod(fields[13]),
                               std::stod(fields[14]));
      if (!dp.allFinite() || !dv.allFinite()) {
        throw std::runtime_error("Non-finite LSTM fused correction");
      }
      result.lstm.push_back({stamp, dp, dv, fields[0] == "LSTM_FRD"});
    } else {
      throw std::runtime_error("Unknown fused correction source: " + fields[0]);
    }
  }
  return result;
}

std::vector<HeadingRow> read_heading_csv(const std::string& path) {
  std::ifstream input(path);
  if (!input.is_open()) {
    throw std::runtime_error("Failed to open heading CSV: " + path);
  }
  std::vector<HeadingRow> rows;
  std::string line;
  std::getline(input, line);
  while (std::getline(input, line)) {
    if (line.empty()) {
      continue;
    }
    const auto fields = split_csv_line(line);
    rows.push_back({
        static_cast<uint64_t>(std::stoull(fields[0])),
        std::stod(fields[1]),
        std::stod(fields[2]),
        std::stod(fields[3]),
    });
  }
  return rows;
}

std::vector<RollPitchRow> read_roll_pitch_csv(const std::string& path) {
  std::ifstream input(path);
  if (!input.is_open()) throw std::runtime_error("Failed to open roll/pitch CSV: " + path);
  std::vector<RollPitchRow> rows;
  std::string line;
  std::getline(input, line);
  while (std::getline(input, line)) {
    if (line.empty()) continue;
    const auto fields = split_csv_line(line);
    rows.push_back({static_cast<uint64_t>(std::stoull(fields[0])),
                    std::stod(fields[1]), std::stod(fields[2]),
                    std::stod(fields[3]), std::stod(fields[4])});
  }
  return rows;
}

bool finite_state(const state::RobotState& state) {
  return state.get_X().allFinite() && state.get_P().allFinite() &&
         state.get_theta().allFinite();
}

double wrap_angle(double angle) {
  while (angle > kPi) {
    angle -= 2.0 * kPi;
  }
  while (angle < -kPi) {
    angle += 2.0 * kPi;
  }
  return angle;
}

double oracle_yaw_at(const std::vector<OracleYawRow>& rows, double stamp) {
  if (stamp < rows.front().stamp || stamp > rows.back().stamp)
    throw std::runtime_error("Oracle yaw does not cover requested stamp");
  const auto upper = std::lower_bound(rows.begin(), rows.end(), stamp,
      [](const OracleYawRow& row, double t) { return row.stamp < t; });
  if (upper == rows.begin()) return upper->yaw_rad;
  if (upper == rows.end()) return rows.back().yaw_rad;
  const auto& lower = *(upper - 1);
  const double fraction = (stamp - lower.stamp) / (upper->stamp - lower.stamp);
  return wrap_angle(lower.yaw_rad +
                    fraction * wrap_angle(upper->yaw_rad - lower.yaw_rad));
}

Eigen::Quaterniond oracle_attitude_at(const std::vector<OracleAttitudeRow>& rows,
                                      double stamp) {
  if (stamp < rows.front().stamp || stamp > rows.back().stamp)
    throw std::runtime_error("Oracle attitude does not cover requested stamp");
  const auto upper = std::lower_bound(rows.begin(), rows.end(), stamp,
      [](const OracleAttitudeRow& row, double t) { return row.stamp < t; });
  if (upper == rows.begin()) return upper->rotation;
  if (upper == rows.end()) return rows.back().rotation;
  const auto& lower = *(upper - 1);
  const double fraction = (stamp - lower.stamp) / (upper->stamp - lower.stamp);
  return lower.rotation.slerp(fraction, upper->rotation).normalized();
}

void set_oracle_yaw(state::RobotState& state, double yaw) {
  const Eigen::Matrix3d rotation = state.get_rotation();
  const double current = std::atan2(rotation(1, 0), rotation(0, 0));
  state.set_rotation(Eigen::AngleAxisd(wrap_angle(yaw - current),
      Eigen::Vector3d::UnitZ()).toRotationMatrix() * rotation);
}

Eigen::Matrix3d rotation_from_quaternion_config(const YAML::Node& config) {
  const auto values =
      config["settings"]["rotation_imu2body"]
          ? config["settings"]["rotation_imu2body"].as<std::vector<double>>()
          : std::vector<double>({1.0, 0.0, 0.0, 0.0});
  if (values.size() != 4) {
    throw std::runtime_error("rotation_imu2body must contain four values");
  }
  return Eigen::Quaterniond(values[0], values[1], values[2], values[3])
      .normalized()
      .toRotationMatrix();
}

Eigen::Vector3d accel_bias_from_config(const YAML::Node& config) {
  const auto values =
      config["priors"]["accelerometer_bias"]
          ? config["priors"]["accelerometer_bias"].as<std::vector<double>>()
          : std::vector<double>({0.0, 0.0, 0.0});
  if (values.size() != 3) {
    throw std::runtime_error("accelerometer_bias must contain three values");
  }
  return Eigen::Vector3d(values[0], values[1], values[2]);
}

bool estimate_roll_pitch_from_static_imu(const std::vector<ImuRow>& rows,
                                         double start_time,
                                         const std::string& imu_config,
                                         double& roll,
                                         double& pitch) {
  const YAML::Node config = YAML::LoadFile(imu_config);
  const Eigen::Matrix3d rotation_imu_to_body =
      rotation_from_quaternion_config(config);
  const Eigen::Vector3d accel_bias = accel_bias_from_config(config);

  Eigen::Vector3d mean_accel = Eigen::Vector3d::Zero();
  std::size_t count = 0;
  double first_stamp = std::numeric_limits<double>::quiet_NaN();
  for (const auto& row : rows) {
    if (row.stamp < start_time) {
      continue;
    }
    if (!std::isfinite(first_stamp)) {
      first_stamp = row.stamp;
    }
    if (row.stamp - first_stamp >= kInitialGravityDurationS - 1e-9) {
      break;
    }
    const Eigen::Vector3d accel_imu(row.ax, row.ay, row.az);
    mean_accel += rotation_imu_to_body * accel_imu - accel_bias;
    ++count;
  }

  if (count == 0 || mean_accel.norm() < 1e-6) {
    return false;
  }

  mean_accel /= static_cast<double>(count);
  const Eigen::Vector3d gravity_body = mean_accel.normalized();
  roll = std::atan2(gravity_body.y(), gravity_body.z());
  pitch = std::atan2(
      -gravity_body.x(),
      std::sqrt(gravity_body.y() * gravity_body.y() +
                gravity_body.z() * gravity_body.z()));
  return true;
}

void initialize_roll_pitch_preserving_yaw(state::RobotState& state,
                                          double roll,
                                          double pitch) {
  const Eigen::Matrix3d current_rotation = state.get_rotation();
  const double yaw =
      std::atan2(current_rotation(1, 0), current_rotation(0, 0));
  const Eigen::Matrix3d initialized_rotation =
      (Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()) *
       Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY()) *
       Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX()))
          .toRotationMatrix();
  state.set_rotation(initialized_rotation);
}

const HeadingRow* nearest_heading_row(const std::vector<HeadingRow>& rows,
                                      double stamp,
                                      double max_dt) {
  const HeadingRow* best = nullptr;
  double best_dt = std::numeric_limits<double>::infinity();
  for (const auto& row : rows) {
    const double dt = std::abs(row.stamp - stamp);
    if (dt < best_dt) {
      best = &row;
      best_dt = dt;
    }
  }
  return best_dt <= max_dt ? best : nullptr;
}

void initialize_yaw_from_heading(state::RobotState& state,
                                 const HeadingRow& heading,
                                 double heading_offset_deg) {
  const double vehicle_heading_rad =
      (heading.true_heading_deg + heading_offset_deg) * kDegToRad;
  const double target_yaw = 0.5 * kPi - vehicle_heading_rad;
  const Eigen::Matrix3d current_rotation = state.get_rotation();
  const double current_yaw =
      std::atan2(current_rotation(1, 0), current_rotation(0, 0));
  const double yaw_delta = wrap_angle(target_yaw - current_yaw);
  const Eigen::AngleAxisd yaw_update(yaw_delta, Eigen::Vector3d::UnitZ());
  state.set_rotation(yaw_update.toRotationMatrix() * current_rotation);
}

void write_state_row(std::ofstream& output, const state::RobotState& state,
                     uint64_t index, double output_stamp, bool propagated,
                     bool corrected) {
  const Eigen::Vector3d position = state.get_world_position();
  const Eigen::Vector3d velocity = state.get_world_velocity();
  const Eigen::Quaterniond quat(state.get_world_rotation());
  output << index << "," << std::setprecision(17) << output_stamp << ","
         << position.x() << "," << position.y() << "," << position.z() << ","
         << velocity.x() << "," << velocity.y() << "," << velocity.z() << ","
         << quat.w() << "," << quat.x() << "," << quat.y() << "," << quat.z()
         << ","
         << (propagated ? 1 : 0) << "," << (corrected ? 1 : 0) << "\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 6) {
    std::cerr << "Usage: drift_inekf_full_sample <imu.csv> <odom.csv> "
                 "<imu_config.yaml> <position_config.yaml> <state_output.csv> "
                 "[heading.csv heading_config.yaml] [--initial-heading csv config] "
                 "[--disable-position] [--output-rate-hz hz] "
                 "[--roll-pitch-csv csv] [--initial-state-csv csv] "
                 "[--diagnostics-csv csv] "
                 "[--imu-shadow-csv csv --gnss-teacher-csv csv] "
                 "[--fused-corrections-csv csv] "
                 "[--oracle-yaw-csv csv --oracle-yaw-start-s s --oracle-yaw-end-s s] "
                 "[--oracle-attitude-csv csv --oracle-attitude-start-s s "
                 "--oracle-attitude-end-s s]\n";
    return 2;
  }

  const auto imu_rows = read_imu_csv(argv[1]);
  auto odom_rows = read_odom_csv(argv[2]);
  const std::string imu_config = argv[3];
  const std::string position_config = argv[4];
  const std::string state_output = argv[5];
  bool use_position = true;
  double start_time = -std::numeric_limits<double>::infinity();
  double output_rate_hz = 30.0;
  std::string heading_csv;
  std::string heading_config;
  std::string initial_heading_csv;
  std::string initial_heading_config;
  std::string roll_pitch_csv;
  std::string initial_state_csv;
  std::string diagnostics_csv;
  std::string imu_shadow_csv;
  std::string gnss_teacher_csv;
  std::string fused_corrections_csv;
  std::string oracle_yaw_csv;
  std::string oracle_attitude_csv;
  double oracle_yaw_start_s = std::numeric_limits<double>::quiet_NaN();
  double oracle_yaw_end_s = std::numeric_limits<double>::quiet_NaN();
  double oracle_attitude_start_s = std::numeric_limits<double>::quiet_NaN();
  double oracle_attitude_end_s = std::numeric_limits<double>::quiet_NaN();
  for (int index = 6; index < argc; ++index) {
    const std::string arg = argv[index];
    if (arg == "--disable-position") {
      use_position = false;
    } else if (arg == "--start-time" && index + 1 < argc) {
      start_time = std::stod(argv[++index]);
    } else if (arg == "--output-rate-hz" && index + 1 < argc) {
      output_rate_hz = std::stod(argv[++index]);
    } else if (arg == "--roll-pitch-csv" && index + 1 < argc) {
      roll_pitch_csv = argv[++index];
    } else if (arg == "--initial-state-csv" && index + 1 < argc) {
      initial_state_csv = argv[++index];
    } else if (arg == "--diagnostics-csv" && index + 1 < argc) {
      diagnostics_csv = argv[++index];
    } else if (arg == "--imu-shadow-csv" && index + 1 < argc) {
      imu_shadow_csv = argv[++index];
    } else if (arg == "--gnss-teacher-csv" && index + 1 < argc) {
      gnss_teacher_csv = argv[++index];
    } else if (arg == "--fused-corrections-csv" && index + 1 < argc) {
      fused_corrections_csv = argv[++index];
    } else if (arg == "--oracle-yaw-csv" && index + 1 < argc) {
      oracle_yaw_csv = argv[++index];
    } else if (arg == "--oracle-yaw-start-s" && index + 1 < argc) {
      oracle_yaw_start_s = std::stod(argv[++index]);
    } else if (arg == "--oracle-yaw-end-s" && index + 1 < argc) {
      oracle_yaw_end_s = std::stod(argv[++index]);
    } else if (arg == "--oracle-attitude-csv" && index + 1 < argc) {
      oracle_attitude_csv = argv[++index];
    } else if (arg == "--oracle-attitude-start-s" && index + 1 < argc) {
      oracle_attitude_start_s = std::stod(argv[++index]);
    } else if (arg == "--oracle-attitude-end-s" && index + 1 < argc) {
      oracle_attitude_end_s = std::stod(argv[++index]);
    } else if (arg == "--initial-heading" && index + 2 < argc) {
      initial_heading_csv = argv[++index];
      initial_heading_config = argv[++index];
    } else if (arg.rfind("--", 0) == 0) {
      std::cerr << "Unknown option: " << arg << "\n";
      return 2;
    } else if (heading_csv.empty() && index + 1 < argc) {
      heading_csv = arg;
      heading_config = argv[++index];
    } else {
      std::cerr << "Unexpected argument: " << arg << "\n";
      return 2;
    }
  }
  const bool use_heading = !heading_csv.empty();
  if ((!oracle_yaw_csv.empty()) !=
          (std::isfinite(oracle_yaw_start_s) &&
           std::isfinite(oracle_yaw_end_s) &&
           oracle_yaw_start_s < oracle_yaw_end_s)) {
    std::cerr << "Oracle yaw requires CSV and a valid [start,end) interval.\n";
    return 2;
  }
  const auto oracle_yaw_rows = oracle_yaw_csv.empty()
      ? std::vector<OracleYawRow>{} : read_oracle_yaw_csv(oracle_yaw_csv);
  if ((!oracle_attitude_csv.empty()) !=
          (std::isfinite(oracle_attitude_start_s) &&
           std::isfinite(oracle_attitude_end_s) &&
           oracle_attitude_start_s < oracle_attitude_end_s)) {
    std::cerr << "Oracle attitude requires CSV and a valid [start,end) interval.\n";
    return 2;
  }
  if (!oracle_attitude_csv.empty() && !oracle_yaw_csv.empty()) {
    std::cerr << "Yaw-only and full-attitude oracle modes are exclusive.\n";
    return 2;
  }
  const auto oracle_attitude_rows = oracle_attitude_csv.empty()
      ? std::vector<OracleAttitudeRow>{} : read_oracle_attitude_csv(oracle_attitude_csv);
  const bool use_roll_pitch = !roll_pitch_csv.empty();
  const bool trace_teacher = !imu_shadow_csv.empty() && !gnss_teacher_csv.empty();
  if (imu_shadow_csv.empty() != gnss_teacher_csv.empty()) {
    std::cerr << "Both IMU shadow and GNSS teacher paths are required.\n";
    return 2;
  }
  std::vector<LstmCorrectionRow> lstm_rows;
  if (!fused_corrections_csv.empty()) {
    const auto fused = read_fused_corrections_csv(fused_corrections_csv);
    if (fused.gnss.size() != odom_rows.size()) {
      std::cerr << "Fused GNSS row count differs from GNSS input.\n";
      return 2;
    }
    for (size_t i = 0; i < odom_rows.size(); ++i) {
      const auto& a = fused.gnss[i];
      const auto& b = odom_rows[i];
      if (a.seq != b.seq || std::abs(a.stamp - b.stamp) > 1e-8 ||
          std::abs(a.x - b.x) > 1e-8 || std::abs(a.y - b.y) > 1e-8 ||
          std::abs(a.z - b.z) > 1e-8 ||
          std::abs(a.std_x - b.std_x) > 1e-8 ||
          std::abs(a.std_y - b.std_y) > 1e-8 ||
          std::abs(a.std_z - b.std_z) > 1e-8) {
        std::cerr << "Fused GNSS rows differ from GNSS input.\n";
        return 2;
      }
    }
    odom_rows = fused.gnss;
    lstm_rows = fused.lstm;
  }
  std::vector<RollPitchRow> roll_pitch_rows;
  if (use_roll_pitch) roll_pitch_rows = read_roll_pitch_csv(roll_pitch_csv);
  std::vector<HeadingRow> heading_rows;
  double heading_std = 0.2;
  double heading_time_threshold = 0.3;
  double heading_offset = 0.0;
  if (use_heading) {
    heading_rows = read_heading_csv(heading_csv);
    YAML::Node heading_config_node = YAML::LoadFile(heading_config);
    heading_std =
        heading_config_node["noises"]["heading_std_deg"]
            ? heading_config_node["noises"]["heading_std_deg"].as<double>()
            : 0.2;
    heading_time_threshold =
        heading_config_node["settings"]["correction_time_threshold"]
            ? heading_config_node["settings"]["correction_time_threshold"].as<double>()
            : 0.3;
    heading_offset =
        heading_config_node["settings"]["heading_offset_deg"]
            ? heading_config_node["settings"]["heading_offset_deg"].as<double>()
            : 0.0;
  }

  std::vector<HeadingRow> initial_heading_rows;
  double initial_heading_offset = heading_offset;
  double initial_heading_default_std = heading_std;
  if (!initial_heading_csv.empty()) {
    initial_heading_rows = read_heading_csv(initial_heading_csv);
    const YAML::Node initial_heading_config_node =
        YAML::LoadFile(initial_heading_config);
    initial_heading_offset =
        initial_heading_config_node["settings"]["heading_offset_deg"]
            ? initial_heading_config_node["settings"]["heading_offset_deg"].as<double>()
            : 0.0;
    initial_heading_default_std =
        initial_heading_config_node["noises"]["heading_std_deg"]
            ? initial_heading_config_node["noises"]["heading_std_deg"].as<double>()
            : 0.2;
  }

  auto imu_queue = std::make_shared<IMUQueue>();
  auto shadow_imu_queue = std::make_shared<IMUQueue>();
  auto odom_queue = std::make_shared<OdomQueue>();
  auto heading_queue = std::make_shared<sbg::TrueHeadingQueue>();
  auto roll_pitch_queue = std::make_shared<sbg::RollPitchQueue>();
  auto imu_mutex = std::make_shared<std::mutex>();
  auto shadow_imu_mutex = std::make_shared<std::mutex>();
  auto odom_mutex = std::make_shared<std::mutex>();
  auto heading_mutex = std::make_shared<std::mutex>();
  auto roll_pitch_mutex = std::make_shared<std::mutex>();

  double first_imu_stamp = std::numeric_limits<double>::infinity();
  for (const auto& row : imu_rows) {
    if (row.stamp >= start_time) {
      first_imu_stamp = row.stamp;
      break;
    }
  }
  if (!std::isfinite(first_imu_stamp)) {
    std::cerr << "No IMU rows remain after start-time filtering.\n";
    return 1;
  }

  for (const auto& row : imu_rows) {
    if (row.stamp < start_time) {
      continue;
    }
    auto imu = std::make_shared<measurement::ImuMeasurement<double>>();
    imu->set_header(row.seq, row.stamp, "sbg_imu");
    imu->set_quaternion(1.0, 0.0, 0.0, 0.0);
    imu->set_angular_velocity(row.wx, row.wy, row.wz);
    imu->set_lin_acc(row.ax, row.ay, row.az);
    imu_queue->push(imu);
    if (trace_teacher) shadow_imu_queue->push(imu);
  }

  for (const auto& row : odom_rows) {
    if (row.stamp < first_imu_stamp - 1e-6) {
      continue;
    }
    Eigen::Vector3d translation(row.x, row.y, row.z);
    Eigen::Quaterniond rotation(1.0, 0.0, 0.0, 0.0);
    auto odom = std::make_shared<measurement::OdomMeasurement>(
        translation, rotation, row.seq, row.stamp, "map");
    if (std::isfinite(row.std_x) && std::isfinite(row.std_y) &&
        std::isfinite(row.std_z) && row.std_x > 0.0 && row.std_y > 0.0 &&
        row.std_z > 0.0) {
      Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
      covariance(0, 0) = row.std_x * row.std_x;
      covariance(1, 1) = row.std_y * row.std_y;
      covariance(2, 2) = row.std_z * row.std_z;
      odom->set_position_covariance(covariance);
    }
    odom_queue->push(odom);
  }

  if (use_heading) {
    for (const auto& row : heading_rows) {
      if (row.stamp < first_imu_stamp - 1e-6) {
        continue;
      }
      auto heading = std::make_shared<sbg::TrueHeadingMeasurement>();
      heading->seq = row.seq;
      heading->stamp = row.stamp;
      heading->true_heading_deg = row.true_heading_deg;
      heading->heading_accuracy_deg = row.heading_acc_deg;
      heading_queue->push(heading);
    }
  }

  if (use_roll_pitch) {
    for (const auto& row : roll_pitch_rows) {
      if (row.stamp < first_imu_stamp - 1e-6) continue;
      auto measurement = std::make_shared<sbg::RollPitchMeasurement>();
      measurement->seq = row.seq;
      measurement->stamp = row.stamp;
      measurement->roll_rad = row.roll_rad;
      measurement->pitch_rad = row.pitch_rad;
      measurement->std_rad = row.std_rad;
      roll_pitch_queue->push(measurement);
    }
  }

  state::RobotState robot_state;
  filter::inekf::ImuPropagation propagation(
      imu_queue, imu_mutex, filter::inekf::RightInvariant, imu_config);
  std::unique_ptr<filter::inekf::ImuPropagation> shadow_propagation;
  state::RobotState shadow_state;
  if (trace_teacher) {
    shadow_propagation = std::make_unique<filter::inekf::ImuPropagation>(
        shadow_imu_queue, shadow_imu_mutex, filter::inekf::RightInvariant,
        imu_config);
  }
  filter::inekf::PositionCorrection correction(
      odom_queue, odom_mutex, filter::inekf::RightInvariant, position_config);
  std::unique_ptr<sbg::TrueHeadingCorrection> heading_correction;
  if (use_heading) {
    heading_correction = std::make_unique<sbg::TrueHeadingCorrection>(
        heading_queue, heading_mutex, filter::inekf::RightInvariant,
        heading_std, heading_time_threshold, heading_offset);
  }
  std::unique_ptr<sbg::RollPitchCorrection> roll_pitch_correction;
  if (use_roll_pitch) {
    roll_pitch_correction = std::make_unique<sbg::RollPitchCorrection>(
        roll_pitch_queue, roll_pitch_mutex, 0.3);
  }

  if (!propagation.set_initial_state(robot_state)) {
    std::cerr << "Failed to initialize state from IMU queue.\n";
    return 1;
  }
  if (trace_teacher && !shadow_propagation->set_initial_state(shadow_state)) {
    std::cerr << "Failed to initialize IMU shadow state.\n";
    return 1;
  }
  robot_state.set_position(Eigen::Vector3d::Zero());
  robot_state.set_velocity(Eigen::Vector3d::Zero());
  // Common roll/pitch initialization from static IMU.
  double initial_roll = 0.0;
  double initial_pitch = 0.0;
  if (initial_state_csv.empty() && estimate_roll_pitch_from_static_imu(
          imu_rows, start_time, imu_config, initial_roll, initial_pitch)) {
    initialize_roll_pitch_preserving_yaw(robot_state, initial_roll,
                                         initial_pitch);
    std::cout << "Initial roll/pitch from static IMU: "
              << initial_roll / kDegToRad << " deg, "
              << initial_pitch / kDegToRad << " deg\n";
  }
  if (!initial_state_csv.empty()) {
    const InitialStateRow initial = read_initial_state_csv(initial_state_csv);
    if (initial.stamp > first_imu_stamp + 1e-6 ||
        first_imu_stamp - initial.stamp > 0.1) {
      throw std::runtime_error("Initial state must precede first IMU by <= 0.1 s");
    }
    robot_state.set_position(initial.position);
    robot_state.set_velocity(initial.velocity);
    robot_state.set_rotation(initial.rotation.normalized().toRotationMatrix());
    std::cout << "Initial position/velocity/orientation from state CSV: "
              << initial.stamp << " s\n";
  }
  double initial_heading_std_deg = std::numeric_limits<double>::quiet_NaN();
  const HeadingRow* initial_heading_used = nullptr;
  if (!initial_heading_rows.empty()) {
    const HeadingRow* initial_heading =
        nearest_heading_row(initial_heading_rows, first_imu_stamp, 0.3);
    if (initial_heading != nullptr) {
      initial_heading_used = initial_heading;
      initialize_yaw_from_heading(
          robot_state, *initial_heading, initial_heading_offset);
      initial_heading_std_deg =
          initial_heading->heading_acc_deg > 0.0
              ? initial_heading->heading_acc_deg
              : initial_heading_default_std;
      std::cout << "Initial yaw from HDT: raw="
                << initial_heading->true_heading_deg
                << " deg, offset=" << initial_heading_offset
                << " deg, std=" << initial_heading_std_deg << " deg\n";
    }
  }

  const YAML::Node imu_config_node = YAML::LoadFile(imu_config);
  const YAML::Node initial_cov = imu_config_node["initial_covariance"];
  const double roll_pitch_std =
      initial_cov["roll_pitch_std_deg"].as<double>() * kDegToRad;
  const double yaw_std =
      (std::isfinite(initial_heading_std_deg)
           ? initial_heading_std_deg
           : initial_cov["yaw_std_deg"].as<double>()) * kDegToRad;
  const auto velocity_std =
      initial_cov["velocity_std_mps"].as<std::vector<double>>();
  const auto position_std =
      initial_cov["position_std_m"].as<std::vector<double>>();
  Eigen::Matrix3d rotation_cov = Eigen::Matrix3d::Zero();
  rotation_cov.diagonal() << roll_pitch_std * roll_pitch_std,
      roll_pitch_std * roll_pitch_std, yaw_std * yaw_std;
  robot_state.set_rotation_covariance(rotation_cov);
  robot_state.set_velocity_covariance(
      Eigen::Vector3d(velocity_std[0] * velocity_std[0],
                      velocity_std[1] * velocity_std[1],
                      velocity_std[2] * velocity_std[2]).asDiagonal());
  robot_state.set_position_covariance(
      Eigen::Vector3d(position_std[0] * position_std[0],
                      position_std[1] * position_std[1],
                      position_std[2] * position_std[2]).asDiagonal());

  std::ofstream output(state_output);
  if (!output.is_open()) {
    std::cerr << "Failed to open state output: " << state_output << "\n";
    return 1;
  }
  output << "index,stamp,x,y,z,vx,vy,vz,qw,qx,qy,qz,propagated,corrected\n";
  std::ofstream lstm_applied;
  if (!fused_corrections_csv.empty()) {
    lstm_applied.open(state_output + ".lstm_applied.csv");
    if (!lstm_applied.is_open()) {
      std::cerr << "Failed to open LSTM application trace.\n";
      return 1;
    }
    lstm_applied << "correction_stamp,applied_stamp,dp_e,dp_n,dp_u,"
                    "dv_e,dv_n,dv_u\n";
  }
  std::ofstream shadow_output;
  std::ofstream teacher_output;
  if (trace_teacher) {
    shadow_output.open(imu_shadow_csv);
    teacher_output.open(gnss_teacher_csv);
    if (!shadow_output.is_open() || !teacher_output.is_open()) {
      std::cerr << "Failed to open L07 teacher trace outputs.\n";
      return 1;
    }
    shadow_output << "stamp,base_output_index,base_output_stamp,x,y,z,vx,vy,vz\n";
    teacher_output << "stamp,base_output_index,base_output_stamp,"
                      "ref_x,ref_y,ref_z,ref_vx,ref_vy,ref_vz,"
                      "imu_x,imu_y,imu_z,imu_vx,imu_vy,imu_vz,"
                      "dp_e,dp_n,dp_u,dv_e,dv_n,dv_u\n";
  }
  std::ofstream diagnostics;
  if (!diagnostics_csv.empty()) {
    diagnostics.open(diagnostics_csv);
    if (!diagnostics.is_open()) {
      std::cerr << "Failed to open diagnostics output: " << diagnostics_csv << "\n";
      return 1;
    }
    diagnostics << "index,stamp,source_imu_stamp,imu_steps,position_corrections,"
                   "hdt_corrections,roll_pitch_corrections,filter_compute_us\n";
  }

  uint64_t state_count = 0;
  uint64_t propagation_count = 0;
  uint64_t correction_count = 0;
  uint64_t heading_correction_count = 0;
  uint64_t roll_pitch_correction_count = 0;
  uint64_t lstm_correction_count = 0;
  size_t next_lstm = 0;
  double max_position_norm = 0.0;
  double max_velocity_norm = 0.0;

  bool initial_corrected = false;
  uint64_t pending_imu_steps = 0;
  uint64_t pending_position_corrections = 0;
  uint64_t pending_hdt_corrections = 0;
  uint64_t pending_roll_pitch_corrections = 0;
  double pending_filter_compute_us = 0.0;
  uint64_t shadow_base_index = 0;
  double shadow_base_stamp = first_imu_stamp;
  bool shadow_has_base = false;
  const auto correct_position = [&]() {
    if (!correction.Correct(robot_state)) return false;
    if (trace_teacher && shadow_has_base) {
      const Eigen::Vector3d ref_p = robot_state.get_world_position();
      const Eigen::Vector3d ref_v = robot_state.get_world_velocity();
      const Eigen::Vector3d imu_p = shadow_state.get_world_position();
      const Eigen::Vector3d imu_v = shadow_state.get_world_velocity();
      const Eigen::Vector3d dp = ref_p - imu_p;
      const Eigen::Vector3d dv = ref_v - imu_v;
      teacher_output << std::setprecision(17)
                     << robot_state.get_propagate_time() << ","
                     << shadow_base_index << "," << shadow_base_stamp << ","
                     << ref_p.x() << "," << ref_p.y() << "," << ref_p.z() << ","
                     << ref_v.x() << "," << ref_v.y() << "," << ref_v.z() << ","
                     << imu_p.x() << "," << imu_p.y() << "," << imu_p.z() << ","
                     << imu_v.x() << "," << imu_v.y() << "," << imu_v.z() << ","
                     << dp.x() << "," << dp.y() << "," << dp.z() << ","
                     << dv.x() << "," << dv.y() << "," << dv.z() << "\n";
    }
    return true;
  };
  if (std::isfinite(start_time)) {
    if (use_position) {
      while (correct_position()) {
        initial_corrected = true;
        correction_count++;
        pending_position_corrections++;
      }
    }
    if (heading_correction) {
      while (heading_correction->Correct(robot_state)) {
        initial_corrected = true;
        heading_correction_count++;
        pending_hdt_corrections++;
      }
    }
  }
  // A simultaneous GNSS position correction can rotate yaw through the
  // filter cross-covariance. Keep the requested EKF_QUAT initial yaw exact.
  if (!initial_state_csv.empty() && initial_heading_used != nullptr) {
    initialize_yaw_from_heading(robot_state, *initial_heading_used,
                                initial_heading_offset);
  }

  if (!(output_rate_hz > 0.0)) {
    std::cerr << "output-rate-hz must be positive.\n";
    return 2;
  }
  const double output_period = 1.0 / output_rate_hz;
  double next_output_stamp = first_imu_stamp;
  write_state_row(output, robot_state, state_count++, next_output_stamp, false,
                  initial_corrected);
  if (trace_teacher) {
    shadow_state = robot_state;
    shadow_has_base = true;
  }
  if (diagnostics.is_open()) {
    diagnostics << 0 << "," << std::setprecision(17) << next_output_stamp
                << "," << first_imu_stamp << "," << pending_imu_steps << ","
                << pending_position_corrections << "," << pending_hdt_corrections
                << "," << pending_roll_pitch_corrections << ","
                << pending_filter_compute_us << "\n";
  }
  pending_position_corrections = 0;
  pending_hdt_corrections = 0;
  next_output_stamp += output_period;

  size_t oracle_prediction_count = 0;
  size_t oracle_rotation_count = 0;
  size_t oracle_attitude_prediction_count = 0;
  size_t oracle_attitude_rotation_count = 0;
  while (!imu_queue->empty()) {
    const auto filter_start = std::chrono::steady_clock::now();
    if (!oracle_yaw_rows.empty()) {
      const double next_imu_stamp = imu_queue->front()->get_time();
      if (next_imu_stamp >= oracle_yaw_start_s &&
          next_imu_stamp < oracle_yaw_end_s) {
        set_oracle_yaw(robot_state,
            oracle_yaw_at(oracle_yaw_rows, robot_state.get_propagate_time()));
        ++oracle_prediction_count;
      }
    }
    if (!oracle_attitude_rows.empty()) {
      const double next_imu_stamp = imu_queue->front()->get_time();
      if (next_imu_stamp >= oracle_attitude_start_s &&
          next_imu_stamp < oracle_attitude_end_s) {
        robot_state.set_rotation(oracle_attitude_at(
            oracle_attitude_rows, robot_state.get_propagate_time()).toRotationMatrix());
        ++oracle_attitude_prediction_count;
      }
    }
    const bool propagated = propagation.Propagate(robot_state);
    if (trace_teacher) {
      const bool shadow_propagated = shadow_propagation->Propagate(shadow_state);
      if (shadow_propagated != propagated ||
          std::abs(shadow_state.get_propagate_time() -
                   robot_state.get_propagate_time()) > 1e-9) {
        std::cerr << "IMU shadow propagation lost time alignment.\n";
        return 1;
      }
      if (shadow_propagated) {
        const Eigen::Vector3d p = shadow_state.get_world_position();
        const Eigen::Vector3d v = shadow_state.get_world_velocity();
        shadow_output << std::setprecision(17)
                      << shadow_state.get_propagate_time() << ","
                      << shadow_base_index << "," << shadow_base_stamp << ","
                      << p.x() << "," << p.y() << "," << p.z() << ","
                      << v.x() << "," << v.y() << "," << v.z() << "\n";
      }
    }
    bool corrected_any = false;
    if (propagated) {
      propagation_count++;
      pending_imu_steps++;
    }

    if (use_position) {
      while (correct_position()) {
        corrected_any = true;
        correction_count++;
        pending_position_corrections++;
      }
    }
    if (heading_correction) {
      while (heading_correction->Correct(robot_state)) {
        corrected_any = true;
        heading_correction_count++;
        pending_hdt_corrections++;
      }
    }
    if (roll_pitch_correction) {
      while (roll_pitch_correction->Correct(robot_state)) {
        corrected_any = true;
        roll_pitch_correction_count++;
        pending_roll_pitch_corrections++;
      }
    }
    if (propagated && !oracle_yaw_rows.empty() &&
        robot_state.get_propagate_time() >= oracle_yaw_start_s &&
        robot_state.get_propagate_time() < oracle_yaw_end_s) {
      set_oracle_yaw(robot_state, oracle_yaw_at(
          oracle_yaw_rows, robot_state.get_propagate_time()));
      ++oracle_rotation_count;
    }
    if (propagated && !oracle_attitude_rows.empty() &&
        robot_state.get_propagate_time() >= oracle_attitude_start_s &&
        robot_state.get_propagate_time() < oracle_attitude_end_s) {
      robot_state.set_rotation(oracle_attitude_at(
          oracle_attitude_rows, robot_state.get_propagate_time()).toRotationMatrix());
      ++oracle_attitude_rotation_count;
    }
    if (propagated) {
      while (next_lstm < lstm_rows.size() &&
             lstm_rows[next_lstm].stamp <=
                 robot_state.get_propagate_time() + 1e-9) {
        const auto& row = lstm_rows[next_lstm++];
        Eigen::Vector3d position_delta = row.position_delta;
        Eigen::Vector3d velocity_delta = row.velocity_delta;
        if (row.body_frd) {
          const Eigen::Matrix3d rotation = robot_state.get_world_rotation();
          position_delta = rotation *
                           Eigen::Vector3d(row.position_delta.x(),
                                           -row.position_delta.y(),
                                           -row.position_delta.z());
          velocity_delta = rotation *
                           Eigen::Vector3d(row.velocity_delta.x(),
                                           -row.velocity_delta.y(),
                                           -row.velocity_delta.z());
        }
        robot_state.set_position(robot_state.get_world_position() +
                                  position_delta);
        robot_state.set_velocity(robot_state.get_world_velocity() +
                                  velocity_delta);
        corrected_any = true;
        ++lstm_correction_count;
        lstm_applied << std::setprecision(17) << row.stamp << ","
                     << robot_state.get_propagate_time() << ","
                      << position_delta.x() << "," << position_delta.y()
                      << "," << position_delta.z() << ","
                      << velocity_delta.x() << "," << velocity_delta.y()
                      << "," << velocity_delta.z() << "\n";
      }
    }
    pending_filter_compute_us +=
        std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - filter_start).count();

    if (propagated || corrected_any) {
      if (!finite_state(robot_state)) {
        std::cerr << "Non-finite state at output index " << state_count << "\n";
        return 1;
      }
      max_position_norm =
          std::max(max_position_norm, robot_state.get_world_position().norm());
      max_velocity_norm =
          std::max(max_velocity_norm, robot_state.get_world_velocity().norm());
      const double filter_stamp = robot_state.get_propagate_time();
      while (filter_stamp + 1e-9 >= next_output_stamp) {
        const uint64_t output_index = state_count++;
        write_state_row(output, robot_state, output_index, next_output_stamp,
                        propagated, corrected_any);
        if (trace_teacher) {
          shadow_state = robot_state;
          shadow_base_index = output_index;
          shadow_base_stamp = next_output_stamp;
        }
        if (diagnostics.is_open()) {
          diagnostics << output_index << "," << std::setprecision(17)
                      << next_output_stamp << "," << filter_stamp << ","
                      << pending_imu_steps << ","
                      << pending_position_corrections << ","
                      << pending_hdt_corrections << ","
                      << pending_roll_pitch_corrections << ","
                      << pending_filter_compute_us << "\n";
        }
        pending_imu_steps = 0;
        pending_position_corrections = 0;
        pending_hdt_corrections = 0;
        pending_roll_pitch_corrections = 0;
        pending_filter_compute_us = 0.0;
        next_output_stamp += output_period;
      }
    }
  }

  if (use_position) {
    while (correct_position()) {
      correction_count++;
      if (!finite_state(robot_state)) {
        std::cerr << "Non-finite state during final corrections.\n";
        return 1;
      }
    }
  }
  if (heading_correction) {
    while (heading_correction->Correct(robot_state)) {
      heading_correction_count++;
      if (!finite_state(robot_state)) {
        std::cerr << "Non-finite state during final heading corrections.\n";
        return 1;
      }
    }
  }

  const Eigen::Vector3d final_position = robot_state.get_world_position();
  const Eigen::Vector3d final_velocity = robot_state.get_world_velocity();
  std::cout << "DRIFT InEKF full-sample loop: PASS\n";
  std::cout << "Start time: " << start_time << "\n";
  std::cout << "Propagation updates: " << propagation_count << "\n";
  std::cout << "Position corrections: " << correction_count << "\n";
  std::cout << "True-heading corrections: " << heading_correction_count << "\n";
  std::cout << "Roll/pitch corrections: " << roll_pitch_correction_count << "\n";
  std::cout << "LSTM corrections: " << lstm_correction_count << "\n";
  if (!oracle_yaw_rows.empty())
    std::cout << "Oracle yaw before Prediction: " << oracle_prediction_count
              << ", before LSTM rotation: " << oracle_rotation_count << "\n";
  if (!oracle_attitude_rows.empty())
    std::cout << "Oracle full attitude before Prediction: "
              << oracle_attitude_prediction_count
              << ", before LSTM rotation: " << oracle_attitude_rotation_count << "\n";
  std::cout << "State rows: " << state_count << "\n";
  std::cout << "Final position: " << final_position.transpose() << "\n";
  std::cout << "Final velocity: " << final_velocity.transpose() << "\n";
  std::cout << "Max position norm: " << max_position_norm << "\n";
  std::cout << "Max velocity norm: " << max_velocity_norm << "\n";
  std::cout << "Wrote " << state_output << "\n";

  if (next_lstm != lstm_rows.size()) {
    std::cerr << "Not all LSTM corrections were applied.\n";
    return 1;
  }

  if (propagation_count == 0 || (use_position && correction_count == 0)) {
    return 1;
  }
  if (use_heading && heading_correction_count == 0) {
    return 1;
  }
  if (max_position_norm > 100.0 || max_velocity_norm > 100.0) {
    std::cout << "Warning: large state norm observed; keeping output for "
                 "comparison analysis.\n";
  }
  return 0;
}
