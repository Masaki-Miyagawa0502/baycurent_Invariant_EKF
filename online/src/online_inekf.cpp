#include <cmath>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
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
struct TimingSamples {
  std::vector<double> ms;
  void add(std::chrono::steady_clock::time_point start) {
    ms.push_back(std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count());
  }
  void report(const char* name) {
    if (ms.empty()) return;
    std::sort(ms.begin(), ms.end());
    double sum = 0;
    for (double x : ms) sum += x;
    auto percentile = [&](double p) { return ms[static_cast<size_t>(p * (ms.size() - 1))]; };
    std::cerr << "Timing " << name << " count=" << ms.size()
              << " mean_ms=" << sum / ms.size()
              << " p95_ms=" << percentile(0.95)
              << " p99_ms=" << percentile(0.99)
              << " max_ms=" << ms.back() << '\n';
  }
};
constexpr double pi = 3.14159265358979323846;
std::vector<std::string> fields(const std::string& line) {
  std::stringstream in(line); std::string field; std::vector<std::string> out;
  while (std::getline(in, field, ',')) out.push_back(field);
  return out;
}
double number(const std::vector<std::string>& f, size_t i) {
  if (i >= f.size()) throw std::runtime_error("Missing event field");
  double v = std::stod(f[i]);
  if (!std::isfinite(v)) throw std::runtime_error("Non-finite event field");
  return v;
}
void set_initial_covariance(state::RobotState& state, const std::string& path,
                            double observed_yaw_std_deg) {
  const auto c = YAML::LoadFile(path)["initial_covariance"];
  double rp = c["roll_pitch_std_deg"].as<double>() * pi / 180.0;
  double yaw_std_deg = std::isfinite(observed_yaw_std_deg)
      ? observed_yaw_std_deg : c["yaw_std_deg"].as<double>();
  double yaw = yaw_std_deg * pi / 180.0;
  const auto vs = c["velocity_std_mps"].as<std::vector<double>>();
  const auto ps = c["position_std_m"].as<std::vector<double>>();
  Eigen::Matrix3d r = Eigen::Matrix3d::Zero();
  r.diagonal() << rp*rp, rp*rp, yaw*yaw;
  state.set_rotation_covariance(r);
  state.set_velocity_covariance(Eigen::Vector3d(vs[0]*vs[0],vs[1]*vs[1],vs[2]*vs[2]).asDiagonal());
  state.set_position_covariance(Eigen::Vector3d(ps[0]*ps[0],ps[1]*ps[1],ps[2]*ps[2]).asDiagonal());
}
double set_initial_attitude(state::RobotState& state, const std::string& imu_path,
                          const std::string& heading_path,
                          const std::string& imu_config,
                          const std::string& heading_config,
                          double first_stamp) {
  const auto config=YAML::LoadFile(imu_config);
  auto q=config["settings"]["rotation_imu2body"].as<std::vector<double>>();
  auto b=config["priors"]["accelerometer_bias"].as<std::vector<double>>();
  Eigen::Quaterniond quat(q[0],q[1],q[2],q[3]);
  Eigen::Vector3d bias(b[0],b[1],b[2]);
  Eigen::Vector3d mean=Eigen::Vector3d::Zero(); size_t count=0;
  std::ifstream imu(imu_path); std::string line; std::getline(imu,line);
  while (std::getline(imu,line)) {
    auto f=fields(line); if(f.size()<8) continue;
    double stamp=number(f,1);
    if(stamp<first_stamp) continue;
    if(stamp-first_stamp>=1.25-1e-9) break;
    mean+=quat.normalized().toRotationMatrix()*Eigen::Vector3d(number(f,5),number(f,6),number(f,7))-bias;
    ++count;
  }
  double roll=0,pitch=0;
  if(count && mean.norm()>1e-6) {
    mean.normalize(); roll=std::atan2(mean.y(),mean.z());
    pitch=std::atan2(-mean.x(),std::hypot(mean.y(),mean.z()));
  }
  double yaw=0;
  double yaw_std_deg=std::numeric_limits<double>::quiet_NaN();
  std::ifstream hdt(heading_path); std::getline(hdt,line);
  auto hc=YAML::LoadFile(heading_config);
  double offset=hc["settings"]["heading_offset_deg"].as<double>();
  double fallback_std=hc["noises"]["heading_std_deg"].as<double>();
  while(std::getline(hdt,line)) {
    auto f=fields(line); if(f.size()<4) continue;
    double stamp=number(f,1);
    if(stamp>first_stamp+1e-9) break;
    if(first_stamp-stamp<=0.3) {
      yaw=(90.0-number(f,2)-offset)*pi/180.0;
      double accuracy=number(f,3);
      yaw_std_deg=accuracy>0 ? accuracy : fallback_std;
    }
  }
  state.set_rotation((Eigen::AngleAxisd(yaw,Eigen::Vector3d::UnitZ())*
    Eigen::AngleAxisd(pitch,Eigen::Vector3d::UnitY())*
    Eigen::AngleAxisd(roll,Eigen::Vector3d::UnitX())).toRotationMatrix());
  return yaw_std_deg;
}
struct OutputStatus {
  std::vector<std::pair<double,bool>> position_events;
  std::vector<std::pair<double,bool>> hdt_events;
  double max_position_age_s = 0.3;
  double max_hdt_age_s = 0.3;
  double freshness_epsilon_s = 1e-9;
  bool use_status_for_health = true;
  bool use_age_for_health = true;
  std::vector<std::pair<double,bool>> lstm_mode_events;
  bool lstm_applied = false;
  double lstm_stamp = 0;
  Eigen::Vector3d dp = Eigen::Vector3d::Zero();
  Eigen::Vector3d dv = Eigen::Vector3d::Zero();
};
const char* channel_health(const std::vector<std::pair<double,bool>>& events,
                           double stamp, double max_age_s, double epsilon_s,
                           bool use_status, bool use_age) {
  auto it = std::upper_bound(events.begin(), events.end(), stamp + epsilon_s,
                             [](double t, const std::pair<double,bool>& event) {
                               return t < event.first;
                             });
  if (it == events.begin()) return "missing";
  const auto& latest = *std::prev(it);
  if (use_age && stamp - latest.first >= max_age_s - epsilon_s) return "missing";
  return !use_status || latest.second ? "fresh" : "invalid";
}
void output(std::ostream& stream, const state::RobotState& state, double stamp,
            const OutputStatus& status, bool diagnostics) {
  auto p = state.get_world_position(); auto v = state.get_world_velocity();
  auto R = state.get_world_rotation();
  double yaw = std::atan2(R(1,0), R(0,0));
  double heading = std::fmod(90.0 - yaw*180.0/pi + 360.0, 360.0);
  stream << std::fixed << std::setprecision(6) << stamp << ','
         << p.x() << ',' << p.y() << ',' << p.z() << ','
          << v.x() << ',' << v.y() << ',' << v.z() << ',' << heading;
  if (diagnostics) {
    const char* position_health = channel_health(status.position_events, stamp,
        status.max_position_age_s, status.freshness_epsilon_s,
        status.use_status_for_health, status.use_age_for_health);
    const char* hdt_health = channel_health(status.hdt_events, stamp,
        status.max_hdt_age_s, status.freshness_epsilon_s,
        status.use_status_for_health, status.use_age_for_health);
    bool missing = std::string(position_health) != "fresh";
    bool hdt_missing = std::string(hdt_health) != "fresh";
    const char* gnss_state = !missing && !hdt_missing ? "normal" :
                             missing && hdt_missing ? "outage" : "degraded";
    auto mode = std::upper_bound(status.lstm_mode_events.begin(),
                                 status.lstm_mode_events.end(), stamp + 1e-9,
                                 [](double t, const std::pair<double,bool>& event) {
                                   return t < event.first;
                                 });
    bool active = mode != status.lstm_mode_events.begin() && std::prev(mode)->second;
    stream << ',' << position_health
           << ',' << int(missing)
           << ',' << int(active && missing)
           << ',' << int(status.lstm_applied) << ',';
    if (status.lstm_applied) stream << status.lstm_stamp;
    stream << ',' << status.dp.x() << ',' << status.dp.y() << ',' << status.dp.z()
           << ',' << status.dv.x() << ',' << status.dv.y() << ',' << status.dv.z();
    // The current six-output regression model provides no predictive variance.
    stream << ",,";
    stream << ',' << hdt_health
           << ',' << int(hdt_missing) << ',' << gnss_state;
  }
  stream << '\n';
}
}

int main(int argc, char** argv) {
  if (argc != 12) {
    std::cerr << "Usage: online_inekf IMU_YAML POSITION_YAML HEADING_YAML OUTPUT_CSV IMU_CSV HDT_CSV MAX_POSITION_AGE_S MAX_HDT_AGE_S FRESHNESS_EPSILON_S USE_STATUS_FOR_HEALTH USE_AGE_FOR_HEALTH\n";
    return 2;
  }
  try {
    auto iq=std::make_shared<IMUQueue>(); auto pq=std::make_shared<OdomQueue>();
    auto hq=std::make_shared<sbg::TrueHeadingQueue>();
    auto rq=std::make_shared<sbg::RollPitchQueue>();
    auto im=std::make_shared<std::mutex>(); auto pm=std::make_shared<std::mutex>();
    auto hm=std::make_shared<std::mutex>();
    auto rm=std::make_shared<std::mutex>();
    state::RobotState state;
    filter::inekf::ImuPropagation propagate(iq,im,filter::inekf::RightInvariant,argv[1]);
    filter::inekf::PositionCorrection position(pq,pm,filter::inekf::RightInvariant,argv[2]);
    auto hc=YAML::LoadFile(argv[3]);
    sbg::TrueHeadingCorrection heading(hq,hm,filter::inekf::RightInvariant,
      hc["noises"]["heading_std_deg"].as<double>(),
      hc["settings"]["correction_time_threshold"].as<double>(),
      hc["settings"]["heading_offset_deg"].as<double>());
    sbg::RollPitchCorrection roll_pitch(rq,rm,0.3);
    std::ofstream csv(argv[4]);
    if (!csv) throw std::runtime_error("Cannot open output CSV");
    OutputStatus status;
    status.max_position_age_s = std::stod(argv[7]);
    status.max_hdt_age_s = std::stod(argv[8]);
    status.freshness_epsilon_s = std::stod(argv[9]);
    status.use_status_for_health = std::stoi(argv[10]) != 0;
    status.use_age_for_health = std::stoi(argv[11]) != 0;
    if (!std::isfinite(status.max_position_age_s) || status.max_position_age_s <= 0)
      throw std::runtime_error("Invalid position freshness limit");
    if (!std::isfinite(status.max_hdt_age_s) || status.max_hdt_age_s <= 0)
      throw std::runtime_error("Invalid HDT freshness limit");
    if (!std::isfinite(status.freshness_epsilon_s) || status.freshness_epsilon_s < 0)
      throw std::runtime_error("Invalid freshness epsilon");
    const char* header = "stamp,x_east_m,y_north_m,z_up_m,vx_east_mps,vy_north_mps,vz_up_mps,heading_deg,gnss_position_status,gnss_position_missing,lstm_active,lstm_applied,lstm_stamp,dp_e_m,dp_n_m,dp_u_m,dv_e_mps,dv_n_mps,dv_u_mps,lstm_position_std_m,lstm_velocity_std_mps,gnss_hdt_status,gnss_hdt_missing,gnss_status\n";
    csv << header;
    std::cout << header;
    bool initialized=false, position_initialized=false;
    OdomMeasurementPtr initial_position;
    double last_input=-std::numeric_limits<double>::infinity();
    uint64_t position_corrections=0, heading_corrections=0;
    uint64_t roll_pitch_corrections=0, lstm_corrections=0;
    const bool timing_enabled = std::getenv("ONLINE_TIMING") != nullptr;
    TimingSamples prediction_timing, position_timing, heading_timing;
    TimingSamples roll_pitch_timing, lstm_apply_timing, output_timing;
    TimingSamples position_applied_timing, heading_applied_timing;
    TimingSamples roll_pitch_applied_timing;
    double next_output=0; const double period=1.0/30.0;
    double last_attitude_stamp=-std::numeric_limits<double>::infinity();
    double prior_attitude_stamp=-std::numeric_limits<double>::infinity();
    Eigen::Matrix3d last_attitude=Eigen::Matrix3d::Identity();
    Eigen::Matrix3d prior_attitude=Eigen::Matrix3d::Identity();
    auto record_output_attitude = [&](double output_stamp) {
      prior_attitude_stamp=last_attitude_stamp;
      prior_attitude=last_attitude;
      last_attitude_stamp=output_stamp;
      last_attitude=state.get_world_rotation();
    };
    auto apply_corrections = [&]() {
      auto stage_start=std::chrono::steady_clock::now();
      for (;;) {
        auto correction_start=std::chrono::steady_clock::now();
        if (!position.Correct(state)) break;
        ++position_corrections;
        if (timing_enabled) position_applied_timing.add(correction_start);
      }
      if (timing_enabled) position_timing.add(stage_start);
      stage_start=std::chrono::steady_clock::now();
      for (;;) {
        auto correction_start=std::chrono::steady_clock::now();
        if (!heading.Correct(state)) break;
        ++heading_corrections;
        if (timing_enabled) heading_applied_timing.add(correction_start);
      }
      if (timing_enabled) heading_timing.add(stage_start);
      stage_start=std::chrono::steady_clock::now();
      for (;;) {
        auto correction_start=std::chrono::steady_clock::now();
        if (!roll_pitch.Correct(state)) break;
        ++roll_pitch_corrections;
        if (timing_enabled) roll_pitch_applied_timing.add(correction_start);
      }
      if (timing_enabled) roll_pitch_timing.add(stage_start);
      if (!state.get_X().allFinite() || !state.get_P().allFinite())
        throw std::runtime_error("Invalid InEKF state");
    };
    auto emit_output = [&](double output_stamp) {
      if (std::abs(state.get_propagate_time() - output_stamp) > 1e-7)
        throw std::runtime_error("Output stamp differs from InEKF state time");
      output(csv,state,output_stamp,status,true);
      output(std::cout,state,output_stamp,status,true);
      record_output_attitude(output_stamp);
      status.lstm_applied=false;
      status.dp.setZero(); status.dv.setZero();
    };
    // Start the output grid at the first GNSS fix for which a causal IMU
    // sample exists. The input loop collects all events at that timestamp first.
    auto start_at_position = [&]() {
      const double t=initial_position->get_time();
      if (!propagate.PropagateHeldTo(state,t))
        throw std::runtime_error("Propagation to initial GNSS time failed");
      apply_corrections();
      Eigen::MatrixXd covariance=state.get_P();
      // Initialize position from the lever-arm-corrected P event. Remove the
      // old position correlations, which belonged to the temporary origin.
      covariance.block(6,0,3,covariance.cols()).setZero();
      covariance.block(0,6,covariance.rows(),3).setZero();
      state.set_position(initial_position->get_transformation().block<3,1>(0,3));
      const Eigen::Matrix3d R=state.get_rotation();
      // If a heading has the same timestamp, use it for the initial yaw.
      if (!hq->empty() && std::abs(hq->back()->stamp-t)<=1e-9) {
        const auto h=hq->back();
        const double yaw=(90.0-h->true_heading_deg-
            hc["settings"]["heading_offset_deg"].as<double>())*pi/180.0;
        const double current_yaw=std::atan2(R(1,0),R(0,0));
        const Eigen::Matrix3d updated=(Eigen::AngleAxisd(
            yaw-current_yaw,Eigen::Vector3d::UnitZ())*R).eval();
        state.set_rotation(updated);
        const Eigen::Vector3d up=updated.transpose()*Eigen::Vector3d::UnitZ();
        Eigen::MatrixXd projection=Eigen::MatrixXd::Identity(
            covariance.rows(),covariance.cols());
        projection.block<3,3>(0,0)-=up*up.transpose();
        covariance=projection*covariance*projection.transpose().eval();
        const double sigma=h->heading_accuracy_deg*pi/180.0;
        covariance.block<3,3>(0,0)+=sigma*sigma*up*up.transpose();
        while (!hq->empty() && hq->front()->stamp<=t+1e-9) hq->pop();
      }
      const Eigen::Matrix3d final_rotation=state.get_rotation();
      covariance.block<3,3>(6,6)=final_rotation.transpose()*
          initial_position->get_position_covariance()*final_rotation;
      state.set_P(covariance);
      position_initialized=true;
      next_output=t;
      emit_output(next_output);
      next_output+=period;
      initial_position.reset();
    };
    std::string line;
    while (std::getline(std::cin,line)) {
      if (line.empty()) continue;
      auto f=fields(line); if (f.size()<3) throw std::runtime_error("Short event");
      double stamp=number(f,2);
      if (stamp < last_input-1e-9) throw std::runtime_error("Event time moved backwards");
      last_input=stamp;
      if (initialized && !position_initialized && initial_position &&
          stamp>initial_position->get_time()+1e-9) start_at_position();
      auto seq=static_cast<uint64_t>(std::stoull(f[1]));
      if (f[0]=="I") {
        if (f.size()!=9) throw std::runtime_error("IMU event needs 9 fields");
        auto imu=std::make_shared<measurement::ImuMeasurement<double>>();
        imu->set_header(seq,stamp,"sbg_imu"); imu->set_quaternion(1,0,0,0);
        imu->set_angular_velocity(number(f,3),number(f,4),number(f,5));
        imu->set_lin_acc(number(f,6),number(f,7),number(f,8)); iq->push(imu);
        if (!initialized) {
          if (!propagate.set_initial_state(state)) throw std::runtime_error("IMU initialization failed");
          double initial_yaw_std=set_initial_attitude(state,argv[5],argv[6],argv[1],argv[3],stamp);
          set_initial_covariance(state,argv[1],initial_yaw_std);
          initialized=true;
          // A fix before the first IMU cannot be initialized causally.
          if (initial_position && initial_position->get_time()<stamp-1e-9)
            initial_position.reset();
        } else if (!position_initialized) {
          if (!propagate.PropagateNextCausal(state))
            throw std::runtime_error("IMU warmup propagation failed");
          apply_corrections();
        } else {
          auto stage_start=std::chrono::steady_clock::now();
          while (next_output <= stamp+1e-9) {
            if (!propagate.PropagateHeldTo(state,next_output))
              throw std::runtime_error("IMU output propagation failed");
            if (timing_enabled) prediction_timing.add(stage_start);
            apply_corrections();
            emit_output(next_output);
            next_output+=period;
            stage_start=std::chrono::steady_clock::now();
          }
          if (!propagate.PropagateNextCausal(state))
            throw std::runtime_error("IMU propagation failed");
          if (timing_enabled) prediction_timing.add(stage_start);
          apply_corrections();
          stage_start=std::chrono::steady_clock::now();
          csv.flush(); std::cout.flush();
          if (timing_enabled) output_timing.add(stage_start);
        }
      } else if (f[0]=="P") {
        if (f.size()!=9) throw std::runtime_error("Position event needs 9 fields");
        auto odom=std::make_shared<measurement::OdomMeasurement>(
          Eigen::Vector3d(number(f,3),number(f,4),number(f,5)),
          Eigen::Quaterniond(1,0,0,0),seq,stamp,"map");
        Eigen::Matrix3d cov=Eigen::Matrix3d::Zero();
        for (int i=0;i<3;++i) {double sd=number(f,6+i); if(sd<=0) throw std::runtime_error("Invalid GNSS accuracy"); cov(i,i)=sd*sd;}
        odom->set_position_covariance(cov);
        status.position_events.emplace_back(stamp,true);
        status.lstm_mode_events.emplace_back(stamp,false);
        if (position_initialized) pq->push(odom);
        else if (!initialized || !initial_position) initial_position=odom;
      } else if (f[0]=="H") {
        if (f.size()!=5) throw std::runtime_error("HDT event needs 5 fields");
        auto h=std::make_shared<sbg::TrueHeadingMeasurement>();
        h->seq=seq; h->stamp=stamp; h->true_heading_deg=number(f,3);
        h->heading_accuracy_deg=number(f,4); hq->push(h);
        status.hdt_events.emplace_back(stamp,true);
      } else if (f[0]=="V") {
        if (f.size()!=3) throw std::runtime_error("Position health event needs 3 fields");
        status.position_events.emplace_back(stamp,true);
        status.lstm_mode_events.emplace_back(stamp,false);
      } else if (f[0]=="X" || f[0]=="Y") {
        if (f.size()!=3) throw std::runtime_error("Rejected GNSS event needs 3 fields");
        if (f[0]=="X") status.position_events.emplace_back(stamp,false);
        else status.hdt_events.emplace_back(stamp,false);
      } else if (f[0]=="R") {
        if (f.size()!=6) throw std::runtime_error("Roll/pitch event needs 6 fields");
        auto r=std::make_shared<sbg::RollPitchMeasurement>();
        r->seq=seq; r->stamp=stamp; r->roll_rad=number(f,3);
        r->pitch_rad=number(f,4); r->std_rad=number(f,5); rq->push(r);
      } else if (f[0]=="L" || f[0]=="B") {
        auto stage_start=std::chrono::steady_clock::now();
        if (f.size()!=9) throw std::runtime_error("LSTM event needs 9 fields");
        if (!position_initialized) throw std::runtime_error("LSTM correction before GNSS initialization");
        Eigen::Vector3d dp(number(f,3),number(f,4),number(f,5));
        Eigen::Vector3d dv(number(f,6),number(f,7),number(f,8));
        if (f[0]=="B") {
          const Eigen::Matrix3d* rotation=nullptr;
          if (last_attitude_stamp < stamp-1e-9) rotation=&last_attitude;
          else if (prior_attitude_stamp < stamp-1e-9) rotation=&prior_attitude;
          if (!rotation) throw std::runtime_error("No causal 30 Hz attitude for FRD correction");
          dp=(*rotation)*Eigen::Vector3d(dp.x(),-dp.y(),-dp.z());
          dv=(*rotation)*Eigen::Vector3d(dv.x(),-dv.y(),-dv.z());
        }
        state.set_position(state.get_world_position()+dp);
        state.set_velocity(state.get_world_velocity()+dv);
        ++lstm_corrections;
        status.lstm_applied=true;
        status.lstm_mode_events.emplace_back(stamp,true);
        status.lstm_stamp=stamp;
        status.dp+=dp; status.dv+=dv;
        if (timing_enabled) lstm_apply_timing.add(stage_start);
      } else throw std::runtime_error("Unknown event type");
    }
    if (!initialized) throw std::runtime_error("No IMU event");
    if (!position_initialized && initial_position) start_at_position();
    if (!position_initialized) throw std::runtime_error("No valid GNSS position after first IMU");
    // Preserve a correction applied after the last scheduled 30 Hz output.
    if (status.lstm_applied) output(csv,state,status.lstm_stamp,status,true);
    std::cerr << "Corrections: GPS1 position=" << position_corrections
              << ", GPS1_HDT=" << heading_corrections
              << ", roll/pitch=" << roll_pitch_corrections
              << ", LSTM=" << lstm_corrections << '\n';
    std::cerr << "Saved: " << argv[4] << '\n';
    if (timing_enabled) {
      prediction_timing.report("prediction");
      position_timing.report("position_correction_checks");
      heading_timing.report("hdt_correction_checks");
      roll_pitch_timing.report("roll_pitch_correction_checks");
      position_applied_timing.report("position_correction_applied");
      heading_applied_timing.report("hdt_correction_applied");
      roll_pitch_applied_timing.report("roll_pitch_correction_applied");
      lstm_apply_timing.report("lstm_final_correction");
      output_timing.report("output_and_flush_per_imu");
    }
  } catch (const std::exception& e) { std::cerr << "Online InEKF: " << e.what() << '\n'; return 1; }
}
