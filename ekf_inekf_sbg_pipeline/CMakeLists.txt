cmake_minimum_required(VERSION 3.14)
project(ekf_inekf_sbg_pipeline LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Eigen3 REQUIRED)
find_package(yaml-cpp REQUIRED)

set(DRIFT_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/third_party/drift)
set(DRIFT_SOURCES
  ${DRIFT_ROOT}/src/state/robot_state.cpp
  ${DRIFT_ROOT}/src/math/lie_group.cpp
  ${DRIFT_ROOT}/src/math/se_k_3.cpp
  ${DRIFT_ROOT}/src/filter/base_propagation.cpp
  ${DRIFT_ROOT}/src/filter/base_correction.cpp
  ${DRIFT_ROOT}/src/filter/inekf/correction/position_correction.cpp
  ${DRIFT_ROOT}/src/filter/inekf/propagation/imu_propagation.cpp
  ${DRIFT_ROOT}/src/filter/inekf/inekf.cpp
  ${DRIFT_ROOT}/src/measurement/measurement.cpp
)

add_executable(inekf_sbg_runner
  src/inekf_pipeline/inekf_runner.cpp
  src/inekf_pipeline/sbg_roll_pitch_correction.cpp
  src/inekf_pipeline/sbg_true_heading_correction.cpp
  ${DRIFT_SOURCES}
)

target_include_directories(inekf_sbg_runner PRIVATE
  src/inekf_pipeline
  ${DRIFT_ROOT}/include
  ${EIGEN3_INCLUDE_DIR}
)

target_link_libraries(inekf_sbg_runner PRIVATE yaml-cpp)

install(TARGETS inekf_sbg_runner RUNTIME DESTINATION bin)
