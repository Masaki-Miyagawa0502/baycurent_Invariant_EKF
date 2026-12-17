cmake_minimum_required(VERSION 3.14)
project(online_inekf LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(Eigen3 REQUIRED)
find_package(yaml-cpp REQUIRED)
set(BASE ${CMAKE_CURRENT_SOURCE_DIR}/../ekf_inekf_sbg_pipeline)
set(DRIFT ${BASE}/third_party/drift)
add_executable(online_inekf
  src/online_inekf.cpp
  ${BASE}/src/inekf_pipeline/sbg_true_heading_correction.cpp
  ${BASE}/src/inekf_pipeline/sbg_roll_pitch_correction.cpp
  ${DRIFT}/src/state/robot_state.cpp
  ${DRIFT}/src/math/lie_group.cpp
  ${DRIFT}/src/math/se_k_3.cpp
  ${DRIFT}/src/filter/base_propagation.cpp
  ${DRIFT}/src/filter/base_correction.cpp
  ${DRIFT}/src/filter/inekf/correction/position_correction.cpp
  ${DRIFT}/src/filter/inekf/propagation/imu_propagation.cpp
  ${DRIFT}/src/filter/inekf/inekf.cpp
  ${DRIFT}/src/measurement/measurement.cpp)
target_include_directories(online_inekf PRIVATE ${BASE}/src/inekf_pipeline ${DRIFT}/include ${EIGEN3_INCLUDE_DIR})
target_link_libraries(online_inekf PRIVATE yaml-cpp)
