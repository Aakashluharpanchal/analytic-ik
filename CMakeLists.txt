cmake_minimum_required(VERSION 3.16)
project(analytic_ik CXX)

# Closed-form inverse kinematics for Python: UR arms (ROS-Industrial's
# ur_kinematics, vendor/, its DH values set at run time) and six-axis arms
# with a spherical wrist (src/spherical.cpp), with thin pybind11 bindings.

set(CMAKE_CXX_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_kin
  src/bindings.cpp
  src/spherical.cpp
  vendor/ur_kinematics/src/ur_kin.cpp)
target_include_directories(_kin PRIVATE vendor/ur_kinematics/include)
target_compile_options(_kin PRIVATE -O3)

# The module lands next to the Python package, so `import analytic_ik`
# works from the repository root after a build.
set_target_properties(_kin PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/analytic_ik)
