# Vendored: ur_kinematics (closed-form UR inverse kinematics)

`src/ur_kin.cpp` and `include/ur_kinematics/ur_kin.h` are copied from
ROS-Industrial's universal_robot repository, package `ur_kinematics`
(branch melodic-devel), with one change (below):

    https://github.com/ros-industrial/universal_robot/tree/melodic-devel/ur_kinematics

Author: Kelsey Hawkins, Georgia Institute of Technology (2013).
Licence: BSD (3-clause), as stated in the files' headers -- kept as is.

The one change: the robot's DH parameters were constants chosen at compile
time (UR5_PARAMS, UR10_PARAMS ...). They are variables instead, set at run
time by `set_parameters(d1, a2, a3, d4, d5, d6)` (the UR5's by default), so
one build solves every UR arm, calibrated ones too. The maths is untouched.

`include/ur_kinematics/ikfast.h` (the IKFast interface that ur_kin.cpp's
IKFast-compatible wrapper uses) comes from the same place, unchanged; it is
OpenRAVE's header, Apache License 2.0 (see its header).
