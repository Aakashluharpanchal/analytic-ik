# analytic-ik

[![CI](https://github.com/Aakashluharpanchal/analytic-ik/actions/workflows/ci.yml/badge.svg)](https://github.com/Aakashluharpanchal/analytic-ik/actions/workflows/ci.yml)
[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-0275fa.svg)](LICENSE)

Closed-form inverse kinematics for six-axis robot arms, in C++ with Python
bindings. You give a target pose and get back every joint solution, up to
eight. It takes thousands of poses in one call. It does not need ROS,
MoveIt or a planning pipeline.

```python
import numpy as np
from analytic_ik import SphericalArm, URArm

ur5 = URArm()                                  # UR5 DH values by default
joints, valid = ur5.ik(poses)                  # poses: N x 4 x 4, base_link -> TCP
# joints: N x 8 x 6 (rad, -pi..pi), valid: N x 8

arm = SphericalArm(open('examples/six_axis_arm.urdf').read())
for q in arm.solve(pose):                      # the valid answers for one pose
    print(np.degrees(q))
```

The solver checks every answer with forward kinematics before it returns
it. It drops any answer that misses the pose.

## Two solvers

| | Arms | From | Code |
|---|---|---|---|
| `URArm` | Universal Robots (any model, calibrated DH too) | six DH values | ROS-Industrial's `ur_kinematics` (vendored, BSD), DH set at run time |
| `SphericalArm` | six-axis arms whose last three axes meet in a point | the arm's URDF | [`src/spherical.cpp`](src/spherical.cpp) |

**`SphericalArm`** reads the chain from `base_link` to `tool0` in the URDF
and works out the geometry the closed form needs.

1. Joint 1 turns the arm's plane towards the wrist centre. It can also
   turn the other way, so that the arm reaches back over the top.
2. Joints 2 and 3 fold the upper arm and forearm so that the wrist centre
   lands on the target (elbow up or elbow down).
3. Joints 4 to 6 give the orientation that is left. They are solved as
   roll-pitch-roll angles about the wrist's own axes, with the wrist
   flipped or not.

When the arm is made, the solver checks its shape:

- joint 1 turns about the base Z axis;
- joints 2 and 3 lie across the arm;
- the three wrist axes meet in one point.

It also solves 300 random postures and compares them with the URDF.
If the closed form does not fit the arm, the arm is refused with a
`ValueError` and no wrong answers are given.

**`URArm`** puts `ur_kin`'s frames into the URDF's `base_link` and `tool0`
and adds an optional tool. The original code chose the DH values when it
was compiled. They are now set when the solver runs, so one build works
for every UR model. The maths is unchanged. See
[vendor/ur_kinematics/README.md](vendor/ur_kinematics/README.md).

## Speed

`python3 examples/benchmark.py`: 100,000 random reachable poses in one
call on one core of a laptop (Intel i5-11300H).

| Arm | Time | Per pose | Answers per pose |
|---|---|---|---|
| UR5 (`URArm`) | 255 ms | 2.6 µs | 7.1 |
| Example six-axis arm (`SphericalArm`) | 468 ms | 4.7 µs | 6.9 |

These times include the forward-kinematics check of every answer. The
solver releases Python's GIL while it runs.

## Build and test

You need CMake, a C++17 compiler, pybind11 and NumPy. On Ubuntu:

```bash
sudo apt install cmake g++ python3-dev pybind11-dev python3-numpy python3-pytest
cmake -S . -B build && cmake --build build   # puts _kin*.so into analytic_ik/
python3 -m pytest                            # 10 tests
PYTHONPATH=. python3 examples/solve_one.py
```

The tests use NumPy forward kinematics of each URDF as an independent
reference, separate from the C++ code. They check that:

- every answer reaches the target within 1e-6 (metres and
  rotation-matrix entries);
- the posture each pose came from is one of the answers;
- the solver also works with a tool and with a sideways shoulder offset;
- the solver refuses a wrist whose axes do not meet;
- a pose out of reach gives no answer.

## Limits

- **Near the UR wrist singularity:** within about 1e-3 rad of joint 5 = 0,
  `ur_kin` sets joint 5 to 0. Those answers can be up to about 0.4 mm off,
  and a few reachable poses there get no answer. This happened to 20 of
  142,396 answers in a 20,000-pose test, and the test covers it. Elsewhere
  the answers are exact to 1e-9.
- **Arm shapes:** `SphericalArm` covers the usual industrial shape: a
  vertical joint 1, joints 2 and 3 parallel, and a spherical wrist. It may
  also have offsets at the shoulder and elbow and to the side. Any other
  shape is refused; it is never solved wrongly.
- **Joint limits:** the solver returns every closed-form answer in
  -pi..pi. Filter them by your joint limits (`arm.lower`, `arm.upper`) and
  pick by your own rule, for example the answer closest to the current
  joints.

## Where it comes from

I wrote this for [Robot Process Studio](https://github.com/Aakashluharpanchal/robot-process-studio),
my ROS 2 software for robot cells. There it checks whether a robot can
reach a part. The workpiece-placement optimiser scores thousands of
candidate placements with it, and it does this for UR, FANUC and ABB arms.
This repository is the solver on its own, without ROS.

## Licence

My code is under Apache-2.0 ([LICENSE](LICENSE)). The vendored
`ur_kinematics` files keep their BSD 3-Clause licence. See
[NOTICE](NOTICE).

---

<sub><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Aakashluharpanchal/Aakashluharpanchal/main/brand/mark-dark.png"><img src="https://raw.githubusercontent.com/Aakashluharpanchal/Aakashluharpanchal/main/brand/mark-light.png" width="14" alt=""></picture> <b>Aakash Luharpanchal</b> · robotics engineer · maker of <a href="https://github.com/Aakashluharpanchal/robot-process-studio">Robot Process Studio</a> · <a href="https://aakashluharpanchal.github.io">aakashluharpanchal.github.io</a></sub>
