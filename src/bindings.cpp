// Python bindings for the closed-form inverse kinematics:
//
//   UR arms (ur_kin.cpp): ROS-Industrial's ur_kinematics, its DH values set
//   per call. Poses are 4x4 row-major in ur_kin's own base and tip frames
//   (metres); analytic_ik/ur.py turns them into base_link / tool0.
//   Spherical wrists (spherical.cpp): FANUC, ABB, from the arm's URDF chain;
//   poses are tool0 in base_link.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cmath>
#include <mutex>
#include <stdexcept>

#include <ur_kinematics/ur_kin.h>

#include "spherical.h"

namespace py = pybind11;

namespace {

using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

// ur_kin's DH values are one set for the process: a call sets them and
// holds this while it runs, so callers with other arms wait their turn.
std::mutex ur_lock;

void set_dh(const Array& dh) {
  if (dh.size() != 6) {
    throw std::invalid_argument("dh: give d1, a2, a3, d4, d5, d6 (m)");
  }
  const double* v = dh.data();
  ur_kinematics::set_parameters(v[0], v[1], v[2], v[3], v[4], v[5]);
}

py::array_t<double> forward(Array q, Array dh) {
  if (q.size() != 6) {
    throw std::invalid_argument("forward: give 6 joint angles");
  }
  py::array_t<double> out({4, 4});
  std::lock_guard<std::mutex> hold(ur_lock);
  set_dh(dh);
  ur_kinematics::forward(q.data(), out.mutable_data());
  return out;
}

// All solutions for many poses at once: (N x 8 x 6 angles, N x 8 valid).
// Unused slots are NaN and not valid.
py::tuple inverse_many(Array poses, double q6_des, Array dh) {
  if (poses.ndim() != 3 || poses.shape(1) != 4 || poses.shape(2) != 4) {
    throw std::invalid_argument("inverse_many: give N x 4 x 4 poses");
  }
  const py::ssize_t n = poses.shape(0);
  py::array_t<double> q({n, py::ssize_t(8), py::ssize_t(6)});
  py::array_t<bool> valid({n, py::ssize_t(8)});
  auto qs = q.mutable_unchecked<3>();
  auto ok = valid.mutable_unchecked<2>();
  const double* t = poses.data();
  double sols[8 * 6];
  {
    py::gil_scoped_release release;
    std::lock_guard<std::mutex> hold(ur_lock);
    set_dh(dh);
    for (py::ssize_t i = 0; i < n; ++i) {
      const int count = ur_kinematics::inverse(t + 16 * i, sols, q6_des);
      for (int b = 0; b < 8; ++b) {
        const bool here = b < count;
        ok(i, b) = here;
        for (int j = 0; j < 6; ++j) {
          qs(i, b, j) = here ? sols[6 * b + j] : NAN;
        }
      }
    }
  }
  return py::make_tuple(q, valid);
}

// Every solution of a spherical-wrist arm for N tool0 poses (base_link):
// (N x 8 x 6 angles, N x 8 valid). `geometry` is spherical::Geometry's
// fields in order (33 numbers; analytic_ik/spherical.py gives them).
py::tuple spherical_many(Array poses, Array pre, Array axis, Array post,
                         Array geometry) {
  if (poses.ndim() != 3 || poses.shape(1) != 4 || poses.shape(2) != 4) {
    throw std::invalid_argument("spherical_many: give N x 4 x 4 poses");
  }
  if (pre.size() != 96 || axis.size() != 18 || post.size() != 16 ||
      geometry.size() != 33) {
    throw std::invalid_argument(
        "spherical_many: pre 6x4x4, axis 6x3, post 4x4, geometry 33");
  }
  spherical::Chain chain{pre.data(), axis.data(), post.data()};
  spherical::Geometry g{};
  const double* v = geometry.data();
  std::copy(v, v + 3, g.centre);
  g.s0x = v[3];
  g.s0z = v[4];
  g.b = v[5];
  g.l2 = v[6];
  g.l3 = v[7];
  g.ang_upper0 = v[8];
  g.gamma0 = v[9];
  std::copy(v + 10, v + 13, g.sign);
  g.w_sign = v[13];
  std::copy(v + 14, v + 23, g.wrist_basis);
  std::copy(v + 23, v + 32, g.after_wrist);
  g.tolerance = v[32];
  const py::ssize_t n = poses.shape(0);
  py::array_t<double> q({n, py::ssize_t(8), py::ssize_t(6)});
  py::array_t<bool> valid({n, py::ssize_t(8)});
  double* qs = q.mutable_data();
  bool* ok = valid.mutable_data();
  const double* t = poses.data();
  {
    py::gil_scoped_release release;
    for (py::ssize_t i = 0; i < n; ++i) {
      spherical::inverse(chain, g, t + 16 * i, qs + 48 * i, ok + 8 * i);
    }
  }
  return py::make_tuple(q, valid);
}

py::array_t<double> spherical_forward(Array q, Array pre, Array axis,
                                      Array post) {
  if (q.ndim() != 2 || q.shape(1) != 6) {
    throw std::invalid_argument("spherical_forward: give N x 6 angles");
  }
  spherical::Chain chain{pre.data(), axis.data(), post.data()};
  const py::ssize_t n = q.shape(0);
  py::array_t<double> out({n, py::ssize_t(4), py::ssize_t(4)});
  double* o = out.mutable_data();
  for (py::ssize_t i = 0; i < n; ++i) {
    const auto m = spherical::tool0(chain, q.data() + 6 * i);
    std::copy(m.begin(), m.end(), o + 16 * i);
  }
  return out;
}

}  // namespace

PYBIND11_MODULE(_kin, m) {
  m.doc() = "Closed-form inverse kinematics: UR arms (ROS-Industrial "
            "ur_kinematics) and spherical wrists (FANUC, ABB)";
  m.def("forward", &forward, py::arg("q"), py::arg("dh"),
        "Tip pose (4x4, ur_kin frames, m) for 6 joint angles; dh: d1, a2, "
        "a3, d4, d5, d6 (m).");
  m.def("inverse_many", &inverse_many, py::arg("poses"),
        py::arg("q6_des"), py::arg("dh"),
        "All solutions for N tip poses: (N x 8 x 6, N x 8 valid).");
  m.def("spherical_many", &spherical_many, py::arg("poses"), py::arg("pre"),
        py::arg("axis"), py::arg("post"), py::arg("geometry"),
        "All solutions of a spherical-wrist arm for N tool0 poses.");
  m.def("spherical_forward", &spherical_forward, py::arg("q"),
        py::arg("pre"), py::arg("axis"), py::arg("post"),
        "tool0 (N x 4 x 4) of a spherical-wrist arm for N x 6 angles.");
}
