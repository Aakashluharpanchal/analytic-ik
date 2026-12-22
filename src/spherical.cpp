// Closed-form inverse kinematics of a six-axis arm with a spherical wrist
// (FANUC, ABB): every solution, for many poses at once.
//
// The arm comes as its URDF chain (analytic_ik/spherical.py works the
// numbers out and checks them): each joint's fixed transform from the
// frame before it (pre), its axis, and tool0 after joint 6 (post). Joints
// 1-3 put the wrist centre where the pose needs it -- joint 1 turns the
// arm's plane to it, or the other way round reaching back over the top;
// joints 2 and 3 fold the upper arm and forearm (elbow up or down). Joints
// 4-6 then give the orientation left, as roll-pitch-roll angles about the
// wrist's axes (wrist flipped or not). Eight answers at most; each is
// checked against the chain's forward kinematics before it is kept.

#include "spherical.h"

#include <algorithm>
#include <cmath>

namespace spherical {

namespace {

using Mat4 = std::array<double, 16>;  // row-major
using Mat3 = std::array<double, 9>;

Mat4 identity() {
  return {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
}

Mat4 mul(const Mat4& a, const Mat4& b) {
  Mat4 c{};
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) {
      double s = 0;
      for (int k = 0; k < 4; ++k) s += a[4 * i + k] * b[4 * k + j];
      c[4 * i + j] = s;
    }
  return c;
}

// A turn of `angle` about the unit `axis`, as a 4x4.
Mat4 turn(const double* axis, double angle) {
  const double x = axis[0], y = axis[1], z = axis[2];
  const double c = std::cos(angle), s = std::sin(angle), t = 1 - c;
  return {c + x * x * t,     x * y * t - z * s, x * z * t + y * s, 0,
          y * x * t + z * s, c + y * y * t,     y * z * t - x * s, 0,
          z * x * t - y * s, z * y * t + x * s, c + z * z * t,     0,
          0,                 0,                 0,                 1};
}

Mat3 mul3(const Mat3& a, const Mat3& b) {
  Mat3 c{};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      double s = 0;
      for (int k = 0; k < 3; ++k) s += a[3 * i + k] * b[3 * k + j];
      c[3 * i + j] = s;
    }
  return c;
}

Mat3 transpose3(const Mat3& a) {
  return {a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]};
}

Mat3 rotation(const Mat4& m) {
  return {m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]};
}

double wrap(double q) {
  q = std::fmod(q + M_PI, 2 * M_PI);
  if (q < 0) q += 2 * M_PI;
  return q - M_PI;
}

double clamp1(double v) { return std::max(-1.0, std::min(1.0, v)); }

}  // namespace

Mat4 tool0(const Chain& chain, const double* q) {
  Mat4 m = identity();
  for (int j = 0; j < 6; ++j) {
    Mat4 pre;
    std::copy(chain.pre + 16 * j, chain.pre + 16 * (j + 1), pre.begin());
    m = mul(mul(m, pre), turn(chain.axis + 3 * j, q[j]));
  }
  Mat4 post;
  std::copy(chain.post, chain.post + 16, post.begin());
  return mul(m, post);
}

int inverse(const Chain& chain, const Geometry& g, const double* pose,
            double* solutions, bool* valid) {
  const double* T = pose;  // tool0, row-major 4x4
  // The wrist centre: fixed in tool0's frame.
  double c[3];
  for (int i = 0; i < 3; ++i)
    c[i] = T[4 * i] * g.centre[0] + T[4 * i + 1] * g.centre[1] +
           T[4 * i + 2] * g.centre[2] + T[4 * i + 3];
  const Mat3 r_tool0 = {T[0], T[1], T[2], T[4], T[5], T[6], T[8], T[9],
                        T[10]};
  Mat3 basis, after;
  std::copy(g.wrist_basis, g.wrist_basis + 9, basis.begin());
  std::copy(g.after_wrist, g.after_wrist + 9, after.begin());
  const Mat3 basis_t = transpose3(basis), after_t = transpose3(after);
  std::fill(valid, valid + 8, false);
  int found = 0;
  const double r = std::hypot(c[0], c[1]);
  if (r < std::fabs(g.b) - 1e-12) return 0;
  const double alpha = std::atan2(c[1], c[0]);
  const double side = std::asin(clamp1(g.b / std::max(r, 1e-12)));
  for (int k = 0; k < 2; ++k) {
    const double phi = k == 0 ? alpha - side : alpha - M_PI + side;
    const double x = r * std::cos(alpha - phi);
    const double vx = x - g.s0x, vz = c[2] - g.s0z;
    const double d2 = vx * vx + vz * vz;
    const double cos_g = (d2 - g.l2 * g.l2 - g.l3 * g.l3) / (2 * g.l2 * g.l3);
    if (std::fabs(cos_g) > 1 + 1e-9) continue;
    for (int e = 0; e < 2; ++e) {
      const double gam = (e == 0 ? 1.0 : -1.0) * std::acos(clamp1(cos_g));
      const double upper =
          std::atan2(vx, vz) -
          std::atan2(g.l3 * std::sin(gam), g.l2 + g.l3 * std::cos(gam));
      double q[6];
      q[0] = g.sign[0] * phi;
      q[1] = g.sign[1] * (upper - g.ang_upper0);
      q[2] = g.sign[2] * (gam - g.gamma0);
      // Joint 4's frame for these three: the orientation left for 4-6.
      Mat4 m = identity();
      for (int j = 0; j < 3; ++j) {
        Mat4 pre;
        std::copy(chain.pre + 16 * j, chain.pre + 16 * (j + 1), pre.begin());
        m = mul(mul(m, pre), turn(chain.axis + 3 * j, q[j]));
      }
      Mat4 pre4;
      std::copy(chain.pre + 48, chain.pre + 64, pre4.begin());
      const Mat3 r4 = rotation(mul(m, pre4));
      const Mat3 w = mul3(mul3(basis_t, mul3(mul3(transpose3(r4), r_tool0),
                                             after_t)),
                          basis);
      // w = Rx(t4) Ry(t5) Rx(t6), in the wrist's own axes.
      const double sb = std::hypot(w[1], w[2]);
      for (int flip = 0; flip < 2; ++flip) {
        double t5 = std::atan2(sb, w[0]);
        double t4 = std::atan2(w[3], -w[6]);
        double t6 = std::atan2(w[1], w[2]);
        if (flip) {
          t5 = -t5;
          t4 += M_PI;
          t6 += M_PI;
        }
        if (sb < 1e-9) {  // the wrist singularity: only t4 + t6 counts
          t4 = std::atan2(w[7], w[4]);
          t5 = 0;
          t6 = 0;
        }
        q[3] = t4;
        q[4] = t5;
        q[5] = g.w_sign * t6;
        const int slot = 4 * k + 2 * e + flip;
        double* out = solutions + 6 * slot;
        for (int j = 0; j < 6; ++j) out[j] = wrap(q[j]);
        // Kept only if it really gives the pose.
        const Mat4 got = tool0(chain, out);
        double error = 0;
        for (int i = 0; i < 12; ++i)
          error = std::max(error, std::fabs(got[i] - T[i]));
        if (error < g.tolerance) {
          valid[slot] = true;
          ++found;
        }
      }
    }
  }
  return found;
}

}  // namespace spherical
