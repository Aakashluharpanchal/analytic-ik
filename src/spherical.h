// Closed-form inverse kinematics of a spherical-wrist arm (spherical.cpp).

#ifndef ANALYTIC_IK_SPHERICAL_H
#define ANALYTIC_IK_SPHERICAL_H

#include <array>

namespace spherical {

// The arm's URDF chain, base_link to tool0 (all row-major, metres).
struct Chain {
  const double* pre;   // 6 x 4 x 4: each joint's frame in the one before
  const double* axis;  // 6 x 3: each joint's axis in its own frame
  const double* post;  // 4 x 4: tool0 in link 6's frame
};

// What the closed form needs, worked out once from the chain at zero.
struct Geometry {
  double centre[3];       // the wrist centre in tool0's frame
  double s0x, s0z;        // joint 2's axis at zero (x, z)
  double b;               // the wrist centre's sideways offset (y)
  double l2, l3;          // upper arm, forearm (joint 2-3, 3-centre)
  double ang_upper0;      // the upper arm's angle at zero
  double gamma0;          // the elbow's angle at zero
  double sign[3];         // joints 1-3: +1 or -1 (their axes' directions)
  double w_sign;          // joint 6 along joint 4 (+1) or against it (-1)
  double wrist_basis[9];  // joint 4, 5 and their cross, as columns
  double after_wrist[9];  // joints 5, 6 and tool0's fixed turns
  double tolerance;       // m / rotation entries, after FK
};

// tool0 for joint angles q (6).
std::array<double, 16> tool0(const Chain& chain, const double* q);

// Every solution for one tool0 pose (4 x 4): writes 8 x 6 angles in
// -pi..pi and 8 valid flags; gives how many are valid.
int inverse(const Chain& chain, const Geometry& g, const double* pose,
            double* solutions, bool* valid);

}  // namespace spherical

#endif  // ANALYTIC_IK_SPHERICAL_H
