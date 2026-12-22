"""
Six-axis arms whose last three axes meet in one point (a spherical
wrist), read from their URDF.

Joints 1-3 put the wrist centre where the pose needs it: joint 1 turns
the arm's plane to it (or the other way round, reaching back over the
top), joints 2 and 3 fold the upper arm and forearm so the centre lands
on it (elbow up or down). Joints 4-6 then give the orientation that is
left: three turns about the wrist's axes (wrist flipped or not). Eight
answers at most, solved in C++ (src/spherical.cpp).

The shape this needs is checked when the arm is made: joint 1 about the
base Z axis, joints 2 and 3 across the arm, a roll-pitch-roll wrist whose
axes meet. The closed form is then tested against the URDF's forward
kinematics on random postures; an arm it does not fit is refused.
"""

import math

import numpy as np

from . import _kin
from .chain import UrdfChain, inv, wrap

TOLERANCE = 1e-6        # m and rotation-matrix entries, after FK


def _ang(v):
    """The angle of an x-z vector, growing as it turns about +Y."""
    return math.atan2(v[0], v[2])


def _closest(p1, d1, p2, d2):
    """The midpoint of the closest points of two lines."""
    w = p1 - p2
    a, b, c = d1 @ d1, d1 @ d2, d2 @ d2
    d, e = d1 @ w, d2 @ w
    den = a * c - b * b
    if abs(den) < 1e-12:
        return p1
    s = (b * e - c * d) / den
    t = (a * e - b * d) / den
    return (p1 + s * d1 + p2 + t * d2) / 2


class SphericalArm:
    """Every IK solution of a spherical-wrist arm, from its URDF."""

    def __init__(self, urdf: str, base: str = 'base_link',
                 tip: str = 'tool0', tool=None):
        """tool: the TCP in the tip's frame (4x4; none: the tip itself)."""
        self.chain = UrdfChain(urdf, base, tip)
        self.tool = np.eye(4) if tool is None else np.asarray(tool, float)
        self.lower = np.array([a for a, _b in self.chain.limits])
        self.upper = np.array([b for _a, b in self.chain.limits])
        self.geometry = self._geometry()
        self._check()

    def _geometry(self) -> np.ndarray:
        """Work out, at zero, what the closed form needs; check the shape."""
        chain = self.chain
        zero = chain.links(np.zeros(6))[0]
        before = zero[:6] @ chain.pre
        points = before[:, :3, 3]
        dirs = np.einsum('kij,kj->ki', before[:, :3, :3], chain.axis)
        z, y = np.array([0, 0, 1.0]), np.array([0, 1.0, 0])
        if abs(abs(dirs[0] @ z) - 1) > 1e-9 or \
                np.hypot(*points[0][:2]) > 1e-9:
            raise ValueError('joint 1 does not turn about the base Z axis')
        for k in (1, 2):
            if abs(abs(dirs[k] @ y) - 1) > 1e-9:
                raise ValueError(f'joint {k + 1} is not across the arm')
        sign = [float(np.sign(dirs[0] @ z)), float(np.sign(dirs[1] @ y)),
                float(np.sign(dirs[2] @ y))]
        # The wrist centre: where joints 4 and 5 meet (6 must pass it too).
        centre = _closest(points[3], dirs[3], points[4], dirs[4])
        for k in (3, 4, 5):
            if np.linalg.norm(np.cross(centre - points[k], dirs[k])) > 1e-6:
                raise ValueError('the wrist axes do not meet in a point')
        tip = zero[6] @ chain.post
        # The centre, seen from the tip: fixed, as joint 6 turns about it.
        centre_in_tip = (inv(tip) @ np.append(centre, 1.0))[:3]
        s0, e0 = points[1], points[2]
        l2 = float(np.hypot(*(e0 - s0)[[0, 2]]))
        l3 = float(np.hypot(*(centre - e0)[[0, 2]]))
        ang_upper0 = _ang(e0 - s0)
        gamma0 = _ang(centre - e0) - ang_upper0
        # The wrist: u (joint 4), v (joint 5), w (joint 6), in joint 4's
        # frame; w = +-u for a roll-pitch-roll wrist.
        r5 = chain.pre[4][:3, :3]
        r6 = chain.pre[5][:3, :3]
        u = chain.axis[3]
        v = r5 @ chain.axis[4]
        w = r5 @ r6 @ chain.axis[5]
        if abs(u @ v) > 1e-9 or abs(abs(u @ w) - 1) > 1e-9:
            raise ValueError('the wrist is not a roll-pitch-roll wrist')
        wrist_basis = np.column_stack([u, v, np.cross(u, v)])
        w_sign = float(np.sign(u @ w))
        after_wrist = r5 @ r6 @ chain.post[:3, :3]
        # spherical.h's Geometry, field by field (33 numbers).
        return np.concatenate([
            centre_in_tip, [s0[0], s0[2], centre[1], l2, l3, ang_upper0,
                            gamma0], sign, [w_sign], wrist_basis.ravel(),
            after_wrist.ravel(), [TOLERANCE]])

    def _check(self):
        """Check the closed form against the URDF on random postures."""
        rng = np.random.default_rng(7)
        q = rng.uniform(self.lower, self.upper, (300, 6))
        joints, valid = self.ik(self.fk(q))
        if valid.any(axis=1).mean() < 0.99:
            raise ValueError("the closed form misses this arm's poses")
        found = np.abs(wrap(joints - q[:, None, :])).max(axis=2)
        found = np.where(valid, found, np.inf)
        if (found.min(axis=1) > 1e-5).mean() > 0.01:
            raise ValueError('the closed form does not give the postures')

    def ik(self, tcp_poses):
        """(N x 8 x 6 joint angles, N x 8 valid) for N TCP poses."""
        poses = np.asarray(tcp_poses, dtype=float).reshape(-1, 4, 4)
        tips = np.ascontiguousarray(poses @ inv(self.tool))
        return _kin.spherical_many(
            tips, np.ascontiguousarray(self.chain.pre),
            np.ascontiguousarray(self.chain.axis),
            np.ascontiguousarray(self.chain.post), self.geometry)

    def solve(self, tcp_pose):
        """The valid solutions for one TCP pose: K x 6 (K <= 8)."""
        joints, valid = self.ik(np.asarray(tcp_pose)[None])
        return joints[0][valid[0]]

    def fk(self, joints):
        """TCP poses (N x 4 x 4) for N x 6 joint angles (C++)."""
        q = np.ascontiguousarray(
            np.asarray(joints, dtype=float).reshape(-1, 6))
        return _kin.spherical_forward(
            q, np.ascontiguousarray(self.chain.pre),
            np.ascontiguousarray(self.chain.axis),
            np.ascontiguousarray(self.chain.post)) @ self.tool
