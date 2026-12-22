"""A URDF's six turning joints, base_link to tool0, and its kinematics."""

import math
import xml.etree.ElementTree as ET

import numpy as np


def wrap(q):
    """Put angles in -pi..pi."""
    return (np.asarray(q) + math.pi) % (2 * math.pi) - math.pi


def rot(axis, angle):
    """Rotations about unit `axis` by N angles: N x 3 x 3."""
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    t = 1.0 - c
    m = np.empty(np.shape(angle) + (3, 3))
    m[..., 0, 0], m[..., 0, 1], m[..., 0, 2] = \
        c + x * x * t, x * y * t - z * s, x * z * t + y * s
    m[..., 1, 0], m[..., 1, 1], m[..., 1, 2] = \
        y * x * t + z * s, c + y * y * t, y * z * t - x * s
    m[..., 2, 0], m[..., 2, 1], m[..., 2, 2] = \
        z * x * t - y * s, z * y * t + x * s, c + z * z * t
    return m


def origin(element) -> np.ndarray:
    """A URDF <origin> as a 4x4 transform."""
    m = np.eye(4)
    if element is None:
        return m
    xyz = [float(v) for v in element.get('xyz', '0 0 0').split()]
    r, p, y = [float(v) for v in element.get('rpy', '0 0 0').split()]
    m[:3, :3] = (rot((0, 0, 1), y) @ rot((0, 1, 0), p)
                 @ rot((1, 0, 0), r))
    m[:3, 3] = xyz
    return m


def inv(m):
    """Invert rigid transforms (... x 4 x 4)."""
    r = np.swapaxes(m[..., :3, :3], -1, -2)
    out = np.zeros_like(m)
    out[..., :3, :3] = r
    out[..., :3, 3] = -np.einsum('...ij,...j->...i', r, m[..., :3, 3])
    out[..., 3, 3] = 1.0
    return out


class UrdfChain:
    """
    An arm's URDF as six turning joints from `base` to `tip`.

    pre[k]: joint k's frame in the frame before it (fixed joints folded
    in); axis[k]: its axis in its own frame; post: the tip in link 6's
    frame; limits[k]: (lower, upper) in rad.
    """

    def __init__(self, urdf: str, base: str = 'base_link',
                 tip: str = 'tool0'):
        tree = ET.fromstring(urdf)
        joints = {j.find('child').get('link'): j
                  for j in tree.findall('joint')}
        path, link = [], tip
        while link in joints and link != base:
            path.append(joints[link])
            link = joints[link].find('parent').get('link')
        if link != base:
            raise ValueError(f'the URDF has no chain from {base} to {tip}')
        path.reverse()
        self.pre, self.axis, self.limits, self.names = [], [], [], []
        fixed = np.eye(4)
        for joint in path:
            if joint.get('type') in ('revolute', 'continuous'):
                self.pre.append(fixed @ origin(joint.find('origin')))
                axis = joint.find('axis')
                v = np.array([float(a) for a in axis.get('xyz').split()]
                             if axis is not None else [1.0, 0, 0])
                self.axis.append(v / np.linalg.norm(v))
                limit = joint.find('limit')
                lo = float(limit.get('lower', -2 * math.pi)) \
                    if limit is not None else -2 * math.pi
                hi = float(limit.get('upper', 2 * math.pi)) \
                    if limit is not None else 2 * math.pi
                self.limits.append((lo, hi))
                self.names.append(joint.get('name'))
                fixed = np.eye(4)
            elif joint.get('type') == 'fixed':
                fixed = fixed @ origin(joint.find('origin'))
            else:
                raise ValueError(f"joint {joint.get('name')}: "
                                 f"{joint.get('type')} is not supported")
        if len(self.pre) != 6:
            raise ValueError(f'{len(self.pre)} turning joints, not 6')
        self.pre = np.array(self.pre)
        self.axis = np.array(self.axis)
        self.post = fixed

    def links(self, q) -> np.ndarray:
        """The frames of the base and links 1-6: N x 7 x 4 x 4."""
        q = np.atleast_2d(np.asarray(q, dtype=float))
        n = len(q)
        out = np.zeros((n, 7, 4, 4))
        m = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
        out[:, 0] = m
        turn = np.zeros((n, 4, 4))
        turn[:, 3, 3] = 1.0
        for k in range(6):
            turn[:, :3, :3] = rot(self.axis[k], q[:, k])
            m = m @ self.pre[k] @ turn
            out[:, k + 1] = m
        return out

    def fk(self, q) -> np.ndarray:
        """The tip for N x 6 joint angles: N x 4 x 4 (numpy)."""
        return self.links(q)[:, 6] @ self.post
