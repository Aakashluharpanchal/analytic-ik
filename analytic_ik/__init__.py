"""
Closed-form inverse kinematics in C++, for Python.

A target pose in, every valid joint solution out (up to eight), for many
poses at once. No planning pipeline, no ROS graph.

    from analytic_ik import URArm, SphericalArm

    ur5 = URArm()                                   # UR5 DH by default
    joints, valid = ur5.ik(poses)                   # N x 8 x 6, N x 8

    arm = SphericalArm(open('arm.urdf').read())     # base_link -> tool0
    joints, valid = arm.ik(poses)

Every answer is checked with forward kinematics before it is returned.
"""

from .chain import UrdfChain, wrap
from .spherical import SphericalArm
from .ur import UR5_DH, URArm

__all__ = ['SphericalArm', 'UR5_DH', 'URArm', 'UrdfChain', 'wrap']
