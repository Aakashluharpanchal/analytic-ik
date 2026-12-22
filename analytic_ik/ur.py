"""
Universal Robots arms: ROS-Industrial's ur_kinematics (vendored, BSD),
its DH values set at run time, put in the URDF's base_link / tool0 frames.
"""

import numpy as np

from . import _kin
from .chain import wrap

# ur_kin's base is the URDF's base_link; its tip, turned this way, is
# tool0: tool0 = forward(q) @ TOOL0_FROM_TIP.
TOOL0_FROM_TIP = np.array([[0.0, 0.0, 1.0, 0.0],
                           [-1.0, 0.0, 0.0, 0.0],
                           [0.0, -1.0, 0.0, 0.0],
                           [0.0, 0.0, 0.0, 1.0]])

# The UR5's published DH values (m): the default arm.
UR5_DH = {'d1': 0.089159, 'a2': -0.425, 'a3': -0.39225, 'd4': 0.10915,
          'd5': 0.09465, 'd6': 0.0823}
DH_ORDER = ('d1', 'a2', 'a3', 'd4', 'd5', 'd6')


class URArm:
    """Every IK solution of a UR arm for TCP poses in base_link."""

    def __init__(self, dh=None, tool=None, q6_des: float = 0.0):
        """
        dh: the arm's DH values (m), d1 a2 a3 d4 d5 d6 (the UR5's if none).
        tool: the TCP in tool0's frame (4x4; none: tool0 itself).
        q6_des: joint 6 where it is free (the wrist singularity).
        """
        dh = UR5_DH if dh is None else dh
        self.dh = np.array([float(dh[k]) for k in DH_ORDER])
        self.tool = np.eye(4) if tool is None else np.asarray(tool, float)
        self.q6_des = float(q6_des)
        self.tip_from_tcp = np.linalg.inv(TOOL0_FROM_TIP @ self.tool)

    def ik(self, tcp_poses):
        """(N x 8 x 6 joint angles, N x 8 valid) for N TCP poses."""
        poses = np.asarray(tcp_poses, dtype=float).reshape(-1, 4, 4)
        tips = np.ascontiguousarray(poses @ self.tip_from_tcp)
        joints, valid = _kin.inverse_many(tips, self.q6_des, self.dh)
        joints = np.where(valid[..., None], wrap(np.nan_to_num(joints)),
                          0.0)
        return joints, valid

    def solve(self, tcp_pose):
        """The valid solutions for one TCP pose: K x 6 (K <= 8)."""
        joints, valid = self.ik(np.asarray(tcp_pose)[None])
        return joints[0][valid[0]]

    def fk(self, joints):
        """TCP poses (N x 4 x 4) for N x 6 joint angles."""
        q = np.asarray(joints, dtype=float).reshape(-1, 6)
        return np.array([_kin.forward(row, self.dh) @ TOOL0_FROM_TIP
                         @ self.tool for row in q])
