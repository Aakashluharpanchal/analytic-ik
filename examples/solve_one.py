"""Every joint solution for one tool0 pose of the example arm."""

from pathlib import Path

import numpy as np

from analytic_ik import SphericalArm

arm = SphericalArm((Path(__file__).parent / 'six_axis_arm.urdf').read_text())
pose = arm.fk(np.radians([20, 10, -30, 40, 60, -15]))[0]
np.set_printoptions(precision=1, suppress=True)
print('tool0:\n', pose.round(4))
for q in arm.solve(pose):
    print(np.degrees(q))
