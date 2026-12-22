"""Time the solvers on random reachable poses: python3 examples/benchmark.py"""

from pathlib import Path
import time

import numpy as np

from analytic_ik import SphericalArm, URArm

N = 100_000
rng = np.random.default_rng(0)
here = Path(__file__).parent

arms = {
    'UR5 (ur_kinematics)': URArm(),
    'six-axis spherical wrist': SphericalArm(
        (here / 'six_axis_arm.urdf').read_text()),
}
for name, arm in arms.items():
    lower = getattr(arm, 'lower', -np.pi)
    upper = getattr(arm, 'upper', np.pi)
    poses = arm.fk(rng.uniform(lower, upper, (N, 6)))
    best = np.inf
    for _ in range(3):
        start = time.perf_counter()
        joints, valid = arm.ik(poses)
        best = min(best, time.perf_counter() - start)
    print(f'{name}: {N} poses in {best * 1e3:.0f} ms '
          f'({best / N * 1e6:.2f} us a pose), '
          f'{valid.sum(axis=1).mean():.1f} answers a pose')
