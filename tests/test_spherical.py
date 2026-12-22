"""Spherical wrists: the closed form against the URDF chain (numpy FK)."""

from pathlib import Path

import numpy as np
import pytest

from analytic_ik import SphericalArm, wrap

ROOT = Path(__file__).parent.parent
ARM = (ROOT / 'examples' / 'six_axis_arm.urdf').read_text()
TOL = 1e-6


def _side_offset(urdf, y):
    """The same arm with its shoulder `y` m to the side."""
    return urdf.replace('<origin xyz="0.15 0 0" rpy="0 0 0"/>',
                        f'<origin xyz="0.15 {y} 0" rpy="0 0 0"/>')


@pytest.mark.parametrize('urdf', [ARM, _side_offset(ARM, 0.05)],
                         ids=['inline', 'side-offset'])
def test_every_answer_reaches_the_pose(urdf):
    arm = SphericalArm(urdf)
    rng = np.random.default_rng(3)
    q = rng.uniform(arm.lower, arm.upper, (2000, 6))
    target = arm.chain.fk(q)                    # numpy, not the C++ FK
    joints, valid = arm.ik(target)
    assert valid.any(axis=1).all()
    reached = arm.chain.fk(joints[valid])
    assert np.abs(reached - np.repeat(target, valid.sum(axis=1), axis=0)
                  ).max() < TOL
    err = np.abs(wrap(joints - q[:, None])).max(axis=2)
    assert (np.where(valid, err, np.inf).min(axis=1) < 1e-6).all()
    assert valid.sum(axis=1).mean() > 4         # usually up to eight


def test_cpp_fk_matches_numpy():
    arm = SphericalArm(ARM)
    q = np.random.default_rng(4).uniform(-3, 3, (300, 6))
    assert np.abs(arm.fk(q) - arm.chain.fk(q)).max() < 1e-12


def test_a_tool():
    tool = np.eye(4)
    tool[:3, 3] = (0.0, 0.0, 0.2)
    arm = SphericalArm(ARM, tool=tool)
    q = np.random.default_rng(5).uniform(arm.lower, arm.upper, (300, 6))
    target = arm.fk(q)
    joints, valid = arm.ik(target)
    assert valid.any(axis=1).all()
    assert np.abs(arm.fk(joints[valid]) -
                  np.repeat(target, valid.sum(axis=1), axis=0)).max() < TOL


def test_a_wrist_that_does_not_meet_is_refused():
    bad = ARM.replace('<origin xyz="0.55 0 0" rpy="0 0 0"/>',
                      '<origin xyz="0.55 0.03 0" rpy="0 0 0"/>')
    with pytest.raises(ValueError, match='wrist'):
        SphericalArm(bad)


def test_out_of_reach_gives_nothing():
    arm = SphericalArm(ARM)
    pose = np.eye(4)
    pose[:3, 3] = (3.0, 0.0, 0.5)
    assert len(arm.solve(pose)) == 0
