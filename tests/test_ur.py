"""UR arms: the closed form against the UR5's URDF chain (numpy FK)."""

from pathlib import Path

import numpy as np
import pytest

from analytic_ik import URArm, UrdfChain, wrap

HERE = Path(__file__).parent
TOL = 1e-6                  # m and rotation-matrix entries


@pytest.fixture(scope='module')
def urdf_ur5():
    return UrdfChain((HERE / 'ur5_kinematics.urdf').read_text())


def test_fk_matches_the_urdf(urdf_ur5):
    q = np.random.default_rng(0).uniform(-np.pi, np.pi, (200, 6))
    assert np.abs(URArm().fk(q) - urdf_ur5.fk(q)).max() < 1e-9


def test_every_answer_reaches_the_pose(urdf_ur5):
    rng = np.random.default_rng(1)
    q = rng.uniform(-np.pi, np.pi, (2000, 6))
    joints, valid = URArm().ik(urdf_ur5.fk(q))
    assert valid.any(axis=1).mean() > 0.995       # singular poses aside
    reached = urdf_ur5.fk(joints[valid])
    target = np.repeat(urdf_ur5.fk(q), valid.sum(axis=1), axis=0)
    error = np.abs(reached - target).max(axis=(1, 2))
    # ur_kin snaps joint 5 to 0 within about 1e-3 rad of the wrist
    # singularity: those answers are near, the rest exact.
    snapped = np.abs(joints[valid][:, 4]) < 1e-12
    assert error[~snapped].max() < TOL
    assert error[snapped].max(initial=0.0) < 1e-3
    # The posture each pose came from is one of its answers.
    err = np.abs(wrap(joints - q[:, None])).max(axis=2)
    err = np.where(valid, err, np.inf).min(axis=1)
    assert (err < 1e-6).mean() > 0.995


def test_a_tool_and_other_dh_values(urdf_ur5):
    tool = np.eye(4)
    tool[:3, 3] = (0.0, 0.02, 0.16)
    ur10 = {'d1': 0.1273, 'a2': -0.612, 'a3': -0.5723, 'd4': 0.163941,
            'd5': 0.1157, 'd6': 0.0922}
    arm = URArm(dh=ur10, tool=tool)
    q = np.random.default_rng(2).uniform(-np.pi, np.pi, (500, 6))
    target = arm.fk(q)
    joints, valid = arm.ik(target)
    assert valid.any(axis=1).mean() > 0.99
    reached = arm.fk(joints[valid])
    assert np.abs(reached - np.repeat(target, valid.sum(axis=1), axis=0)
                  ).max() < TOL


def test_out_of_reach_gives_nothing():
    pose = np.eye(4)
    pose[:3, 3] = (2.0, 0.0, 0.5)
    assert len(URArm().solve(pose)) == 0
