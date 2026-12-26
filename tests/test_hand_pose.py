"""Tests for the hand-pose benchmark metrics."""

import numpy as np

from benchmarks import hand_pose
from egoalign import taskspace


def test_pa_mpjpe_ignores_similarity_transform():
    gt = np.random.default_rng(0).uniform(-0.05, 0.05, (21, 3)) + [0, 0, 0.5]
    rot = taskspace.euler_to_matrix([0.3, -0.5, 1.2])
    pred = 1.7 * gt @ rot.T + [0.1, 0.0, 0.2]
    e = hand_pose.errors(pred, gt)
    assert e['PA-MPJPE [mm]'] < 1e-6
    assert e['root-relative MPJPE [mm]'] > 1.0


def test_wrist_errors_measure_absolute_shift():
    gt = np.random.default_rng(1).uniform(-0.05, 0.05, (21, 3)) + [0, 0, 0.5]
    e = hand_pose.errors(gt + [0.03, 0.0, 0.04], gt)
    np.testing.assert_allclose(
        [e['wrist [mm]'], e['wrist xy [mm]'], e['wrist depth [mm]'],
         e['root-relative MPJPE [mm]']], [50.0, 30.0, 40.0, 0.0], atol=1e-9)
