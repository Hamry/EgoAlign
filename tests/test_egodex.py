"""EgoDex loading on a synthetic episode: no dataset needed."""

import h5py
import numpy as np
import pytest

from egoalign import augment
from egoalign import egodex
from egoalign import validate


def _write(path, height):
    """Right hand reaching 10 cm left while following `height` (world y)."""
    n = len(height)
    camera = np.eye(4)
    camera[:3, :3] = np.diag([1.0, -1.0, -1.0])  # Level, looking along -z.
    camera[:3, 3] = [0.0, 1.3, 0.0]
    wrist = np.column_stack([np.linspace(0.2, 0.1, n), height,
                             np.full(n, -0.4)])
    rng = np.random.default_rng(0)
    with h5py.File(path, 'w') as f:
        f['transforms/camera'] = np.tile(camera, (n, 1, 1))
        for name in egodex.JOINTS:
            pose = np.tile(np.eye(4), (n, 1, 1))
            pose[:, :3, 3] = wrist + rng.uniform(-0.03, 0.03, 3)
            f[f'transforms/right{name}'] = pose


def test_pick_lands_on_grasp_point_and_validates(tmp_path):
    height = np.r_[np.linspace(1.2, 1.0, 30), np.linspace(1.0, 1.12, 15)]
    _write(tmp_path / 'ep.hdf5', height)
    traj, scene = egodex.load_pick(tmp_path / 'ep.hdf5')
    grasp = augment.grasp_frame(traj)
    np.testing.assert_allclose(traj.poses[grasp, :3], [0.5, 0, 0.07],
                               atol=1e-6)
    assert traj.poses[-1, 2] > 0.17
    low = traj.poses[:grasp, 2] < egodex.CLEARANCE
    np.testing.assert_allclose(traj.poses[:grasp][low, :2],
                               np.tile([0.5, 0], (low.sum(), 1)), atol=1e-6)
    # Human camera is 0.4 m behind the scene: robot +y with a 90 deg base yaw.
    assert scene['cam_pos'][1] > 0.3
    assert validate.validate(traj).valid


@pytest.mark.parametrize('rise', [0.0, 0.075])
def test_too_small_a_lift_is_rejected(tmp_path, rise):
    _write(tmp_path / 'ep.hdf5', np.r_[np.linspace(1.2, 1.0, 30),
                                       np.linspace(1.0, 1.0 + rise, 15)])
    with pytest.raises(ValueError, match='no lift'):
        egodex.load_pick(tmp_path / 'ep.hdf5')
