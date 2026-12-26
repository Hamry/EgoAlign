"""Augmentation: retargeting math and end-to-end generation."""

import collections

import numpy as np
import pytest

from egoalign import pipeline
from egoalign import register
from egoalign import validate

from egoalign import augment
from egoalign import export
from egoalign import taskspace

import test_replay


def test_retarget_keeps_start_and_shifts_after_grasp():
    traj = test_replay._pick(close=True)  # pylint: disable=protected-access
    g = augment.grasp_frame(traj)
    out = augment.retarget(traj, (0.05, -0.02))
    np.testing.assert_allclose(out.poses[0], traj.poses[0])
    np.testing.assert_allclose(out.poses[g:, :2] - traj.poses[g:, :2],
                               np.tile([0.05, -0.02], (len(traj) - g, 1)))
    np.testing.assert_allclose(out.poses[:, 2:], traj.poses[:, 2:])


def test_generate_and_roundtrip(tmp_path):
    traj = test_replay._pick(close=True)  # pylint: disable=protected-access
    episodes = list(augment.generate(traj, 2, radius=0.03, width=64,
                                     height=64))
    assert len(episodes) == 2
    mug_xy, rollout = episodes[1]
    assert rollout.success and not np.allclose(mug_xy, test_replay.MUG)
    path = export.save_rollout(tmp_path / 'r.npz', rollout, 'pick', 30.0)
    assert np.load(path)['images'].shape == rollout.images.shape


def test_load_trajectory_roundtrip(tmp_path):
    poses = np.zeros((3, 6))
    np.savez(tmp_path / 'ep.npz',
             actions=np.c_[poses, [0, 1, 1]].astype(np.float32),
             fps=np.array(30.0), fov_deg=np.array(60.0),
             instruction=np.array('pick'), camera_rot=np.eye(3),
             camera_pos=np.ones(3))
    traj, scene, instruction = export.load_trajectory(tmp_path / 'ep.npz')
    assert isinstance(traj, taskspace.Trajectory)
    assert traj.gripper.tolist() == [False, True, True]
    assert scene['hfov_deg'] == 60.0 and scene['cam_pos'] == (1.0, 1.0, 1.0)
    assert instruction == 'pick'


def test_save_episode_feeds_load_trajectory(tmp_path):
    traj = test_replay._pick(close=True)  # pylint: disable=protected-access
    ext = register.Extrinsics(np.eye(3), np.array([1.0, 0.0, 0.5]))
    verdict = validate.Verdict(True, None, None, np.zeros((len(traj), 7)))
    result = pipeline.Result(traj, None, verdict, True, len(traj), {}, ext,
                             60.0)
    path = export.save_episode(tmp_path / 'ep.npz', result, 'pick')
    loaded, scene, _ = export.load_trajectory(path)
    np.testing.assert_allclose(loaded.poses, traj.poses, atol=1e-6)
    np.testing.assert_allclose(scene['cam_rot'], np.eye(3))
    assert scene['hfov_deg'] == 60.0


def _descent(heights):
    poses = np.zeros((len(heights), 6))
    poses[:, 2] = heights
    closed = np.arange(len(heights)) >= len(heights) - 5
    return taskspace.Trajectory(poses, closed, 30.0)


def test_retarget_ignores_an_early_dip():
    heights = np.r_[0.15, 0.13, np.full(28, 0.2), np.full(15, 0.07)]
    out = augment.retarget(_descent(heights), (0.08, 0.08), clear_height=0.14)
    steps = np.linalg.norm(np.diff(out.poses[:, :2], axis=0), axis=1)
    assert steps.max() * 30 < 0.6
    np.testing.assert_allclose(out.poses[29:, :2], 0.08)


def test_retarget_stands_still_below_the_clear_height():
    heights = np.r_[np.full(10, 0.08), np.full(15, 0.2), np.full(5, 0.1),
                    np.full(15, 0.2), np.full(15, 0.07)]
    demo = _descent(heights)
    out = augment.retarget(demo, (0.08, 0.08), clear_height=0.14)
    moved = np.any(np.diff(out.poses[:, :2], axis=0), axis=1)
    assert moved.any() and not moved[heights[1:] < 0.14].any()


@pytest.mark.parametrize('heights', [
    np.full(40, 0.1),  # Never above the mug.
    np.r_[np.full(5, 0.2), np.full(35, 0.07)],  # Too briefly above it.
    np.r_[np.full(30, 0.08), np.full(5, 0.2), np.full(15, 0.07)]])
def test_retarget_rejects_no_time_above_the_mug(heights):
    with pytest.raises(ValueError, match='sideways'):
        augment.retarget(_descent(heights), (0.08, 0.0), clear_height=0.14)


def test_thin_regions():
    tally = collections.Counter({('near', True): 2, ('near', False): 8,
                                 ('middle', True): 9, ('far', False): 1})
    assert augment.thin_regions(tally, 0.5) == ['near']
    assert not augment.thin_regions(tally, 0.0)


def test_randomized_visuals_are_seeded_and_leave_physics_alone():
    traj = test_replay._pick(close=True)  # pylint: disable=protected-access

    def first(visuals):
        return next(augment.generate(traj, 1, {'visuals': visuals},
                                     radius=0.03, width=64, height=64))[1]

    clean, looks, again = first(None), first('train'), first('train')
    np.testing.assert_array_equal(looks.images, again.images)
    assert np.abs(looks.images.astype(int) - clean.images).mean() > 5
    np.testing.assert_array_equal(looks.states, clean.states)
    np.testing.assert_array_equal(looks.actions, clean.actions)
