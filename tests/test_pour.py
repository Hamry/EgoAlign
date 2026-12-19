"""Pouring task: motion sources, contact rule and reference replays."""

import h5py
import numpy as np
import pytest

from egoalign import taskspace
from egoalign.pour import __main__ as pour_cli
from egoalign.pour import demos
from egoalign.pour import motion
from egoalign.pour import scene


def _write_tilt(path, degrees):
    """EgoDex-like file whose right hand tips from upright to `degrees`."""
    tilt = np.radians(np.linspace(0, degrees, 60))
    axis = np.column_stack([np.sin(tilt), np.cos(tilt), 0 * tilt])  # y up.
    with h5py.File(path, 'w') as f:
        for name, along in (('Index', 0.03), ('Middle', 0), ('Little', -0.05)):
            pose = np.tile(np.eye(4), (60, 1, 1))
            pose[:, :3, 3] = along * axis
            f[f'transforms/right{name}FingerKnuckle'] = pose


def test_human_tilt_is_kept_and_shallow_pours_are_rejected(tmp_path):
    _write_tilt(tmp_path / 'deep.hdf5', 110)
    poses = motion.from_egodex(tmp_path / 'deep.hdf5')
    axis = taskspace.euler_to_matrix(poses[:, 3:])[:, :, 0]
    assert np.degrees(np.arccos(axis[-1, 2])) == pytest.approx(110, abs=3)
    assert axis[-1, 0] > 0.9  # Tips towards +x.
    _write_tilt(tmp_path / 'shallow.hdf5', 60)
    with pytest.raises(ValueError, match='tips far enough'):
        motion.from_egodex(tmp_path / 'shallow.hdf5')


def test_pickup_is_trimmed_but_a_low_pour_is_rejected():
    tilt = np.radians(np.r_[np.zeros(30), np.linspace(0, 110, 30)])
    axis = np.column_stack([np.sin(tilt), 0 * tilt, np.cos(tilt)])
    height = scene.TABLE_Z + 0.25 * np.r_[np.linspace(0, 1, 30), np.ones(30)]
    position = np.column_stack([0 * tilt, 0 * tilt, height])
    # pylint: disable=protected-access
    keep = motion._pour_phase(position, axis)
    assert 0 < keep.start < 30
    assert motion.lowest_edge(position, axis)[keep].min() >= motion.TABLE_MARGIN
    with pytest.raises(ValueError, match='close to the table'):
        motion._pour_phase(position - [0, 0, 0.25], axis)


def test_only_the_oracle_fills_a_moved_cup():
    start, poses = demos.start_joints(), motion.two_stage()
    fastest = demos.speed(demos.joints(poses, (0, 0), start))
    assert fastest <= demos.MAX_SPEED
    assert demos.reference(poses, 5000, scene.CUP, start, True) == 'poured'
    assert demos.reference(poses, 5000, scene.CUP, start, False) != 'poured'


def test_touching_the_table_or_shoving_the_cup_fails():
    start, poses = demos.start_joints(), motion.two_stage()
    path = demos.joints(poses - np.r_[0, 0, 0.25, 0, 0, 0], (0, 0), start)
    assert demos.play(path, (0, 0)) == 'table'
    model = scene.build()
    data, _ = scene.reset(model, start)
    rule = scene.ContactRule(model, data)
    assert not rule.broken(data)
    data.body('cup').xpos[0] += 2 * scene.MAX_CUP_SHIFT
    assert rule.broken(data) == 'cup'


def test_convert_survives_bad_files_and_refuses_duplicates(
        tmp_path, monkeypatch, capsys):
    bad = tmp_path / 'bad.hdf5'
    bad.write_text('not hdf5')
    h5py.File(tmp_path / 'empty.hdf5', 'w').close()
    (tmp_path / 'bad.npy').write_text('stale')
    args = ['pour', 'convert', str(bad), str(tmp_path / 'empty.hdf5'),
            '--out', str(tmp_path)]
    monkeypatch.setattr('sys.argv', args)
    pour_cli.main()
    assert capsys.readouterr().out.count('rejected') == 2
    assert not (tmp_path / 'bad.npy').exists()
    monkeypatch.setattr('sys.argv', args + [str(bad)])
    with pytest.raises(SystemExit):
        pour_cli.main()
