"""Gymnasium API conformance and the blind/oracle reference policies."""

import pathlib
import sys

import gymnasium
from gymnasium.utils import env_checker
import numpy as np
import pytest

from egoalign import baseline
from egoalign import env

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / 'cloud'))
import make_synthetic_demo  # pylint: disable=wrong-import-position


@pytest.fixture(name='demo')
def _demo(tmp_path, monkeypatch):
    path = tmp_path / 'demo.npz'
    monkeypatch.setattr(sys, 'argv', ['make_synthetic_demo', str(path)])
    make_synthetic_demo.main()
    return path


def test_env_passes_gymnasium_checker(demo):
    pick = gymnasium.make(env.ENV_ID, demo=demo, size=64)
    env_checker.check_env(pick.unwrapped, skip_render_check=True)
    pick.close()


def test_only_the_oracle_lifts_a_moved_mug(demo):
    with env.PickMugEnv(demo, size=64) as pick:
        seed = next(s for s in range(50) if np.abs(
            pick.reset(seed=s)[1]['offset']).min() > 0.04)
        assert baseline.run_episode(pick, seed, oracle=True)[0]
        assert not baseline.run_episode(pick, seed, oracle=False)[0]


def test_unregistered_demo_is_rejected(demo, tmp_path):
    data = dict(np.load(demo))
    del data['camera_rot'], data['camera_pos']
    np.savez(tmp_path / 'bare.npz', **data)
    with pytest.raises(ValueError, match='camera'):
        env.PickMugEnv(tmp_path / 'bare.npz')


def test_episode_truncates(demo):
    with env.PickMugEnv(demo, size=64, max_steps=2) as pick:
        obs, _ = pick.reset(seed=0)
        hold = np.r_[obs['agent_pos'][:7], 0].astype(np.float32)
        assert not pick.step(hold)[3]
        assert pick.step(hold)[3]
