"""Gymnasium API conformance and the blind/oracle reference policies."""

import json
import pathlib
import sys

import gymnasium
import mujoco
from gymnasium.utils import env_checker
import numpy as np
import pytest

from egoalign import arms
from egoalign import baseline
from egoalign import env
from egoalign import sim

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
        assert all(pick.stages.values())
        assert not baseline.run_episode(pick, seed, oracle=False)[0]
        assert not any(pick.stages.values())


def test_unregistered_demo_is_rejected(demo, tmp_path):
    data = dict(np.load(demo))
    del data['camera_rot'], data['camera_pos']
    np.savez(tmp_path / 'bare.npz', **data)
    with pytest.raises(ValueError, match='camera'):
        env.PickMugEnv(tmp_path / 'bare.npz')


def test_episode_truncates_and_logs_its_stages(demo, tmp_path):
    log = tmp_path / 'stages.jsonl'
    with env.PickMugEnv(demo, size=64, max_steps=2,
                        stage_log=str(log)) as pick:
        obs, _ = pick.reset(seed=0)
        hold = np.r_[obs['agent_pos'][:7], 0].astype(np.float32)
        assert not pick.step(hold)[3]
        *_, truncated, info = pick.step(hold)
        assert truncated and not info['reached']
    assert json.loads(log.read_text()) == {
        'seed': 0, **dict.fromkeys(env.STAGES, False)}


@pytest.mark.parametrize('robot', ['panda', 'ur5e', 'xarm7', 'so101'])
def test_grasp_needs_both_jaws(robot, monkeypatch):
    model, arm = sim.build(robot=robot), arms.ARMS[robot]
    data = mujoco.MjData(model)
    data.ctrl[-1] = arm.grip_ctrl[1]
    first, second = jaws = sim.jaws(model, arm)
    assert first and second and not first & second
    wrist = int(model.body_parentid[model.body(arm.tcp_body).id])
    for touching, held in (({wrist, *first}, False), (first, False),
                           ({min(first), min(second)}, True)):
        monkeypatch.setattr(sim, 'mug_contacts', lambda *_, t=touching: t)
        assert env.stages(model, data, arm, jaws)['grasped'] == held
