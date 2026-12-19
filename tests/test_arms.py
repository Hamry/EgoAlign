"""Every supported arm performs the same demo."""

import collections
import pathlib
import sys

import mujoco
import numpy as np
import pytest

from egoalign import arms
from egoalign import augment
from egoalign import baseline
from egoalign import env
from egoalign import export
from egoalign import replay
from egoalign import robot as robot_lib
from egoalign import sim

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / 'cloud'))
import make_synthetic_demo  # pylint: disable=wrong-import-position


@pytest.fixture(name='demo')
def _demo(tmp_path, monkeypatch):
    path = tmp_path / 'demo.npz'
    monkeypatch.setattr(sys, 'argv', ['make_synthetic_demo', str(path)])
    make_synthetic_demo.main()
    return path


@pytest.mark.parametrize('robot', arms.ARMS)
def test_arm_lifts_a_moved_mug(robot, demo):
    with env.PickMugEnv(demo, size=64, robot=robot) as pick:
        obs, info = pick.reset(seed=3)
        assert np.abs(info['offset']).max() > 0.04
        size = arms.ARMS[robot].dof + 1
        assert obs['agent_pos'].shape == pick.action_space.shape == (size,)
        assert baseline.run_episode(pick, 3, oracle=True)[0]
    traj, scene, _ = export.load_trajectory(demo)
    _, rollout = next(augment.generate(traj, 1, {**scene, 'robot': robot},
                                       width=64, height=64))
    assert rollout.states.shape[1] == rollout.actions.shape[1] == size


def test_model_remembers_its_arm():
    for name, arm in arms.ARMS.items():
        assert arms.of(sim.build(robot=name)) is arm


@pytest.mark.parametrize('robot', ['ur5e', 'xarm7', 'so101'])
def test_near_mug_is_not_hit_when_grasping_at_yaw_90(robot, demo):
    with env.PickMugEnv(demo, size=64, robot=robot) as pick:
        pick.traj.poses[:, 5] = np.pi / 2
        actions = baseline.actions_for(pick.traj, (-0.05, -0.05), robot)
        pick.reset(options={'offset': (-0.05, -0.05)})
        assert any(pick.step(a)[2] for a in actions)


def test_gripper_and_ceiling_helpers():
    arm = arms.ARMS['so101']
    model = sim.build(robot='so101')
    data = replay.reset(model, np.array(arm.ready))
    assert not arm.is_closed(data)
    replay.apply_action(data, np.r_[arm.ready, 1.0])
    assert arm.is_closed(data)
    assert arm.clip(np.ones((2, 6)))[:, 2].max() == arm.ceiling


def test_lift_above_the_ceiling_is_rejected(demo):
    traj, _, _ = export.load_trajectory(demo)
    traj.poses[:, 2] += 0.06
    with pytest.raises(ValueError, match='ceiling'):
        next(augment.generate(traj, 1, {'robot': 'so101'}))


def test_tally_counts_every_attempt(demo):
    traj, scene, _ = export.load_trajectory(demo)
    traj.poses[:, 0] += 0.3  # Far mugs are out of the Panda's reach.
    tally = collections.Counter()
    kept = list(augment.generate(traj, 9, scene, max_attempts=9, width=64,
                                 height=64, tally=tally))
    assert sum(tally.values()) == 9
    assert sum(n for (_, ok), n in tally.items() if ok) == len(kept) < 9


def test_arm_touching_itself_is_seen_in_a_running_simulation():
    model = sim.build(robot='so101')
    data = replay.reset(model, np.array(arms.ARMS['so101'].ready))
    arm = robot_lib.Panda(model)
    assert 'self' not in arm.collisions(data)
    data.qpos[:5] = [0.0, -1.74, 1.69, 1.65, 0.0]  # Folded onto its base.
    mujoco.mj_forward(model, data)
    assert 'self' in arm.collisions(data)
