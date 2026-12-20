"""Recovery episodes and the disturbed test."""

import collections
import json
import pathlib
import sys

import mujoco
import numpy as np
import pytest

from egoalign import arms
from egoalign import baseline
from egoalign import egodex
from egoalign import env
from egoalign import export
from egoalign import mix
from egoalign import nudge
from egoalign import recover
from egoalign import replay
from egoalign import sim
from egoalign import vary

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / 'cloud'))
import make_synthetic_demo  # pylint: disable=wrong-import-position

SCENE = {'hfov_deg': 65.0, 'cam_pos': (1.0, 0.0, 0.6),
         'cam_rot': sim.look_at((1.0, 0.0, 0.6), (0.5, 0.0, 0.05))}


def test_recoveries_start_after_the_mistake_and_succeed():
    traj = make_synthetic_demo.scripted_pick((0.5, 0.0))
    made = list(recover.generate(traj, 3, SCENE, size=64))
    assert {kind for kind, _, _ in made} == set(recover.TRAIN_KINDS)
    for kind, _, rollout in made:
        assert rollout.success
        assert len(rollout.images) == len(rollout.actions)
        # The first action holds the arm where it is and opens the hand.
        np.testing.assert_allclose(rollout.actions[0, :7],
                                   rollout.states[0, :7], atol=1e-5)
        assert rollout.actions[0, 7] == 0
        if kind == 'miss':
            assert rollout.states[0, 7] < 0.03


@pytest.mark.parametrize('name', ['ur5e', 'xarm7', 'so101'])
def test_every_arm_recovers(name):
    traj = make_synthetic_demo.scripted_pick((0.5, 0.0))
    tally = collections.Counter()
    made = list(mix.episodes(traj, 4, {**SCENE, 'robot': name}, 0.03, 0, 64,
                             recoveries=0.5, varied=0.25, tally=tally))
    assert [kind for kind, *_ in made] == ['clean', 'slide', 'push', 'varied']
    size = arms.ARMS[name].dof + 1
    assert all(r.success and r.actions.shape[1] == r.states.shape[1] == size
               for *_, r in made)
    assert sum(n for (_, kept), n in tally.items() if kept) == 4


def test_nudge_height_is_within_a_low_arms_reach():
    traj = make_synthetic_demo.scripted_pick((0.5, 0.0))
    arm = arms.ARMS['so101']
    assert traj.poses[0, 2] > arm.ceiling
    assert _nudge('push', traj, arm).height <= arm.ceiling


def test_varied_episodes_are_ordinary_picks_from_spread_out_starts():
    traj = make_synthetic_demo.scripted_pick((0.5, 0.0))
    made = list(vary.generate(traj, 3, SCENE, size=64))
    starts = np.array([rollout.states[0] for _, _, rollout in made])
    assert len(made) == 3 and all(r.success for *_, r in made)
    assert (starts[:, 7] > 0.07).all()
    assert (np.ptp(starts[:, :7], axis=0) > 0.01).all()


def test_mix_keeps_the_clean_episodes_and_the_shares():
    traj = make_synthetic_demo.scripted_pick((0.5, 0.0))
    args = traj, 4, SCENE, 0.08, 0, 64, 'hover'
    clean, mixed = list(mix.episodes(*args)), list(
        mix.episodes(*args, recoveries=0.25, varied=0.25))
    assert [kind for kind, *_ in mixed[:2]] == ['clean'] * 2
    assert [kind for kind, *_ in mixed[2:]] == ['slide', 'varied']
    for (*_, a), (*_, b) in zip(clean, mixed[:2]):
        np.testing.assert_array_equal(a.actions, b.actions)
    with pytest.raises(ValueError, match='exceed 1'):
        mix.episodes(*args, recoveries=0.6, varied=0.6)


def test_mix_never_exceeds_the_count_when_both_shares_round_up():
    traj = make_synthetic_demo.scripted_pick((0.5, 0.0))
    made = list(mix.episodes(traj, 3, SCENE, 0.08, 0, 64, 'hover',
                             recoveries=0.5, varied=0.5))
    assert len(made) == 3
    assert [kind for kind, *_ in made].count('varied') == 1


def test_clean_planned_episodes_start_at_the_demo_start():
    traj = make_synthetic_demo.scripted_pick((0.5, 0.0))
    (kind, _, first), (_, _, second) = recover.generate(
        traj, 2, SCENE, size=64, kinds=(recover.CLEAN,))
    assert kind == recover.CLEAN
    assert first.success and second.success
    np.testing.assert_allclose(first.states[0], second.states[0], atol=1e-3)


def test_nudges_are_seeded_and_keep_placements(tmp_path):
    demo = export.save_demo(tmp_path / 'demo.npz',
                            make_synthetic_demo.scripted_pick((0.5, 0.0)),
                            SCENE, 'pick up the mug')
    with env.PickMugEnv(demo, size=64) as calm, env.PickMugEnv(
            demo, size=64, disturb=True) as rough:
        kinds = {}
        for seed in range(12):
            offset = calm.reset(seed=seed)[1]['offset']
            np.testing.assert_array_equal(
                offset, rough.reset(seed=seed)[1]['offset'])
            kinds.setdefault(rough.nudge.kind, seed)
        assert calm.nudge is None
        assert set(kinds) == set(nudge.KINDS)
        seed = kinds['slide']
        assert baseline.run_episode(rough, seed, oracle=True)[0]
        assert not baseline.run_episode(rough, seed, oracle=True,
                                        react=False)[0]


def _nudge(kind, traj, arm=arms.ARMS['panda']):
    return next(n for n in (nudge.Nudge(np.random.default_rng(s), traj,
                                          np.zeros(2), 0.08, arm)
                            for s in range(50)) if n.kind == kind)


def test_drop_opens_the_hand_then_returns_control():
    disturbance = _nudge('drop', make_synthetic_demo.scripted_pick((0.5, 0.0)))
    model = sim.build()
    data = replay.reset(model, np.zeros(7))
    closed = np.r_[np.zeros(7), 1.0]
    assert disturbance.apply(model, data, closed)[7] == 1
    assert not disturbance.fired
    data.joint('mug').qpos[2] += 2 * nudge.DROP_HEIGHT
    mujoco.mj_forward(model, data)
    grips = [disturbance.apply(model, data, closed)[7]
             for _ in range(nudge.DROP_STEPS + 1)]
    assert grips == [0] * nudge.DROP_STEPS + [1]
    assert disturbance.fired and disturbance.done


@pytest.mark.parametrize('kind', ['slide', 'push'])
def test_nudge_fires_on_height_while_clear_of_the_mug(kind):
    traj = make_synthetic_demo.scripted_pick((0.5, 0.0))
    disturbance = _nudge(kind, traj)
    assert egodex.CLEARANCE <= disturbance.height <= traj.poses[0, 2]
    model = sim.build()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    tcp = data.site('tcp').xpos
    action = np.zeros(8)
    tcp[2] = disturbance.height + 0.01
    disturbance.apply(model, data, action)
    assert not disturbance.fired
    tcp[2] = disturbance.height - 0.001
    disturbance.apply(model, data, action)
    assert disturbance.fired
    assert disturbance.done == (kind == 'slide')


def test_arm_that_starts_low_is_nudged_at_once():
    traj = make_synthetic_demo.scripted_pick((0.5, 0.0))
    traj.poses[0, 2] = egodex.CLEARANCE / 2
    assert _nudge('slide', traj).height == egodex.CLEARANCE / 2


def test_unfired_nudges_are_logged(tmp_path):
    demo = export.save_demo(tmp_path / 'demo.npz',
                            make_synthetic_demo.scripted_pick((0.5, 0.0)),
                            SCENE, 'pick up the mug')
    log = tmp_path / 'eval' / 'nudges.jsonl'
    with env.PickMugEnv(demo, size=64, disturb=True, max_steps=2,
                        nudge_log=str(log)) as pick:
        start = pick.reset(seed=3)[0]['agent_pos']
        for _ in range(2):  # The arm stays up, so nothing fires.
            pick.step(np.r_[start[:7], 0.0])
    line = json.loads(log.read_text())
    assert (line['seed'], line['fired']) == (3, False)
