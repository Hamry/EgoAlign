"""Teleop stand-in and several demos: format, success, mug positions."""

import collections

import numpy as np

from egoalign import augment
from egoalign import mix

import test_replay


def test_teleop_episodes_match_format_and_succeed():
    demo = test_replay._pick(close=True)  # pylint: disable=protected-access
    tally = collections.Counter()
    # A second demo takes the clean positions after the first one's.
    episodes = list(mix.episodes(demo, 4, None, 0.03, 0, 32, 'hover',
                                 tally=tally, teleop=0.5, extra=[demo]))
    assert [kind for kind, *_ in episodes] == ['clean'] * 2 + ['teleop'] * 2
    for _, _, rollout in episodes:
        steps = len(rollout.actions)
        assert rollout.images.shape == (steps, 32, 32, 3)
        assert rollout.states.shape == rollout.actions.shape == (steps, 8)
    assert not np.allclose(episodes[0][1], episodes[1][1], atol=0.005)
    kept = sum(n for (_, ok), n in tally.items() if ok)
    assert kept >= 0.8 * sum(tally.values())
    # Teleop takes the proposals after those the clean episodes tried.
    places = np.random.default_rng([0, 2])
    proposals = [places.uniform(-0.03, 0.03, 2) for _ in range(20)]
    offset = episodes[2][1] - demo.poses[augment.grasp_frame(demo), :2]
    assert np.flatnonzero(np.isclose(proposals, offset).all(1))[0] >= 2
