"""Chooses which generator supplies each episode of a training set."""

import itertools

from egoalign import augment
from egoalign import recover
from egoalign import vary


def episodes(traj, count, scene, radius, seed, size, planner='ramp',
             recoveries=0.0, varied=0.0, tally=None):
    """Yields (kind, mug xy, Rollout): clean episodes, then the others.

    Args:
        traj: Robot-frame `taskspace.Trajectory` of one pick.
        count: Episodes wanted in total.
        scene: `sim.build` camera and robot arguments.
        radius: Half-width of the square of mug offsets [m]; None for the
            arm's.
        seed: RNG seed.
        size: Image side length [px].
        planner: 'ramp' or 'hover', for the clean episodes.
        recoveries: Share of episodes that start just after a mistake.
        varied: Share of ordinary picks that start from varied arm poses.
        tally: Optional `collections.Counter`, as for `augment.generate`.

    Raises:
        ValueError: If the shares exceed 1, or as for `augment.check_demo`.
    """
    if recoveries + varied > 1:
        raise ValueError('recoveries and varied must not exceed 1 together')
    _, radius = augment.prepare(traj, scene, radius)
    wrong = round(count * recoveries)
    other = min(round(count * varied), count - wrong)  # Both may round up.
    clean = count - wrong - other
    args = scene, radius, seed, size
    if planner == 'hover':
        base = recover.generate(traj, clean, *args, (recover.CLEAN,), tally)
    else:
        base = ((recover.CLEAN, *episode) for episode in augment.generate(
            traj, clean, scene, radius, seed, width=size, height=size,
            tally=tally))
    return itertools.chain(
        base, recover.generate(traj, wrong, *args, tally=tally),
        vary.generate(traj, other, *args, tally=tally))
