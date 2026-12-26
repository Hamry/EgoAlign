"""Chooses which generator supplies each episode of a training set."""

import collections
import functools
import itertools

from egoalign import augment
from egoalign import recover
from egoalign import teleop as teleop_lib
from egoalign import vary


def _after(make, tried):
    """Runs `make(skip)` late, skipping the mug positions tried before it."""
    yield from make(tried())


def episodes(traj, count, scene, radius, seed, size, planner='ramp',
             recoveries=0.0, varied=0.0, tally=None, teleop=0.0, extra=()):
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
        teleop: Share of scripted teleop stand-in picks (`teleop`). With the
            hover planner they take the positions after the clean episodes'.
        extra: More demo `Trajectory`s; the clean episodes are split evenly
            over `traj` and these, each on the positions after the last's.
            The other kinds use `traj` only.

    Raises:
        ValueError: If the shares exceed 1, `extra` is given without the hover
            planner, or as for `augment.check_demo`.
    """
    if recoveries + varied + teleop > 1:
        raise ValueError('the shares of episodes must not exceed 1 together')
    if extra and planner != 'hover':
        raise ValueError('several demos need the hover planner')
    _, radius = augment.prepare(traj, scene, radius)
    tally = collections.Counter() if tally is None else tally
    start = sum(tally.values())

    def tried():  # Mug positions proposed so far by this call.
        return sum(tally.values()) - start
    wrong = round(count * recoveries)
    other = min(round(count * varied), count - wrong)  # Both may round up.
    scripted = min(round(count * teleop), count - wrong - other)
    clean = count - wrong - other - scripted
    args = scene, radius, seed, size
    if planner == 'hover':
        demos = [traj, *extra]
        base = itertools.chain.from_iterable(
            _after(functools.partial(
                recover.generate, demo,
                clean // len(demos) + (i < clean % len(demos)), *args,
                (recover.CLEAN,), tally), tried)
            for i, demo in enumerate(demos))
    else:
        base = ((recover.CLEAN, *episode) for episode in augment.generate(
            traj, clean, scene, radius, seed, width=size, height=size,
            tally=tally))
    return itertools.chain(
        base, _after(functools.partial(teleop_lib.generate, traj, scripted,
                                       *args, tally=tally), tried),
        recover.generate(traj, wrong, *args, tally=tally),
        vary.generate(traj, other, *args, tally=tally))
