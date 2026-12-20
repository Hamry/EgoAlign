"""Checks pour motions and replays them in simulation."""

import collections
import itertools

import mujoco
import numpy as np

from egoalign import robot
from egoalign import sim
from egoalign.pour import motion
from egoalign.pour import scene

RADIUS = 0.08  # Half-width of the square of cup offsets [m].
TRANSIT, HOLD = 45, 30  # Frames before and after the motion.
# Below the Panda's 2.6 rad/s wrist limit; applies to every motion source.
MAX_SPEED, MAX_STRETCH = 2.3, 5.0
# Placements for checking motions, apart from training and test seeds.
CHECK_SEED, CHECKS, MIN_WINS = 900000, 10, 8
CORNERS = [(0, 0), *itertools.product((-RADIUS, RADIUS), repeat=2)]
POURED = 'poured'
# Solver seed near a comfortable arm pose, clear of the joint limits.
SEED_Q = np.array([-0.69, 0.65, 0.39, -1.76, 1.14, 1.47, -1.56])


def start_joints():
    """Joint angles of the shared start pose."""
    q, ok = robot.Panda(scene.build()).solve(motion.start_pose(), SEED_Q,
                                             iters=500)
    if not ok:
        raise ValueError('start pose is unreachable')
    return q


def joints(poses, offset, start):
    """Joint path: ease from `start` to the shifted motion, then hold.

    Returns:
        (T, 7) joint targets, or None if part of the motion is unreachable.
    """
    # Any scene with the same arm will do; this one has no beads to slow it.
    panda = robot.Panda(sim.build())
    q, path = start, []
    for pose in poses + np.r_[offset, np.zeros(6 - len(offset))]:
        # Loose tolerances would make the arm move in visible steps.
        q, ok = panda.solve(pose, q, iters=300, pos_tol=5e-4, rot_tol=2e-3)
        if not ok:
            return None
        path.append(q)
    t = np.linspace(0, 1, TRANSIT)[:, None]
    ease = start + (path[0] - start) * t * t * (3 - 2 * t)
    return np.vstack([ease, path, np.repeat(path[-1:], HOLD, 0)])


def speed(path):
    """Fastest joint motion along a path [rad/s]."""
    return float(np.abs(np.diff(path, axis=0)).max() * scene.FPS)


def slowdown_to_limit(load, start):
    """Slows `load(stretch)` until it obeys MAX_SPEED at every cup corner.

    Returns:
        (stretch, poses).

    Raises:
        ValueError: If the motion is unreachable or still too fast.
    """
    stretch = 1.0
    while stretch < MAX_STRETCH:
        poses = load(stretch)
        paths = [joints(poses, offset, start) for offset in CORNERS]
        if any(path is None for path in paths):
            raise ValueError('motion is unreachable')
        fastest = max(speed(path) for path in paths)
        if fastest <= MAX_SPEED:
            return stretch, poses
        stretch *= max(1.05, fastest / MAX_SPEED)
    raise ValueError('motion stays above the joint speed limit')


def prepare(load, start):
    """Speed-limits one motion source and checks that it pours cleanly.

    Args:
        load: Maps a time stretch to (T, 6) gripper poses.
        start: (7,) joint angles every episode starts from.

    Returns:
        (poses, one-line report).

    Raises:
        ValueError: If the motion is unreachable, too fast, or fails the pour
            or contact check too often.
    """
    stretch, poses = slowdown_to_limit(load, start)
    results = [reference(poses, CHECK_SEED + i, scene.CUP, start, oracle=True)
               for i in range(CHECKS)]
    counts = dict(collections.Counter(results))
    if results.count(POURED) < MIN_WINS:
        raise ValueError(f'check failed: {counts}')
    return poses, f'{stretch:.2f}x time, {len(poses)} frames, {counts}'


def reference(poses, seed, cup, start, oracle):
    """Outcome of replaying `poses` for the cup placement drawn from `seed`.

    The oracle is told where the cup is and how tall it is.
    """
    offset = np.random.default_rng(seed).uniform(-RADIUS, RADIUS, 2)
    known = np.r_[offset, cup[1] - scene.CUP[1]] if oracle else np.zeros(3)
    path = joints(poses, known, start)
    return 'unreachable' if path is None else play(path, offset, cup)


def play(path, offset, cup=scene.CUP):
    """Simulates a joint path until it pours or breaks the contact rule.

    Returns:
        POURED, 'missed', 'table' or 'cup'.
    """
    model = scene.build(np.add(scene.CUP_XY, offset), cup)
    data, substeps = scene.reset(model, path[0])
    rule = scene.ContactRule(model, data)
    for q in path:
        data.ctrl[:7] = q
        mujoco.mj_step(model, data, substeps)
        broken = rule.broken(data)
        if broken:
            return broken
        if scene.fraction_in_cup(data, cup) >= scene.SUCCESS_FRACTION:
            return POURED
    return 'missed'
