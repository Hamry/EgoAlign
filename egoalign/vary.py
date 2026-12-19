"""Ordinary picks that begin from varied arm poses; nothing has gone wrong.

A control for `recover`: it shows how much of the benefit of recovery data
comes from varied starts alone. The hand is open and empty, the mug is still.
"""

import collections

import mujoco
import numpy as np

from egoalign import arms
from egoalign import augment
from egoalign import recover
from egoalign import replay
from egoalign import robot
from egoalign import sim

KIND = 'varied'
# Joint noise giving about the spread of recovery starts [rad].
NOISE_RAD = 0.25
MIN_HEIGHT = 0.04  # Fingertips stay this far above the table [m].


def _start(panda, traj, radius, rng):
    """Draws an arm pose around the demo's approach, or None if too low.

    The approach aims at a random spot unrelated to the mug.
    """
    arm = arms.of(panda.model)
    aimed = augment.retarget(traj, rng.uniform(-radius, radius, 2),
                             arm.clear_height)
    step = rng.integers(0, augment.grasp_frame(traj) + 1)
    noise = rng.uniform(-NOISE_RAD, NOISE_RAD, arm.dof)
    joints = replay.joint_path(panda.model, aimed[:step + 1])
    if joints is None:
        return None
    q = np.clip(joints[-1] + noise, panda.lo, panda.hi)
    panda.forward(q)
    return q if panda.tcp_pose()[0][2] >= MIN_HEIGHT else None


def _touching(model, data):
    """Whether the arm touches itself, the mug or the table."""
    if 'self' in robot.Panda(model).collisions(data):
        return True
    scene = {model.geom(name).id for name in ('mug', 'table')}
    return any(len(scene & set(pair)) == 1
               for pair in data.contact.geom.tolist())


def generate(traj, n, scene_kwargs=None, radius=None, seed=0, size=256,
             tally=None):
    """Yields up to `n` successful (KIND, mug xy, Rollout) picks.

    Gives up after 4 * n attempts, like `recover.generate`. `radius`, `tally`
    and the errors raised are as for `augment.generate`.
    """
    _, radius = augment.prepare(traj, scene_kwargs, radius)
    tally = collections.Counter() if tally is None else tally
    rng = np.random.default_rng([seed, 3])  # Streams 1, 2: `recover`.
    src = traj.poses[augment.grasp_frame(traj), :2]
    found = 0
    for _ in range(4 * n):
        if found == n:
            return
        mug_xy = src + rng.uniform(-radius, radius, 2)
        model = sim.build(mug_xy=tuple(mug_xy), width=size, height=size,
                          **(scene_kwargs or {}))
        q = _start(robot.Panda(model), traj, radius, rng)
        if q is None:
            continue
        substeps = replay.control_substeps(model, traj.fps)
        data = replay.reset(model, q)
        mujoco.mj_forward(model, data)
        if _touching(model, data):
            continue
        # Rejected starts are not tallied: they say nothing about the mug.
        where = augment.region(mug_xy[0] - src[0], radius)
        actions = recover.plan(model, traj, data)
        if actions is None:
            tally[where, False] += 1
            continue
        rollout = recover.record(model, data, actions, substeps, size)
        tally[where, rollout.success] += 1
        if rollout.success:
            found += 1
            yield KIND, mug_xy, rollout
