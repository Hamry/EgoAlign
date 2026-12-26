"""Teleop stand-in: scripted picks that know the mug, with human-like noise.

A baseline for "does human video replace teleop?". It is not real teleop: the
script sees the true mug position, so treat it as an optimistic stand-in. From
the demo it takes only the scene (camera, start pose, grasp height and gripper
orientation), never the human's motion. Episodes go through the same physics,
rendering and export as `augment`'s.
"""

import collections

import numpy as np

from egoalign import augment
from egoalign import recover
from egoalign import replay
from egoalign import sim
from egoalign import taskspace

KIND = 'teleop'
SPEED = (0.15, 0.3)  # Operator pace, drawn per episode [m/s].
SEGMENT_JITTER = (0.8, 1.25)  # Per-segment factor on duration.
MIN_SEGMENT_S = 0.5
HOVER = (0.16, 0.22)  # Pause height above the table [m].
HOVER_ERROR = 0.01  # Sideways error of the hover point [m].
GRASP_ERROR = 0.004  # Sideways and vertical error at the grasp [m].
PAUSE_S = (0.0, 0.4)  # Hesitation before closing.
LIFT = (0.15, 0.22)  # [m]
DWELL_S = (0.2, 0.6)  # Hold at the top before the episode ends.
WOBBLE = 0.002  # Hand-tremor amplitude [m].
WOBBLE_HZ = (0.3, 1.5)


def _move(a, b, fps, speed, rng):
    """Minimum-jerk poses from `a` to `b`, excluding `b`."""
    seconds = max(MIN_SEGMENT_S, np.linalg.norm(b[:3] - a[:3]) / speed)
    t = np.arange(round(seconds * rng.uniform(*SEGMENT_JITTER) * fps))
    t = t[:, None] / len(t)
    s = t ** 3 * (10 - 15 * t + 6 * t * t)
    step = b - a
    step[3:] = (step[3:] + np.pi) % (2 * np.pi) - np.pi  # Shortest turn.
    return a + s * step


def script(traj, mug_xy, rng):
    """One noisy scripted pick of the mug at `mug_xy` as a `Trajectory`.

    Args:
        traj: The demo, for its start pose, grasp height and orientation.
        mug_xy: Where the mug is [m].
        rng: `np.random.Generator` for pace and errors.
    """
    fps, grasp = traj.fps, traj.poses[augment.grasp_frame(traj)]
    speed = rng.uniform(*SPEED)
    start = traj.poses[0]
    above = np.r_[np.asarray(mug_xy) + rng.uniform(-1, 1, 2) * HOVER_ERROR,
                  rng.uniform(*HOVER), grasp[3:]]
    down = np.r_[mug_xy, grasp[2:]]
    down[:3] += rng.uniform(-1, 1, 3) * GRASP_ERROR
    top = down + [0, 0, rng.uniform(*LIFT), 0, 0, 0]
    reach = np.vstack([_move(start, above, fps, speed, rng),
                       _move(above, down, fps, speed, rng),
                       np.repeat(down[None], round(rng.uniform(*PAUSE_S)
                                                   * fps), 0)])
    lift = np.vstack([_move(down, top, fps, speed, rng),
                      np.repeat(top[None], round(rng.uniform(*DWELL_S) * fps)
                                + 1, 0)])
    poses = np.vstack([reach, lift])
    t = np.arange(len(poses))[:, None] / fps
    hz, phase = rng.uniform(*WOBBLE_HZ, 3), rng.uniform(0, 2 * np.pi, 3)
    wobble = WOBBLE * np.sin(2 * np.pi * hz * t + phase)
    poses[:, :3] += wobble - wobble[0]  # Starts where the robot rests.
    grip = np.arange(len(poses)) >= len(reach)
    return taskspace.Trajectory(poses, grip, fps)


def generate(traj, n, scene_kwargs=None, radius=None, seed=0, size=256,
             skip=0, tally=None):
    """Yields up to `n` successful (KIND, mug xy, Rollout) scripted picks.

    Mug positions follow the hover planner's stream (`recover.generate` with
    only clean episodes), so the same seed proposes the same positions.
    Gives up after 4 * n attempts.

    Args:
        traj: The demo, for its scene only; see `script`.
        n: Successful episodes wanted.
        scene_kwargs: Extra `sim.build` arguments (camera, robot, visuals).
        radius: Half-width of the square of mug offsets [m]; defaults to the
            arm's.
        seed: RNG seed for positions and noise.
        size: Image side length [px].
        skip: Mug positions to drop from the start of the stream.
        tally: Optional `collections.Counter`, as for `augment.generate`.

    Raises:
        ValueError: As for `augment.check_demo`.
    """
    arm, radius = augment.prepare(traj, scene_kwargs, radius)
    tally = collections.Counter() if tally is None else tally
    places = np.random.default_rng([seed, 2])
    noise = np.random.default_rng([seed, 4])
    for _ in range(skip):
        places.uniform(-radius, radius, 2)
    src = traj.poses[augment.grasp_frame(traj), :2]
    found = 0
    for _ in range(4 * n):
        if found == n:
            return
        offset = places.uniform(-radius, radius, 2)
        model = sim.build(mug_xy=tuple(src + offset), width=size, height=size,
                          **(scene_kwargs or {}))
        picked = script(traj, src + offset, noise)
        joints = replay.joint_path(model, picked)
        where = augment.region(offset[0], radius)
        if joints is None:
            tally[where, False] += 1
            continue
        joints, grip = replay.hold_on_grip_change(joints, picked.gripper,
                                                  recover.HOLD_FRAMES)
        tail = (0, arm.final_hold)
        rollout = replay.replay(model, np.pad(joints, (tail, (0, 0)), 'edge'),
                                np.pad(grip, tail, 'edge'), traj.fps, size,
                                size)
        tally[where, rollout.success] += 1
        if rollout.success:
            found += 1
            yield KIND, src + offset, rollout
