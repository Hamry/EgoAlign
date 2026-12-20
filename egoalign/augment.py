"""Turns one demo into many by moving the mug and retargeting the reach."""

import collections

import numpy as np

from egoalign import arms
from egoalign import replay
from egoalign import sim
from egoalign import taskspace

REGIONS = ('near', 'middle', 'far')
# Keeps the sideways shift to a far corner of the mug area under 0.5 m/s.
MIN_SHIFT_S = 0.35


def grasp_frame(traj):
    """Index of the first closed-gripper frame.

    Raises:
        ValueError: If the gripper never closes.
    """
    closed = np.flatnonzero(traj.gripper)
    if not len(closed):
        raise ValueError('demo never closes the gripper')
    return int(closed[0])


def retarget(traj, delta_xy, clear_height=0.0):
    """Shifts the trajectory by `delta_xy`, ramping in until the grasp.

    The start pose is unchanged; from the grasp on, the full shift applies.

    Args:
        traj: Robot-frame `taskspace.Trajectory` of one pick.
        delta_xy: Mug offset from the demo [m].
        clear_height: Shift only while the tool is above this height, so that
            an off-centre gripper cannot hit the mug [m]. 0 shifts all the way
            to the grasp.

    Raises:
        ValueError: If the demo leaves too little time for the shift.
    """
    g = grasp_frame(traj)
    t = np.ones(len(traj))
    if clear_height:
        # Advances only on frames above the height; stands still below it.
        up = np.cumsum(traj.poses[:g + 1, 2] >= clear_height) - 1
        if up[-1] < MIN_SHIFT_S * traj.fps:
            raise ValueError(
                f'demo is above {clear_height:.2f} m for only '
                f'{max(up[-1], 0) / traj.fps:.2f} s before the grasp; moving '
                f'sideways clear of the mug needs {MIN_SHIFT_S:.2f} s')
        t[:g + 1] = np.maximum(up, 0) / up[-1]
    elif g:
        t[:g + 1] = np.arange(g + 1) / g
    ramp = t * t * (3 - 2 * t)  # Smoothstep.
    poses = traj.poses.copy()
    poses[:, :2] += ramp[:, None] * np.asarray(delta_xy)
    return taskspace.Trajectory(poses, traj.gripper.copy(), traj.fps)


def check_demo(traj, arm):
    """Checks that `arm` has room for the lift and time for the mug offsets.

    Raises:
        ValueError: If its ceiling cuts the lift below `replay.LIFT_SUCCESS`, or
            as for `retarget`.
    """
    retarget(traj, (0, 0), arm.clear_height)
    heights = arm.clip(traj.poses)[grasp_frame(traj):, 2]
    lift = heights.max() - heights[0]
    if lift < replay.LIFT_SUCCESS:
        raise ValueError(
            f'demo lifts {lift:.2f} m from a {heights[0]:.2f} m grasp, under '
            f'this arm\'s {arm.ceiling:.2f} m ceiling; a pick needs '
            f'{replay.LIFT_SUCCESS:.2f} m')


def prepare(traj, scene_kwargs, radius):
    """Checks the demo; returns (arm, radius), the latter never None.

    Raises:
        ValueError: As for `check_demo`.
    """
    arm = arms.ARMS[(scene_kwargs or {}).get('robot', 'panda')]
    check_demo(traj, arm)
    return arm, arm.radius if radius is None else radius


def region(offset_x, radius):
    """Third of the mug area that `offset_x` falls in, seen from the arm."""
    return REGIONS[int(np.digitize(offset_x, [-radius / 3, radius / 3]))]


def thin_regions(tally, min_share):
    """Regions that kept under `min_share` of at least 4 attempts."""
    return [where for where in REGIONS
            if tally[where, True] < min_share * (
                total := tally[where, True] + tally[where, False])
            and total >= 4]


def generate(traj, n, scene_kwargs=None, radius=None, seed=0, hold_frames=15,
             max_attempts=None, width=256, height=256, tally=None):
    """Yields up to `n` successful (mug_xy, Rollout) variations of a demo.

    The demo's mug is assumed to sit under its grasp point.

    Args:
        traj: Robot-frame `taskspace.Trajectory` of one pick.
        n: Successful episodes wanted.
        scene_kwargs: Extra `sim.build` arguments (camera pose, FOV).
        radius: Half-width of the square of mug offsets [m]; defaults to the
            arm's.
        seed: RNG seed.
        hold_frames: Frames held at each gripper toggle.
        max_attempts: Attempts before giving up; defaults to 3 * n.
        width: Render width [px].
        height: Render height [px].
        tally: Optional `collections.Counter`; gains one (region, kept) count
            per attempt, so that gaps in the data are visible.

    Raises:
        ValueError: As for `check_demo`.
    """
    arm, radius = prepare(traj, scene_kwargs, radius)
    tally = collections.Counter() if tally is None else tally
    rng = np.random.default_rng(seed)
    src = traj.poses[grasp_frame(traj), :2]
    found = 0
    for i in range(3 * n if max_attempts is None else max_attempts):
        if found == n:
            return
        delta = np.zeros(2) if i == 0 else rng.uniform(-radius, radius, 2)
        model = sim.build(mug_xy=tuple(src + delta), width=width,
                          height=height, **(scene_kwargs or {}))
        shifted = retarget(traj, delta, arm.clear_height)
        joints = replay.joint_path(model, shifted)
        where = region(delta[0], radius)
        if joints is None:
            tally[where, False] += 1
            continue
        joints, grip = replay.hold_on_grip_change(joints, shifted.gripper,
                                                  hold_frames)
        tail = (0, arm.final_hold)
        joints = np.pad(joints, (tail, (0, 0)), mode='edge')
        grip = np.pad(grip, tail, mode='edge')
        rollout = replay.replay(model, joints, grip, traj.fps, width, height)
        tally[where, rollout.success] += 1
        if rollout.success:
            found += 1
            yield src + delta, rollout
