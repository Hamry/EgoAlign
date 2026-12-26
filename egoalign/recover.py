"""Disturbances, and planned picks that start just after them.

The mistake itself is never recorded, so a policy cannot learn to imitate it.
Whether one learns to correct mistakes is unproven: see docs/recovery.md.
"""

import collections

import mujoco
import numpy as np

from egoalign import arms
from egoalign import augment
from egoalign import egodex
from egoalign import replay
from egoalign import robot
from egoalign import sim
from egoalign import taskspace

TRAIN_KINDS = ('slide', 'push', 'miss')
# No mistake: the same planner, from the demo's start.
CLEAN = 'clean'
MIN_SLIDE = 0.04  # [m]
PUSH_STEPS, PUSH_RAD = 15, 0.35
# Miss distance that usually clears the mug instead of toppling it [m].
MISS = (0.05, 0.08)
OPEN_FRAMES, HOLD_FRAMES = 10, 15
JOINT_SPEED, RISE_SPEED = 1.0, 0.2  # [rad/s], [m/s]


def hover_frame(traj):
    """Last frame before the grasp with the fingertips clear of the mug."""
    heights = traj.poses[:augment.grasp_frame(traj) + 1, 2]
    clear = np.flatnonzero(heights >= egodex.CLEARANCE)
    return int(clear[-1]) if len(clear) else int(np.argmax(heights))


def slide_offset(rng, offset, radius):
    """New mug offset in the usual square, at least MIN_SLIDE from `offset`."""
    while True:
        new = rng.uniform(-radius, radius, 2)
        if np.linalg.norm(new - offset) >= min(MIN_SLIDE, radius):
            return new


def move_mug(model, data, xy):
    """Puts the mug upright and still at `xy`."""
    joint = data.joint('mug')
    joint.qpos[:] = [*xy, sim.MUG_HALF_HEIGHT, 1, 0, 0, 0]
    joint.qvel[:] = 0
    mujoco.mj_forward(model, data)


def plan(model, traj, data):
    """Corrective (T, dof + 1) actions from the current state to a lifted mug.

    Opens the gripper if needed, rises clear of the mug, moves over its current
    position, then follows the demo's own descent, grasp and lift.

    Returns:
        The actions, or None if part of the motion is unreachable.
    """
    panda, arm = robot.Panda(model), arms.of(model)
    fps, grasp, hover = traj.fps, augment.grasp_frame(traj), hover_frame(traj)
    q = data.qpos[:arm.dof].copy()
    panda.forward(q)
    pos, rot = panda.tcp_pose()
    path = [q] * (OPEN_FRAMES if arm.is_closed(data) else 1)

    rise = max(0.0, egodex.CLEARANCE - pos[2])
    for height in np.linspace(0, rise, int(np.ceil(rise / RISE_SPEED * fps))):
        pose = np.r_[pos + [0, 0, height], taskspace.matrix_to_euler(rot)]
        q, ok = panda.solve(pose, q)
        if not ok:
            return None
        path.append(q)

    poses = arm.clip(traj.poses[hover:])
    poses[:, :2] += data.body('mug').xpos[:2] - traj.poses[grasp, :2]
    final = []
    for pose in poses:
        q, ok = panda.solve(pose, q)
        if not ok:
            return None
        final.append(q)
    gap = final[0] - path[-1]
    t = np.linspace(0, 1, max(8, int(np.abs(gap).max() / JOINT_SPEED * fps)))
    path += list(path[-1] + gap * (t * t * (3 - 2 * t))[:, None])

    joints = np.vstack([path, final])
    grip = np.r_[np.zeros(len(path), bool), traj.gripper[hover:]]
    joints, grip = replay.hold_on_grip_change(joints, grip, HOLD_FRAMES)
    actions = np.column_stack([joints, grip]).astype(np.float32)
    return np.vstack([actions, np.repeat(actions[-1:], HOLD_FRAMES, 0)])


def _run(model, data, actions, substeps):
    for action in actions:
        replay.apply_action(data, action)
        mujoco.mj_step(model, data, substeps)


def _go_wrong(kind, model, data, traj, offset, radius, substeps, rng):
    """Plays the demo up to and through one mistake; False if unreachable."""
    if kind == CLEAN:
        return True
    aim = offset
    if kind == 'miss':
        angle = rng.uniform(0, 2 * np.pi)
        aim = offset + rng.uniform(*MISS) * np.array([np.cos(angle),
                                                      np.sin(angle)])
    arm = arms.of(model)
    shifted = augment.retarget(traj, aim, arm.clear_height)
    joints = replay.joint_path(model, shifted)
    if joints is None:
        return False
    grip = shifted.gripper
    if kind == 'miss':
        joints, grip = replay.hold_on_grip_change(joints, grip, HOLD_FRAMES)
        stop = augment.grasp_frame(traj) + HOLD_FRAMES + rng.integers(0, 10)
    else:
        stop = rng.integers(5, max(6, hover_frame(traj)))
    actions = np.column_stack([joints, grip])[:stop]
    _run(model, data, actions, substeps)
    if kind == 'push':
        shove = rng.uniform(-PUSH_RAD, PUSH_RAD, arm.dof)
        pushed = actions[-1] + np.r_[shove, 0]
        _run(model, data, np.repeat(pushed[None], PUSH_STEPS, 0), substeps)
    elif kind == 'slide':
        src = traj.poses[augment.grasp_frame(traj), :2]
        move_mug(model, data, src + slide_offset(rng, offset, radius))
    return True


def record(model, data, actions, substeps, size):
    """Renders and plays `actions` from the current state as a Rollout."""
    arm, touched = robot.Panda(model), False
    images, states = [], []
    with mujoco.Renderer(model, size, size) as renderer:
        for action in actions:
            image, state = replay.observe(renderer, data)
            images.append(image)
            states.append(state)
            _run(model, data, [action], substeps)
            touched = touched or 'self' in arm.collisions(data)
    lifted = bool(sim.mug_height(data) >= replay.LIFT_SUCCESS)
    return replay.Rollout(np.array(images), np.array(states), actions,
                          lifted and not touched)


def generate(traj, n, scene_kwargs=None, radius=None, seed=0, size=256,
             kinds=TRAIN_KINDS, tally=None, skip=0):
    """Yields up to `n` successful (kind, mug xy, Rollout) recoveries.

    Keeps `kinds` balanced and gives up after 4 * n attempts. `skip` drops that
    many mug positions first; a clean-only attempt uses exactly one. `radius`,
    `tally` and the errors raised are as for `augment.generate`.
    """
    _, radius = augment.prepare(traj, scene_kwargs, radius)
    tally = collections.Counter() if tally is None else tally
    # Clean and recovery episodes of one dataset draw different positions.
    rng = np.random.default_rng([seed, 1 + (CLEAN in kinds)])
    for _ in range(skip):
        rng.uniform(-radius, radius, 2)
    src = traj.poses[augment.grasp_frame(traj), :2]
    start = None
    made = dict.fromkeys(kinds, 0)
    for _ in range(4 * n):
        if sum(made.values()) == n:
            return
        kind = min(made, key=made.get)
        offset = rng.uniform(-radius, radius, 2)
        model = sim.build(mug_xy=tuple(src + offset), width=size, height=size,
                          **(scene_kwargs or {}))
        if start is None:
            start = replay.joint_path(model, traj[:1])
            if start is None:
                raise ValueError('demo start pose is unreachable')
        substeps = replay.control_substeps(model, traj.fps)
        data = replay.reset(model, start[0])
        if not _go_wrong(kind, model, data, traj, offset, radius, substeps,
                         rng):
            tally[augment.region(offset[0], radius), False] += 1
            continue
        mug_xy = data.body('mug').xpos[:2].copy()
        where = augment.region(mug_xy[0] - src[0], radius)
        actions = plan(model, traj, data)
        if actions is None:
            tally[where, False] += 1
            continue
        rollout = record(model, data, actions, substeps, size)
        tally[where, rollout.success] += 1
        if rollout.success:
            made[kind] += 1
            yield kind, mug_xy, rollout
