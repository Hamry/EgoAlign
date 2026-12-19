"""Pour motions in the robot frame, from a script or an EgoDex recording.

The gripper points along +y and the container tips towards +x. Every source
tips with its spout above the cup at `scene.CUP_XY`.
"""

import h5py
import numpy as np

from egoalign import egodex
from egoalign import taskspace
from egoalign.pour import scene

FPS = scene.FPS
# Spout height above the cup rim at the deepest tilt [m].
SPOUT_CLEARANCE = 0.05
# Tilt from upright needed for beads to roll out [rad].
MIN_TILT = np.radians(95)
# Tilt that marks the start of the pour [rad], and table clearance [m].
POUR_TILT, TABLE_MARGIN = np.radians(30), 0.02
# Start of every episode, from the centre of the cup rim [m].
START_OFFSET = (-0.17, 0.0, 0.16)


def _poses(position, axis):
    """(T, 6) gripper poses holding a container whose spout is along `axis`."""
    ahead = np.array([0.0, 1.0, 0.0])
    z = ahead - axis * (axis @ ahead)[:, None]
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    rot = np.stack([axis, np.cross(z, axis), z], -1)
    return np.hstack([position, taskspace.matrix_to_euler(rot)])


def _rim():
    return np.array([*scene.CUP_XY, scene.TABLE_Z + scene.CUP[1]])


def _over_cup(position, axis):
    """Shifts a motion so its spout is over the cup while tilted deepest."""
    spout = position + axis * scene.SPOUT
    tilt = np.arccos(np.clip(axis[:, 2], -1, 1))
    deepest = tilt > tilt.max() - np.radians(10)
    target = _rim() + [0, 0, SPOUT_CLEARANCE]
    return position + target - spout[deepest].mean(0)


def _ease(seconds):
    """Minimum-jerk ramp from 0 to 1."""
    t = np.linspace(0, 1, max(2, round(seconds * FPS)))
    return t**3 * (10 - 15 * t + 6 * t * t)


def _follow(spout, tilt):
    """Poses tipping by `tilt` while the spout follows a path over the cup."""
    axis = np.column_stack([np.sin(tilt), np.zeros_like(tilt), np.cos(tilt)])
    return _poses(_rim() + spout - axis * scene.SPOUT, axis)


def two_stage(slowdown=1.0, fast_deg=75.0, end_deg=105.0, fast_s=1.2,
              slow_s=1.5, high=0.15, low=0.03, travel=0.08, hold_s=1.0):
    """Engineered pour: tip fast, then slowly while the spout moves in.

    The spout travels `travel` forward and from `high` down to `low` above
    the cup rim. Defaults tied for best among 225 sampled settings, over
    aim errors of 0 to 3 cm.
    """
    fast, slow = _ease(slowdown * fast_s), _ease(slowdown * slow_s)
    hold = np.ones(round(slowdown * hold_s * FPS))
    tilt = np.r_[fast_deg * fast, fast_deg + (end_deg - fast_deg) * slow,
                 end_deg * hold]
    move = np.r_[_ease(slowdown * (fast_s + slow_s)), hold]
    move = np.interp(np.linspace(0, 1, len(tilt)),
                     np.linspace(0, 1, len(move)), move)
    spout = np.column_stack([-travel * (1 - move), 0 * move,
                             high + (low - high) * move])
    return _follow(spout, np.radians(tilt))


def lowest_edge(position, axis):
    """Height of the container's lowest edge above the table [m]."""
    radius = scene.HELD_RADIUS + 2 * scene.WALL
    ends = position[:, 2] + axis[:, 2] * np.array(
        [[scene.HELD_BOTTOM], [scene.SPOUT]])
    return (ends.min(0) - radius * np.sqrt(1 - np.clip(axis[:, 2], -1, 1)**2)
            - scene.TABLE_Z)


def _pour_phase(position, axis):
    """Slice without the pickup and set-down, both while still upright.

    Starts once the container is clear of the table and ends when it is
    upright again after the deepest tilt.

    Raises:
        ValueError: If the pour itself comes too close to the table.
    """
    deepest = int(np.argmin(axis[:, 2]))
    upright = axis[:, 2] > np.cos(POUR_TILT)
    before = np.flatnonzero(upright[:deepest])
    after = np.flatnonzero(upright[deepest:])
    pour = before[-1] + 1 if len(before) else 0
    end = deepest + after[0] if len(after) else len(axis)
    low = np.flatnonzero(lowest_edge(position, axis)[:end] < TABLE_MARGIN)
    if len(low) and low[-1] >= pour:
        raise ValueError('the pour itself comes too close to the table')
    return slice(low[-1] + 1 if len(low) else 0, end)


def from_egodex(path, hand='right', slowdown=1.0):
    """Human pour: hand path, tilt profile and timing as recorded.

    The container axis follows the knuckles, little finger to index finger.
    The motion is turned about the vertical so that it pours towards +x.
    Only the upright pickup and set-down are trimmed.

    Raises:
        ValueError: If the hand never tips the container past MIN_TILT or
            pours too close to the table.
    """
    with h5py.File(path) as f:
        knuckle = {name: f['transforms'][f'{hand}{name}FingerKnuckle'][:, :3, 3]
                   for name in ('Index', 'Middle', 'Little')}
    # Smoothed before stretching, so the peak tilt does not depend on speed.
    index, middle, little = (egodex.stretch(taskspace.smooth(p, 5), slowdown)
                             for p in knuckle.values())
    # EgoDex is y up; the robot is z up.
    to_z_up = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
    axis = (index - little) @ to_z_up.T
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    deepest = int(np.argmin(axis[:, 2]))
    if np.arccos(axis[deepest, 2]) < MIN_TILT:
        raise ValueError('hand never tips far enough to pour')
    yaw = -np.arctan2(axis[deepest, 1], axis[deepest, 0])
    turn = taskspace.euler_to_matrix([0, 0, yaw])
    axis, position = axis @ turn.T, middle @ to_z_up.T @ turn.T
    position = _over_cup(position, axis)
    keep = _pour_phase(position, axis)
    return _poses(position[keep], axis[keep])


def start_pose():
    """Upright pose beside the cup, shared by every episode."""
    return _poses(_rim()[None] + START_OFFSET, np.array([[0.0, 0.0, 1.0]]))[0]
