"""Loads one EgoDex episode (.hdf5) as a robot-frame pick trajectory.

EgoDex ships 3D hand joints and camera poses, so neither MediaPipe nor an
ArUco marker is needed. The data is CC BY-NC-ND: keep it out of this repo.
"""

import h5py
import numpy as np

from egoalign import register
from egoalign import replay
from egoalign import sim
from egoalign import taskspace

FPS = 30.0
DOWN = (np.pi, 0.0, np.pi / 2)  # Fingers close along robot x.
# Lift needed to count as a pick, with room for grasp slip.
MIN_LIFT = replay.LIFT_SUCCESS + 0.01
# Fingertips above this height clear the mug.
CLEARANCE = 2 * sim.MUG_HALF_HEIGHT + 0.04
# Joint names in MediaPipe landmark order, without the left/right prefix.
JOINTS = ['Hand'] + [
    f'{finger}{part}'
    for finger in ('Thumb', 'IndexFinger', 'MiddleFinger', 'RingFinger',
                   'LittleFinger')
    for part in ('Knuckle', 'IntermediateBase', 'IntermediateTip', 'Tip')]


def _read(path, hand):
    """Returns (T, 21, 3) world landmarks and the first (4, 4) camera pose."""
    with h5py.File(path) as f:
        joints = f['transforms']
        points = np.stack([joints[hand + name][:, :3, 3] for name in JOINTS], 1)
        return points, joints['camera'][0]


def _stretch(points, factor):
    """Slows a (T, ...) motion by linear interpolation in time."""
    t = np.linspace(0, len(points) - 1, round(len(points) * factor))
    lo = np.floor(t).astype(int)
    hi = np.minimum(lo + 1, len(points) - 1)
    frac = (t - lo).reshape(-1, *[1] * (points.ndim - 1))
    return points[lo] * (1 - frac) + points[hi] * frac


def _pick_phase(height):
    """Returns (grasp, end): the lowest frame, then the first lift's peak.

    Raises:
        ValueError: If the hand never rises MIN_LIFT above its lowest point.
    """
    grasp = int(np.argmin(height))
    falling = np.flatnonzero(np.diff(height[grasp:]) < 0)
    falling = falling[height[grasp + falling] > height[grasp] + MIN_LIFT]
    end = grasp + int(falling[0]) if len(falling) else len(height) - 1
    if height[end] < height[grasp] + MIN_LIFT:
        raise ValueError(f'no lift of {MIN_LIFT:.2f} m after the grasp')
    return grasp, end


def _world_to_robot(camera, grasp, grasp_xyz, base_yaw):
    """Rigid transform placing the human's grasp point at `grasp_xyz`.

    Args:
        camera: (4, 4) camera-to-world pose, OpenCV axes, world y up.
        grasp: (3,) grasp point in the world.
        grasp_xyz: Where that point lands in the robot frame [m].
        base_yaw: Robot heading left of the camera's heading [rad].
    """
    ahead = camera[:3, 2] * [1, 0, 1]
    ahead /= np.linalg.norm(ahead)
    up = np.array([0.0, 1.0, 0.0])
    left = np.cross(up, ahead)
    c, s = np.cos(base_yaw), np.sin(base_yaw)
    rot = np.stack([c * ahead + s * left, c * left - s * ahead, up])
    return register.Extrinsics(rot, np.asarray(grasp_xyz) - rot @ grasp)


def _approach_from_above(poses, grasp):
    """Points the gripper down and finishes sideways motion above the mug.

    A parallel gripper knocks the mug over on a human's low, sideways reach.
    Heights and timing stay human; only the sideways motion is compressed.

    Raises:
        ValueError: If the hand starts too low to clear the mug.
    """
    above = int(np.argmax(poses[:grasp + 1, 2] < CLEARANCE))
    if not above:
        raise ValueError('hand starts too low for an approach from above')
    out = poses.copy()
    t = np.linspace(0, grasp, above + 1)
    for axis in (0, 1):
        out[:above + 1, axis] = np.interp(t, np.arange(grasp + 1),
                                          poses[:grasp + 1, axis])
    out[above:grasp + 1, :2] = poses[grasp, :2]
    out[:, 3:] = DOWN
    return out


def load_pick(path, hand='right', slowdown=2.0, base_yaw=np.pi / 2,
              grasp_xyz=(0.5, 0.0, 0.07), hfov_deg=65.0):
    """Extracts the reach, grasp and lift of one EgoDex episode.

    The gripper closes at the hand's lowest point. The default `base_yaw`
    keeps the arm out of the head camera.

    Args:
        path: EgoDex .hdf5 file.
        hand: 'left' or 'right'.
        slowdown: Time stretch bringing human speed within joint limits.
        base_yaw: Robot heading left of the camera's heading [rad].
        grasp_xyz: Robot-frame position of the grasp [m].
        hfov_deg: Field of view of the sim camera, aimed at the grasp.

    Returns:
        (`taskspace.Trajectory`, `sim.build` camera kwargs).

    Raises:
        ValueError: If the hand never lifts or starts too low.
    """
    points, camera = _read(path, hand)
    points = taskspace.smooth(_stretch(points, slowdown), 5)
    tips = points[:, [taskspace.THUMB_TIP, taskspace.INDEX_TIP]].mean(1)
    grasp, end = _pick_phase(tips[:, 1])
    to_robot = _world_to_robot(camera, tips[grasp], grasp_xyz, base_yaw)
    traj = taskspace.to_trajectory(points[:end + 1], FPS, window=1,
                                   left=hand == 'left', extrinsics=to_robot)
    traj.poses = _approach_from_above(traj.poses, grasp)
    traj.gripper = np.arange(len(traj)) >= grasp
    cam_pos = to_robot.to_robot(camera[:3, 3])
    return traj, {'cam_pos': tuple(cam_pos), 'hfov_deg': hfov_deg,
                  'cam_rot': sim.look_at(cam_pos, grasp_xyz)}
