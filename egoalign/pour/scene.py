"""MuJoCo scene: the Panda holds a container of beads beside a cup.

The container is fixed to the hand: this task tests pouring, not grasping.
"""

import mujoco
import numpy as np

from egoalign import replay
from egoalign import sim

# A raised table keeps the wrist away from its joint limits.
TABLE_Z = 0.2
CUP_XY = (0.6, 0.0)
# Inner radius and height [m].
CUP = (0.04, 0.09)
# The script was tuned on 'train'; 'novel' is 2 cm taller and narrower.
CUPS = {'train': CUP, 'novel': (0.034, 0.11)}
# Container, along the hand x axis: inner radius, bottom and spout offsets.
HELD_RADIUS, HELD_BOTTOM, SPOUT = 0.026, -0.045, 0.075
WALL = 0.003
BEADS, BEAD_RADIUS = 20, 0.007
SUCCESS_FRACTION = 0.8
# Any source that shoves the cup further than this fails [m].
MAX_CUP_SHIFT = 0.01
FPS = 30.0
# Opens the fingers to the width of the container.
GRIP_CTRL = 205.0
CAMERA_POS, CAMERA_TARGET = (0.95, 0.6, 0.7), (0.56, 0.0, 0.3)
HFOV_DEG = 50.0


def _add_vessel(body, name, radius, axis, start, end, rgba, **geom):
    """Adds an open eight-sided vessel to `body`, from `start` to `end`."""
    axis = np.asarray(axis, float)
    side = np.roll(axis, 1)
    box = mujoco.mjtGeom.mjGEOM_BOX
    half_width = (radius + 2 * WALL) * np.tan(np.pi / 8)
    for i in range(8):
        angle = i * np.pi / 4
        out = np.cos(angle) * side + np.sin(angle) * np.cross(axis, side)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, np.column_stack(
            [out, np.cross(axis, out), axis]).ravel())
        body.add_geom(name=f'{name}{i}', type=box, rgba=rgba, quat=quat,
                      pos=out * (radius + WALL) + axis * (start + end) / 2,
                      size=[WALL, half_width, (end - start) / 2], **geom)
    body.add_geom(name=f'{name}_bottom', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                  rgba=rgba, quat=quat, pos=axis * (start + WALL),
                  size=[radius + WALL, WALL, 0], **geom)


def build(cup_xy=CUP_XY, cup=CUP, size=256):
    """Compiles the scene with a `cup` (inner radius, height) at `cup_xy`."""
    spec = mujoco.MjSpec.from_file(str(sim.panda_xml()))
    hand = spec.body('hand')
    hand.add_site(name='tcp', pos=[0, 0, sim.TCP_OFFSET], rgba=[0] * 4)
    held = hand.add_body(name='held', pos=[0, 0, sim.TCP_OFFSET])
    _add_vessel(held, 'held', HELD_RADIUS, [1, 0, 0], HELD_BOTTOM, SPOUT,
                [0.2, 0.4, 0.9, 0.5], mass=0.005, friction=[0.2, 0.005, 1e-4])
    for finger in ('left_finger', 'right_finger'):
        spec.add_exclude(bodyname1='held', bodyname2=finger)
    world = spec.worldbody
    world.add_light(pos=[0.5, 0, 1.5], dir=[0, 0, -1], diffuse=[0.8] * 3)
    world.add_geom(name='table', type=mujoco.mjtGeom.mjGEOM_BOX,
                   pos=[0.75, 0, TABLE_Z - 0.025], size=[0.4, 0.6, 0.025],
                   rgba=[0.55, 0.4, 0.3, 1])
    body = world.add_body(name='cup', pos=[*cup_xy, TABLE_Z + 0.0005])
    body.add_freejoint(name='cup')
    _add_vessel(body, 'cup', cup[0], [0, 0, 1], 0.0, cup[1],
                [0.9, 0.2, 0.2, 1], mass=0.03)
    for i in range(BEADS):
        bead = world.add_body(name=f'bead{i}', pos=[0, 1 + i * 0.02, 0.1])
        bead.add_freejoint(name=f'bead{i}')
        bead.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[BEAD_RADIUS] * 3,
                      mass=0.002, condim=6, friction=[0.4, 0.005, 5e-4],
                      rgba=[1, 0.85, 0.1, 1])
    fovy = 2 * np.degrees(np.arctan(np.tan(np.radians(HFOV_DEG) / 2)))
    world.add_camera(name='pov', pos=CAMERA_POS, fovy=fovy, quat=list(
        sim.camera_quat(sim.look_at(CAMERA_POS, CAMERA_TARGET))))
    model = spec.compile()
    model.vis.global_.offwidth = model.vis.global_.offheight = max(size, 640)
    return model


def reset(model, q0, settle_s=0.7):
    """Returns (data, substeps) at arm pose `q0` with the beads settled."""
    substeps = replay.control_substeps(model, FPS)
    data = mujoco.MjData(model)
    data.qpos[:7] = data.ctrl[:7] = q0
    data.qpos[7:9] = GRIP_CTRL / 255 * 0.04
    data.ctrl[7] = GRIP_CTRL
    _fill(model, data)
    mujoco.mj_step(model, data, round(settle_s * FPS) * substeps)
    return data, substeps


def _fill(model, data):
    """Stacks the beads inside the held container at the current arm pose."""
    mujoco.mj_kinematics(model, data)
    held = data.body('held')
    rot = held.xmat.reshape(3, 3)
    for i in range(BEADS):
        angle = i * np.pi / 2
        along = HELD_BOTTOM + 2 * WALL + BEAD_RADIUS * (1.2 + 2.1 * (i // 4))
        local = [along, 0.012 * np.cos(angle), 0.012 * np.sin(angle)]
        data.joint(f'bead{i}').qpos[:3] = held.xpos + rot @ local


class ContactRule:
    """Fails an episode that touches the table or shoves the cup."""

    def __init__(self, model, data):
        """Remembers where the cup stands at the start."""
        self._table = model.geom('table').id
        root = model.body_rootid
        self._arm = root[model.geom_bodyid] == root[model.body('held').id]
        self._cup = data.body('cup').xpos.copy()

    def broken(self, data):
        """Returns 'table', 'cup' or '' for the current contacts."""
        for contact in data.contact[:data.ncon]:
            pair = contact.geom1, contact.geom2
            if self._table in pair and self._arm[list(pair)].any():
                return 'table'
        shift = np.linalg.norm(data.body('cup').xpos - self._cup)
        return 'cup' if shift > MAX_CUP_SHIFT else ''


def fraction_in_cup(data, cup):
    """Share of beads inside the cup, wherever the cup now stands."""
    body = data.body('cup')
    beads = np.array([data.body(f'bead{i}').xpos for i in range(BEADS)])
    local = (beads - body.xpos) @ body.xmat.reshape(3, 3)
    radius, height = cup
    inside = (np.hypot(*local[:, :2].T) < radius + WALL) & (
        local[:, 2] > 0) & (local[:, 2] < height)
    return float(inside.mean())
