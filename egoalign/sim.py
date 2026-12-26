"""MuJoCo scene: a Menagerie robot arm, table, mug and a POV camera.

The mug is a 6x6x10 cm box stand-in: flat faces give the pads a stable grasp.
"""

import os
import pathlib
import urllib.request
from xml.etree import ElementTree

import mujoco
import numpy as np

from egoalign import arms
from egoalign import looks

MENAGERIE_SHA = '71f066ad0be9cd271f7ed58c030243ef157af9f4'
_RAW = ('https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/'
        f'{MENAGERIE_SHA}/')

MUG_HALF_WIDTH, MUG_HALF_HEIGHT = 0.03, 0.05
TCP_OFFSET = arms.ARMS['panda'].tcp_pos[2]
# OpenCV camera (x right, y down, z forward) to MuJoCo camera (z backward).
CV_TO_MJ = np.diag([1.0, -1.0, -1.0])


def _download(url):
    with urllib.request.urlopen(url, timeout=60) as resp:
        return resp.read()


def _write(dst, data):
    tmp = dst.with_suffix(dst.suffix + '.part')
    tmp.write_bytes(data)
    tmp.replace(dst)


def menagerie_xml(folder, name):
    """Returns a cached Menagerie model file, downloading it if missing."""
    root = pathlib.Path(os.environ.get(
        'EGOALIGN_CACHE', pathlib.Path.home() / '.cache' / 'egoalign'))
    root = root / f'menagerie_{MENAGERIE_SHA[:8]}' / folder
    url = f'{_RAW}{folder}/'
    xml = root / name
    if xml.exists():
        return xml
    (root / 'assets').mkdir(parents=True, exist_ok=True)
    text = _download(url + name)
    for asset in ElementTree.fromstring(text).iterfind('.//asset/*[@file]'):
        dst = root / 'assets' / asset.get('file')
        if not dst.exists():
            _write(dst, _download(url + 'assets/' + asset.get('file')))
    _write(root / 'LICENSE', _download(url + 'LICENSE'))
    _write(xml, text)  # Written last: marks the cache complete.
    return xml


def panda_xml():
    """Returns the cached Menagerie panda.xml."""
    return menagerie_xml('franka_emika_panda', 'panda.xml')


def _arm_spec(name):
    """Loads arm `name` with its gripper, a 'tcp' site and a name marker."""
    arm = arms.ARMS[name]
    spec = mujoco.MjSpec.from_file(str(menagerie_xml(arm.folder, arm.xml)))
    if arm.compensated:
        spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        spec.option.impratio = 10
    if arm.gripper:
        gripper = mujoco.MjSpec.from_file(str(menagerie_xml(*arm.gripper)))
        spec.delete(spec.keys[0])  # Its pose lacks the gripper's joints.
        spec.attach(gripper, site=spec.site('attachment_site'),
                    prefix='gripper-')
    spec.add_text(name='arm', data=name)
    spec.body(arm.tcp_body).add_site(name='tcp', pos=arm.tcp_pos,
                                     quat=arm.tcp_quat)
    spec.worldbody.first_body().pos = arm.base
    if arm.compensated:
        for body in spec.bodies[1:]:
            body.gravcomp = 1
    grip = spec.actuators[-1]
    grip.gainprm[0] *= arm.grip_gain
    grip.biasprm[1] *= arm.grip_gain
    grip.biasprm[2] *= arm.grip_gain
    return spec


def camera_quat(rot_cv):
    """MuJoCo camera quaternion from an OpenCV-convention world rotation."""
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, (rot_cv @ CV_TO_MJ).ravel())
    return quat


def build(mug_xy=(0.5, 0.0), cam_pos=(1.0, 0.0, 0.6), cam_rot=None,
          hfov_deg=65.0, width=320, height=240, robot='panda', visuals=None):
    """Compiles the scene.

    Args:
        mug_xy: Mug position on the table, robot base frame [m].
        cam_pos: POV camera position, robot base frame [m].
        cam_rot: (3, 3) OpenCV-convention camera-to-world rotation; defaults to
            looking from `cam_pos` at the mug.
        hfov_deg: Camera horizontal field of view [deg].
        width: Render width [px], used for the vertical FOV.
        height: Render height [px].
        robot: Key of `arms.ARMS`.
        visuals: None for the plain scene, or a `looks.STYLES` key to
            randomize its looks, seeded by the style and `mug_xy`.

    Returns:
        A compiled `mujoco.MjModel`.
    """
    spec = _arm_spec(robot)
    world = spec.worldbody
    world.add_light(name='sun', pos=[0.5, 0, 1.5], dir=[0, 0, -1],
                    diffuse=[0.8] * 3)
    world.add_geom(name='table', type=mujoco.mjtGeom.mjGEOM_BOX,
                   pos=[0.5, 0, -0.025], size=[0.6, 0.6, 0.025],
                   rgba=[0.55, 0.4, 0.3, 1])
    x, y, riser = arms.ARMS[robot].base
    if riser:  # Drawn only; nothing collides with it.
        world.add_geom(name='riser', type=mujoco.mjtGeom.mjGEOM_BOX,
                       pos=[x, y, riser / 2], size=[0.05, 0.05, riser / 2],
                       contype=0, conaffinity=0, rgba=[0.4, 0.4, 0.4, 1])
    mug = world.add_body(name='mug', pos=[*mug_xy, MUG_HALF_HEIGHT])
    mug.add_freejoint(name='mug')
    mug.add_geom(name='mug', type=mujoco.mjtGeom.mjGEOM_BOX,
                 size=[MUG_HALF_WIDTH, MUG_HALF_WIDTH, MUG_HALF_HEIGHT],
                 mass=0.1, condim=4,
                 friction=[2.0, 0.05, 0.001], rgba=[0.9, 0.2, 0.2, 1])
    if cam_rot is None:
        cam_rot = look_at(cam_pos, [*mug_xy, MUG_HALF_HEIGHT])
    if visuals:
        gen, style = looks.rng(visuals, mug_xy), looks.STYLES[visuals]
        looks.dress(spec, gen, style, mug_xy, [(x, y), cam_pos])
        cam_pos, cam_rot = looks.jitter_camera(gen, style, cam_pos, cam_rot)
    fovy = 2 * np.degrees(np.arctan(
        np.tan(np.radians(hfov_deg) / 2) * height / width))
    world.add_camera(name='pov', pos=list(cam_pos),
                     quat=list(camera_quat(cam_rot)), fovy=fovy)
    model = spec.compile()
    model.vis.global_.offwidth = max(width, 640)
    model.vis.global_.offheight = max(height, 480)
    return model


def look_at(eye, target):
    """OpenCV-convention rotation for a camera at `eye` facing `target`."""
    z = np.asarray(target, float) - np.asarray(eye, float)
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    if np.linalg.norm(x) < 1e-6:  # Looking straight down or up.
        x = np.cross(z, [0.0, 1.0, 0.0])
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def mug_height(data):
    """Height of the mug centre above its resting height [m]."""
    return data.body('mug').xpos[2] - MUG_HALF_HEIGHT


def mug_contacts(model, data):
    """Ids of the bodies touching the mug, other than the world."""
    mug = model.body('mug').id
    pairs = model.geom_bodyid[data.contact.geom]
    return set((pairs[(pairs == mug).any(1)].sum(1) - mug).tolist()) - {0}


def _within(model, body, root):
    while body and body != root:
        body = model.body_parentid[body]
    return body == root


def jaws(model, arm):
    """Body-id sets of the gripper's two jaws; a grasp touches both.

    Args:
        model: Compiled scene.
        arm: Its `arms.ArmSpec`.
    """
    tool = model.body(arm.tcp_body).id
    inside = [b for b in range(model.nbody) if _within(model, b, tool)]
    # ponytail: jaws found by 'left'/'right' in body names; add per-arm jaw
    # bodies to ArmSpec if a new gripper names them otherwise.
    sides = [{b for b in inside if side in model.body(b).name}
             for side in ('left', 'right')]
    if all(sides):
        return sides
    # One moving jaw closing on the tool body, as on the SO-101.
    moving = model.jnt_bodyid[model.joint(arm.fingers[0]).id]
    return [{b for b in inside if _within(model, b, moving)}, {tool}]
