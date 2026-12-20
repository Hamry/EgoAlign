"""Renders the simulated robot clips used by the EgoAlign visual.

Everything comes from the repo's own scripted demo: no EgoDex data.
Usage: python assets/src/render_sim.py OUT_DIR
"""

import json
import pathlib
import sys

import cv2
import mujoco
import numpy as np

ROOT = pathlib.Path(__file__).parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'cloud')]
# pylint: disable=wrong-import-position
from egoalign import arms
from egoalign import augment
from egoalign import replay
from egoalign import sim
import make_synthetic_demo

MUG = (0.5, 0.0)
EYE, TARGET, HFOV_DEG = (1.22, -0.62, 0.50), (0.47, 0.0, 0.185), 44.0
# Hero frames render at twice the output size, for clean edges.
HERO, TILE, TILE_EYE = (3840, 2160), (256, 288), (1.12, -0.5, 0.62)
TILES, HERO_STEP, TILE_STEP = 50, 2, 3
BACKGROUND = (0x14, 0x21, 0x3d)
COLORS = {'table': (0.15, 0.24, 0.42, 1), 'mug': (0.95, 0.22, 0.15, 1)}


def build(mug_xy, size, eye, target, hfov_deg):
    """Scene from the repo, recoloured to match the artwork."""
    model = sim.build(mug_xy=mug_xy, cam_pos=eye, cam_rot=sim.look_at(
        eye, target), hfov_deg=hfov_deg, width=size[0], height=size[1])
    model.vis.global_.offwidth, model.vis.global_.offheight = (
        max(size[0], 640), max(size[1], 480))
    for name, rgba in COLORS.items():
        model.geom(name).rgba = rgba
    model.geom('table').size[:2] = 3, 3
    model.vis.quality.offsamples, model.vis.quality.shadowsize = 8, 8192
    model.vis.headlight.ambient[:] = 0.35
    model.vis.headlight.diffuse[:] = 0.45
    return model


def film(traj, offset, size, eye, target, hfov_deg, every):
    """Yields an image every `every` control steps.

    Raises:
        RuntimeError: If the motion is unreachable or the lift fails.
    """
    mug_xy = tuple(np.add(MUG, offset))
    model = build(mug_xy, size, eye, target, hfov_deg)
    moved = augment.retarget(traj, offset, arms.of(model).clear_height)
    path = replay.joint_path(model, moved)
    if path is None:
        raise RuntimeError(f'motion is unreachable with the mug at {mug_xy}')
    joints, grip = replay.hold_on_grip_change(path, moved.gripper, 15)
    substeps = replay.control_substeps(model, traj.fps)
    data = replay.reset(model, joints[0])
    option = mujoco.MjvOption()
    option.sitegroup[:] = 0
    with mujoco.Renderer(model, size[1], size[0]) as renderer:
        for i, (q, closed) in enumerate(zip(joints, grip)):
            if i % every == 0:
                renderer.update_scene(data, 'pov', option)
                image = renderer.render().copy()
                image[image.max(2) < 14] = BACKGROUND  # Empty or unlit.
                yield image
            replay.apply_action(data, np.r_[q, closed])
            mujoco.mj_step(model, data, substeps)
    if sim.mug_height(data) < replay.LIFT_SUCCESS:
        raise RuntimeError(f'the lift failed with the mug at {mug_xy}')


def write_hero(traj, out):
    """Writes the large clip as numbered images; returns the frame count."""
    count = 0
    for image in film(traj, (0, 0), HERO, EYE, TARGET, HFOV_DEG, HERO_STEP):
        half = cv2.resize(image[..., ::-1], None, fx=0.5, fy=0.5,
                          interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / f'hero_{count:02d}.jpg'), half,
                    [cv2.IMWRITE_JPEG_QUALITY, 93])
        count += 1
    if not count:
        raise SystemExit('the hero clip has no frames')
    return count


def write_tiles(traj, out):
    """Writes one sprite strip per random mug placement."""
    rng = np.random.default_rng(3)
    for k in range(TILES):
        strip = list(film(traj, rng.uniform(-0.08, 0.08, 2), TILE, TILE_EYE,
                          (0.5, 0.0, 0.14), 34.0, TILE_STEP))
        if not strip:
            raise SystemExit(f'tile {k} has no frames')
        cv2.imwrite(str(out / f'tile_{k:02d}.jpg'),
                    np.hstack(strip)[..., ::-1])


def main():
    """Writes the hero frames, tile strips and their sizes for scene.html."""
    if len(sys.argv) != 2:
        raise SystemExit('usage: python assets/src/render_sim.py OUT_DIR')
    out = pathlib.Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    traj = make_synthetic_demo.scripted_pick(MUG)
    frames = write_hero(traj, out)
    write_tiles(traj, out)
    (out / 'sim.js').write_text('const SIM = ' + json.dumps(
        {'frames': frames, 'tile': TILE, 'tiles': TILES}))


if __name__ == '__main__':
    main()
