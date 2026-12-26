"""Visual domain randomization: lights, colours, textures, camera, distractors.

Only visual properties change; distractors never collide. 'shifted' draws
hues, lights, tints and textures from ranges disjoint from 'train', so it tests
unseen looks; camera jitter is the same in both.
"""

import colorsys
import dataclasses
import zlib

import mujoco
import numpy as np

TABLE_XY = ((0.1, 1.0), (-0.5, 0.5))  # Where distractors may stand [m].
CLEAR_M = 0.12  # Distractors keep this far from the mug and its sight lines.


@dataclasses.dataclass(frozen=True)
class Style:
    """Ranges that one style draws from.

    Attributes:
        hues: (lo, hi) hue range for table, floor and mug colours.
        light: (lo, hi) light intensity.
        tint: (lo, hi) per-channel light colour factor.
        texture: `mujoco.mjtBuiltin` pattern of table and floor.
        cam_m: Camera position jitter, per axis [m].
        cam_deg: Camera rotation jitter [deg].
        distractors: (lo, hi) distractor count, inclusive.
    """

    hues: tuple
    light: tuple
    tint: tuple
    texture: int
    cam_m: float
    cam_deg: float
    distractors: tuple


STYLES = {
    'train': Style((0.0, 0.5), (0.5, 1.0), (0.85, 1.0),
                   mujoco.mjtBuiltin.mjBUILTIN_CHECKER, 0.02, 3.0, (0, 2)),
    'shifted': Style((0.5, 0.9), (1.05, 1.4), (0.6, 0.85),
                     mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, 0.02, 3.0, (2, 3)),
}


def rng(style, mug_xy):
    """RNG for one scene; fixed by the style and the mug position."""
    key = zlib.crc32(f'{style}{np.round(mug_xy, 6).tolist()}'.encode())
    return np.random.default_rng(key)


def _colour(gen, style, sat, val):
    rgb = colorsys.hsv_to_rgb(gen.uniform(*style.hues), gen.uniform(*sat),
                              gen.uniform(*val))
    return [*rgb, 1.0]


def jitter_camera(gen, style, pos, rot):
    """Returns (pos, rot) nudged a little, as by imperfect registration."""
    axis = gen.normal(size=3)
    quat, mat = np.zeros(4), np.zeros(9)
    mujoco.mju_axisAngle2Quat(quat, axis / np.linalg.norm(axis),
                              np.radians(gen.uniform(0, style.cam_deg)))
    mujoco.mju_quat2Mat(mat, quat)
    pos = np.asarray(pos, float) + gen.uniform(-style.cam_m, style.cam_m, 3)
    return tuple(pos), mat.reshape(3, 3) @ rot


def _textured(spec, gen, style, name, repeat):
    """Adds a patterned material in two style colours; returns its name."""
    spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=style.texture, width=64, height=64, random=0,
                     mark=mujoco.mjtMark.mjMARK_NONE,
                     rgb1=_colour(gen, style, (0.1, 0.5), (0.3, 0.8))[:3],
                     rgb2=_colour(gen, style, (0.1, 0.5), (0.3, 0.8))[:3])
    mat = spec.add_material(name=name, texrepeat=[repeat, repeat])
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name
    return name


def _segment_dist(p, a, b):
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0, 1)
    return np.linalg.norm(p - a - t * ab)


def _spots(gen, count, mug_xy, sources):
    """Up to `count` table spots clear of the mug and its sight lines."""
    mug, spots = np.asarray(mug_xy, float), []
    for _ in range(50 * count):
        if len(spots) == count:
            break
        p = np.array([gen.uniform(*TABLE_XY[0]), gen.uniform(*TABLE_XY[1])])
        if all(_segment_dist(p, np.asarray(s, float)[:2], mug) > CLEAR_M
               for s in sources):
            spots.append(p)
    return spots


def _light(spec, gen, style):
    # Moved, not tilted: tilting speckles the table with shadow acne.
    sun = spec.light('sun')
    sun.pos = [gen.uniform(0, 1), gen.uniform(-0.5, 0.5),
               gen.uniform(1.2, 1.8)]
    sun.dir = np.array([0.5, 0, 0]) - sun.pos
    sun.diffuse = gen.uniform(*style.light) * gen.uniform(*style.tint, 3)


def _surfaces(spec, gen, style):
    """Patterns the table, adds a visual-only floor and recolours the mug."""
    table = spec.geom('table')
    table.rgba = [1.0] * 4
    table.material = _textured(spec, gen, style, 'table_look', 4)
    spec.worldbody.add_geom(
        type=mujoco.mjtGeom.mjGEOM_PLANE, pos=[0.5, 0, -0.75],
        size=[3, 3, 0.1], contype=0, conaffinity=0,
        material=_textured(spec, gen, style, 'floor_look', 8))
    spec.geom('mug').rgba = _colour(gen, style, (0.8, 1.0), (0.6, 1.0))


def _distractors(spec, gen, style, mug_xy, sources):
    """Adds non-colliding shapes on the table, clear of the mug."""
    shapes = (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER,
              mujoco.mjtGeom.mjGEOM_SPHERE)
    count = gen.integers(style.distractors[0], style.distractors[1] + 1)
    for x, y in _spots(gen, count, mug_xy, sources):
        half = gen.uniform(0.015, 0.04)
        spec.worldbody.add_geom(
            type=shapes[gen.integers(len(shapes))], pos=[x, y, half],
            size=[half] * 3, contype=0, conaffinity=0,
            rgba=_colour(gen, style, (0.3, 1.0), (0.3, 1.0)))


def dress(spec, gen, style, mug_xy, sources):
    """Restyles the compiled-to-be scene in place.

    Args:
        spec: `mujoco.MjSpec` with a 'sun' light and 'table', 'mug' geoms.
        gen: `numpy.random.Generator`.
        style: `Style`.
        mug_xy: Mug position [m].
        sources: Points (robot base, camera) whose line to the mug stays clear.
    """
    _light(spec, gen, style)
    _surfaces(spec, gen, style)
    _distractors(spec, gen, style, mug_xy, sources)
