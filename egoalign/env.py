"""Gymnasium environment: lift the mug, seen from the demo's camera.

Registered as `egoalign/PickMug-v0`. Observations follow the LeRobot layout
(`pixels`, `agent_pos`) and `info['is_success']` reports the outcome. `info`
also carries each of STAGES, True once the episode has reached it.
"""

import json
import pathlib

import gymnasium
import mujoco
import numpy as np

from egoalign import arms
from egoalign import augment
from egoalign import export
from egoalign import nudge
from egoalign import recover
from egoalign import replay
from egoalign import sim

ENV_ID = 'egoalign/PickMug-v0'
SIZE = 256
# Room for gripper settling and a final hold on top of the demo.
EXTRA_STEPS = 60
# More room in a disturbed episode, to notice and redo the pick.
RECOVERY_STEPS = 100
# Partial credit for a pick, in order; 'lifted' is success.
STAGES = ('reached', 'grasped', 'lifted')
# Tool centre to mug centre that counts as reached [m].
REACH_DISTANCE = 0.05


def stages(model, data, arm, jaws):
    """Which of STAGES hold at this instant; `jaws` from `sim.jaws`."""
    mug = data.body('mug').xpos
    touching = sim.mug_contacts(model, data)
    held = arm.is_closed(data) and all(jaw & touching for jaw in jaws)
    return {'reached': bool(np.linalg.norm(data.site('tcp').xpos - mug)
                            <= REACH_DISTANCE),
            'grasped': bool(held),
            'lifted': bool(sim.mug_height(data) >= replay.LIFT_SUCCESS)}


def _append(path, record):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(record) + '\n')


class PickMugEnv(gymnasium.Env):
    """Robot arm picking a mug placed at random around the demo's grasp point.

    Actions are absolute joint targets plus a gripper command (1 = closed). An
    episode terminates once the mug has risen `replay.LIFT_SUCCESS`.
    """

    metadata = {'render_modes': ['rgb_array'], 'render_fps': 30}

    def __init__(self, demo, radius=None, size=SIZE, max_steps=None,
                 render_mode='rgb_array', robot='panda', disturb=False,
                 nudge_log='', visual='clean', stage_log=''):
        """Loads the demo.

        Args:
            demo: Registered demo .npz (`egoalign process` or `egodex`).
            radius: Half-width of the square of mug offsets [m]; defaults to
                the arm's.
            size: Image side length [px].
            max_steps: Step limit; defaults to twice the demo length
                plus EXTRA_STEPS.
            render_mode: Only 'rgb_array' is supported.
            robot: Key of `arms.ARMS`.
            disturb: Adds one seeded `nudge.Nudge` to every episode. Mug
                placements stay those of the undisturbed test.
            nudge_log: Optional .jsonl file that gains one line per finished
                disturbed episode, saying whether its nudge fired.
            visual: 'clean' for the plain scene; 'shifted' for lights,
                colours and textures outside the training randomization, plus
                distractors, drawn anew per mug placement.
            stage_log: Optional .jsonl file that gains one line per finished
                episode, with its seed and STAGES.

        Raises:
            ValueError: If the demo has no camera pose, its start pose is
                unreachable, it fails `augment.check_demo`, or `visual` is
                unknown.
        """
        self.traj, self._scene, self.task_description = (
            export.load_trajectory(demo))
        if 'cam_rot' not in self._scene:
            raise ValueError('demo has no camera registration')
        if visual not in ('clean', 'shifted'):
            raise ValueError(f'unknown visual {visual!r}')
        self.robot = self._scene['robot'] = robot
        self._scene['visuals'] = None if visual == 'clean' else visual
        self.render_mode = render_mode
        self.metadata = {**self.metadata, 'render_fps': round(self.traj.fps)}
        self._arm = arms.ARMS[robot]
        self.radius = self._arm.radius if radius is None else radius
        self._size = size
        self._max_episode_steps = (max_steps
                                   or 2 * len(self.traj) + EXTRA_STEPS
                                   + RECOVERY_STEPS * disturb)
        self._disturb, self._nudge_log = disturb, nudge_log
        self._stage_log = stage_log
        self._grasp_xy = self.traj.poses[augment.grasp_frame(self.traj), :2]
        augment.check_demo(self.traj, self._arm)
        start = replay.joint_path(self._build(self._grasp_xy), self.traj[:1])
        if start is None:
            raise ValueError('demo start pose is unreachable')
        self._start = start[0]
        self._renderer = None
        size_q = (self._arm.dof + 1,)
        self.observation_space = gymnasium.spaces.Dict({
            'pixels': gymnasium.spaces.Dict({
                'camera1': gymnasium.spaces.Box(0, 255, (size, size, 3),
                                                np.uint8)}),
            'agent_pos': gymnasium.spaces.Box(-np.inf, np.inf, size_q,
                                              np.float32)})
        self.action_space = gymnasium.spaces.Box(-np.inf, np.inf, size_q,
                                                 np.float32)

    def _build(self, mug_xy):
        return sim.build(mug_xy=tuple(mug_xy), width=self._size,
                         height=self._size, **self._scene)

    def _observe(self):
        self._image, state = replay.observe(self._renderer, self._data)
        return {'pixels': {'camera1': self._image}, 'agent_pos': state}

    def reset(self, *, seed=None, options=None):
        """Places the mug; `options['offset']` overrides the random offset."""
        super().reset(seed=seed)
        self._seed = seed
        offset = (options or {}).get('offset')
        if offset is None:
            offset = self.np_random.uniform(-self.radius, self.radius, 2)
        self.close()
        self._model = self._build(self._grasp_xy + offset)
        self._substeps = replay.control_substeps(self._model, self.traj.fps)
        self._data = replay.reset(self._model, self._start)
        self._renderer = mujoco.Renderer(self._model, self._size, self._size)
        self._steps = 0
        self.stages = dict.fromkeys(STAGES, False)
        self._jaws = sim.jaws(self._model, self._arm)
        self.nudge = (nudge.Nudge(self.np_random, self.traj, offset,
                                  self.radius, self._arm)
                      if self._disturb else None)
        return self._observe(), {'is_success': False, **self.stages,
                                 'offset': np.asarray(offset)}

    def recovery_actions(self):
        """Corrective actions from here, using the mug's true position."""
        return recover.plan(self._model, self.traj, self._data)

    def step(self, action):
        """Applies one control step."""
        if self.nudge:
            action = self.nudge.apply(self._model, self._data, action)
        replay.apply_action(self._data, action)
        mujoco.mj_step(self._model, self._data, self._substeps)
        self._steps += 1
        now = stages(self._model, self._data, self._arm, self._jaws)
        self.stages = {k: self.stages[k] or now[k] for k in STAGES}
        success = now['lifted']
        truncated = not success and self._steps >= self._max_episode_steps
        if success or truncated:
            self._log(success)
        return (self._observe(), float(success), success, truncated,
                {'is_success': success, **self.stages})

    def _log(self, success):
        if self.nudge and self._nudge_log:
            _append(self._nudge_log, {
                'seed': self._seed, 'kind': self.nudge.kind,
                'fired': self.nudge.fired, 'success': success})
        if self._stage_log:
            _append(self._stage_log, {'seed': self._seed, **self.stages})

    def render(self):
        """Returns the latest camera image."""
        return self._image

    def close(self):
        """Frees the renderer."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


if ENV_ID not in gymnasium.registry:
    gymnasium.register(ENV_ID, entry_point=PickMugEnv)
