"""LeRobot plug-in exposing `egoalign/PickMug-v0` as `--env.type=egoalign`.

Load it with `--env.discover_packages_path=egoalign.lerobot_plugin`.
LeRobot only loads packages, so this must not become a plain module.
"""

import dataclasses

from lerobot.configs import FeatureType
from lerobot.configs import PolicyFeature
from lerobot.envs.configs import EnvConfig

from egoalign import arms
from egoalign import env

IMAGE_KEY = 'observation.images.camera1'


@EnvConfig.register_subclass('egoalign')
@dataclasses.dataclass
class EgoAlignEnvConfig(EnvConfig):
    """Settings for the mug-picking environment; `demo` is required."""

    task: str | None = 'PickMug-v0'
    demo: str = ''
    robot: str = 'panda'
    radius: float | None = None
    size: int = env.SIZE
    disturb: bool = False
    nudge_log: str = ''
    visual: str = 'clean'
    stage_log: str = ''
    features_map: dict[str, str] = dataclasses.field(default_factory=lambda: {
        'action': 'action',
        'agent_pos': 'observation.state',
        'pixels/camera1': IMAGE_KEY})

    def __post_init__(self):
        size_q = (arms.ARMS[self.robot].dof + 1,)
        self.features = {
            'action': PolicyFeature(FeatureType.ACTION, size_q),
            'agent_pos': PolicyFeature(FeatureType.STATE, size_q),
            'pixels/camera1': PolicyFeature(FeatureType.VISUAL,
                                            (self.size, self.size, 3))}

    @property
    def package_name(self):
        """Gymnasium namespace of the environment."""
        return 'egoalign'

    @property
    def gym_kwargs(self):
        """Arguments for `PickMugEnv`."""
        return {'demo': self.demo, 'radius': self.radius, 'size': self.size,
                'robot': self.robot, 'disturb': self.disturb,
                'nudge_log': self.nudge_log, 'visual': self.visual,
                'stage_log': self.stage_log}
