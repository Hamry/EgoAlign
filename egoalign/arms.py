"""The robot arms EgoAlign can target, all from MuJoCo Menagerie.

A compiled model carries its arm's name, so `of` recovers the entry. The
gripper is always the last actuator, after one actuator per arm joint.
"""

import dataclasses
import math

import numpy as np


@dataclasses.dataclass(frozen=True)
class ArmSpec:
    """What the pipeline needs to know about one arm.

    Attributes:
        folder: Menagerie folder of the arm.
        xml: Model file in `folder`.
        ready: Joint seed for IK, gripper pointing down [rad].
        grip_ctrl: Gripper commands for (open, closed).
        fingers: Finger joints; the gripper state is their sum, in the model's
            units: metres for sliding fingers, radians for hinged ones.
        tcp_body: Body holding the tool centre point.
        tcp_pos: Tool centre in `tcp_body` [m].
        tcp_quat: Tool frame: z leaves the gripper, fingers close along y.
        base: Where the arm is mounted; the table top is z = 0 [m].
        ceiling: Highest tool position; taller demos are cut off there [m].
        radius: Half-width of the square of mug offsets it can serve [m].
        grip_gain: Factor on the gripper servo's stiffness.
        gripper: (folder, xml) of a separate gripper, attached with the
            prefix 'gripper-'.
        compensated: Cancel gravity, as real controllers do, and use
            Menagerie's low-slip contact settings for grippers.
        clear_height: Tool height that clears the mug; see `augment.retarget`.
        final_hold: Frames a training episode holds its last pose, so that the
            arm catches up before the lift is judged. Matches `baseline`.
    """

    folder: str
    xml: str
    ready: tuple[float, ...]
    grip_ctrl: tuple[float, float]
    fingers: tuple[str, ...]
    tcp_body: str
    tcp_pos: tuple[float, float, float]
    tcp_quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    base: tuple[float, float, float] = (0.0, 0.0, 0.0)
    ceiling: float = math.inf
    radius: float = 0.08
    grip_gain: float = 1.0
    gripper: tuple[str, str] | None = None
    compensated: bool = True
    clear_height: float = 0.14
    final_hold: int = 15

    @property
    def dof(self):
        """Number of arm joints; states and actions add one for the gripper."""
        return len(self.ready)

    def is_closed(self, data):
        """Whether the gripper is commanded shut in MuJoCo `data`."""
        opened, closed = self.grip_ctrl
        return abs(data.ctrl[-1] - closed) < abs(data.ctrl[-1] - opened)

    def clip(self, poses):
        """Copy of (T, 6) `poses` with heights cut off at the arm's ceiling."""
        poses = poses.copy()
        poses[:, 2] = np.minimum(poses[:, 2], self.ceiling)
        return poses


ARMS = {
    # Stock gripper servo squeezes ~3 N; stiffened for dynamic lifts.
    # Uncompensated and without a hold, as in the first published run.
    'panda': ArmSpec(
        'franka_emika_panda', 'panda.xml',
        (0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785), (255.0, 0.0),
        ('finger_joint1', 'finger_joint2'), 'hand', (0, 0, 0.1034),
        grip_gain=3.0, compensated=False, final_hold=0),
    'ur5e': ArmSpec(
        'universal_robots_ur5e', 'ur5e.xml',
        (3.14, -1.57, 1.57, -1.57, -1.57, 0.0), (0.0, 255.0),
        ('gripper-right_driver_joint', 'gripper-left_driver_joint'),
        'gripper-base', (0, 0, 0.145), gripper=('robotiq_2f85', '2f85.xml')),
    'xarm7': ArmSpec(
        'ufactory_xarm7', 'xarm7.xml',
        (0.0, -0.247, 0.0, 0.909, 0.0, 1.15644, 0.0), (0.0, 255.0),
        ('left_driver_joint', 'right_driver_joint'), 'xarm_gripper_base_link',
        (0, 0, 0.172)),
    # Five joints: only motions with the gripper near vertical are reachable.
    'so101': ArmSpec(
        'robotstudio_so101', 'so101.xml', (0.0, -0.5, 0.5, 1.4, 1.57),
        (1.4, -0.17), ('gripper',), 'gripper', (0.028, 0, -0.088),
        tcp_quat=(0.0, 0.7071068, 0.7071068, 0.0), base=(0.23, 0.0, 0.15),
        ceiling=0.2, radius=0.06, compensated=False),
}
# The first published run: shifts sideways until the grasp, clipping far mugs.
ARMS['panda-v1'] = dataclasses.replace(ARMS['panda'], clear_height=0.0)


def of(model):
    """The `ArmSpec` a compiled model was built from; unmarked means Panda."""
    if not model.ntext:
        return ARMS['panda']
    return ARMS[bytes(model.text_data).split(b'\0')[0].decode()]
