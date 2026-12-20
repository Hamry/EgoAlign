"""The seeded disturbance of a disturbed test episode."""

import numpy as np

from egoalign import augment
from egoalign import egodex
from egoalign import recover
from egoalign import sim

KINDS = ('slide', 'push', 'drop')
# Change this whenever nudges change, so old results are not mixed in.
# 1: fired on a step count. 2: fires on fingertip height.
VERSION = 2
DROP_HEIGHT, DROP_STEPS = 0.03, 10  # [m], control steps


class Nudge:
    """One seeded disturbance of a test episode.

    It fires on what the robot does, not on a clock, so that fast and slow
    policies are disturbed at the same point. A slide or push fires when the
    fingertips first come down to a random height, always while still clear of
    the mug. An arm that starts lower than that is disturbed at once, and one
    that never descends is not disturbed.

    Attributes:
        kind: 'slide' moves the mug during the approach, 'push' drags the arm
            off its path, 'drop' opens the fingers early in the lift.
        height: Fingertip height that fires a slide or push [m].
        fired: True once the disturbance has begun.
    """

    def __init__(self, rng, traj, offset, radius, arm):
        """Draws the kind, trigger height and size for an `arms.ArmSpec`."""
        self.kind = str(rng.choice(KINDS))
        start = arm.clip(traj.poses[:1])[0, 2]
        self.height = rng.uniform(min(egodex.CLEARANCE, start), start)
        self._mug = (traj.poses[augment.grasp_frame(traj), :2]
                     + recover.slide_offset(rng, offset, radius))
        self._push = rng.uniform(-recover.PUSH_RAD, recover.PUSH_RAD, arm.dof)
        self._left = {'slide': 1, 'push': recover.PUSH_STEPS,
                      'drop': DROP_STEPS}[self.kind]
        self.fired = False

    @property
    def done(self):
        """True once the disturbance is over."""
        return self._left == 0

    def _due(self, data):
        if self.kind == 'drop':
            return sim.mug_height(data) >= DROP_HEIGHT
        return data.site('tcp').xpos[2] <= self.height

    def apply(self, model, data, action):
        """Returns the action to run, after disturbing it or the mug."""
        action = np.array(action, float)
        self.fired = self.fired or bool(self._due(data))
        if not self.fired or self.done:
            return action
        self._left -= 1
        if self.kind == 'slide':
            recover.move_mug(model, data, self._mug)
        elif self.kind == 'push':
            action[:-1] += self._push
        else:
            action[-1] = 0.0
        return action
