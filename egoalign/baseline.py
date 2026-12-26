"""Reference scores a fine-tuned policy must be read against.

`blind` replays the demo unchanged, ignoring the mug; `oracle` is told where
the mug is and retargets the demo to it. In a disturbed test the oracle also
replans once after the disturbance; `no reaction` is the oracle that does not.
`hover` is an oracle that uses the hover planner throughout.
"""

import numpy as np

from egoalign import arms
from egoalign import augment
from egoalign import replay
from egoalign import sim

HOLD_FRAMES = 15


def actions_for(traj, offset, robot):
    """(T, dof + 1) joint actions for the demo shifted by `offset`, or None."""
    shifted = augment.retarget(traj, offset, arms.ARMS[robot].clear_height)
    joints = replay.joint_path(sim.build(robot=robot), shifted)
    if joints is None:
        return None
    joints, grip = replay.hold_on_grip_change(joints, shifted.gripper,
                                              HOLD_FRAMES)
    actions = np.column_stack([joints, grip]).astype(np.float32)
    return np.vstack([actions, np.repeat(actions[-1:], HOLD_FRAMES, 0)])


def run_episode(env, seed, oracle, react=True, hover=False):
    """Runs one episode; returns (success, list of frames).

    `react` lets the oracle replan once a disturbance is over; `hover` has it
    follow `recover.plan` from the start.
    """
    obs, info = env.reset(seed=seed)
    frames = [obs['pixels']['camera1']]
    actions = (env.unwrapped.recovery_actions() if hover else
               actions_for(env.unwrapped.traj,
                           info['offset'] if oracle else np.zeros(2),
                           env.unwrapped.robot))
    if actions is None:
        print(f'seed {seed}: placement unreachable, counted as a failure')
        return False, frames
    pending = env.unwrapped.nudge if oracle and react else None
    actions = list(actions)
    while actions:
        obs, _, done, truncated, info = env.step(actions.pop(0))
        frames.append(obs['pixels']['camera1'])
        if done or truncated:
            break
        if pending and pending.done:
            pending, recovery = None, env.unwrapped.recovery_actions()
            actions = actions if recovery is None else list(recovery)
    return info['is_success'], frames


def score(env, episodes, seed, oracle, react=True, hover=False):
    """Returns `env.STAGES` flags per episode, seeded `seed`, `seed` + 1, ...

    'lifted' is success.
    """
    results = []
    for i in range(episodes):
        run_episode(env, seed + i, oracle, react, hover)
        results.append(dict(env.unwrapped.stages))
    return results
