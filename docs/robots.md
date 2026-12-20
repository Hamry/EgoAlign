# Choose your robot

Pass `--robot` to `egoalign augment`, `baseline` and `report`, `ROBOT=` to the
scripts in `cloud/`, or `--env.robot=` to `lerobot-eval`. Models come from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) and are
downloaded, with their licences, on first use. Settings are in
[`egoalign/arms.py`](../egoalign/arms.py).

| | `panda` | `ur5e` | `xarm7` | `so101` |
|---|---|---|---|---|
| Arm | Franka Panda | UR5e + Robotiq 2F-85 | UFACTORY xArm7 | SO-101 |
| Joints | 7 | 6 | 7 | 5 |
| Mount, from the robot origin | 0 | 0 | 0 | 23 cm forward, 15 cm riser |
| Highest tool position | none set | none set | none set | 20 cm |
| Mug area, each way from the demo's mug | 8 cm | 8 cm | 8 cm | 6 cm |
| Gravity compensation, low-slip contacts | no | yes | yes | stock model |
| Gripper stiffness | 3x stock | stock | stock | stock |
| Final pose held, plain planner | no | 0.5 s | 0.5 s | 0.5 s |

The gripper state is the sum of the finger joints: metres on the Panda, radians
on the others. `panda-v1` is the Panda as first published; see below.

The plain planner is `augment`'s default and shifts the demo gradually.
`cloud/run_all.sh` uses the hover planner with recoveries instead. Those
episodes hold the final pose for 0.5 s on every arm.

## Simulation scores

Mugs lifted 10 cm, out of 100 random positions in each arm's mug area (seed
5000). "Blind" replays the demo; "oracle" is told where the mug is; "kept" is
how many of 100 `augment` attempts (seed 0, plain planner, no recoveries) became
training episodes.

| | Synthetic demo: blind / oracle / kept | EgoDex cup: blind / oracle / kept |
|---|---|---|
| `panda` | 9 / 100 / 100 | 6 / 100 / 100 |
| `ur5e` | 20 / 100 / 100 | 7 / 100 / 100 |
| `xarm7` | 10 / 100 / 100 | 9 / 100 / 100 |
| `so101`, smaller area | 16 / 77 / 73 | 8 / 100 / 98 |
| `panda-v1` | not run | 6 / 75 / 68 |

The SO-101 was tested within 6 cm of the demo's mug and the others within 8 cm,
so its scores can't be compared with theirs. The rest compare settings as much
as robots, so don't read them as a ranking.

With `--disturb`, each episode has one problem: the mug slides, the arm is
pushed, or the grip opens early in the lift. The oracle makes one new plan
afterwards. On the EgoDex cup (100 positions, seed 20000, all four arms scored
on one Windows laptop) it still lifted the mug after:

| | Slide | Push | Grip opened | All |
|---|---|---|---|---|
| `panda` | 32/32 | 38/39 | 29/29 | 99 |
| `ur5e` | 29/32 | 33/39 | 28/29 | 90 |
| `xarm7` | 32/32 | 39/39 | 29/29 | 100 |
| `so101`, smaller area | 32/32 | 36/39 | 6/29 | 74 |

When the SO-101's grip opens, the mug often tips or shifts, and the second grasp
misses. Read its disturbed scores against this reference, not against 100. A few
positions are close calls that depend on the machine: the GPU machine below
scored 76.

## A model trained for the SO-101

We ran `cloud/run_all.sh` once on an RTX 4090 with its default training
settings: 50 episodes from the EgoDex cup, half of them recoveries. We only made
the test larger (`TEST=100 TEST_SEED=20000`). Successes out of 100 positions
within 6 cm, all scored on that machine:

| | Normal test | Disturbed test |
|---|---|---|
| **Fine-tuned SmolVLA** | **93** | **46** |
| Blind | 5 | 4 |
| Oracle, without a new plan after the disturbance | - | 21 |
| Oracle | 100 | 76 |
| Hover planner, told where the mug is | 100 | 77 |

With disturbances, the model succeeded after 15 of 32 slides, 21 of 39 pushes
and 10 of 29 opened grips. From demo to report it took 86 minutes, about $1.30
at $0.89 an hour, with the software and base model already downloaded.

This is one training run, in simulation, over a smaller area than the other
arms. It can't be compared with the [Panda results](recovery.md), and it doesn't
show how much another run would vary. No model has been trained for the UR5e or
xArm7.

## When EgoAlign stops or drops an episode

- **Demo:** the tool must spend at least 0.35 s above 14 cm before the grasp.
  The path shifts sideways to the new mug position only in that time, clear of
  the mug. Other demos are rejected.
- **Self-contact:** `augment` drops an episode, recoveries included, if the arm
  touches itself. In our test of ordinary picks only the SO-101 did, when
  lifting mugs close to its base. The oracle and policy scores don't check
  this.
- **Gaps:** `augment` fails if the near, middle or far third of the mug area
  keeps under half of its attempts (ignored below 4 attempts). Shrink
  `--radius` (`RADIUS=`) for data and test alike, or accept the gap with
  `--min-region 0` (`MIN_REGION=0`).

## Know before you train

- **SO-101 reach:** place the mug 0.40-0.45 m from the robot origin in your own
  recordings. The synthetic demo's mug is at 0.50 m, where the arm can't reach
  most of the far third, so `augment` stops; `--radius 0.03` works. That means
  `SYNTHETIC=1 ROBOT=so101` needs `RADIUS=0.03`. The arm's five joints also rule
  out motions that tilt the gripper sideways.
- **SO-101 speed:** the peak commanded joint speed on the EgoDex cup is
  3.7 rad/s within 6 cm. The [datasheet][servo] of its 7.4 V STS3215 servo
  lists 5.4 rad/s at 7.4 V and 4.4 rad/s at 6 V, both with no load. We found no
  figure under load, so slow the demo down first on a real arm.
- **Not checked:** joint speeds on each arm, cable limits, and the riser, which
  is drawn but can't be hit.
- **Not tested:** any real robot.

## Reproducing earlier runs

The first SmolVLA run (62/100) used a Panda that shifted sideways until the
grasp, so it clipped many far mugs and kept few of them for training. To repeat
its training settings:

```bash
ROBOT=panda-v1 MIN_REGION=0 RECOVERIES=0 DEMO=cup.npz bash cloud/run_all.sh
```

The script ends with 20-position tests. The 62/100 came from a separate
`lerobot-eval` run of 100 positions with `--seed=5000`; the
[README](../README.md#from-a-recording-to-a-readiness-report) has that command.

The [starting-pose experiment](recovery.md#try-it) also used `panda-v1`. Its
clean episodes use the hover planner, which rises and moves above the mug before
following the demo down. That planner never used the old sideways shift, so
those episodes are the same for `panda` and `panda-v1`. The mistakes before each
recovery, the varied starting poses and the oracle scores do use the shift, so
they differ.

[servo]: https://core-electronics.com.au/attachments/uploads/sts3215-smart-servo-datasheet-translated.pdf
