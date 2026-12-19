# Choose your robot

Pass `--robot` to `egoalign augment` and `egoalign baseline`, `ROBOT=` to
`cloud/run_all.sh`, or `--env.robot=` to `lerobot-eval`. Models come from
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
| Final pose held in training episodes | no | 0.5 s | 0.5 s | 0.5 s |

The gripper state is the sum of the finger joints: metres on the Panda, radians
on the others. `panda-v1` is the Panda as first published; see below.

## Simulation scores

Mugs lifted 10 cm, out of 100 random positions in each arm's mug area (seed
5000). "Blind" replays the demo; "oracle" is told where the mug is; "kept" is
how many of 100 `augment` attempts (seed 0) became training episodes.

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

## When EgoAlign stops or drops an episode

- **Demo:** the tool must spend at least 0.35 s above 14 cm before the grasp.
  The path shifts sideways to the new mug position only in that time, clear of
  the mug. Other demos are rejected.
- **Self-contact:** `augment` drops an episode if the arm touches itself. Only
  the SO-101 did in our runs, when lifting mugs close to its base. The oracle
  and policy scores don't check this.
- **Gaps:** `augment` fails if the near, middle or far third of the mug area
  keeps under half of its attempts (ignored below 4 attempts). Shrink
  `--radius` (`RADIUS=`) for data and test alike, or accept the gap with
  `--min-region 0` (`MIN_REGION=0`).

## Know before you train

- **SO-101 reach:** on the synthetic demo it can't reach most of the far third,
  so `augment` stops there; `--radius 0.03` works. Its five joints also rule out
  motions that tilt the gripper sideways.
- **SO-101 speed:** the peak commanded joint speed on the EgoDex cup is
  3.7 rad/s within 6 cm. The [datasheet][servo] of its 7.4 V STS3215 servo
  lists 5.4 rad/s at 7.4 V and 4.4 rad/s at 6 V, both with no load. We found no
  figure under load, so slow the demo down first on a real arm.
- **Not checked:** joint speeds on each arm, cable limits, and the riser, which
  is drawn but can't be hit.
- **Not tested:** any real robot.

## Reproducing the first published run

The first SmolVLA run (62/100) used a Panda that shifted sideways until the
grasp, so it clipped many far mugs and kept few of them for training. To repeat
its training settings:

```bash
ROBOT=panda-v1 MIN_REGION=0 DEMO=cup.npz bash cloud/run_all.sh
```

The script ends with a 20-position test. The 62/100 came from a separate
`lerobot-eval` run of 100 positions with `--seed=5000`.

[servo]: https://core-electronics.com.au/attachments/uploads/sts3215-smart-servo-datasheet-translated.pdf
