# EgoAlign in one page

EgoAlign is an open-source tool that turns a short first-person video of a
person doing a task into simulation-tested training data for a robot arm.

## The problem

Vision-language-action (VLA) models take a camera image and an instruction,
such as "pick up the cup", and output robot movements. Even a pretrained model
usually has to be fine-tuned on examples of your task with your robot. Those
examples mostly come from a person steering a real robot, over and over, which
is slow and needs the robot.

Video of people using their hands is much easier to get. But it shows a hand,
not a robot, so it can't be used as robot training data directly.

## What EgoAlign does

1. **Reads the hand motion** from your own video, or from a clip in
   [EgoDex](https://github.com/apple/ml-egodex), a public dataset that already
   includes 3D hand tracking.
2. **Converts it to robot motion** for a Franka Panda, UR5e, xArm7 or SO-101
   ([details](robots.md)), and rejects motion the arm can't follow.
3. **Makes variations.** It moves the object around in simulation, adjusts the
   motion to match, and keeps only the attempts that succeed. It can also add
   episodes that recover from a mistake, such as a missed grasp.
4. **Writes a dataset** in [LeRobot](https://github.com/huggingface/lerobot)
   format: camera images of the simulated robot, the instruction, and the
   robot's movements.
5. **Scores the result.** A model fine-tuned on that dataset is tested on
   object positions drawn separately from the training ones, with and without
   disturbances, and a readiness report sums up the scores.

The model never sees the original video. The video supplies the motion, and
the simulator supplies the pictures.

<!-- TODO: update the results when the control experiment is done. -->
## First result

We turned one EgoDex clip of someone picking up a tea cup into 50 simulated
episodes and fine-tuned [SmolVLA](https://huggingface.co/lerobot/smolvla_base)
on them. Then we counted how often the simulated robot lifted the cup at least
10 cm. The two test sets are separate, with random seeds starting at 1000 and
5000:

| | First 20 positions | 100 new positions |
|---|---|---|
| Replaying the same motion without looking | 2 | 6 |
| **Fine-tuned SmolVLA, using the camera** | **15** | **62** |
| Adjusted motion, told exactly where the cup is | 17 | 75 |

The gap between 6 and 62 means the model uses what it sees to find the cup; it
isn't just repeating one motion.

Most of the misses were in one place. Cup positions varied by up to 8 cm in each
direction from the original one:

| Cup position, forward or back | Lifted by the model |
|---|---|
| More than 4 cm closer to the robot | 16 of 26 |
| Within 4 cm of the original | 46 of 48 |
| More than 4 cm further from the robot | 0 of 26 |

The likely cause is the motion we used then. Even when told the exact position,
it lifted only 4 of the 26 far cups. Because we keep only successful attempts,
just 2 of the 50 training episodes had the cup that far away.

We have since fixed that motion: told the exact position, it now lifts all 100.
We haven't retrained the model with it.

The [README](../README.md#from-a-recording-to-a-readiness-report) has the
commands to repeat the 100-position test with the original motion.

Training ran for 20,000 steps, about an hour on a rented RTX 4090. The whole
session cost about $1.25.

## What isn't proven yet

- **Real robots.** Everything so far is in simulation, and the "cup" is a plain
  box.
- **Other arms.** The converted motion works on all four arms in simulation, but
  we have only trained a model on the Panda.
- **Your own videos.** EgoDex supplied the hand tracking for this result. Our
  own tracker hasn't been tested on real footage.
- **Reliability.** 62 out of 100 shows the model is learning. It isn't good
  enough for real work.
- **Whether human video is worth it.** A short hand-written script might train
  the model just as well on a task this simple. On [pouring](pouring.md), a
  tuned script did as well as human motion or better on the usual cup.

## Who it's for

- **Robotics teams** who want to try a new task in simulation before spending
  time steering a robot through it.
- **Researchers and students** who want a small, readable path from human video
  to a fine-tuned VLA model.

It isn't ready to produce data for a robot in production.

## Try it

You need Python 3.11 or newer. The [README](../README.md#install) covers setup.
To convert an EgoDex pick-up clip and see how it scores without any training:

```bash
egoalign egodex 112.hdf5 --instruction "pick up the tea cup" --out cup.npz
egoalign baseline cup.npz --robot so101
```

On a machine with Python 3.12 and a 24 GB NVIDIA GPU, one command builds the
dataset, fine-tunes SmolVLA, tests it and writes the readiness report:

```bash
DEMO=cup.npz ROBOT=so101 bash cloud/run_all.sh
```

Today this supports four arms and one task (picking up a cup or mug). The
simulated task is also a standard [Gymnasium](https://gymnasium.farama.org)
environment, so you can test other models on it.

## What's next

1. Find out whether recovery data helps, how much and why.
2. Test hand tracking on ordinary video.
3. Train on an arm other than the Panda.

The goal is a tool that turns a few videos of a new task into a dataset you can
fine-tune on. Much further out, the same approach might help produce the larger
and more varied data used to train base models.

## Data credit

The first result uses [EgoDex](https://github.com/apple/ml-egodex), by Apple,
licensed CC BY-NC-ND. This repository doesn't include EgoDex clips or anything
derived from them, so you'll need to download the dataset yourself. EgoAlign's
own code is under the [MIT licence](../LICENSE).
