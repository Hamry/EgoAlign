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
   motion to match, and keeps only the attempts that succeed. It can also start
   episodes from varied arm poses, or just after a mistake such as a missed
   grasp.
4. **Writes a dataset** in [LeRobot](https://github.com/huggingface/lerobot)
   format: camera images of the simulated robot, the instruction, and the
   robot's movements.
5. **Scores the result.** A model fine-tuned on that dataset is tested on
   object positions drawn separately from the training ones, with and without
   disturbances, and a readiness report sums up the scores.

The model never sees the original video. The video supplies the motion, and
the simulator supplies the pictures.

## Results

**Don't start every training example from the same pose.** That is the most
useful thing we have learned so far.

We turned one EgoDex clip of someone picking up a tea cup into three training
sets of 50 simulated episodes, and fine-tuned
[SmolVLA](https://huggingface.co/lerobot/smolvla_base) on each. Then we counted
how often the simulated robot lifted the cup at least 10 cm from 100 new
positions. In the disturbed test, the cup moves, the arm is pushed or the grip
opens mid-task:

| Training episodes | Normal test | Disturbed test |
|---|---|---|
| All start from the same pose | 77% | 5% |
| Half start from varied arm poses | 84% | 34% |
| Half start just after a mistake | 88% | 41% |
| *For reference: a planner told where the cup is* | *100%* | *98%* |

Varied starting poses explain most of the gain. Starting just after a mistake
scored highest, but its lead over varied poses is within the uncertainty, so we
don't claim the model learned to correct mistakes.

These are averages of three training runs per row, in simulation, on a Franka
Panda with an older version of our converted motion. They come from one demo and
one generated dataset per row. 41% is far from reliable.
[The full experiment](recovery.md) has the details.

**A second arm.** One run with the default training settings produced a model
for the SO-101, a low-cost arm. It scored 93 of 100 in the normal test and 46 of
100 in the disturbed one. Its cup positions covered a smaller area, so don't
compare that with the Panda. [More on this
run](robots.md#a-model-trained-for-the-so-101).

**Our first run** scored 62 of 100. Replaying the same motion without looking
scored 6, so the model was using its camera to find the cup. Most misses were
cups further from the robot, which our first motion rarely reached. We have
since fixed that motion. The
[README](../README.md#from-a-recording-to-a-readiness-report) has the commands
to repeat that run.

Training one model takes about an hour on a rented RTX 4090. The whole SO-101
run, from demo to report, took 86 minutes and cost about $1.30.

## What isn't proven yet

- **Real robots.** Everything so far is in simulation, and the "cup" is a plain
  box.
- **Other arms.** The converted motion works on all four arms in simulation, but
  we haven't trained a model for the UR5e or xArm7, and the SO-101 has had only
  one training run.
- **Your own videos.** EgoDex supplied the hand tracking for this result. Our
  own tracker hasn't been tested on real footage.
- **Reliability.** The best models still fail more than half the time when
  something goes wrong. That isn't good enough for real work.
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

1. Repeat the starting-pose experiment with more demos.
2. Test hand tracking on ordinary video.
3. Train on the UR5e and xArm7, and try a real SO-101.

The goal is a tool that turns a few videos of a new task into a dataset you can
fine-tune on. Much further out, the same approach might help produce the larger
and more varied data used to train base models.

## Data credit

The results use [EgoDex](https://github.com/apple/ml-egodex), by Apple,
licensed CC BY-NC-ND. This repository doesn't include EgoDex clips or anything
derived from them, so you'll need to download the dataset yourself. EgoAlign's
own code is under the [MIT licence](../LICENSE).
