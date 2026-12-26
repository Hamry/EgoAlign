# EgoAlign

![EgoAlign: from a human video to a simulated robot doing the task](assets/egoalign.gif)

EgoAlign turns a first-person video of someone doing a task into training data
for a robot arm. It reads the hand motion, converts it for
[one of four arms](docs/robots.md), replays it in simulation with the object in
many positions, and saves the attempts that work as a
[LeRobot](https://github.com/huggingface/lerobot) dataset. You can use that to
fine-tune a vision-language-action (VLA) model, which turns camera images and an
instruction into robot movements. It can also start episodes from varied arm
poses or just after a mistake, and report how ready the trained model is.

## Results

**Don't start every training example from the same pose.** We fine-tuned SmolVLA
on three sets of 50 simulated episodes made from one human clip, then tested
each on 100 new cup positions. In the disturbed test the cup moves, the arm is
pushed or the grip opens mid-task.

![Success when something goes wrong: 5% when every example starts the same way, 34% when half start from varied arm poses, 41% when half start just after a mistake](assets/varied_starts.png)

| Training episodes | Normal test | Disturbed test |
|---|---|---|
| All start from the same pose | 77% | 5% |
| Half start from varied arm poses | 84% | 34% |
| Half start just after a mistake ("recoveries") | 88% | 41% |
| *For reference: a planner told where the cup is* | *100%* | *98%* |

Varied starting poses explain most of the gain. Recoveries scored highest, but
their lead over varied starts is within the uncertainty (+7 points, 95% interval
-2 to +16), so we don't claim the model learned to correct mistakes.

These are averages of three training runs on a simulated Franka Panda, with one
demo, one generated dataset per row and an older version of the Panda's motion.
41% is far from reliable. [The full experiment](docs/recovery.md) has the
details and limits.

**The same pipeline also works for an SO-101, a low-cost arm.** One training run
with the default training settings scored 93 of 100 in the normal test and 46 of
100 in the disturbed one, also in simulation. Its cup positions covered a
smaller area, so don't compare that with the Panda. [More on this
run](docs/robots.md#a-model-trained-for-the-so-101).

This is early work. It covers one task, picking up a cup or mug. Models have
been trained for the Panda and the SO-101, but not for the UR5e or xArm7.
Nothing has run on a real robot, and our own hand tracking hasn't been tested on
real footage. **[Read the one-page overview](docs/overview.md)** for how it
works, who it's for and what isn't proven yet, or [watch the animation in full
quality](assets/egoalign.mp4). The animation shows our first run, which scored
62 of 100 with an earlier setup.

## How it works

```
video ─► 1. extract ─► 3. task-space ─► 4. MuJoCo filter ─► 5. export (.npz)
            │ MediaPipe     6D EE pose +     Panda IK, collision,     actions, joints,
            │ hand → 3D     gripper          singularity, joint       embeddings,
            └► 2. align (CLIP frame embeddings) ───────────────────► instruction
```

| Stage | Module | What it does |
|---|---|---|
| 1 Ingestion & pose | `extract.py`, `api.py` | MediaPipe hand landmarks, lifted to camera-frame metres by pinhole fitting |
| 2 View alignment | `align.py` | open_clip encoder → L2-normalized per-frame embeddings |
| 3 Task-space mapping | `taskspace.py` | Wrist → x, y, z, roll, pitch, yaw + gripper (pinch with hysteresis); undoes camera tilt |
| 4 Kinematic filter | `robot.py`, `validate.py`, `pipeline.py` | Capsule Franka Panda in MuJoCo; rejects unreachable, self/table collision, singular, or too-fast frames; keeps the valid prefix if it is ≥15 frames |
| 5 Export | `export.py` | Compressed `.npz` episode per accepted video |
| Sim replication | `register.py`, `sim.py`, `replay.py`, `augment.py`, `cloud/` | ArUco camera registration, MuJoCo robot scene, physics replay, demo augmentation, LeRobot/SmolVLA scripts |
| Public data | `egodex.py` | Reach, grasp and lift of an [EgoDex](https://github.com/apple/ml-egodex) episode as a demo, no marker needed |
| Robot arms | `arms.py` | Settings for the Panda, UR5e, xArm7 and SO-101; see [Choose your robot](docs/robots.md) |
| Varied starts and recoveries | `vary.py`, `recover.py`, `mix.py` | Episodes that start from varied arm poses, or just after a mistake |
| Evaluation | `env.py`, `lerobot_plugin/`, `baseline.py`, `nudge.py` | Gymnasium env `egoalign/PickMug-v0`, its LeRobot plug-in, reference scores, seeded disturbances |
| Reporting | `report.py`, `compare.py` | HTML readiness report; paired comparison of two training sets |

## Install

Needs Python 3.11 or newer (3.12 for fine-tuning). On Ubuntu 24.04, first
install virtual environment support and the libraries used to render without a
screen:

```bash
sudo apt-get update
sudo apt-get install -y python3-venv libegl1 libgl1 libglib2.0-0
```

Then install EgoAlign in a virtual environment, because Ubuntu 24.04 refuses to
install Python packages system-wide:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .                # all you need for cloud/run_all.sh
pip install -e ".[align,dev]"   # optional: frame embeddings (torch) and tests
```

## Use

```bash
egoalign process mug.mp4 --instruction "pick up the mug" --camera-rpy 30 0 0  # tilted 30° down
egoalign serve            # POST /episodes (multipart: video, instruction, camera_*_deg, fov_deg)
docker build -t egoalign . && docker run --gpus all -p 8000:8000 \
    -v $PWD/data:/data -v egoalign-cache:/cache egoalign   # CUDA torch image
```

Episode keys: `actions` (T, 7: xyz, rpy, gripper), `joints` (T, 7), `embeddings`
(T, D), or (0,) without an encoder, `instruction`, `fps`.

Calibration knobs: `--fov` and `--camera-rpy` (degrees about camera x right,
y down, z forward), and `--hand-size`: your palm length in metres, from the
wrist crease to the middle-finger knuckle, measured once with a ruler; round down, since
overestimating hurts more (the ruler protocol itself is unvalidated). Hand
size sets depth, so this cuts depth error (KPI 2b). Others are function
defaults: `home` and `grip_threshold` in `taskspace.to_trajectory`, `min_sigma`
and `max_joint_speed` in `validate.validate`.

## From a recording to a readiness report

A VLA trained on images of a *hand* won't work when it sees a *robot*, so
EgoAlign replays your motion on a simulated robot and renders it from your
camera's exact pose. One command then does the rest, for any of the four arms:

```bash
VIDEO=pick.mp4 MARKER_X=0.35 MARKER_Y=0.25 ROBOT=so101 bash cloud/run_all.sh
```

| Step | Command it runs | What you get in `work/` |
|---|---|---|
| 1. Read the hand motion | `egoalign process` | `demo/pick.npz` |
| 2. Make tested episodes, half of them recoveries | `egoalign augment --recoveries 0.5` | `rollouts/` |
| 3. Convert them | `cloud/to_lerobot.py` | `dataset/` |
| 4. Score reference motions, with and without disturbances | `egoalign baseline` | `base_*.json` |
| 5. Fine-tune SmolVLA | `lerobot-train` | `train/` |
| 6. Test the model, with and without disturbances | `lerobot-eval` | `eval/`, `eval_disturbed/` |
| 7. Write the readiness report | `egoalign report` | `report.html` |

It stops before the paid training if the demo doesn't suit the arm, if too few
episodes succeed, if part of the mug area is missing from them, or if the motion
misses too often even when told where the mug is.
[Choose your robot](docs/robots.md) explains those checks and each arm's limits.

**Record (once):**
1. `egoalign marker` → print `marker.png`; measure the black square (e.g. 0.10 m).
2. Tape it flat on the table. The robot base sits at the origin. The marker is
   axis-aligned: left→right on the paper is robot +x (away from the robot), and
   bottom→top is robot +y (the robot's left). Note the centre's (x, y) in metres.
3. Fix the phone (tripod) so the marker and the mug are both in view. Set its
   horizontal FOV with `FOV=` (≈65° for many main cameras). Measure it in the
   video mode you record with, and turn stabilization off.
4. Record one clear pick: reach, pinch-grasp the mug top-down, and lift ~20 cm.
   One hand, camera still, marker unobstructed for the first 2 s. The mug should
   sit 0.4–0.6 m from the "robot" in x, or 0.40–0.45 m for the SO-101, which
   reaches less far.

**Run on a machine with a 24 GB GPU and Python 3.12 or newer, inside the virtual
environment from [Install](#install).** The default SO-101 run took 86 minutes on a
rented RTX 4090, about $1.30, with the software and base model already
downloaded and `TEST=100`.

```bash
VIDEO=pick.mp4 MARKER_X=0.35 MARKER_Y=0.25 MARKER_SIZE=0.10 FOV=65 bash cloud/run_all.sh
DEMO=cup.npz ROBOT=ur5e bash cloud/run_all.sh    # from a public EgoDex clip, below
SYNTHETIC=1 STEPS=2000 bash cloud/run_all.sh     # smoke test without a video
```
The smoke test's mug is at 0.50 m, so with `ROBOT=so101` it also needs
`RADIUS=0.03`.

| Variable | Default | Meaning |
|---|---|---|
| `ROBOT` | `panda` | `panda`, `ur5e`, `xarm7` or `so101` |
| `RADIUS` | the arm's, 0.06 or 0.08 | how far the mug may be from the demo's, in metres |
| `EPISODES`, `STEPS` | 50, 20000 | training episodes and training steps |
| `RECOVERIES` | 0.5 | share of episodes that start just after a mistake; the default because it scored highest, though not clearly above `VARIED` |
| `VARIED` | 0 | share of ordinary picks that start from varied arm poses; to use only these, also set `RECOVERIES=0` |
| `TEST`, `TEST_SEED` | 20, 1000 | positions per test, and the seed that picks them; use 100 or more for a useful report |
| `RANDOMIZE_VISUALS` | off | set to 1 to vary lights, colours, textures, camera pose (±2 cm, ±3°) and harmless distractors per training episode (`egoalign augment --randomize-visuals`), so the model copes with a real camera |
| `VISUAL` | `clean` | test looks: `shifted` uses lights, colours and textures outside the training ranges, plus distractors (`--env.visual=shifted`) |
| `MIN_REGION` | 0.5 | stop if the near, middle or far mugs keep a smaller share of attempts |
| `MIN_ORACLE` | 0.7 | stop if the motion succeeds less often when told where the mug is |
| `MARKER_SIZE`, `FOV` | 0.1, 65 | printed marker size in metres, and the camera's horizontal field of view in degrees; only used with `VIDEO` |
| `TASK` | "pick up the mug" | instruction; a `DEMO` keeps its own |
| `WORK` | `work` | output folder |

Each run **deletes** `$WORK/{rollouts,dataset,train,eval,eval_disturbed}`, so set
a new `WORK` to keep a finished run.

**Check a demo without a GPU.** Steps 2 and 4 run on a laptop:
```bash
egoalign augment cup.npz --robot so101 --recoveries 0.5 --planner hover
egoalign baseline cup.npz --robot so101 --disturb
```

**Compare training sets.** `cloud/run_recovery.sh` trains on clean, varied and
recovery sets and compares them. [The write-up](docs/recovery.md) has the
command behind our results.

**Does human video replace teleop?** `cloud/run_teleop_compare.sh` trains
SmolVLA on 50 EgoAlign episodes from five EgoDex pick clips (the approach to
the mug is planned; the descent, grasp and lift are human), on 50 scripted picks
standing in for teleop (`augment --teleop 1`, see `egoalign/teleop.py`), and on
half of each. It tests all three on the same 100 normal and 100 disturbed
placements and writes `comparison.txt` with 95% intervals. It fetches the clips
itself, drops any that fail the checks, and takes about 8 GPU hours on an RTX
4090 for two seeds each (`SEEDS=1` halves it). `SIZES="10 25"` adds smaller
sets for a data-efficiency curve, and `RANDOMIZE_VISUALS=1 VISUAL=shifted`
tests on unseen looks. The stand-in knows exactly where the mug is, so it is an
optimistic baseline, not real teleop. [The real-robot
protocol](docs/real_robot_eval.md) repeats the question on an SO-101 with
people collecting both kinds of data on an equal time budget.

**Repeat our first run (62/100).** It used an earlier Panda motion, kept as
`panda-v1`, and no recoveries. Train with those settings, then score the
baselines and your model on the same 100 placements. Expect a score near 62
rather than exactly that, since training varies from run to run.
```bash
export MUJOCO_GL=egl
ROBOT=panda-v1 MIN_REGION=0 RECOVERIES=0 DEMO=cup.npz bash cloud/run_all.sh
egoalign baseline cup.npz --robot panda-v1 --episodes 100 --seed 5000
lerobot-eval \
  --policy.path=work/train/checkpoints/last/pretrained_model \
  --policy.device=cuda \
  --env.discover_packages_path=egoalign.lerobot_plugin \
  --env.type=egoalign \
  --env.demo=cup.npz \
  --env.robot=panda-v1 \
  --eval.n_episodes=100 \
  --eval.batch_size=1 \
  --seed=5000 \
  --output_dir=work/eval100
```

**No recording? Use a public clip.** Download
[EgoDex](https://github.com/apple/ml-egodex) from Apple; its episodes carry 3D
hands and camera poses. The example is `basic_pick_place/112.hdf5` from the test
set; `cloud/fetch_egodex.py` reads just that file (0.3 MB) out of the 17 GB test
zip. The gripper points down and closes at the hand's lowest point; the path
heights and timing (slowed 2×) are the human's. EgoDex is CC BY-NC-ND, and
this repo includes no clips or derived data. Don't commit or share either.
```bash
python cloud/fetch_egodex.py test/basic_pick_place/112.hdf5 --out egodex
egoalign egodex egodex/test/basic_pick_place/112.hdf5 \
  --instruction "pick up the tea cup" --out cup.npz
egoalign baseline cup.npz    # blind: ignores the mug; oracle: told where it is
```

**Use the env elsewhere:** `import egoalign.env, gymnasium` then
`gymnasium.make('egoalign/PickMug-v0', demo='cup.npz', robot='so101')`. With
LeRobot, pass
`--env.discover_packages_path=egoalign.lerobot_plugin --env.type=egoalign`.
Besides `is_success`, each step's `info` says which stages the episode has
reached so far: `reached` (gripper within 5 cm of the mug), `grasped` (closed
fingers holding it) and `lifted` (risen 10 cm: success). Add
`--env.stage_log=stages.jsonl` beside lerobot-eval's output and the report shows
them as stage rates.

**Reading the numbers.** Every success rate the tools print carries a 95%
Wilson interval and its trial count, as in `oracle: reached 100% [96–100%]
(n=100), grasped 99% [95–100%] (n=100), lifted 98% [93–99%] (n=100)`. When two
intervals overlap, the report and `compare` say so: the gap may be chance.

Sim notes: the mug is a 6×6×10 cm box stand-in (flat faces grasp reliably), the
Panda's gripper servo is stiffened 3× (stock squeezes ~3 N), and success means
the mug rose ≥10 cm. Actions are absolute joint targets + gripper (1 = close).

## KPIs

| KPI | Check | Status |
|---|---|---|
| 1 ≥10 FPS end-to-end | `python benchmarks/throughput.py VIDEO` | Validation runs ~800 FPS on CPU; full run unmeasured (needs a GPU + real video) |
| 2 <2 cm MAE at 30° off-angle | `python benchmarks/view_shift.py` | Synthetic landmarks only (real images: 2b): 0.74–0.97 cm when the camera tilt is supplied; 3.8–6.0 cm without it |
| 2b 3D hand pose on real images | `python benchmarks/hand_pose.py FREIHAND_DIR` | FreiHAND eval, all 3960 images: 90.7% detected, PA-MPJPE 15.9 mm. Median wrist depth error 105 mm (mean 135 mm), 72 mm (mean 112 mm) with `--hand-size` set to the true palm length, 75–85 mm (median) when that is off by ±5%. See [results](benchmarks/results/hand_pose.md) |
| 3 100% adversarial rejection | `pytest tests/test_validate.py` | 5/5 adversarial rejected (table, reach, base, wrist spin, teleport), feasible ones pass |
| 4 ≥70% sim success after fine-tune | `cloud/run_all.sh` (SmolVLA) | Met without disturbances: Panda 88% on 100 positions (three-run average), SO-101 93/100 over a smaller area (one run). The first run missed it: 62/100, and 15/20 on the script's own 20, both looking at the camera every 50 steps, not 10. All from one EgoDex clip |

## Limitations

- Simulation only, with a box standing in for the mug. Picking up is the only
  task you can train on. We also compared human and scripted
  [pouring](docs/pouring.md), without training a model; the script did as well or
  better on the usual cup.
- `process` checks your video against the Panda's limits, whichever arm you
  choose; `augment` then checks the chosen arm.
- MediaPipe hand tracking is untested on real footage; the results above used
  EgoDex's hand tracking.
- View alignment of the *trajectory* needs the camera tilt (`--camera-rpy`); the
  CLIP embeddings are not used to estimate it.
- Export targets LeRobot (SmolVLA); OpenVLA would need an RLDS converter.
- The Panda is capsule-approximated, so collision margins are conservative.

## Test

```bash
pytest -q
```
