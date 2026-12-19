# EgoAlign

![EgoAlign: from a human video to a simulated robot doing the task](assets/egoalign.gif)

EgoAlign turns a first-person video of someone doing a task into training data
for a robot arm. It reads the hand motion, converts it for a Franka Panda,
replays it in simulation with the object in many positions, and saves the
attempts that work as a [LeRobot](https://github.com/huggingface/lerobot)
dataset. You can use that to fine-tune a vision-language-action (VLA) model,
which turns camera images and an instruction into robot movements.

**First result:** one human clip became 50 simulated episodes. After
fine-tuning on them, SmolVLA lifted the cup from **62 of 100** new positions in
simulation. Replaying the same motion without looking managed 6, and being told
exactly where the cup was managed 75.

This is early work. It currently covers one arm and one task, picking up a cup
or mug. It hasn't run on a real robot, and our own hand tracking hasn't been
tested on real footage. **[Read the one-page overview](docs/overview.md)** for
how it works, who it's for and what isn't proven yet, or
[watch the animation in full quality](assets/egoalign.mp4).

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
| Sim replication | `register.py`, `sim.py`, `replay.py`, `augment.py`, `cloud/` | ArUco camera registration, MuJoCo Panda scene, physics replay, demo augmentation, LeRobot/SmolVLA scripts |
| Public data | `egodex.py` | Reach, grasp and lift of an [EgoDex](https://github.com/apple/ml-egodex) episode as a demo, no marker needed |
| Evaluation | `env.py`, `lerobot_plugin/`, `baseline.py` | Gymnasium env `egoalign/PickMug-v0`, its LeRobot plug-in, blind and oracle reference scores |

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
pip install -e ".[align,dev]"   # drop `align` to skip torch/open_clip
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
y down, z forward). Others are function defaults: `home` and `grip_threshold` in
`taskspace.to_trajectory`, `min_sigma` and `max_joint_speed` in `validate.validate`.

## Same-POV VLA fine-tune (human video → sim robot → SmolVLA)

A VLA trained on images of a *hand* won't work when it sees a *robot*, so
EgoAlign replays your motion on a simulated Franka Panda and renders the robot
from your camera's exact pose. Those robot frames plus joint actions become a
[LeRobot](https://github.com/huggingface/lerobot) dataset for SmolVLA.

```
video + ArUco ─► process ─► pick in robot frame ─► augment (move mug, physics replay,
                                                   keep lifts, render POV) ─► ≤50 episodes
             ─► to_lerobot ─► lerobot-train (smolvla_base) ─► lerobot-eval (KPI 4)
```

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
   sit 0.4–0.6 m from the "robot" in x.

**Run (GPU box, ~24 GB GPU, Python ≥ 3.12 for lerobot), inside the virtual
environment from [Install](#install).** The full run took a bit over an hour on
an RTX 4090.
```bash
VIDEO=pick.mp4 MARKER_X=0.35 MARKER_Y=0.25 MARKER_SIZE=0.10 FOV=65 bash cloud/run_all.sh
DEMO=cup.npz bash cloud/run_all.sh               # from a public EgoDex clip, below
SYNTHETIC=1 STEPS=2000 bash cloud/run_all.sh     # smoke test without a video
```
Steps inside: `egoalign process --marker-xy …` → `egoalign augment` (up to 50
successful episodes, mug moved ±8 cm; it prints `N/50 successful episodes`) →
`cloud/to_lerobot.py` → `egoalign baseline` →
`lerobot-train --policy.path=lerobot/smolvla_base` → `lerobot-eval` on the same
20 randomized placements as the baseline (scores in `work/eval/eval_info.json`,
videos in `work/eval/videos`). Other env vars: `TASK` ("pick up the mug"; a
`DEMO` keeps its own instruction), `EPISODES` (50), `STEPS` (20000), `WORK`
(`work`). Each run **deletes** `$WORK/{rollouts,dataset,train,eval}`,
so set a new `WORK` to keep a finished run.

**Repeat the 100-position test.** After `DEMO=cup.npz bash cloud/run_all.sh`
has finished, score the baselines and your model on the same 100 placements.
Expect a score near 62 rather than exactly that, since training varies from run
to run.
```bash
export MUJOCO_GL=egl
egoalign baseline cup.npz --episodes 100 --seed 5000
lerobot-eval \
  --policy.path=work/train/checkpoints/last/pretrained_model \
  --policy.device=cuda \
  --env.discover_packages_path=egoalign.lerobot_plugin \
  --env.type=egoalign \
  --env.demo=cup.npz \
  --eval.n_episodes=100 \
  --eval.batch_size=1 \
  --seed=5000 \
  --output_dir=work/eval100
```

**No recording? Use a public clip.** Download
[EgoDex](https://github.com/apple/ml-egodex) from Apple; its episodes carry 3D
hands and camera poses. The example is `basic_pick_place/112.hdf5` from the test
set. The gripper points down and closes at the hand's lowest point; the path
heights and timing (slowed 2×) are the human's. EgoDex is CC BY-NC-ND, and
this repo includes no clips or derived data. Don't commit or share either.
```bash
egoalign egodex 112.hdf5 --instruction "pick up the tea cup" --out cup.npz
egoalign baseline cup.npz    # blind: ignores the mug; oracle: told where it is
```

**Use the env elsewhere:** `import egoalign.env, gymnasium` then
`gymnasium.make('egoalign/PickMug-v0', demo='cup.npz')`. With LeRobot, pass
`--env.discover_packages_path=egoalign.lerobot_plugin --env.type=egoalign`.

Sim notes: the mug is a 6×6×10 cm box stand-in (flat faces grasp reliably), the
gripper servo is stiffened 3× (stock squeezes ~3 N), and success means the mug
rose ≥10 cm. Actions are absolute joint targets + gripper (1 = close).

## KPIs

| KPI | Check | Status |
|---|---|---|
| 1 ≥10 FPS end-to-end | `python benchmarks/throughput.py VIDEO` | Validation runs ~800 FPS on CPU; full run unmeasured (needs a GPU + real video) |
| 2 <2 cm MAE at 30° off-angle | `python benchmarks/view_shift.py` | 0.74–0.97 cm when the camera tilt is supplied; 3.8–6.0 cm without it |
| 3 100% adversarial rejection | `pytest tests/test_validate.py` | 5/5 adversarial rejected (table, reach, base, wrist spin, teleport), feasible ones pass |
| 4 ≥70% sim success after fine-tune | `cloud/run_all.sh` (SmolVLA) | Not met: 62/100 on new placements (15/20 on the script's own 20), from one EgoDex clip |

## Limitations

- Simulation only, one arm and one task, with a box standing in for the mug.
- MediaPipe hand tracking is untested on real footage; the result above used
  EgoDex's hand tracking.
- View alignment of the *trajectory* needs the camera tilt (`--camera-rpy`); the
  CLIP embeddings are not used to estimate it.
- Export targets LeRobot (SmolVLA); OpenVLA would need an RLDS converter.
- The Panda is capsule-approximated, so collision margins are conservative.

## Test

```bash
pytest -q
```
