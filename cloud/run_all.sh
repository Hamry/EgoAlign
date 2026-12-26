#!/usr/bin/env bash
# One human pick demo -> sim robot dataset -> SmolVLA fine-tune -> sim eval.
# Needs an NVIDIA GPU (24 GB+) and Python >= 3.12. Examples:
#   VIDEO=pick.mp4 MARKER_X=0.35 MARKER_Y=0.25 bash cloud/run_all.sh
#   DEMO=cup.npz bash cloud/run_all.sh             # from `egoalign egodex`
#   SYNTHETIC=1 STEPS=2000 bash cloud/run_all.sh   # smoke test, no video
# ROBOT=ur5e targets another arm; see docs/robots.md. Ends with a readiness
# report in WORK/report.html.
set -euo pipefail

TASK="${TASK:-pick up the mug}"
EPISODES="${EPISODES:-50}"
STEPS="${STEPS:-20000}"
WORK="${WORK:-work}"
ROBOT="${ROBOT:-panda}"
# Shares of episodes that start just after a mistake, and from varied arm poses;
# see docs/recovery.md. As there, the others use the hover planner, unless both
# shares are 0.
RECOVERIES="${RECOVERIES:-0.5}"
VARIED="${VARIED:-0}"
python -c "
r, v = float('$RECOVERIES'), float('$VARIED')
raise SystemExit(not (r >= 0 and v >= 0 and r + v <= 1))" || {
  echo "RECOVERIES=$RECOVERIES and VARIED=$VARIED must be 0 to 1 in total;" \
    "for varied starts only, set RECOVERIES=0" >&2
  exit 1
}
PLANNER=hover
[[ ! "$RECOVERIES$VARIED" =~ ^[0.]+$ ]] || PLANNER=ramp
# RANDOMIZE_VISUALS=1 varies training looks; VISUAL=shifted tests unseen ones.
VISUAL="${VISUAL:-clean}"
[[ "$VISUAL" =~ ^(clean|shifted)$ ]] || {
  echo "VISUAL=$VISUAL must be clean or shifted" >&2
  exit 1
}
LOOKS=()
[[ "${RANDOMIZE_VISUALS:-0}" != 1 ]] || LOOKS=(--randomize-visuals)
TEST="${TEST:-20}"  # Positions per test; 100 or more for a useful report.
TEST_SEED="${TEST_SEED:-1000}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"

pip install -q -e . "lerobot[smolvla,dataset]==0.6.1"
# egoalign, mediapipe and lerobot each pull a different OpenCV wheel.
python -c "import cv2" || {
  echo "cv2 import failed; try: apt-get install -y libgl1 libglib2.0-0" >&2
  exit 1
}
# Half-width of the mug area [m]; the same for data, baselines and test.
RADIUS="${RADIUS:-$(python -c "
from egoalign import arms
print(arms.ARMS['$ROBOT'].radius)")}"
# Stale outputs would leak into the dataset or block lerobot-train.
rm -rf "$WORK/rollouts" "$WORK/dataset" "$WORK/train" "$WORK"/eval{,_disturbed} \
  "$WORK/report.html"

if [[ -n "${DEMO:-}" ]]; then
  [[ -f "$DEMO" ]] || { echo "no such demo: $DEMO" >&2; exit 1; }
elif [[ -n "${SYNTHETIC:-}" ]]; then
  DEMO="$WORK/demo/synthetic.npz"
  python cloud/make_synthetic_demo.py "$DEMO" --instruction "$TASK"
else
  : "${VIDEO:?set VIDEO, DEMO or SYNTHETIC=1}"
  : "${MARKER_X:?set MARKER_X, marker centre x in the robot frame [m]}"
  : "${MARKER_Y:?set MARKER_Y, marker centre y in the robot frame [m]}"
  stem="$(basename "$VIDEO")"
  DEMO="$WORK/demo/${stem%.*}.npz"
  rm -f "$DEMO"  # A rejected video must not fall back to an old demo.
  egoalign process "$VIDEO" --instruction "$TASK" --no-embed \
    --marker-xy "$MARKER_X" "$MARKER_Y" \
    --marker-size "${MARKER_SIZE:-0.1}" --fov "${FOV:-65}" --out "$WORK/demo"
  if [[ ! -f "$DEMO" ]]; then
    echo "demo was rejected by the kinematic filter" >&2
    exit 1
  fi
fi

# Stops here if it cannot make all the episodes, or if any region of the mug
# area keeps less than MIN_REGION of its attempts.
egoalign augment "$DEMO" --episodes "$EPISODES" --robot "$ROBOT" \
  --radius "$RADIUS" --min-region "${MIN_REGION:-0.5}" \
  --recoveries "$RECOVERIES" --varied "$VARIED" --planner "$PLANNER" \
  "${LOOKS[@]}" --out "$WORK/rollouts"
python cloud/to_lerobot.py "$WORK/rollouts" --root "$WORK/dataset"

# Fail before the paid training, not after it.
python -c "
from lerobot.configs.parser import load_plugin
load_plugin('egoalign.lerobot_plugin')
from lerobot.envs.factory import make_env, make_env_config
make_env(make_env_config('egoalign', demo='$DEMO',
                         robot='$ROBOT', radius=$RADIUS,
                         disturb=True))['egoalign'][0].reset()"
# Reference scores on the same mug placements as lerobot-eval below; stops
# here if even the oracle fails more often than MIN_ORACLE allows.
score() {  # score NAME OPTION...
  egoalign baseline "$DEMO" --episodes "$TEST" --seed "$TEST_SEED" \
    --robot "$ROBOT" --radius "$RADIUS" --json "$WORK/base_$1.json" "${@:2}"
}
score normal --min-oracle "${MIN_ORACLE:-0.7}"
score disturbed --disturb

lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id=local/egoalign_pick \
  --dataset.root="$WORK/dataset" \
  --batch_size=32 \
  --steps="$STEPS" \
  --output_dir="$WORK/train" \
  --job_name=egoalign_smolvla \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --wandb.enable=false

evaluate() {  # evaluate FOLDER DISTURB: looks at the camera every 10 steps
  lerobot-eval \
    --policy.path="$WORK/train/checkpoints/last/pretrained_model" \
    --policy.device=cuda \
    --policy.n_action_steps=10 \
    --env.discover_packages_path=egoalign.lerobot_plugin \
    --env.type=egoalign \
    --env.demo="$DEMO" \
    --env.robot="$ROBOT" \
    --env.radius="$RADIUS" \
    --env.disturb="$2" \
    --env.visual="$VISUAL" \
    --env.nudge_log="$1/nudges.jsonl" \
    --env.stage_log="$1/stages.jsonl" \
    --eval.n_episodes="$TEST" \
    --eval.batch_size=1 \
    --seed="$TEST_SEED" \
    --output_dir="$1"
}
evaluate "$WORK/eval" false
evaluate "$WORK/eval_disturbed" true

egoalign report "$WORK/eval/eval_info.json" \
  --disturbed "$WORK/eval_disturbed/eval_info.json" \
  --baselines "$WORK/base_normal.json" "$WORK/base_disturbed.json" \
  --seed "$TEST_SEED" --robot "$ROBOT" --radius "$RADIUS" \
  --title "SmolVLA on $ROBOT" --out "$WORK/report.html"
