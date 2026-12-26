#!/usr/bin/env bash
# Does human-video data replace teleop data? Three training sets of EPISODES:
#   video   EgoAlign episodes from K EgoDex clips, split evenly. The approach
#           to the mug is planned; the descent, grasp and lift are human.
#   teleop  scripted picks standing in for teleop (egoalign/teleop.py): they
#           know the true mug position, so read this as an optimistic
#           baseline, not real teleop
#   mix     half of each
# All draw mug positions from one seeded stream, each part on the positions
# after the last's. Each set trains SmolVLA with the same settings and seeds,
# then takes the same 100 normal and 100 disturbed tests, seen from the first
# clip's camera. Ends with WORK/comparison.txt: paired differences with 95%
# intervals. docs/real_robot_eval.md has the real-robot version.
# Caveat: video episodes start from each clip's own start pose; teleop and
# the test start from the first clip's, so video sees more start variety.
# Without DEMO, fetches the EgoDex test/basic_pick_place clips in CLIPS (each
# under 1 MB, by range requests, not the 17 GB zip) and keeps those that
# convert, whose oracle lifts the mug in 7 of 10 tries and whose replay gives
# 3 augmented picks; it stops if fewer than 3 remain (263 fails the replay).
# 112 is a tea cup; the others are picks of small objects, which the sim
# replaces with its box mug anyway. EgoDex is CC BY-NC-ND.
# Cost: 20,000 steps took ~65 of the 86 minutes of one run_all.sh on an RTX
# 4090 (docs/robots.md), so 3 sets x 2 seeds take ~8 GPU hours there, ~10 on
# an RTX 5000 Ada. SIZES="10 25" adds video and teleop sets of those sizes
# (~5 more hours per seed). SEEDS=1 halves the cost.
# Finished stages are skipped, so rerun the same command after a stop.
#   bash cloud/run_teleop_compare.sh
#   SIZES="10 25" bash cloud/run_teleop_compare.sh   # data-efficiency curve
#   RANDOMIZE_VISUALS=1 VISUAL=shifted WORK=teleop_looks \
#     bash cloud/run_teleop_compare.sh               # unseen looks at test
#   STEPS=100 TEST=2 EPISODES=6 SEEDS=1 WORK=smoke \
#     bash cloud/run_teleop_compare.sh               # smoke test
set -euo pipefail

STEPS="${STEPS:-20000}"
EPISODES="${EPISODES:-50}"
SEEDS="${SEEDS:-1 2}"
ARMS="${ARMS:-video teleop mix}"
SIZES="${SIZES:-}"
for size in $SIZES; do
  ARMS="$ARMS video_$size teleop_$size"
done
WORK="${WORK:-teleop_compare}"
TEST="${TEST:-100}"
TEST_SEED=20000
ROBOT="${ROBOT:-so101}"
TASK="${TASK:-pick up the tea cup}"
EGODEX="${EGODEX:-egodex}"
# RANDOMIZE_VISUALS=1 varies training looks; VISUAL=shifted tests unseen ones.
VISUAL="${VISUAL:-clean}"
[[ "$VISUAL" =~ ^(clean|shifted)$ ]] || {
  echo "VISUAL=$VISUAL must be clean or shifted" >&2
  exit 1
}
LOOKS=()
[[ "${RANDOMIZE_VISUALS:-0}" != 1 ]] || LOOKS=(--randomize-visuals)
CLIPS="${CLIPS:-112 115 158 263 265}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"

ldconfig -p | grep -q 'libEGL.so.1' || {
  apt-get update -qq
  apt-get install -y -qq libegl1 libgl1 libglib2.0-0
}
VENV="${VENV:-$HOME/egoalign-venv}"
[[ -x "$VENV/bin/python" ]] || python3 -m venv "$VENV"
export PATH="$VENV/bin:$PATH"
pip install -q -e . "lerobot[smolvla,dataset]==0.6.1"

# Half-width of the mug area [m]; the same for data, baselines and test.
RADIUS="${RADIUS:-$(python -c "
from egoalign import arms
print(arms.ARMS['$ROBOT'].radius)")}"

clip() {  # clip N: prints the demo of EgoDex clip N, or nothing if it fails
  local hdf5="$EGODEX/test/basic_pick_place/$1.hdf5"
  local key
  key="$(printf '%s|%s|%s|v2' "$ROBOT" "$TASK" "$RADIUS" | md5sum | cut -c1-8)"
  local demo="$EGODEX/clip_$1.$key.npz" verdict="$EGODEX/clip_$1.$key"
  if [[ ! -f "$verdict" ]]; then
    # A failed download stops the run rather than dropping the clip for good.
    [[ -f "$hdf5" ]] || python cloud/fetch_egodex.py \
      "test/basic_pick_place/$1.hdf5" --out "$EGODEX" >&2 || return 1
    if egoalign egodex "$hdf5" --instruction "$TASK" --out "$demo" >&2 &&
      egoalign baseline "$demo" --robot "$ROBOT" --radius "$RADIUS" \
        --episodes 10 --seed 1 --min-oracle 0.7 >&2 &&
      # Baselines skip the human motion; augment replays it, as training does.
      egoalign augment "$demo" --episodes 3 --planner hover --robot "$ROBOT" \
        --radius "$RADIUS" --out "$EGODEX/check_$1" >&2; then
      echo ok > "$verdict"
    else
      # Also cached on crashes: delete $EGODEX/clip_* after fixing the env.
      echo "dropped EgoDex clip $1" >&2
      echo dropped > "$verdict"
    fi
  fi
  [[ "$(cat "$verdict")" == ok ]] && echo "$demo"
  return 0
}

if [[ -n "${DEMO:-}" ]]; then
  [[ -f "$DEMO" ]] || { echo "no such demo: $DEMO" >&2; exit 1; }
  DEMOS=("$DEMO")
else
  mkdir -p "$EGODEX"
  DEMOS=()
  for n in $CLIPS; do
    demo="$(clip "$n")"
    [[ -z "$demo" ]] || DEMOS+=("$demo")
  done
  (( ${#DEMOS[@]} >= 3 )) || {
    echo "only ${#DEMOS[@]} of the clips $CLIPS passed; need 3" >&2
    exit 1
  }
  DEMO="${DEMOS[0]}"  # Its camera and start pose are the test's.
fi
echo "video demos: ${DEMOS[*]}"
mkdir -p "$WORK"

# Results made with different settings must not mix in one folder.
disturbance="$(python -c 'from egoalign import nudge; print(nudge.VERSION)')"
# Hashes arrays, not files: a demo rebuilt on a new machine is the same demo.
demos_hash="$(python -c "
import hashlib, sys
import numpy as np
h = hashlib.sha256()
for path in sys.argv[1:]:
    with np.load(path) as demo:
        for key in sorted(demo.files):
            h.update(key.encode() + demo[key].tobytes())
print(h.hexdigest())" "${DEMOS[@]}")"
settings="demos=$demos_hash steps=$STEPS \
episodes=$EPISODES test=$TEST test_seed=$TEST_SEED disturbance=$disturbance \
robot=$ROBOT radius=$RADIUS looks=${#LOOKS[@]} visual=$VISUAL \
teleop=$(sha256sum < egoalign/teleop.py | cut -c1-12)"
if [[ ! -f "$WORK/settings.txt" ]]; then
  if [[ -n "$(ls -A "$WORK")" ]]; then
    echo "$WORK has files but no settings.txt, so its settings are unknown." >&2
    exit 1
  fi
  echo "$settings" > "$WORK/settings.txt"
elif [[ "$(cat "$WORK/settings.txt")" != "$settings" ]]; then
  echo "$WORK was made with other settings:" >&2
  cat "$WORK/settings.txt" >&2
  echo "now: $settings" >&2
  exit 1
fi

# Fail before the paid training, not after it.
python -c "
from lerobot.configs.parser import load_plugin
load_plugin('egoalign.lerobot_plugin')
from lerobot.envs.factory import make_env, make_env_config
make_env(make_env_config('egoalign', demo='$DEMO', robot='$ROBOT',
                         radius=$RADIUS, disturb=True,
                         visual='$VISUAL'))['egoalign'][0].reset()"

once() {  # once NAME COMMAND...: runs the command unless NAME is marked done.
  local mark="$WORK/.done_$1"
  shift
  [[ -f "$mark" ]] && return
  "$@"
  touch "$mark"
}

dataset() {  # dataset ARM: video, teleop, mix, or video_N / teleop_N
  local shares=() count="$EPISODES"
  [[ "$1" == *_* ]] && count="${1#*_}"
  case "${1%_*}" in
    video) ;;
    teleop) shares=(--teleop 1) ;;
    mix) shares=(--teleop 0.5) ;;
    *) echo "unknown arm: $1" >&2; exit 1 ;;
  esac
  rm -rf "$WORK/$1/rollouts" "$WORK/$1/dataset"
  egoalign augment "${DEMOS[@]}" --episodes "$count" "${shares[@]}" \
    --planner hover --robot "$ROBOT" --radius "$RADIUS" "${LOOKS[@]}" \
    --out "$WORK/$1/rollouts"
  python cloud/to_lerobot.py "$WORK/$1/rollouts" --root "$WORK/$1/dataset"
}

train() {  # train ARM SEED: resumes from the last checkpoint, if any
  local out="$WORK/$1/train_$2"
  local config="$out/checkpoints/last/pretrained_model/train_config.json"
  if [[ -f "$config" ]]; then
    lerobot-train --config_path="$config" --resume=true
    return
  fi
  rm -rf "$out"
  lerobot-train --policy.path=lerobot/smolvla_base \
    --dataset.repo_id=local/egoalign_pick --dataset.root="$WORK/$1/dataset" \
    --batch_size=32 --steps="$STEPS" --save_freq=5000 --seed="$2" \
    --output_dir="$out" --job_name="teleop_$1_$2" \
    --policy.device=cuda --policy.push_to_hub=false --wandb.enable=false
}

evaluate() {  # evaluate ARM SEED DISTURB
  local out="$WORK/$1/eval_$2_$3"
  rm -rf "$out"
  lerobot-eval \
    --policy.path="$WORK/$1/train_$2/checkpoints/last/pretrained_model" \
    --policy.device=cuda --policy.n_action_steps=10 \
    --env.discover_packages_path=egoalign.lerobot_plugin \
    --env.type=egoalign --env.demo="$DEMO" --env.disturb="$3" \
    --env.robot="$ROBOT" --env.radius="$RADIUS" --env.visual="$VISUAL" \
    --env.nudge_log="$out/nudges.jsonl" --env.stage_log="$out/stages.jsonl" \
    --eval.n_episodes="$TEST" --eval.batch_size=1 --seed="$TEST_SEED" \
    --output_dir="$out"
}

once base_normal egoalign baseline "$DEMO" --episodes "$TEST" \
  --robot "$ROBOT" --radius "$RADIUS" --seed "$TEST_SEED" \
  --min-oracle "${MIN_ORACLE:-0.7}" --json "$WORK/base_normal.json"
once base_disturbed egoalign baseline "$DEMO" --episodes "$TEST" \
  --robot "$ROBOT" --radius "$RADIUS" --seed "$TEST_SEED" --disturb \
  --json "$WORK/base_disturbed.json"
# All data first: a set that cannot be made stops the run before training.
for arm in $ARMS; do
  once "data_$arm" dataset "$arm"
done
for seed in $SEEDS; do
  for arm in $ARMS; do
    once "train_${arm}_$seed" train "$arm" "$seed"
    once "eval_${arm}_${seed}_false" evaluate "$arm" "$seed" false
    once "eval_${arm}_${seed}_true" evaluate "$arm" "$seed" true
  done
done
for arm in $ARMS; do
  egoalign report "$WORK" --arm "$arm" --baselines "$WORK"/base_*.json \
    --seed "$TEST_SEED" --robot "$ROBOT" --radius "$RADIUS" \
    --title "SmolVLA on $ROBOT, $arm data" \
    --out "$WORK/report_$arm.html"
done
pairs=("video teleop" "video mix" "teleop mix")
for size in $SIZES; do
  pairs+=("video_$size teleop_$size")
done
for pair in "${pairs[@]}"; do
  read -r base other <<< "$pair"
  [[ " $ARMS " == *" $base "* && " $ARMS " == *" $other "* ]] || continue
  echo "=== $other minus $base ==="
  egoalign compare "$WORK" --arms $base $other
  echo
done | tee "$WORK/comparison.txt"
