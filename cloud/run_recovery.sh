#!/usr/bin/env bash
# Does recovery data help? 50 clean episodes vs 25 clean + 25 recoveries.
# The result, and what it does not show: docs/recovery.md.
# An "arm" here is a training set, as in a trial; ROBOT picks the robot arm.
# All arms use the hover planner, so only where the other 25 start differs.
# Rules: same demo, episode count, steps and training seeds; every policy is
# scored on the same 100 normal and 100 disturbed placements, looking at the
# camera every 10 steps in both tests.
# The data, training and normal test were fixed before any result. The disturbed
# test was not. Its slides and pushes first fired at a step drawn from the
# demo's clock, whatever the arm was doing, and a review found that often too
# late. They now fire at a fingertip height. This version was adopted after the
# first normal scores existed, but before the policies it compares were scored
# on it.
# ARMS="varied" adds a control: ordinary picks from varied arm poses, with no
# mistakes. It shows how much of any gain comes from varied starts alone:
#   egoalign compare WORK... --arms varied recovery
# Finished stages are skipped, so rerun the same command after a stop.
#   DEMO=cup.npz ROBOT=so101 bash cloud/run_recovery.sh
#   DEMO=cup.npz ROBOT=panda-v1 ARMS="clean varied recovery" \
#     bash cloud/run_recovery.sh
#                     # the published result, made with the first Panda motion
#   DEMO=cup.npz STEPS=100 TEST=2 EPISODES=6 SEEDS=1 WORK=smoke \
#     bash cloud/run_recovery.sh                     # smoke test
#   DEMO=cup.npz ONLY=disturbed bash cloud/run_recovery.sh
#                     # disturbed test of policies already trained in WORK
# A WORK folder from before ROBOT existed stops with "made with other settings".
# If its demo and settings are otherwise the same, add this to the end of the
# line in its settings.txt, then rerun with ROBOT=panda-v1:
#    robot=panda-v1 radius=0.08
# To split over machines, give each its own SEEDS and its own WORK folder;
# two machines must never share one. Then copy the folders together and run:
#   egoalign compare WORK1 WORK2 WORK3
#   egoalign report WORK1 WORK2 WORK3 --arm recovery --seed 20000 \
#     --robot ROBOT \
#     --baselines WORK1/base_*.json
set -euo pipefail

: "${DEMO:?set DEMO to a .npz from egoalign egodex or process}"
[[ -f "$DEMO" ]] || { echo "no such demo: $DEMO" >&2; exit 1; }
STEPS="${STEPS:-20000}"
EPISODES="${EPISODES:-50}"
SEEDS="${SEEDS:-1 2 3}"
ARMS="${ARMS:-clean recovery}"
WORK="${WORK:-recovery}"
TEST="${TEST:-100}"
TEST_SEED=20000
ONLY="${ONLY:-}"
ROBOT="${ROBOT:-panda}"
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
mkdir -p "$WORK"

# Results made with different settings must not mix in one folder.
disturbance="$(python -c 'from egoalign import nudge; print(nudge.VERSION)')"
settings="demo=$(sha256sum < "$DEMO" | cut -c1-64) steps=$STEPS \
episodes=$EPISODES test=$TEST test_seed=$TEST_SEED disturbance=$disturbance \
robot=$ROBOT radius=$RADIUS"
if [[ ! -f "$WORK/settings.txt" ]]; then
  if [[ -n "$(ls -A "$WORK")" ]]; then
    echo "$WORK has files but no settings.txt, so its settings are unknown." >&2
    echo "If you are sure they match, write this line to that file:" >&2
    echo "$settings" >&2
    exit 1
  fi
  echo "$settings" > "$WORK/settings.txt"
elif [[ "$(cat "$WORK/settings.txt")" != "$settings" ]]; then
  echo "$WORK was made with other settings:" >&2
  cat "$WORK/settings.txt" >&2
  echo "now: $settings" >&2
  exit 1
fi

if [[ "$ONLY" == disturbed ]]; then
  for seed in $SEEDS; do
    for arm in $ARMS; do
      model="$WORK/$arm/train_$seed/checkpoints/last/pretrained_model"
      [[ -f "$model/model.safetensors" ]] || {
        echo "no trained policy in $model" >&2
        exit 1
      }
    done
  done
fi

# Fail before the paid training, not after it.
python -c "
from lerobot.configs.parser import load_plugin
load_plugin('egoalign.lerobot_plugin')
from lerobot.envs.factory import make_env, make_env_config
make_env(make_env_config('egoalign', demo='$DEMO', robot='$ROBOT',
                         radius=$RADIUS, disturb=True))['egoalign'][0].reset()"

once() {  # once NAME COMMAND...: runs the command unless NAME is marked done.
  local mark="$WORK/.done_$1"
  shift
  [[ -f "$mark" ]] && return
  "$@"
  touch "$mark"
}

dataset() {  # dataset ARM
  local shares=()
  case "$1" in
    clean) ;;
    recovery) shares=(--recoveries 0.5) ;;
    varied) shares=(--varied 0.5) ;;
    *) echo "unknown arm: $1" >&2; exit 1 ;;
  esac
  rm -rf "$WORK/$1/rollouts" "$WORK/$1/dataset"
  egoalign augment "$DEMO" --episodes "$EPISODES" "${shares[@]}" \
    --planner hover --robot "$ROBOT" --radius "$RADIUS" \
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
    --output_dir="$out" --job_name="recovery_$1_$2" \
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
    --env.robot="$ROBOT" --env.radius="$RADIUS" \
    --env.nudge_log="$out/nudges.jsonl" --env.stage_log="$out/stages.jsonl" \
    --eval.n_episodes="$TEST" --eval.batch_size=1 --seed="$TEST_SEED" \
    --output_dir="$out"
}

once "base_disturbed_v$disturbance" egoalign baseline "$DEMO" \
  --robot "$ROBOT" --radius "$RADIUS" \
  --episodes "$TEST" --seed "$TEST_SEED" --disturb \
  --json "$WORK/base_disturbed.json"
if [[ "$ONLY" != disturbed ]]; then
  once base_normal egoalign baseline "$DEMO" --episodes "$TEST" \
    --robot "$ROBOT" --radius "$RADIUS" \
    --seed "$TEST_SEED" --json "$WORK/base_normal.json"
  for arm in $ARMS; do
    once "data_$arm" dataset "$arm"
  done
fi
for seed in $SEEDS; do
  for arm in $ARMS; do
    if [[ "$ONLY" != disturbed ]]; then
      once "train_${arm}_$seed" train "$arm" "$seed"
      once "eval_${arm}_${seed}_false" evaluate "$arm" "$seed" false
    fi
    once "eval_${arm}_${seed}_true_v$disturbance" evaluate "$arm" "$seed" true
  done
done
for arm in $ARMS; do
  egoalign report "$WORK" --arm "$arm" --baselines "$WORK"/base_*.json \
    --seed "$TEST_SEED" --robot "$ROBOT" --radius "$RADIUS" \
    --title "SmolVLA on $ROBOT, $arm data" \
    --out "$WORK/report_$arm.html"
done
if [[ "$ARMS" == *clean* && "$ARMS" == *recovery* ]]; then
  egoalign compare "$WORK"
fi
if [[ "$ARMS" == *varied* ]]; then
  echo "To compare varied with the others, add any other WORK folders:"
  echo "  egoalign compare $WORK WORK... --arms varied recovery"
  echo "  egoalign compare $WORK WORK... --arms clean varied"
fi
