#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 CHECKPOINT REPLAY_DIR [planner args] [--world-model-args world-model args]" >&2
  exit 1
fi

checkpoint="$1"
replay_dir="$2"
shift 2

planner_args=()
world_model_args=()
arg_target="planner"

while [ "$#" -gt 0 ]; do
  if [ "$1" = "--world-model-args" ]; then
    arg_target="world_model"
    shift
    continue
  fi

  if [ "${arg_target}" = "planner" ]; then
    planner_args+=("$1")
  else
    world_model_args+=("$1")
  fi
  shift
done

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${repo_root}/src${PYTHONPATH:+:${PYTHONPATH}}"
python3.11 src/evaluate.py \
  planner \
  --config configs/fourrooms_world_model.yaml \
  --checkpoint "${checkpoint}" \
  "${planner_args[@]}"

python3.11 src/evaluate.py \
  world-model \
  --config configs/fourrooms_world_model.yaml \
  --checkpoint "${checkpoint}" \
  --replay-dir "${replay_dir}" \
  "${world_model_args[@]}"
