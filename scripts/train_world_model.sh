#!/usr/bin/env bash
set -euo pipefail

output_dir="${MINIDREAMER_OUTPUT_DIR:-artifacts/world_model_experiment}"

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${repo_root}/src${PYTHONPATH:+:${PYTHONPATH}}"
python3.11 src/train_world_model.py \
  --config configs/fourrooms_world_model.yaml \
  --output-dir "${output_dir}" \
  "$@"
