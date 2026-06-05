#!/usr/bin/env bash
set -euo pipefail

output_dir="${MINIDREAMER_REMOTE_OUTPUT_DIR:-artifacts/world_model_runpod}"

export PYTHONPATH="${PYTHONPATH:-}:$(pwd)/src"
python3.11 -m minidreamer.remote.runpod \
  --remote-config configs/remote/runpod_world_model.yaml \
  --config configs/fourrooms_world_model.yaml \
  --output-dir "${output_dir}" \
  "$@"
