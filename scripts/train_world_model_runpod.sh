#!/usr/bin/env bash
set -euo pipefail

output_dir="${MINIDREAMER_REMOTE_OUTPUT_DIR:-artifacts/world_model_runpod}"

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${repo_root}/src${PYTHONPATH:+:${PYTHONPATH}}"
python3.11 -m minidreamer.remote.runpod \
  --remote-config configs/remote/runpod_world_model.yaml \
  --config configs/fourrooms_world_model.yaml \
  --output-dir "${output_dir}" \
  "$@"
