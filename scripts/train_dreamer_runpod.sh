#!/usr/bin/env bash
set -euo pipefail

output_dir="${MINIDREAMER_REMOTE_OUTPUT_DIR:-artifacts/dreamer_fourrooms_runpod}"

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${repo_root}/src${PYTHONPATH:+:${PYTHONPATH}}"
python3.11 -m minidreamer.remote.runpod \
  --remote-config configs/remote/runpod_dreamer.yaml \
  --config configs/dreamer/fourrooms_dreamer.yaml \
  --output-dir "${output_dir}" \
  "$@"
