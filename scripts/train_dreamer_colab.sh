#!/usr/bin/env bash
set -euo pipefail

output_dir="${MINIDREAMER_REMOTE_OUTPUT_DIR:-artifacts/dreamer_fourrooms_colab}"
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${repo_root}/src${PYTHONPATH:+:${PYTHONPATH}}"
python -m minidreamer.remote.runpod \
  --remote-config configs/remote/colab_dreamer.yaml \
  --config configs/dreamer/fourrooms_dreamer.yaml \
  --output-dir "${output_dir}" \
  "$@"
