#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${repo_root}/src${PYTHONPATH:+:${PYTHONPATH}}"
python3.11 src/minidreamer/data/collect_random.py \
  --config configs/fourrooms_world_model.yaml \
  --output-dir artifacts/bootstrap_replay \
  "$@"

