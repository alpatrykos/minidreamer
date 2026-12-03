#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${repo_root}/src${PYTHONPATH:+:${PYTHONPATH}}"
python3.11 src/minidreamer/baselines/train_ppo.py \
  --config configs/fourrooms_ppo.yaml \
  --output-dir artifacts/ppo \
  "$@"

