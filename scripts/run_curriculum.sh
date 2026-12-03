#!/usr/bin/env bash
set -euo pipefail

output_root="${MINIDREAMER_CURRICULUM_ROOT:-artifacts/curriculum}"

cases=(
  "empty_8x8:configs/curriculum/empty_8x8_world_model.yaml"
  "empty_8x8_restricted_actions:configs/curriculum/empty_8x8_restricted_actions.yaml"
)

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${repo_root}/src${PYTHONPATH:+:${PYTHONPATH}}"

for case_spec in "${cases[@]}"; do
  case_name="${case_spec%%:*}"
  config_path="${case_spec#*:}"
  output_dir="${output_root}/${case_name}"
  echo "Running ${case_name} -> ${output_dir}" >&2
  python3.11 src/train_world_model.py \
    --config "${config_path}" \
    --output-dir "${output_dir}" \
    "$@"
done
