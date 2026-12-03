#!/usr/bin/env bash
set -euo pipefail

output_root="${MINIDREAMER_ABLATION_ROOT:-artifacts/ablations}"

cases=(
  "no_decoder:configs/ablations/fourrooms_no_decoder.yaml"
  "horizon_4:configs/ablations/fourrooms_horizon_4.yaml"
  "horizon_12:configs/ablations/fourrooms_horizon_12.yaml"
  "latent_16:configs/ablations/fourrooms_latent_16.yaml"
  "latent_64:configs/ablations/fourrooms_latent_64.yaml"
  "restricted_actions:configs/ablations/fourrooms_restricted_actions.yaml"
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
