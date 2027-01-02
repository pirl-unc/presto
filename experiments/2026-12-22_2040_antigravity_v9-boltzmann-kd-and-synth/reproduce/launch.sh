#!/usr/bin/env bash
set -euo pipefail
# Reproducible GCP Spot A100 launch contract for F7_boltzmann_kd and F7m_boltzmann_diverse_muon.
ARM="${1:?Usage: launch.sh <F7_boltzmann_kd|F7m_boltzmann_diverse_muon>}"
python3 -u experiments/2026-12-22_2040_antigravity_v9-boltzmann-kd-and-synth/code/run_gcp_v9_boltzmann_kd.py \
  --arm "${ARM}" \
  --poweroff-when-done
