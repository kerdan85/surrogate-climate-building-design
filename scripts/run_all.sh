#!/usr/bin/env bash
# Runs the full chain. Run from the repository root.
set -euo pipefail
mkdir -p runs
for s in make_weather calibrate doe surrogate optimise screen verify crosstest shortlist analyse compare decision decision_gp decision_seeds decision_ref gain results figures; do
  echo "== $s"; python3 "pipeline/$s.py"
done
