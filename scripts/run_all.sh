#!/usr/bin/env bash
# Runs the full R2 chain. Run from the repository root.
set -euo pipefail
mkdir -p runs
run(){ for s in "$@"; do echo "== $s"; python3 "pipeline/$s.py"; done; }
run make_weather make_weather_alt pv calibrate2
run doe surrogate optimise infill            # first round: Sobol designs, first surrogate, infill designs
run doe surrogate optimise screen verify crosstest analyse gain gain_r1   # second round with infill
run fair_compare decision_fair decision_stats erroran compare_fair robust_opt sens_r1 sens_post mc lc_r1
run results figures figures_r1
run weather_doc sat_recheck nvheat_recheck selection_r2 sens_r2 conv_r2 timing_r2 defaults_r2 decision_stats_r2   # R2 checks
run tables_r2 figures_r2
