#!/usr/bin/env bash
# Build every paper table/figure from finished runs (run after run_all.sh completes).
# Usage: cd src && ./run_analysis.sh > ../runs/run_analysis.log 2>&1
set -u
cd "$(dirname "$0")"
step() { echo "[$(date +%H:%M)] $*"; "$@" || echo "[$(date +%H:%M)] FAILED: $*"; }

step python3 fig_data.py              # Figs 1-3 + Table I (dataset)
step python3 report.py                # Tables II-IV (comparison, per-class, ablation) + extra plots
step python3 stats_report.py          # 95% CIs + McNemar / paired-bootstrap significance
step python3 fig_analysis.py          # per-class gain + efficiency, calibration + risk-coverage
step python3 analysis_anatomy.py      # anatomical attention analysis
step python3 xai.py --model aglretnet # XAI grid
echo "[$(date +%H:%M)] analysis done"
