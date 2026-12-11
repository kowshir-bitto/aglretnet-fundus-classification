#!/usr/bin/env bash
# Train every model sequentially (20 epochs each), then build all tables/figures.
# Finished runs (runs/<model>/metrics.json present) are skipped, so the script can be re-run after a stop.
# Usage: cd src && nohup ./run_all.sh > ../runs/run_all.log 2>&1 &
set -u
cd "$(dirname "$0")"
EPOCHS=20

train() {  # train <model> [batch]
  local m=$1 b=${2:-32}
  mkdir -p ../runs/$m
  if [ -f ../runs/$m/metrics.json ]; then echo "[skip] $m"; return; fi
  echo "[$(date +%H:%M)] start $m (batch $b)"
  python3 train.py --model $m --epochs $EPOCHS --batch $b > ../runs/$m/train.log 2>&1 \
    && echo "[$(date +%H:%M)] done  $m: $(tail -1 ../runs/$m/train.log)" \
    || echo "[$(date +%H:%M)] FAILED $m (see runs/$m/train.log)"
}

# 1) Baselines: 3 CNNs + 2 Transformers
train convnextv2_tiny
train inceptionnext_tiny
train mobilenetv4_medium
train hiera_tiny
train dinov2_vits14

# 2) Proposed model + ablation ladder
train aglretnet   32
train agl_global
train agl_glaf    32

# 3) Every table, figure, statistical test and XAI
./run_analysis.sh
echo "[$(date +%H:%M)] all done"
