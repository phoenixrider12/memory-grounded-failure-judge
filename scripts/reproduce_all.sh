#!/usr/bin/env bash
# Reproduce every table and figure of the report from the feature bank and the stored judge answers (CPU; no raw
# data, no VLM calls; Fig. 1 additionally needs the raw BotFails videos and is skipped without them).
#   FEATURE_ROOT=features OUTPUT_ROOT=outputs bash scripts/reproduce_all.sh [parallel jobs, default 24]
# Many hours on a 48-core machine, most of them in the memory experiments (step 4).
set -euo pipefail
cd "$(dirname "$0")/.."
J=${1:-24}
run() { echo "[reproduce] $*"; python "$@"; }

run scripts/02_run_scores.py --jobs "$J"                 # per-window outputs of every score -> outputs/runs/main
run scripts/03_evaluate.py --jobs "$J"                   # Table 4, Sec. 4.3 -> outputs/tables/detection*.csv
run scripts/04_memory_experiments.py run --jobs "$J"     # Sec. 4.3 -> outputs/runs/memory
run scripts/04_memory_experiments.py summarize --jobs "$J"
run scripts/07_vlm_score.py                              # Tables 2 and 3 from results/vlm
run scripts/figures/fig2_simplane.py --jobs "$J"         # Fig. 2 -> figures/simplane.pdf
run scripts/figures/fig3_memory.py                       # Fig. 3 -> figures/memory.pdf
if [ -d "${DATA_ROOT:-datasets}/botfails/BotFails" ]; then
  run scripts/figures/fig1_overview.py                   # Fig. 1 -> figures/overview_spill.pdf
else
  echo "[reproduce] skipping Fig. 1: needs the raw BotFails videos (scripts/00_download.sh botfails)"
fi
echo "[reproduce] done: outputs/tables/*.csv (compare with results/), figures/"
