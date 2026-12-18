#!/usr/bin/env bash
set -euo pipefail
DATA="$(cd "${1:?Pass the extracted data directory}" && pwd)"
cd "$(dirname "$0")"
if [ -e results ]; then echo "Use a fresh copy to avoid mixing outputs." >&2; exit 2; fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
mkdir -p results/figures
mkdir -p results/cache results/figures
python -B src/check_info2d.py "$DATA" results/cache > results/check_info2d.txt
python -B src/sweep.py "$DATA" results/cache results --jobs 2
python -B src/evaluate.py "$DATA" results/cache results
cp inputs/closed_loop.csv results/
python -B src/v2_cheat.py "$DATA" results/cache results --jobs 2
python -B src/fig_slider.py results
python -B src/v3_robust.py "$DATA" results/cache results --jobs 2
python -B src/panels.py "$DATA"
python -B check.py results
