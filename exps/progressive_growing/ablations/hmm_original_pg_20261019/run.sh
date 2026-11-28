#!/bin/bash
set -euo pipefail
export HMM_PG_EXP=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/hmm_original_pg_20261019
set +u
export JULIA_DEPOT_PATH="${JULIA_DEPOT_PATH:-$HOME/.julia}"
source /scratch/tmp/mpfeife3/bachelorarbeit/miniconda/etc/profile.d/conda.sh
conda activate lvd-pg
set -u
export PYTHON="$CONDA_PREFIX/bin/python"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CONDA_PREFIX/lib/julia:${LD_LIBRARY_PATH:-}"
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 JULIA_NUM_THREADS=8
export FAISS_CPU_ONLY=1 PYTHONUNBUFFERED=1
export HMM_PG_WORK="$HMM_PG_EXP/work/smoke"
export PG_PHASE_EPOCHS=1
cd "$HMM_PG_EXP"
mkdir -p "$HMM_PG_WORK"
"$PYTHON" prepare.py
"$CONDA_PREFIX/bin/julia" --project="$HMM_PG_EXP/runtime" train.jl --smoke
export HMM_PG_WORK="$HMM_PG_EXP/work/full"
export PG_PHASE_EPOCHS=10
mkdir -p "$HMM_PG_WORK"
"$CONDA_PREFIX/bin/julia" --project="$HMM_PG_EXP/runtime" train.jl
"$PYTHON" report.py
