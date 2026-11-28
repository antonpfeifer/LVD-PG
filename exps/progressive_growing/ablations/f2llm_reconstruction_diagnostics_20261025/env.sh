#!/bin/bash
set -eo pipefail
export DIAG_ROOT=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/f2llm_reconstruction_diagnostics_20261025
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHON=/scratch/tmp/mpfeife3/bachelorarbeit/miniconda/envs/lvd-pg/bin/python
export PYTHONPATH="$DIAG_ROOT"
export PYTHONUNBUFFERED=1
cd "$DIAG_ROOT"
