#!/bin/bash
set -eo pipefail
set +u
export TOKEN_REF_EXP=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/f2llm_positional_benchmark_20261023
export JULIA_DEPOT_PATH="${JULIA_DEPOT_PATH:-}"
source /scratch/tmp/mpfeife3/bachelorarbeit/miniconda/etc/profile.d/conda.sh
conda activate lvd-pg
export PYTHON="$CONDA_PREFIX/bin/python"
export JULIA="$CONDA_PREFIX/bin/julia"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CONDA_PREFIX/lib/julia:${LD_LIBRARY_PATH:-}"
export JULIA_NUM_THREADS=8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export FAISS_CPU_ONLY=1
export PYTHONPATH="$TOKEN_REF_EXP${PYTHONPATH:+:$PYTHONPATH}"
export REF_PROJECT="$TOKEN_REF_EXP/runtime"
cd "$TOKEN_REF_EXP"
