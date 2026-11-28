#!/bin/bash
set -eo pipefail
export JULIA_DEPOT_PATH="${JULIA_DEPOT_PATH:-}"
source /scratch/tmp/mpfeife3/bachelorarbeit/miniconda/etc/profile.d/conda.sh
conda activate lvd-pg
export BASE_PATH=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg
export TUNE_ROOT="$BASE_PATH/exps/progressive_growing/ablations/lvd_pg_sentence_tuning_20261024/extensions/init_capacity_interactions_20261030"
export PYTHON="$CONDA_PREFIX/bin/python"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CONDA_PREFIX/lib/julia:${LD_LIBRARY_PATH:-}"
export JULIA_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 FAISS_CPU_ONLY=1 SLURM_EXPORT_ENV=ALL
cd "$TUNE_ROOT"
