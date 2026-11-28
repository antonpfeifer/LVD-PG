#!/bin/bash
set -eo pipefail
source /scratch/tmp/mpfeife3/bachelorarbeit/miniconda/etc/profile.d/conda.sh
conda activate lvd-pg
export BASE_PATH=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg
export RANDOM_CLUSTER_EXP="$BASE_PATH/exps/progressive_growing/ablations/random_cluster_control_20261027"
export PYTHON="$CONDA_PREFIX/bin/python"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CONDA_PREFIX/lib/julia:${LD_LIBRARY_PATH:-}"
export JULIA_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 FAISS_CPU_ONLY=1
cd "$RANDOM_CLUSTER_EXP"
