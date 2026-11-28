#!/bin/bash
set -euo pipefail
set +u
source /scratch/tmp/mpfeife3/bachelorarbeit/miniconda/etc/profile.d/conda.sh
conda activate lvd-pg
set -u
export LVD_CLUSTER_EXP=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/lvd_cluster_evaluation_20261027
export PYTHON="$CONDA_PREFIX/bin/python"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 FAISS_CPU_ONLY=1
cd "$LVD_CLUSTER_EXP"
