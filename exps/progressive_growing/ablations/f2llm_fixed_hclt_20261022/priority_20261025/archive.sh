#!/bin/bash
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/f2llm_fixed_hclt_20261022/logs/%x-%A_%a.log
set -eo pipefail
export JULIA_DEPOT_PATH="${JULIA_DEPOT_PATH:-}"
source /scratch/tmp/mpfeife3/bachelorarbeit/miniconda/etc/profile.d/conda.sh
conda activate lvd-pg
export BASE_PATH=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg
export FIXED_EXP=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/f2llm_fixed_hclt_20261022
export PYTHON=/scratch/tmp/mpfeife3/bachelorarbeit/miniconda/envs/lvd-pg/bin/python
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CONDA_PREFIX/lib/julia:${LD_LIBRARY_PATH:-}"
export FAISS_CPU_ONLY=1 JULIA_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
cd /scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/f2llm_fixed_hclt_20261022
python /scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/f2llm_fixed_hclt_20261022/priority_20261025/archive_completed.py "$SLURM_ARRAY_TASK_ID"
