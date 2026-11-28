#!/bin/bash
#SBATCH --partition=gpuh200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=7-00:00:00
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
export RECOVERY_DEADLINE_UNIX=$("$PYTHON" -c 'import time; print(time.time()+47*3600)')
set +e
"$CONDA_PREFIX/bin/julia" --project="/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg" "/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/completion_repair_20261027/random_recovered.jl" "$SLURM_ARRAY_TASK_ID" &
worker_pid=$!
wait "$worker_pid"
status=$?
set -e
if [ "$status" -eq 85 ]; then
    scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    exit 0
fi
exit "$status"
