#!/usr/bin/env bash
#SBATCH --job-name=shared_token_em
#SBATCH --partition=requeue-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/shared_token_em_20261018/slurm-%j.log
set -euo pipefail
ROOT=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg
EXP=$ROOT/exps/progressive_growing/ablations/shared_token_em_20261018
export PYTHON=/scratch/tmp/mpfeife3/bachelorarbeit/miniconda/envs/lvd-pg/bin/python
export LD_LIBRARY_PATH=/scratch/tmp/mpfeife3/bachelorarbeit/miniconda/envs/lvd-pg/lib:/scratch/tmp/mpfeife3/bachelorarbeit/miniconda/envs/lvd-pg/lib/julia:${LD_LIBRARY_PATH:-}
export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4
OUT=$EXP/results-${SLURM_JOB_ID}
mkdir -p "$OUT"
for cid in 61 24 14; do
    /scratch/tmp/mpfeife3/bachelorarbeit/miniconda/envs/lvd-pg/bin/julia --project="$ROOT" "$EXP/run.jl" "$cid" "$OUT"
done
