#!/bin/bash
#SBATCH --partition=gpuh200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=192G
#SBATCH --time=2-00:00:00
#SBATCH --output=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/lvd_pg_sentence_tuning_20261024/repairs/capacity_atomic_v2_20261029/logs/screen-%A_%a.log
source /scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/lvd_pg_sentence_tuning_20261024/repairs/capacity_atomic_v2_20261029/env.sh
"$PYTHON" run.py trial "${SLURM_ARRAY_TASK_ID:-0}"
