#!/bin/bash
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/lvd_cluster_evaluation_20261027/logs/%x-%A_%a.log
set -euo pipefail
source /scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/lvd_cluster_evaluation_20261027/env.sh
"$PYTHON" evaluate.py component --cid "$SLURM_ARRAY_TASK_ID" --phase "$1"
