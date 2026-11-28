#!/bin/bash
#SBATCH --partition=gpuh200mini,gpuh200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=192G
#SBATCH --time=04:00:00
#SBATCH --job-name=lvd_tune_hist_smoke
#SBATCH --output=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/lvd_pg_sentence_tuning_20261024/audits/historical_baseline_20261029/logs/smoke-%j.log
set -eo pipefail
source /scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/lvd_pg_sentence_tuning_20261024/env.sh
export TUNE_ROOT=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/lvd_pg_sentence_tuning_20261024/audits/historical_baseline_20261029
cd "$TUNE_ROOT"
"$PYTHON" run.py smoke
