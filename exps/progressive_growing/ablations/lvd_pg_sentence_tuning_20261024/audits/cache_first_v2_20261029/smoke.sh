#!/bin/bash
#SBATCH --partition=gpuh200mini,gpuh200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=192G
#SBATCH --time=01:00:00
#SBATCH --job-name=lvd_tune_cache_probe
#SBATCH --output=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/lvd_pg_sentence_tuning_20261024/audits/cache_first_v2_20261029/logs/smoke-%j.log
source /scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/lvd_pg_sentence_tuning_20261024/audits/cache_first_v2_20261029/env.sh
"$PYTHON" run.py smoke
