#!/bin/bash
#SBATCH --partition=gpuh200mini
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/lvd_pg_sentence_tuning_20261024/extensions/init_capacity_interactions_20261030/logs/smoke-%j.log
source /scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/lvd_pg_sentence_tuning_20261024/extensions/init_capacity_interactions_20261030/env.sh
"$PYTHON" run.py smoke
