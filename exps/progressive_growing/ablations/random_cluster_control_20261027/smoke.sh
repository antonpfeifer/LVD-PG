#!/bin/bash
#SBATCH --partition=gpuh200mini,gpuh200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
set -eo pipefail
source /scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/random_cluster_control_20261027/env.sh
"$CONDA_PREFIX/bin/julia" --project="$BASE_PATH" smoke.jl
