#!/bin/bash

#SBATCH --nodes=1
#SBATCH --tasks-per-node=1

#SBATCH --job-name=wikitext_sentence
#SBATCH --output=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/temp/logs/pg_wikitext_sentence_02.%j.dat
#SBATCH --mail-type=ALL
#SBATCH --mail-user=anton.pfeifer@uni-muenster.de

#SBATCH --mem=80G
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --partition=gpuh200mini
#SBATCH --gres=gpu:2

# faiss-gpu 1.10 has no Hopper/sm_90 kernels: its C++ assert would ABORT
# the workers on h200mini MIG slices. Default to CPU kmeans there (fast at
# 25/1 anyway); override with FAISS_CPU_ONLY=0 on A40/4090/A100 where GPU
# faiss is verified working (e.g. `FAISS_CPU_ONLY=0 sbatch ...`).
export FAISS_CPU_ONLY="${FAISS_CPU_ONLY:-1}"

# NOTE: sbatch executes a *copy* of this script from its spool dir
# (/var/spool/slurm/...), so BASH_SOURCE[0] does NOT point at the repo.
# SLURM_SUBMIT_DIR is the directory sbatch was invoked from; fall back to
# the script location for manual runs outside Slurm.
SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"

srun bash "${SUBMIT_DIR}/pg_wikitext_sentence.sh" "$@"
