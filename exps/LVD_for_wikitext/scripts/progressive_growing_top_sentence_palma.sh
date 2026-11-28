#!/bin/bash

#SBATCH --nodes=1
#SBATCH --tasks-per-node=1

#SBATCH --job-name=wikitext_sent_top
#SBATCH --output=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/temp/logs/pg_wikitext_sentence_top_%j.dat
#SBATCH --mail-type=ALL
#SBATCH --mail-user=anton.pfeifer@uni-muenster.de

# Single-GPU top-level PC training over sentence-level low-level PCs.
# Preemptible partition + auto-requeue like the ablation jobs.
#SBATCH --mem=130G
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --partition=requeue-gpu
#SBATCH --gres=gpu:1

# NOTE: sbatch executes a *copy* of this script from its spool dir
# (/var/spool/slurm/...), so BASH_SOURCE[0] does NOT point at the repo.
# SLURM_SUBMIT_DIR is the directory sbatch was invoked from; fall back to
# the script location for manual runs outside Slurm.
SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
BASE_PATH="/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg"

set +u
export JULIA_DEPOT_PATH="${JULIA_DEPOT_PATH:-}"
source /scratch/tmp/mpfeife3/bachelorarbeit/miniconda/etc/profile.d/conda.sh
conda activate lvd-pg

export PYTHON=/scratch/tmp/mpfeife3/bachelorarbeit/miniconda/envs/lvd-pg/bin/python
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CONDA_PREFIX/lib/julia:${LD_LIBRARY_PATH:-}"

# Args pass through to progressive_growing_top_sentence.jl, e.g.:
#   sbatch .../progressive_growing_top_sentence_palma.sh --num-tr-samples 20000
# Smoke test (validates end-to-end wiring on production PCs):
#   sbatch ... --num-tr-samples 500 --num-val-samples 100 --num-latents 8 \
#     --num-epochs1 2 --num-epochs2 2 --ll-batch-size 32
# NOTE: TOP_RETOKEN_CIDS force-recompute was removed 2026-10-08 after the
# full run repaired all 14 poisoned caches; the loader still self-heals
# on length mismatch as backstop.

srun julia --project="${BASE_PATH}" "${SUBMIT_DIR}/progressive_growing_top_sentence.jl" "$@"
