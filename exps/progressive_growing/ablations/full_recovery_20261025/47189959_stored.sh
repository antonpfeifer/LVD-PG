#!/bin/bash

#SBATCH --nodes=1
#SBATCH --tasks-per-node=1

#SBATCH --job-name=wikitext_sentence_abl
#SBATCH --output=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/temp/logs/pg_wikitext_sentence_abl_%j.dat
#SBATCH --mail-type=ALL
#SBATCH --mail-user=anton.pfeifer@uni-muenster.de

# Single-GPU ablation (representative cid set, 1 worker): small request,
# schedules fast. Preemptible partition + auto-requeue; per-cid checkpoints
# make reruns resume where they left off.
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

srun bash "${SUBMIT_DIR}/pg_wikitext_sentence_ablate.sh"
