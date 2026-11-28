#!/usr/bin/env bash
#SBATCH --job-name=tref_gpu
#SBATCH --partition=requeue-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/token_pg_sentence_reference_20261018/logs/%x-%A_%a.log
source /scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/token_pg_sentence_reference_20261018/env.sh
MODE=${1:?mode required}
case "$MODE" in
    smoke) "$PYTHON" smoke_annotation.py; "$JULIA" --project="$REF_PROJECT" smoke.jl ;;
    annotate) [[ -f READY_SMOKE ]]; "$PYTHON" annotate.py "$SLURM_ARRAY_TASK_ID" ;;
    low) "$JULIA" --project="$REF_PROJECT" train_position.jl "$SLURM_ARRAY_TASK_ID" ;;
    evidence) "$JULIA" --project="$REF_PROJECT" make_evidence.jl "$SLURM_ARRAY_TASK_ID" ;;
    top) "$JULIA" --project="$REF_PROJECT" train_top.jl "$SLURM_ARRAY_TASK_ID" ;;
    score) "$JULIA" --project="$REF_PROJECT" select_score.jl "$SLURM_ARRAY_TASK_ID" ;;
    *) echo "Unknown mode $MODE" >&2; exit 1 ;;
esac
