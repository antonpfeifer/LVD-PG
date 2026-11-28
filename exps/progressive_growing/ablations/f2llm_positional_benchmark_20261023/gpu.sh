#!/bin/bash
#SBATCH --partition=gpuh200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=192G
#SBATCH --time=2-00:00:00
#SBATCH --output=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/f2llm_positional_benchmark_20261023/logs/%x-%A_%a.log
source /scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/f2llm_positional_benchmark_20261023/env.sh
case "$1" in
 prepare) "$JULIA" --project="$REF_PROJECT" prepare_indices.jl; "$PYTHON" prepare.py; "$JULIA" --project="$REF_PROJECT" smoke.jl ;;
 low) "$JULIA" --project="$REF_PROJECT" train_position.jl "$SLURM_ARRAY_TASK_ID" ;;
 evidence) "$JULIA" --project="$REF_PROJECT" make_evidence.jl "$SLURM_ARRAY_TASK_ID" ;;
 top) "$JULIA" --project="$REF_PROJECT" train_top.jl ;;
 production_score) "$JULIA" --project="$REF_PROJECT" score_production.jl ;;
 *) exit 2 ;;
esac
