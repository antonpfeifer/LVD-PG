#!/usr/bin/env bash
#SBATCH --job-name=paired_chunk_pilot
#SBATCH --partition=requeue-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/paired_chunk_pilot_20261018/%x-%j.log
set -euo pipefail
export PAIR_EXP=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/paired_chunk_pilot_20261018
ROOT=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg
RUNTIME=/scratch/tmp/mpfeife3/bachelorarbeit/miniconda/envs/lvd-pg
set +u
export JULIA_DEPOT_PATH="${JULIA_DEPOT_PATH:-}"
source /scratch/tmp/mpfeife3/bachelorarbeit/miniconda/etc/profile.d/conda.sh
conda activate lvd-pg
set -u
export PYTHON=$RUNTIME/bin/python
export LD_LIBRARY_PATH=$RUNTIME/lib:$RUNTIME/lib/julia:${LD_LIBRARY_PATH:-}
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 JULIA_NUM_THREADS=4
export FAISS_CPU_ONLY=1 PILOT_EPOCHS=10
MODE=${1:?prepare, old, cluster or direct required}
cd "$PAIR_EXP"
if [[ "$MODE" == prepare ]]; then
    "$PYTHON" "$PAIR_EXP/prepare.py"
    "$RUNTIME/bin/julia" --project="$ROOT" "$PAIR_EXP/smoke.jl"
    touch "$PAIR_EXP/PREFLIGHT_PASSED"
    exit 0
fi
[[ -f "$PAIR_EXP/PREFLIGHT_PASSED" ]] || { echo 'Preflight did not pass'; exit 1; }
if [[ "$MODE" == old ]]; then
    "$RUNTIME/bin/julia" --project="$ROOT" "$PAIR_EXP/train_old.jl"
    "$RUNTIME/bin/julia" --project="$ROOT" "$PAIR_EXP/score_old.jl"
else
    [[ "$MODE" == cluster || "$MODE" == direct ]]
    "$RUNTIME/bin/julia" --project="$ROOT" "$PAIR_EXP/train_new.jl" "$MODE"
    "$RUNTIME/bin/julia" --project="$ROOT" "$PAIR_EXP/score_new.jl" "$MODE"
    "$PYTHON" "$PAIR_EXP/finish_new.py" "$MODE"
fi
"$PYTHON" "$PAIR_EXP/report.py"
