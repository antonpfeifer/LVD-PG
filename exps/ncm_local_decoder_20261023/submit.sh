#!/usr/bin/env bash
#SBATCH --job-name=ncm_local_pc
#SBATCH --partition=requeue-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --signal=USR1@120
set -euo pipefail
ROOT=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/ncm_local_decoder_20261023
PYTHON=/scratch/tmp/mpfeife3/bachelorarbeit/miniconda/envs/lvd-pg/bin/python
export PYTHONPATH="$ROOT/deps${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
cd "$ROOT"
set +e
srun "$PYTHON" run.py --data /scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/LVD_for_wikitext/data/data_wikitext/10M \
  --output "$ROOT/runs/${RUN_NAME:-full}" "$@"
status=$?
set -e
if [[ "$status" == 99 && -n "${SLURM_JOB_ID:-}" ]]; then
  scontrol requeue "$SLURM_JOB_ID"
  exit 0
fi
exit "$status"
