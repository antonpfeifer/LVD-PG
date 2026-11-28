#!/usr/bin/env bash
#SBATCH --job-name=ncm_hclt_pg
#SBATCH --partition=gpuexpress-zen4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --requeue
set -euo pipefail
ROOT=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/ncm_hclt_pg_20261024
PARENT=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/ncm_local_decoder_20261023
PYTHON=/scratch/tmp/mpfeife3/bachelorarbeit/miniconda/envs/lvd-pg/bin/python
export PYTHONPATH="$PARENT/deps${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export FAISS_CPU_ONLY=1
cd "$ROOT"
case "${1:-all}" in
  prepare) srun "$PYTHON" prepare.py ;;
  pilot) srun "$PYTHON" train.py --mode pilot --strategy mi ;;
  smoke) srun "$PYTHON" smoke.py ;;
  all) srun "$PYTHON" pipeline.py ;;
  *) echo "Unknown stage" >&2; exit 2 ;;
esac
