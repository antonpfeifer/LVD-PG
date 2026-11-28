#!/usr/bin/env bash
#SBATCH --job-name=ncmimp
#SBATCH --partition=gpuexpress-zen4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --requeue
set -euo pipefail
ROOT=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/ncm_improvements_20261024
PARENT=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/ncm_local_decoder_20261023
PYTHON=/scratch/tmp/mpfeife3/bachelorarbeit/miniconda/envs/lvd-pg/bin/python
export PYTHONPATH="$PARENT/deps${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 FAISS_CPU_ONLY=1
cd "$ROOT"
case "$1" in
  prepare) srun "$PYTHON" driver.py prepare ;;
  smoke) srun "$PYTHON" smoke.py ;;
  original) srun "$PYTHON" driver.py teacher --kind original ;;
  teachers)
    kinds=(control padding larger)
    srun "$PYTHON" driver.py teacher --kind "${kinds[$SLURM_ARRAY_TASK_ID]}"
    ;;
  screens) srun "$PYTHON" driver.py screen --index "$SLURM_ARRAY_TASK_ID" ;;
  soft) srun "$PYTHON" driver.py screen --index 1 ;;
  combine) srun "$PYTHON" driver.py combine ;;
  production) srun "$PYTHON" driver.py production ;;
  *) echo "Unknown isolated-suite stage" >&2; exit 2 ;;
esac
