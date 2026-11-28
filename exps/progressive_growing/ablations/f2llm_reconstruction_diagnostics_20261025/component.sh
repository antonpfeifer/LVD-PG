#!/bin/bash
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/f2llm_reconstruction_diagnostics_20261025/logs/component-%A_%a.log
source /scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/f2llm_reconstruction_diagnostics_20261025/env.sh
if [ "${1:-full}" = pilot ]; then
  DIAG_CID=$("$PYTHON" -c 'import json,os; c=json.load(open("config.json")); print(c["pilot_cids"][int(os.environ["SLURM_ARRAY_TASK_ID"])])')
else
  DIAG_CID="$SLURM_ARRAY_TASK_ID"
fi
"$PYTHON" run.py component --cid "$DIAG_CID"
