#!/bin/bash
#SBATCH --partition=gpuh200mini,gpuh200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
set -eo pipefail
source /scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/random_cluster_control_20261027/env.sh
"$PYTHON" -c 'import json,control; from core import sha256; m=json.load(open("SMOKE_PASS.json")); assert m["manifest_sha256"]==sha256("PREPARED.json")'
export CONTROL_DEADLINE=$("$PYTHON" -c 'import time; print(time.time()+11*3600)')
set +e
"$CONDA_PREFIX/bin/julia" --project="$BASE_PATH" train.jl "$SLURM_ARRAY_TASK_ID" &
worker_pid=$!
wait "$worker_pid"
status=$?
set -e
if [ "$status" -eq 85 ]; then
    scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    exit 0
fi
exit "$status"
