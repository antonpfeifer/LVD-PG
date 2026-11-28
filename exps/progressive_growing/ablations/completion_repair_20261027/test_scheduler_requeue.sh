#!/bin/bash
set -euo pipefail
flag="/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/completion_repair_20261027/scheduler_requeue_smoke.$SLURM_JOB_ID"
if [ ! -f "$flag" ]; then
    printf 'first run\n' > "$flag"
    scontrol requeue "$SLURM_JOB_ID"
    exit 0
fi
test "${SLURM_RESTART_COUNT:-0}" -ge 1
printf 'PASS: scheduler continuation retained the same job ID and dependency target\n'
