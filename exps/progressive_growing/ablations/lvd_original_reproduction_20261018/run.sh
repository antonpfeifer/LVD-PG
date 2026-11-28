#!/bin/bash
set -euo pipefail
cd /scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/lvd_original_reproduction_20261018
export HUGGINGFACE_HUB_CACHE=/scratch/tmp/mpfeife3/bachelorarbeit/hf_cache
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTHONUNBUFFERED=1
PY=/scratch/tmp/mpfeife3/bachelorarbeit/miniconda/envs/lvd-pg/bin/python
case "$1" in
  smoke)
    "$PY" smoke.py
    ;;
  annotate_range)
    "$PY" test_hmm.py
    srun "$PY" prepare.py annotate --start-position "$2" --end-position "$3"
    "$PY" submit.py
    ;;
  annotate)
    "$PY" test_hmm.py
    # Array tasks each cover eight disjoint position columns. Corpus stage has
    # already created all label arrays, avoiding concurrent creation races.
    start=$((SLURM_ARRAY_TASK_ID * 8))
    end=$((start + 8))
    srun "$PY" prepare.py annotate --start-position "$start" --end-position "$end"
    "$PY" submit.py
    ;;
  train)
    "$PY" test_hmm.py
    states=(128 256 512 750 1024 1250)
    for h in "${states[@]}"; do
      # A single process uses the batch allocation's GPU and CPU affinity.
      # Nested srun inherited invalid binding masks on Palma A100 nodes.
      "$PY" train.py --arm "$2" --states "$h"
    done
    ;;
  *) exit 2;;
esac
