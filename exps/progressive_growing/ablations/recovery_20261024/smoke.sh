#!/bin/bash
set -eo pipefail
source /scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/f2llm_positional_benchmark_20261023/env.sh
"$JULIA" --project="$REF_PROJECT" /scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/recovery_20261024/smoke_repair.jl sentence 1 8
source /scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/token_pg_sentence_reference_20261018/env.sh
"$JULIA" --project="$REF_PROJECT" /scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/recovery_20261024/smoke_repair.jl length_control 4 126
