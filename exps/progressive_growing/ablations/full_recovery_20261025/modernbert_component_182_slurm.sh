#!/bin/bash
source "/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/bert_sentence_full_20261018/env.sh"
export PG_DATA_TAG="$1"
start_cid="$2"
end_cid="$3"
srun --export=ALL "$CONDA_PREFIX/bin/julia" --project="/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg" "/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/bert_sentence_full_20261018/repair/low_fixed.jl" "$start_cid" "$end_cid" 200 wikitext
"$PYTHON" "/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/bert_sentence_full_20261018/verify.py" "$PG_DATA_TAG" "$start_cid" "$end_cid"
