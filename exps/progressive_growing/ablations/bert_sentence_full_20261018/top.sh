#!/bin/bash
source "/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/bert_sentence_full_20261018/env.sh"
export PG_DATA_TAG="$1"
"$PYTHON" "/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/bert_sentence_full_20261018/verify.py" "$PG_DATA_TAG" 1 200
task="d${PG_DATA_TAG}_pos50_token800_indep200_init2_final4_abl_fullbest_20261018"
srun --export=ALL "$CONDA_PREFIX/bin/julia" --project="/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg" "/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/bert_sentence_full_20261018/top.jl" --task-identifier "$task" --num-sentence-clusters 200 --num-token-clusters 800 --num-latents 64 --num-tr-samples 20000 --num-val-samples 5000 --num-epochs1 10 --num-epochs2 10 --batch-size 256 --ll-batch-size 32 --token-emission-alpha 1.0 --seed 0 --top-tag _fullbest_20261018
