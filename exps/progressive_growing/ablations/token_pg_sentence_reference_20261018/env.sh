#!/usr/bin/env bash
set -euo pipefail
export TOKEN_REF_EXP=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/token_pg_sentence_reference_20261018
set +u
export JULIA_DEPOT_PATH="${JULIA_DEPOT_PATH:-}"
source /scratch/tmp/mpfeife3/bachelorarbeit/miniconda/etc/profile.d/conda.sh
conda activate lvd-pg
set -u
export PYTHON="$CONDA_PREFIX/bin/python"
export JULIA="$CONDA_PREFIX/bin/julia"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CONDA_PREFIX/lib/julia:${LD_LIBRARY_PATH:-}"
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 JULIA_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export FAISS_CPU_ONLY=1
export NLTK_DATA=/scratch/tmp/mpfeife3/bachelorarbeit/tokenizer_cache
export PYTHONPATH="$TOKEN_REF_EXP${PYTHONPATH:+:$PYTHONPATH}"
export REF_PROJECT="$TOKEN_REF_EXP/runtime"
cd "$TOKEN_REF_EXP"
