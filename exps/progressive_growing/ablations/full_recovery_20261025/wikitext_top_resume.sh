#!/bin/bash
#SBATCH --job-name=f2llm_s200_k800_resume
#SBATCH --partition=gpuh200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=192G
#SBATCH --time=2-00:00:00
#SBATCH --output=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/f2llm_sent200_tok800_resume_20261022/run-%j.log
set -eo pipefail
set +u
export JULIA_DEPOT_PATH="${JULIA_DEPOT_PATH:-}"
source /scratch/tmp/mpfeife3/bachelorarbeit/miniconda/etc/profile.d/conda.sh
conda activate lvd-pg
export BASE_PATH=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg
export PYTHON=/scratch/tmp/mpfeife3/bachelorarbeit/miniconda/envs/lvd-pg/bin/python
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CONDA_PREFIX/lib/julia:${LD_LIBRARY_PATH:-}"
export JULIA_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PG_DATA_TAG=10M ABL_TAG=sent200_tok800

export PG_TOKEN_CLUSTERS=800 PG_SENT_CLUSTERS=200
export PG_HCLT_LATENTS=16 PG_INIT_CLUSTERS=2 PG_FINAL_CLUSTERS=4
export PG_BATCH_SIZE=256 PG_GROW_FRAC=0.4 PG_PRUNE_TH=1e-4 PG_TOKEN_ALPHA=1.0
export PG_EM_EPOCHS=50 PG_EM_PSEUDOCOUNT=0.1 PG_EARLY_STOP=0 PG_MIN_CID=1
export PG_FEATURE_HCLT=0 PG_RESTRICT_VOCAB=0 PG_DIRECT_TOKENS=0
export PG_ADAPTIVE_K=0 PG_HEAD_PHI=0 PG_POST_ESTEP=0 PG_TOKEM_EPOCHS=0
cd /scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing

export FAISS_CPU_ONLY=1
export SLURM_EXPORT_ENV=ALL
unset ABL_CIDS TOP_RETOKEN_CIDS
"$CONDA_PREFIX/bin/julia" --project="/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg" /scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/LVD_for_wikitext/scripts/progressive_growing_top_sentence.jl --num-tr-samples 500 --num-val-samples 100 --num-latents 8 --num-epochs1 2 --num-epochs2 2 --ll-batch-size 32
