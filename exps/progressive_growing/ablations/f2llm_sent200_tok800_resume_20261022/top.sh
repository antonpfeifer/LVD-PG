#!/bin/bash
#SBATCH --job-name=f2llm_s200_k800_top
#SBATCH --partition=gpuh200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=192G
#SBATCH --time=2-00:00:00
#SBATCH --output=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/f2llm_sent200_tok800_resume_20261022/top-%j.log
set -eo pipefail
set +u
export JULIA_DEPOT_PATH="${JULIA_DEPOT_PATH:-}"
source /scratch/tmp/mpfeife3/bachelorarbeit/miniconda/etc/profile.d/conda.sh
conda activate lvd-pg
export BASE_PATH=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg
export PYTHON=/scratch/tmp/mpfeife3/bachelorarbeit/miniconda/envs/lvd-pg/bin/python
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CONDA_PREFIX/lib/julia:${LD_LIBRARY_PATH:-}"
export FAISS_CPU_ONLY=1
export JULIA_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
cd /scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/f2llm_sent200_tok800_resume_20261022
python /scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/f2llm_sent200_tok800_resume_20261022/verify_complete.py
julia -e 'Meta.parseall(read(ARGS[1], String)); println("Top source syntax PASS")' /scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/f2llm_sent200_tok800_resume_20261022/top.jl
julia --project=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg /scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/f2llm_sent200_tok800_resume_20261022/top.jl --task-identifier pos50_token800_indep200_init2_final4_abl_sent200_tok800 --num-sentence-clusters 200 --num-token-clusters 800 --num-latents 64 --num-tr-samples 20000 --num-val-samples 5000 --num-epochs1 10 --num-epochs2 10 --batch-size 256 --ll-batch-size 32 --token-emission-alpha 1.0 --seed 0 --top-tag _resume_20261022
