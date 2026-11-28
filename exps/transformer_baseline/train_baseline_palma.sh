#!/bin/bash

#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --partition=requeue-gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=1-00:00:00

#SBATCH --job-name=transformer_baseline_10M
#SBATCH --output=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/transformer_baseline/runs/run10M/slurm-%j.out
#SBATCH --mail-type=ALL
#SBATCH --mail-user=anton.pfeifer@uni-muenster.de

# NOTE: sbatch executes a *copy* of this script from its spool dir
# (/var/spool/slurm/...), so do not use BASH_SOURCE[0] to locate the repo.
# SLURM_SUBMIT_DIR is the directory sbatch was invoked from.
SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
# sbatch may be invoked from anywhere (then SLURM_SUBMIT_DIR is that directory,
# not the repo). Fall back to the known repo location.
if [[ ! -f "${SUBMIT_DIR}/train_baseline.py" ]]; then
  SUBMIT_DIR="/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/transformer_baseline"
fi

set +u
export BASE_DIR="/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg"
export OUT_DIR="${BASE_DIR}/exps/transformer_baseline/runs/run10M"
export DATA_DIR="${BASE_DIR}/exps/LVD_for_wikitext/data/data_wikitext/10M"
mkdir -p "${OUT_DIR}"

# Tokenizer is cached; run fully offline so the job does not depend on
# outbound network from the compute node.
export HUGGINGFACE_HUB_CACHE="/scratch/tmp/mpfeife3/bachelorarbeit/hf_cache"
export HF_HUB_CACHE="/scratch/tmp/mpfeife3/bachelorarbeit/hf_cache"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

source /scratch/tmp/mpfeife3/bachelorarbeit/miniconda/etc/profile.d/conda.sh
conda activate lvd-pg

export PYTHON=/scratch/tmp/mpfeife3/bachelorarbeit/miniconda/envs/lvd-pg/bin/python

# Preflight: fail fast if torch cannot see the GPU instead of burning CPU hours
nvidia-smi || { echo "ERROR: nvidia-smi failed, no GPU visible"; exit 1; }
python -c "import torch, sys; print(f'torch={torch.__version__} cuda_build={torch.version.cuda} available={torch.cuda.is_available()}'); sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "ERROR: CPU-only torch (torch.cuda.is_available()=False)"; exit 1; }

# ~132M-param Llama-style causal LM from scratch (random init):
# tied 151669-vocab embeddings, 16x512, ffn 1536. Effective batch 1024 sents.
# --resume continues from ckpt_latest.pt (incl. mid-epoch) after TIMEOUT/preemption.
srun python "${SUBMIT_DIR}/train_baseline.py" \
  --data-dir "${DATA_DIR}" \
  --out-dir "${OUT_DIR}" \
  --epochs 2 \
  --micro-batch 128 \
  --accum 8 \
  --eval-batch 1024 \
  --ckpt-every 500 \
  --lr 3e-4 \
  --warmup-steps 1000 \
  --hidden 512 \
  --layers 16 \
  --heads 8 \
  --intermediate 1536 \
  --seed 0 \
  --resume
