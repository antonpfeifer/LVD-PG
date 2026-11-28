#!/bin/bash
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --partition=express
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --job-name=partition_signal
#SBATCH --output=partition_signal_%j.dat

source /scratch/tmp/mpfeife3/bachelorarbeit/miniconda/etc/profile.d/conda.sh
conda activate lvd-pg

BASE=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg
srun python "$BASE/exps/progressive_growing/scripts/wikitext/partition_signal_test.py" \
  --data-dir "$BASE/exps/LVD_for_wikitext/data/data_wikitext/10M" \
  --cid-cache "$BASE/exps/progressive_growing/temp/temp_wikitext/global_indep_cls/clusters_400_sentence.npz" \
  --pad-id 151643 --vocab-size 151643 --alpha 1.0 \
  --out "$BASE/exps/progressive_growing/temp/logs/partition_signal_400.json"
