#!/bin/bash
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --partition=express
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --job-name=honest_rescore
#SBATCH --output=honest_rescore_%j.dat

source /scratch/tmp/mpfeife3/bachelorarbeit/miniconda/etc/profile.d/conda.sh
conda activate lvd-pg

BASE=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg
SCRIPT="$BASE/exps/progressive_growing/scripts/wikitext/honest_rescore.py"
echo "### rvocab on 10M ###"
srun python "$SCRIPT" \
  --data-dir "$BASE/exps/LVD_for_wikitext/data/data_wikitext/10M" \
  --cid-cache "$BASE/exps/progressive_growing/temp/temp_wikitext/global_indep_cls/clusters_400_sentence.npz" \
  --tsv "$BASE/exps/progressive_growing/temp/logs/pg_wikitext_sentence_abl_rvocab.tsv" \
  --pad-id 151643 --vocab-size 151643 \
  --out "$BASE/exps/progressive_growing/temp/logs/honest_rvocab.json"
echo "### bertsuf on 1M_bert_suffix ###"
srun python "$SCRIPT" \
  --data-dir "$BASE/exps/LVD_for_wikitext/data/data_wikitext/1M_bert_suffix" \
  --cid-cache "$BASE/exps/progressive_growing/temp/temp_wikitext/global_indep_cls/clusters_400_sentence_1M_bert_suffix.npz" \
  --tsv "$BASE/exps/progressive_growing/temp/logs/pg_wikitext_sentence_abl_bertsuf.tsv" \
  --pad-id 50283 --vocab-size 50368 \
  --out "$BASE/exps/progressive_growing/temp/logs/honest_bertsuf.json"
