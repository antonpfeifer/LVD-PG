#!/usr/bin/env bash
# Ablation runner: fixed representative cid set, env-driven config, one GPU.
#
# Required: ABL_TAG (namespaces all artifacts: <task>_abl_<TAG>).
# Optional (defaults = production values):
#   ABL_CIDS          comma list; default = representative 10-cid set below
#   ABL_GPU           default 0
#   PG_TOKEN_CLUSTERS PG_SENT_CLUSTERS PG_HCLT_LATENTS PG_INIT_CLUSTERS
#   PG_FINAL_CLUSTERS PG_BATCH_SIZE PG_GROW_FRAC PG_PRUNE_TH PG_TOKEN_ALPHA
#   PG_EM_EPOCHS PG_EM_PSEUDOCOUNT PG_EARLY_STOP(1/0) PG_PATIENCE PG_MIN_CID
#   PG_ADAPTIVE_K (1/0: dynK arm, per-(cid,pos) K capped by real-token counts)
#   PG_MIN_PTS_PER_CENTROID (dynK density floor, default 100)
#   PG_HEAD_PHI (1/0: dynphi arm, head-specific dense emissions)
#   PG_PHI_MIN_HEAD_N (heads below this fall back to shared phi, default 50)
#   PG_POST_ESTEP (1/0: postestep arm, soft head-responsibility phi refit)
#   PG_POST_ITERS (E/M rounds, default 2) PG_TOKEM_EPOCHS (token-EM finetune,
#     default 0 = refit only; v1 constraints: dynphi/postestep are dense-path
#     only and pair with default K=200; postestep implies head_phi machinery)
#   PG_FEATURE_HCLT (1/0: HCLT structure from F2LLM token-embedding similarities
#     instead of categorical Chow-Liu MI; default 0 = production behavior)
#   PG_RESTRICT_VOCAB (1/0: per-position restricted token-emission vocabs
#     (support + OOV bin) with full-vocab fallback below PG_MIN_VOCAB_SUPPORT
#     / PG_MIN_VOCAB_COUNT; default 0 = production behavior)
#   PG_DATA_TAG (annotation subdir under data_wikitext, default 10M;
#     e.g. 1M_bert_suffix. Non-10M tags namespace all caches/artifacts.)
#
# Examples (submit via pg_wikitext_sentence_ablate_palma.sh):
#   1. baseline reproduction (validates harness vs production numbers):
#        ABL_TAG=prod sbatch .../pg_wikitext_sentence_ablate_palma.sh
#   2. capacity arm:
#        ABL_TAG=lat32 PG_HCLT_LATENTS=32 PG_FINAL_CLUSTERS=8 sbatch ...
#   3. regularization arm:
#        ABL_TAG=es_alpha2 PG_EARLY_STOP=1 PG_TOKEN_ALPHA=2.0 PG_MIN_CID=2000 sbatch ...
#   4. token clusters up/down (same cids):
#        ABL_TAG=tok400 PG_TOKEN_CLUSTERS=400 sbatch ...
#        ABL_TAG=tok100 PG_TOKEN_CLUSTERS=100 sbatch ...
#   5. sentence clusters down/up (ids change meaning: use ABL_CIDS=auto to
#      auto-pick 10 decile-spanning cids of the new decomposition):
#        ABL_TAG=sent200 PG_SENT_CLUSTERS=200 ABL_CIDS=auto sbatch ...
#        ABL_TAG=sent800 PG_SENT_CLUSTERS=800 ABL_CIDS=auto sbatch ...
#   6. longer EM / keep more structure:
#        ABL_TAG=em100 PG_EM_EPOCHS=100 sbatch ...
#        ABL_TAG=prune5 PG_PRUNE_TH=1e-5 PG_GROW_FRAC=6e-1 sbatch ...
#   7. feature HCLT structure (production params otherwise):
#        ABL_TAG=feat_hclt PG_FEATURE_HCLT=1 sbatch ...
#   8. restricted per-position emission vocabs (production params otherwise):
#        ABL_TAG=rvocab PG_RESTRICT_VOCAB=1 sbatch ...
#   9. direct-token HCLT (train on actual token ids, no cluster layer or
#      emission tables; needs pad id inside vocab, e.g. BERT data):
#        ABL_TAG=dtokbert PG_DIRECT_TOKENS=1 PG_DATA_TAG=1M_bert_suffix sbatch ...
#   10. dynamic per-(cid,pos) token K (same cids, default K=200):
#        ABL_TAG=dynk PG_ADAPTIVE_K=1 PG_MIN_PTS_PER_CENTROID=100 sbatch ...
#   11. head-specific token emissions (same cids, dense path, default K=200):
#        ABL_TAG=dynphi PG_HEAD_PHI=1 PG_PHI_MIN_HEAD_N=50 sbatch ...
#   12. posterior E-step: soft head-responsibility phi refit (2 rounds) plus
#      token-EM finetune of the swapped PCs (5 epochs):
#        ABL_TAG=postestep PG_POST_ESTEP=1 PG_POST_ITERS=2 PG_TOKEM_EPOCHS=5 sbatch ...
#
# Reruns are cheap: finished cids are skipped via their checkpoints.
set -e
set +u
export JULIA_DEPOT_PATH="${JULIA_DEPOT_PATH:-}"
export BASE_PATH="/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg"

if [ -z "${ABL_TAG:-}" ]; then
    echo "ERROR: ABL_TAG is required (namespaces ablation artifacts)." >&2
    exit 1
fi
# Representative set: tiny -> huge (trn weights 784 .. 108k).
export ABL_CIDS="${ABL_CIDS:-108,201,212,263,165,172,227,114,235,283}"
export ABL_GPU="${ABL_GPU:-0}"

source /scratch/tmp/mpfeife3/bachelorarbeit/miniconda/etc/profile.d/conda.sh
conda activate lvd-pg

export PYTHON=/scratch/tmp/mpfeife3/bachelorarbeit/miniconda/envs/lvd-pg/bin/python
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CONDA_PREFIX/lib/julia:${LD_LIBRARY_PATH:-}"

echo "ABL_TAG=$ABL_TAG ABL_CIDS=$ABL_CIDS ABL_GPU=$ABL_GPU"
julia -e 'using PyCall; println("PyCall Python: ", PyCall.pyprogramname); pyimport("faiss"); println("faiss ok")'

JULIA_PROJ=$BASE_PATH
LOG_DIR="${BASE_PATH}/exps/progressive_growing/temp/logs"

# The cid list governs; the positional range is unused when ABL_CIDS is set.
set +e
CUDA_VISIBLE_DEVICES="${ABL_GPU}" julia --project="${JULIA_PROJ}" "${BASE_PATH}/exps/progressive_growing/parallel_PG_sentence.jl" 1 400 400 "wikitext" 2>&1 | tee "${LOG_DIR}/pg_wikitext_sentence_abl_${ABL_TAG}.dat"
JULIA_STATUS=${PIPESTATUS[0]}
set -e

# Collate results table (finished cids only; rerun tag to fill gaps).
/scratch/tmp/mpfeife3/bachelorarbeit/miniconda/envs/lvd-pg/bin/python \
    "${BASE_PATH}/exps/progressive_growing/scripts/wikitext/collate_ablation.py" \
    "${BASE_PATH}/exps/progressive_growing/temp/temp_wikitext/logs" \
    "${ABL_TAG}" \
    "${LOG_DIR}/pg_wikitext_sentence_abl_${ABL_TAG}.tsv" || echo "collate failed (no finished cids yet?)" >&2
column -t -s $'\t' "${LOG_DIR}/pg_wikitext_sentence_abl_${ABL_TAG}.tsv" 2>/dev/null | head -n 15 || true

exit "${JULIA_STATUS}"
