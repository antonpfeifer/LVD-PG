# Paired reduced-data pilot: positional LVD-PG vs chunk LVD-PG

Purpose: compare normalized likelihoods of original ModernBERT token IDs,
using a small identical dataset, rather than byte-reduced or embedding-assigned
scores. This is an exploratory pilot, not a final benchmark or a
parameter-budget-matched architecture claim.

## Fixed data and split

Source: `exps/LVD_for_wikitext/data/data_wikitext/1M_bert_chunk_suffix` on Palma.
ModernBERT-base, existing suffix embeddings, full contiguous chunks of 32 tokens.
Seed 20261018. Train 8192 chunks from the existing training pool; development and
final test 2048 chunks each from the existing validation pool. Selection is
random, reproducible, without repeated indices or exact duplicate chunks across
any selected split. This is a holdout relative to this pilot; the source
validation pool has already been used in prior exploratory experiments.

Token arrays retain their full Int32 IDs and complete vocabulary of 50368.
No byte reduction, OOV-bin score, padding, test embeddings, test clustering,
or embedding-based component assignment enters the primary evaluation.
Indices, array hashes, source metadata and code hashes are recorded.

## Three arms

1. `old`: original positions-first PG function, eight embedding clusters at
   each of 32 positions, direct full-vocabulary categorical leaves, two latent
   leaf states, two initial and four final heads. A chain HCLT with eight latent
   states combines all positional heads, marginalized at evaluation. The native
   head cap applies to very small positional clusters. Empty development subsets
   are allowed; they do not select local checkpoints. To keep the top input
   rectangular, shorter positional likelihood vectors are padded by duplicating
   an existing normalized component. This adds no predictive component.
2. `cluster`: current chunk PG function, four outer chunk clusters, sixteen
   token clusters per position within each outer cluster, eight HCLT latents,
   two initial/four final heads. Shared full-vocabulary emission tables with
   alpha 1.0. No restricted vocabulary or common OOV bin.
3. `direct`: same outer chunk partition, HCLT latents and head counts as arm 2,
   but direct training on original token IDs. Both chunk arms learn the initial
   Chow-Liu structure on the SAME token-cluster IDs; direct-arm leaves are then
   expanded to the full vocabulary before parameter initialization. This avoids
   dense full-vocabulary pair-count tables and holds initial structure learning
   fixed. Subsequent pruning and growing can diverge.

Each PG phase uses ten EM epochs, batch size 256, pseudocount 0.1, inertia
0.9 to 0.99, pruning threshold 1e-4. Per-arm model sizes are recorded; parameter
counts are not forced equal. Categorical slot counts describe compiled token
models; they are not counts of independent trainable parameters (shared phi is
compiled into multiple token leaves). Seeds and data are shared, but the architectures
and optimization paths remain different.

Old top-level EM runs at most twenty epochs; development likelihood selects
including epoch zero. Chunk arms fit mixture priors using training likelihoods
only, with development selection among at most 200 EM iterations including zero.
All chunk heads from all outer clusters enter the final mixture, without
conditioning on BERT assignments. The test does not select checkpoints or priors.

## Correctness and results

`smoke.jl` uses real-vocabulary synthetic categorical data with IDs above 255
and explicitly detects the historical mod-256 error. Each trained model checks
full-vocabulary normalization and GPU likelihood against independent Float64
CPU DAG evaluation. The old top HCLT has independent soft-evidence checks too. Its categorical
leaf alphabet is explicitly fixed to ALL 32 positional heads, independent of
the eight hidden states. This avoids the upstream customized_hclt_p2 callback
changing its num_hidden_cats keyword partway through tree traversal.
The tests cover duplicate exclusion, normalized mixtures, train-only prior
fitting and token-weighted likelihood aggregation. Existing source files and
checkpoints remain unchanged; adapted copies and artifacts live inside this
experiment folder.

Primary metrics:

`BPT = -sum(chunk_loglikelihood) / (ln(2) * number_of_tokens)`

`PPL = exp(-sum(chunk_loglikelihood) / number_of_tokens)`

Python performs all final numerical calculations. Decimal at 50-digit precision
independently checks final test BPT. Paired bootstrap intervals resample full
32-token chunks (5000 draws, seed 20261018). All intermediates retain Float64
precision; the JSON files are unrounded. Any presentation rounds only at the end.

Remote directory:
`/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/paired_chunk_pilot_20261018`

Run `submit.sh prepare` first; submit `old`, `cluster`, and `direct` with an
afterok dependency on preparation and smoke checks. Each arm writes its own
progress, models and scores. `report.py` writes `comparison.json` once all
three arms have succeeded. It cannot silently average incomplete clusters.
