# Fixed-structure token-objective ablation

The experiment uses existing F2LLM sentence checkpoints on Palma. Existing source
files, training data, token-cluster caches, and checkpoints remain unchanged.

## Retrospective audit

`audit_existing.py` reads completed token evaluation logs and weights each
cluster's score by its actual non-padding validation token count:

`BPT = sum_c(tokens_c * BPT_c) / sum_c(tokens_c)`.

The strongest available directly paired F2LLM comparison is the 800-token-cluster,
200-outer-sentence-cluster run, initialized with 2 heads and grown to 4 heads.
Only completed clusters are compared with their counterparts in the 200-token-
cluster run. Other tokenizations are separate comparisons. Restricted-vocabulary
scores require a correction distributing OOV-bin mass among actual token IDs.
Existing scores condition on an embedding-derived head assignment, so they are
diagnostics rather than full marginal-model perplexity. Their printed precision
limits retrospective aggregate precision.

See `existing_audit.jsonl` and `manifest.json` for numerical results and selection.

## New paired comparison

- Outer clusters: 61 (small), 24 (middle size), and 14 (larger), chosen by training
  sample count among completed checkpoints, without selecting by test improvement.
- Original checkpoint: `pos50_token800_indep200_init2_final4_abl_sent200_tok800`.
- Control: original cluster PC with fixed shared full-vocabulary token emissions;
  inner-head mixture priors fitted on training token likelihoods.
- Intervention: identical initialization, graph and fixed shared emission tables;
  update HCLT leaf distributions over token clusters and sum parameters using
  actual token evidence. No growing, splitting, pruning or head-specific phi.
- Matched additional-training control: same checkpoint, initial head priors,
  optimizer, random seed, maximum epochs, stopping split and token-based score,
  but optimize the likelihood of the original hard token-cluster IDs. This
  distinguishes token-objective adaptation from simply doing more EM.
- The numerical evidence for cluster value y at position i is
  `log(phi_i(actual_token | y))`; padding contributes zero log evidence for every y.
  Soft-evidence EM therefore maximizes token likelihood while keeping phi tied.
- Maximum 10 epochs; inertia 0.99; pseudocount 0.1; batch size 256; checkpoint
  patience 2, with epoch zero eligible. An improvement must exceed 0.0001 BPT.
- A fixed random half of the pre-existing validation rows selects the checkpoint.
  The other half provides the final paired comparison. This is an exploratory
  holdout within previously used validation data, not a new independent benchmark.
- Primary score: exact marginal over inner heads, conditioned on each selected
  outer cluster, divided by the number of non-padding tokens. No best-head oracle.
  This is a local conditional diagnostic, not whole-model perplexity.

## Checks

`test_evidence.py` enumerates a tiny full vocabulary (including unseen tokens),
checks normalization against independent frequency calculations, excludes padding
from fitting and treats it as missing evidence. Python syntax and shell syntax
are checked locally; Julia syntax is checked on Palma.

Each GPU run independently compares its soft-evidence likelihood with a Float64
CPU evaluation of the same ordinary PC DAG, checks that marginalizing all tokens
gives probability one, and verifies that node and edge counts never change.

## Reproduction

Remote experiment directory:

`/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/shared_token_em_20261018`

`submit.sh` invokes `run.jl` separately for each selected cluster. Evidence and
inference helpers are isolated from the existing pipeline. JSONL files record
source checkpoint SHA256, seeds, parameters, likelihood sums, token counts and
selected epochs. Existing unrelated held jobs are left untouched.

`TOKEN_EM_OBJECTIVE=cluster` selects the matched control; the default is `token`.

Final aggregation must use likelihood sums and token counts, with
`BPT = -sum(log_likelihood) / (log(2) * sum(tokens))` and
`PPL = exp(-sum(log_likelihood) / sum(tokens))`.
Do not average cluster perplexities. Keep full precision until presentation.
