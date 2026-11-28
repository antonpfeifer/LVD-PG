# Frozen-model reconstruction diagnostics — 25 October 2026

User request: queue PALMA experiments testing whether cluster prediction is
effective while fixed token reconstruction limits density-estimation quality.

## Experiments

Use the saved original F2LLM sentence pipeline, K=800 token labels, S=200 fixed
outer sentence groups and the saved final inner heads. No models are trained,
no clustering is rerun, and all original scientific inputs are read-only.

1. **Cluster prediction control:** score the actual token-cluster labels under
   a normalized uniform mixture over every saved inner head, conditional on the
   supplied outer group. Compare with position-wise independent training-label
   frequencies, fixed pseudocount 0.1, and a uniform-label baseline.
2. **Reconstruction ceiling:** reproduce the original count-based emission
   distributions with alpha=1, empirical within-outer-group backoff, probability
   floor 1e-9, and renormalization. Compute the optimistic bound
   `U_z(x)=prod_valid_positions max_y p(x_i|y,z)`. On the complete model also
   compute `U(x)=max_z U_z(x)`. Any normalized latent prior with these emissions
   has `p(x_real)<=U(x)`. Its attainable token perplexity is therefore bounded
   below by `exp(-sum(log U)/sum(real_token_lengths))`. This diagnostic quantity
   is not a normalized language-model perplexity.

Also record reconstruction conditional on the supplied teacher-derived labels,
actual token likelihood marginalized uniformly over inner heads, and a direct
position-token frequency baseline. All conditional comparisons use the same
sentences, masks, and original token IDs. Full-model comparison reuses the
existing fully marginalized production scorer on exactly the same text rows.

## Matching and scope

The full sample is the existing 20,000-sentence matched benchmark at
`f2llm_positional_benchmark_20261023/test_indices.npy`. That benchmark excluded
exact duplicates of training, top-development and other evaluation sentences.
This is an already used historical validation pool, not a new untouched test
set. No document IDs or independent training-seed repetitions are available.
Both new diagnostics inherit identical source indices. The pilot reports only
the subset assigned to its four preselected completed outer groups (57, 18,
130, 4); it is not ranked as a full-data model result.

The four pilot groups were already selected by training-size quantiles in the
separate parameter-search setup, not by these diagnostic outcomes. This task
does not change that setup or its reserved confirmation data/automation.

The global oracle bound can assess the fixed-emission limitation but cannot
separate representation compression from emission estimation error. A good
bound is inconclusive about which remaining component causes poor likelihood.
Beating the cluster-frequency baseline supports a relative predictive gain,
not an unqualified claim that cluster modeling is excellent. Existing scores
such as 749.6, 34.8, or 43.40 are not reused as matched observations here.

## Numerical and provenance checks

- SHA256 hashes bind raw token arrays, outer assignments, evaluation indices,
  per-position token-label caches, saved circuits and configuration.
- Cache files newer than the fitted circuit fail visibly; the diagnostic never
  regenerates labels to conceal an identity mismatch.
- The JPC evaluator checks smoothness, decomposability, category ranges and
  all-missing evidence normalization. Tiny printed checkpoint normalization
  errors are corrected consistently in the independent Float64 reference.
- Sparse reconstruction avoids allocating a K-by-vocabulary-by-position tensor.
  Unit tests compare the sparse floor/renormalization and label maxima with an
  independently formed dense table, including empty labels and high token IDs.
- Real-data smoke compares selected emission rows with independent dense
  Float64 and legacy Float32 calculations, checks head likelihoods against the
  oracle bound, and masks padding in both numerator and denominator.
- Final aggregates use Python Decimal precision 60 with independent math.fsum
  checks. Only display values are rounded, using ties to even. Bootstrap
  intervals resample paired sentences and do not account for article dependence
  or training-seed variation.

## Queued workflow

Remote directory:
`/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/f2llm_reconstruction_diagnostics_20261025`.

1. CPU smoke and data preparation.
2. Pilot array, two simultaneous CPU workers, gated by smoke success.
3. Pilot report.
4. Full component array, at most two simultaneous CPU workers, gated by the
   pilot report and the existing production continuation job 47460093.
5. Full diagnostics report, requiring all 200 components and complete coverage
   of the fixed evaluation sample.
6. Global token-likelihood comparison, additionally waiting for the existing
   production scoring job 47432181. It verifies exact index and token equality.

Each worker requests 2 CPU cores and 8 GB RAM. No new GPU allocation is needed.
The full array reuses identical completed pilot outputs after verifying input
hashes. Results stay in this isolated directory and do not alter existing jobs.

`jobs.json` records scheduler IDs and dependencies. `pilot_report.md`,
`full_report.md` and `global_comparison.md` are produced automatically by their
queued report jobs. Per-sentence scores and component manifests are retained
under `components/`. There is no new scheduled chat follow-up or notification
automation associated with this experiment.
