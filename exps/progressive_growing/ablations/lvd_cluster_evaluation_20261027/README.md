# Non-PG LVD on held-out token-cluster labels

This is a read-only evaluation of the saved **cluster-space** LVD checkpoints,
before token reconstruction and native-token fine-tuning. Final raw-token
checkpoints cannot be scored by treating cluster IDs as vocabulary IDs.

Two fixed cohorts are scored: the existing 20,000 matched diagnostic rows and
the 5,000 rows of the completed LVD native-token validation score. Both come
from the historical validation pool. The teacher outer sentence group is
supplied, every saved inner head is marginalized, and padding is marginalized
and excluded from the denominator. No model or cluster center is refitted.

Primary head mixing is uniform, matching the existing PG cluster diagnostics.
A second LVD score uses the training head frequencies plus pseudocount 0.1,
matching the initial mixture used before native fine-tuning. Baselines are
position-wise independent training-label frequencies (pseudocount 0.1) and
uniform labels. Cluster-label and native-token perplexities score different
targets and are not directly comparable.

LVD labels are bound to each component's saved provenance. Original cache
SHA256 values must match; where LVD originally fitted and saved its own
centroids, held-out assignments use those exact saved centroids. PG is scored
only after its low-level production finishes. Training and held-out labels
are compared position by position; paired PG/LVD contrasts include only
identical mappings. Changed mappings remain descriptive own-label scores.

The independent Float64 circuit evaluator checks smoothness, decomposability,
category ranges, finite scores and all-missing normalization. A tiny model
with independently enumerated probabilities tests plain/gzip loading,
head marginalization, missing positions and aggregate metrics.

PPL = exp(-sum(log likelihood)/nonpadding positions).
BPT = -sum(log likelihood)/(nonpadding positions * ln(2)).
Python Decimal precision 60 and math.fsum cross-check aggregation. Display
rounding is nearest, ties to even, after all intermediate calculations.

Jobs and source hashes are recorded in jobs.json. Existing source data,
models, annotations and running jobs are not modified.

The initial per-component array was replaced with one eight-CPU batch using
four persistent workers, preserving finished scores and avoiding scheduler
startup overhead. The LVD report runs after this batch; the PG comparison
waits for both the LVD batch and existing production low-level job 47488973.
Per-sentence aggregate arrays are exported for an independent local check.
