# Reconstruction diagnostics — full

Evaluated 20000 matched validation-pool sentences from 200 outer components. Token and cluster diagnostics use identical sentence indices, native token IDs, and non-padding positions.

| Diagnostic | Bits per real position | Perplexity units |
|---|---:|---:|
| cluster_model | 6.8242 | 113.31 |
| cluster_frequency | 8.0451 | 264.12 |
| cluster_uniform | 9.6439 | 800.00 |
| token_model | 9.6164 | 784.90 |
| direct_token_frequency | 10.4482 | 1397.06 |
| oracle_assigned | 3.9621 | 15.59 |
| reconstruction_assigned_labels | 7.7392 | 213.67 |

Cluster PC and frequency baseline score the same cluster-label target. Token scores are a separate target; their numerical scale cannot be compared directly to cluster scores.

Cluster-model gain over the independent label-frequency baseline: 1.220860 BPT. Paired sentence-bootstrap interval: [1.2109107258198217, 1.2307748360934532].

The supplied-label reconstruction score uses teacher-derived labels from the complete sentence and is an oracle conditional diagnostic. The best-label reconstruction bound allows even more favorable labels. Neither is a language-model perplexity.

The all-outer-component reconstruction bound is 10.13 in perplexity units. This is a lower bound on attainable token perplexity with these fixed emissions and any normalized prior over the existing latent states.

The full normalized production-model comparison is saved separately after its existing scoring job completes. No reference-transformer comparison is inferred from unmatched historical scores.
