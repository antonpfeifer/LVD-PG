# Reconstruction diagnostics — pilot

Evaluated 417 matched validation-pool sentences from 4 outer components. Token and cluster diagnostics use identical sentence indices, native token IDs, and non-padding positions.

| Diagnostic | Bits per real position | Perplexity units |
|---|---:|---:|
| cluster_model | 6.9426 | 123.01 |
| cluster_frequency | 8.2174 | 297.63 |
| cluster_uniform | 9.6439 | 800.00 |
| token_model | 9.2010 | 588.56 |
| direct_token_frequency | 10.0417 | 1054.07 |
| oracle_assigned | 3.5701 | 11.88 |
| reconstruction_assigned_labels | 7.0670 | 134.08 |

Cluster PC and frequency baseline score the same cluster-label target. Token scores are a separate target; their numerical scale cannot be compared directly to cluster scores.

Cluster-model gain over the independent label-frequency baseline: 1.274801 BPT. Paired sentence-bootstrap interval: [1.2095861070095286, 1.3418296730279264].

The supplied-label reconstruction score uses teacher-derived labels from the complete sentence and is an oracle conditional diagnostic. The best-label reconstruction bound allows even more favorable labels. Neither is a language-model perplexity.

This pilot reports only paired diagnostics within the selected outer components. It makes no claim about a bound for the complete global model.

The full normalized production-model comparison is saved separately after its existing scoring job completes. No reference-transformer comparison is inferred from unmatched historical scores.
