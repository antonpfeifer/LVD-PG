# Full token-ID progressive-growing reference

Identical documents, token streams, tokenizer and token budgets in all arms. Primary scores marginalize all trained heads and require no BERT at inference.

| Arm | Test bits/token | Test perplexity | Dev-selected unigram mixture |
|---|---:|---:|---:|
| chunk32 | 10.780268 | 1758.67 | 0.01 |
| sentence | 10.639696 | 1595.39 | 0.03 |
| length_control | 10.865571 | 1865.79 | 0.03 |

BPT = −Σ ln(p)/(N ln 2); PPL = exp(−Σ ln(p)/N). Numbers rounded to nearest at the displayed decimal places. Padding is marginalized and excluded from N.

| Paired raw comparison A − B | Δ bits/token | 95% document-bootstrap interval |
|---|---:|---|
| chunk32 − sentence | 0.140572 | [0.124214, 0.152675] |
| chunk32 − length_control | -0.085303 | [-0.090490, -0.081457] |
| sentence − length_control | -0.225875 | [-0.235448, -0.214266] |

Positive Δ means A is worse. Intervals use 5,000 paired document resamples and linear percentile interpolation.

These are likelihoods conditional on supplied segment lengths, not a complete code for unsegmented raw text. The length-matched random-boundary arm is therefore essential for interpreting a sentence benefit.

The three restarts vary only the top model. Full low-level training-seed variance remains unmeasured.
