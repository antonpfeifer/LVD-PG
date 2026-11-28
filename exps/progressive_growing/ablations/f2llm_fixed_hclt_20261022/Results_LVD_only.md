# F2LLM LVD without progressive growing

Global marginal validation PPL: 789.0244; BPT: 9.6239.

All 200 components and latent heads are marginalized. The outer mixture is fitted on the shared training rows. Checkpoint selection uses validation data; this is not an untouched test estimate.

PPL = exp(-sum(log p)/N_tokens); BPT = -sum(log p)/(N_tokens ln 2). Full precision is retained until display; four decimals, ties to even.
