# Requested experiment

Implement the second proposal discussed with the user on Palma: use the official NCM VQ-VAE, adapt it to an independent decoder compatible with exact PC token inference, train on the existing 8,000,000 Wikipedia training sentences and evaluate on the existing 2,000,000 held-out sentences. Preserve tokenization and sentence rows. Prefer global sentence and local token latents; other discrete latents are permitted. Report exact marginalized sentence likelihoods and token-normalized perplexity, not NCM reference-model generative perplexity. Do not use test data to select checkpoints. Keep existing user code, jobs, caches and checkpoints unchanged.

## Architecture

Use the pinned author VQVAE/encoder/EMA residual quantizer with scales [1,P] and codebook sizes [8,128]. Disable spatial residual convolutions. Replace decoder self-attention with a position-wise residual MLP using author components, retaining the decoder normalization and full-vocabulary output. Train the decoder under its independence constraint. The student is a sum of global-code-conditioned chain PCs, whose hidden states emit local VQ codes through the same frozen decoder table. Score by exact sums over every global code, hidden chain and local code. The PC is an HMM special case; original progressive growing is not part of this initial controlled implementation.

## Evaluation

Use supplied sentence lengths, with padding marginalized. Include first tokens and the full tokenizer vocabulary. Fit no parameters or selection decisions on held-out data. Store sentence log likelihoods and token counts. Fixed epoch budgets and synthetic/small training-only pilots precede the held-out evaluation.
