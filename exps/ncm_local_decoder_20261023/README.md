# Independent NCM decoder with an exact chain PC

This experiment uses the official HazyResearch/NCM VQ-VAE at the revision in
`UPSTREAM.json`. The upstream files are unchanged. `model.py` constructs the
author model and replaces only its attention-based decoder block with an
independent residual MLP built from the author's LayerNorm and MLP components.
Spatial residual convolutions and learned resampling are disabled. Levels
`[1,50]` and separate codebooks provide one sentence code G and fifty local
token codes Y. Linear upsampling of a single global vector simply repeats it;
the finest level is already at token resolution. Thus a token's decoder can
depend only on G and its own Y, not on any other local code.

The student is a chain probabilistic circuit, i.e. a mixture over global codes
of hidden Markov chains. Each hidden state emits a local VQ code. The shared,
frozen local teacher decoder then emits a real token. This initial experiment
uses a fixed chain architecture rather than the original progressive-growing
structure learner. It implements the independent-decoder proposal and gives
exact global sentence likelihoods without any embedding lookup at evaluation.

Training stages:

1. Train the adapted author's VQ-VAE with token cross-entropy and its original
   residual VQ losses. All training sentences are used. Padding has no token
   reconstruction loss. The author's quantizer still sees padded latent slots.
2. Encode the training split once, then fit a global-code-conditioned chain PC
   on the hard training codes using forward/backward EM.
3. Keep the teacher decoder fixed, and update PC parameters with soft token
   evidence from the original training token IDs, marginalizing G, H, and Y.
4. Score every held-out sentence under the full marginal model. Never use an
   observed test cluster or an oracle/best head.

Input files are the existing `data_train.npy` and `data_test.npy` in
`exps/LVD_for_wikitext/data/data_wikitext/10M` on Palma. They contain the same
8M/2M rows and F2LLM token IDs as the existing transformer experiment. The full
tokenizer alphabet is retained; there is no shared OOV category. Sentence
lengths are supplied. Padding is missing evidence, so the reported density is
conditioned on length and does not include a length model.

No held-out test rows are used for model selection. Epoch budgets are fixed in
`config.json`. Smoke tests score a separate slice of training rows. The speed
pilot updates the same resumable full-training checkpoint and does not score
test data. The default training budget is provisional until the GPU pilot is
measured and any user resource constraint is incorporated.

Protocol exposure: the first throwaway smoke job 47460187 scored the first 128
held-out rows before the smoke evaluation was corrected to use training-only
rows (job 47460188). No settings or checkpoint were selected from either smoke
score. Both used a distinct tiny model, unrelated to the full-run checkpoint.
The full evaluation still covers all original held-out rows; this exposure is
recorded rather than describing the entire test set as previously unseen.

`result.json` records sums of natural sentence log likelihoods and real token
counts. The primary metric is

`PPL = exp(-sum(sentence_LL)/sum(nonpad_tokens))`.

Sentence LLs and token counts are also saved separately as NumPy arrays. Do not
average per-sentence perplexities. Display-only rounding uses Python's nearest,
ties-to-even behavior; raw results retain full precision.

Correctness tests independently enumerate all hidden/global/local paths in a
tiny model, verify normalization and missing evidence, check EM improvement
with a fixed decoder, and check decoder locality and upstream gradient flow.
Production evaluation additionally compares a small batch against a separate
CPU float64 log-domain implementation and checks all-missing normalization.

Remote root: `/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/ncm_local_decoder_20261023`.
Dependencies are installed under that directory's `deps/`, leaving the shared
Conda environment unchanged. `submit.sh` requests a single GPU and checkpoints
teacher training; PC epochs restart without applying partial sufficient stats.
Original jobs, artifacts, and sources are not modified.
