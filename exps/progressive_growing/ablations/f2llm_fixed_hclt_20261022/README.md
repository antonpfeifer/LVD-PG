# Fixed HCLT experiments using the F2LLM K=800 / S=200 reference

Reference: original PALMA job **47281817**, task
`pos50_token800_indep200_init2_final4_abl_sent200_tok800`.
Its current continuation is **47427878**; its top-level job is **47427879**.
The earlier continuation 47427710 failed because its FAISS GPU build did not
support H200; the active continuation uses CPU FAISS and GPU PC training.

The reference files are read only. All new outputs go into the isolated remote
directory `/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/f2llm_fixed_hclt_20261022`.
The local `reference/` directory contains source snapshots, not modified production code.

## Submitted PALMA jobs

| Stage | Job |
| --- | --- |
| GPU smoke checks, completed successfully | 47428955 |
| Raw-token topology for the teacher-free HCLT | 47429673 |
| LVD without progressive growing, all sentence groups | 47429674 |
| Teacher-free HCLT, three random starts | 47429675 |
| Global marginal LVD evaluation | 47429676 |
| Final comparison report | 47429677 |

Submission verified on 22 October 2026. LVD training had started; random
restarts were waiting for scheduling priority. These are submitted experiments,
not completed full-data results. Both GPU smoke arms passed CPU/GPU likelihood
agreement, full marginal normalization, a real EM update and topology checks.
`verification.json` retains the audited evidence. The two earlier smoke attempts
failed at data conversion before training; the successful retry fixed those
issues. Existing experiments were not modified or cancelled.

## Exact data identity

Teacher/tokenizer: `codefuse-ai/F2LLM-4B`. Native vocabulary: 151,643 IDs.
Padding ID: 151643, outside the native vocabulary.
Reference data: `exps/LVD_for_wikitext/data/data_wikitext/10M`.
Training and validation contain 8,000,000 and 2,000,000 sentence rows respectively,
with at most 50 positions per row. These are verified source inputs, not estimates.
`data_inventory.json` records shapes and SHA256 checksums of the exact files.
The file named `data_test.npy` serves as the existing validation split; no new
independent test set is claimed.

## LVD only, no progressive growing

Keep the exact 200 sentence-group assignments and training token annotations
(800 categories per position, capped by group size for tiny groups).
Existing reference token annotation caches are reused and hashed. Missing
annotations are fitted with the same teacher features and clustering helper on
training rows only, with outputs isolated in this experiment.

Initialize four heads immediately, rather than growing from two to four. Use
16 HCLT hidden states, batch size 256, pseudocount 0.1 and emission alpha 1.
Train the fixed PC on teacher labels for 50 epochs, then collapse its label
emissions into full-vocabulary token leaves and fine-tune actual marginal token
likelihood for at most 50 epochs. Head assignments are hidden during this
fine-tuning. No splitting, growing, pruning, or reclustering occurs.

This follows the original LVD paper's augmented-data initialization followed by
optimization of the marginal observed-data objective. The factorization used to
collapse a leaf is `p(x | h) = sum_y p(y | h) phi(x | y)`; the transformation
preserves the initialized token distribution exactly up to floating-point error.
The later native-token optimization updates that equivalent HCLT directly.
Source: [Liu, Zhang and Van den Broeck, ICLR 2023, Sections 3-4](https://arxiv.org/abs/2210.04398).

Save every component as an ordinary native-token PC. Score every sampled
sentence under every outer component, and fit a normalized outer mixture on
20,000 sampled training sentences. This marginalizes outer groups at inference;
held-out teacher embeddings never route examples.

## Fully teacher-free random HCLT

The user explicitly selected removal of **all** teacher grouping. Train one
fixed HCLT directly on the complete original token training set. No sentence
group labels, token-cluster targets, teacher embeddings, distilled emissions,
or trained reference PCs are used.

Use a larger HCLT with 128 hidden states and three independent random starts
(20261022, 20262022, 20263022). Initial categorical, root and transition
probabilities are independently random and strictly positive. The tree topology
is a maximum spanning tree of empirical mutual information between raw token
positions, using a fixed random sample of 200,000 training sentences. Padding
is excluded from pairwise token counts. No teacher features enter structure
learning. Sparse counts avoid allocating a vocabulary-squared table.

Each restart trains for at most 50 epochs on actual token likelihood with
validation checkpoint selection. This is a stronger practical baseline than
using the reference's 16 states for a single whole-corpus HCLT. Its capacity and
architecture differ from the 200-component LVD model, so this comparison does
not isolate the effect of initialization alone.

## Selection, scores and checks

Native-token EM uses batch size 256, pseudocount 0.1, and an inertia schedule
from 0.9 to 0.99. Checkpoint selection uses improvement greater than 0.0001
bits/token, patience five epochs, with epoch zero eligible. Random runs monitor
the same 5,000 shuffled validation sentences used for the global LVD score,
with the reference Julia sampling algorithm and seed zero. Each LVD component
monitors its existing validation subset; a component with no validation rows
uses a documented training monitor. Seed selection uses validation only.

Primary score is the log likelihood of original token IDs, marginalizing all
latent states, heads and (for LVD) outer groups. For likelihood sum L and real
token count N: `BPT = -L/(N ln 2)`, `PPL = exp(-L/N)`. Padding is missing evidence
and contributes neither likelihood nor token count. No cluster-label PPL or
best-head routing is used for the final comparison. Retain full floating-point
precision in JSON; round only displayed results, ties to even.

`check_data.py` independently checks emission counts, normalization, unseen
tokens, padding and the label-to-token marginalization identity. GPU checks
compare native-token likelihoods against an independent Float64 CPU DAG
evaluation, check that marginalizing every token gives probability one, and
assert that topology is unchanged during EM. Full training is gated by a small
GPU smoke job. Python, Julia and shell source syntax is checked before launch.

`jobs.json` records the smoke, raw topology, LVD training, random restarts,
global evidence and report jobs. Downstream work requires successful
prerequisites. Failed components cannot silently disappear from the score.
Native-token training saves best and last checkpoints plus epoch state for
resumption. `results.json` and the final `DONE` appear only after all required
components and random restarts complete.

The shared validation set selects checkpoints and seeds. Final reported values
are validation diagnostics, not untouched test performance.
