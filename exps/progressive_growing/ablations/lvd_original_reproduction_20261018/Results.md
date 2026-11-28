# Original LVD WikiText-2/BERT reproduction: completed results

Completed on Palma; both final sweep jobs, `47345000` (random) and `47345001`
(BERT LVD), ended with exit code 0. All six published state sizes finished in both
arms. The full annotations cover every training window and passed range/shape,
center-finiteness and hash validation.

The reconstructed BERT-initialized HMM has lower final test perplexity at 5
of the six matched sizes, but the gains shrink with size. At the largest size it
is slightly worse: **213.92 versus 213.71**.
This experiment does not establish superiority over the current sentence LVD-PG
pipeline and does not reproduce a strong scaling advantage from BERT initialization.

## Primary result: final epoch of the fixed paper schedule

Lower perplexity is better. Positive reduction favors BERT; negative reduction
means BERT is worse. No model size or stopping protocol was selected using test
performance.

| States per hidden position | Random initialization | BERT LVD initialization | PPL reduction from BERT |
|---|---:|---:|---:|
| 128 | 284.28 | 275.76 | 3.00% |
| 256 | 250.03 | 245.54 | 1.80% |
| 512 | 228.16 | 225.14 | 1.32% |
| 750 | 220.08 | 218.95 | 0.51% |
| 1024 | 216.08 | 215.54 | 0.25% |
| 1250 | 213.71 | 213.92 | -0.10% |

The benefit is 3.00% at the smallest size and
does not persist at the largest size. Both arms improve as capacity grows.
With one seed, these point estimates do not establish the reliability of small
differences across repeated training runs.

## What was reproduced

The model is a non-homogeneous HMM: 32 observed word positions and 32 hidden
positions, with different categorical emission and transition tables at each
position. There is no progressive growing or sentence-topic partition.

Canonical WikiText-2 provides the original train/validation/test splits. The
verified vocabulary is 33,278 words, all present in training. Every 32-word
sliding window is used within its own split: 2,088,597 training windows, 217,615
validation windows and 245,538 test windows. No padding, cross-split windows or
discarding long sentences enters this benchmark.

For each hidden position, BERT represents that window's corresponding suffix.
Training-only independent k-means labels initialize the entire hidden sequence;
complete-data counts initialize the HMM. Both arms then use genuine marginal
observed-word EM with the same full vocabulary, batch size 1024, smoothing,
seed and fixed schedule. The published schedule is 20 epochs at EM mixing
coefficient 0.1 below 750 states, otherwise 30, followed by five epochs at 0.01.
Held-out scoring never uses BERT assignments.

## Interpretation for the current sentence LVD-PG setup

**There is no measured basis here for saying the original HMM is better than
the current system.** The current pipeline uses Wikipedia text, other token
vocabularies, sentence filtering/padding, outer sentence clusters, inner token
features and progressive growing. Its existing diagnostic scores also do not
match this conditional next-word metric. Comparing their raw perplexities would
mix different prediction tasks.

The original construction remains a useful controlled baseline. It tests
supervision aligned with each latent state's suffix scope and returns to the
actual marginal word objective after initialization. A global sentence label
does not supply those same full hidden-state assignments. The current pipeline
already has inner token features; these differ from teacher labels for every
hidden chain state.

The most defensible transfer to the current model is to test the likelihood of
actual tokens and scope-aligned internal supervision while holding the dataset,
tokenization and evaluation fixed. The project's separate fixed-structure
token-EM ablation already addresses the objective mismatch locally. This
reproduction provides no evidence that removing progressive growing itself
improves language modeling.

## Reconstruction limits

No original language implementation was recovered from the official repository,
including its public history. The paper leaves BERT checkpoint, pooling,
word alignment, smoothing, batch size, seed and clustering details unspecified.
The choices here are explicit: pinned `google-bert/bert-base-uncased`, independent
suffix encoding, mean pooling of final subword states, and sampled centroid
fitting with all training windows assigned afterward. One k-means run uses
20 iterations and at most 256 training vectors per state. These choices may
explain a different scaling pattern; this is a documented reconstruction, not
an exact recovered implementation.

Mixed-precision BERT features are stored in Float16; pooling, clustering and the
HMM use Float32 with TF32 disabled. Unicode-only suffixes that BERT normalizes
to empty use its explicit teacher `[UNK]` representation; the original benchmark
words and counts remain unchanged. This fix was verified on the actual failing
GPU batch. Checkpoint serialization's CPU-storage retention was independently
reproduced and fixed without changing the numerical training procedure.

## Formula, checks and rounding

For each held-out window, `ell = log p(x1,...,x32) - log p(x1,...,x31)` with all
hidden states marginalized. `PPL = exp(-sum(ell)/N)`; `N = 245538` test targets.
The first 31 words of each split serve only as context. The conditional
interpretation follows the paper's stated 31-word context; its original
evaluation code is unavailable.

`reduction_percent = 100*(1-PPL_BERT/PPL_random)` compares equal state counts,
data, token units and training schedules. Raw JSON retains precision. Tables
round only final PPL and percentage values to two decimal places, to nearest
with ties to even. Every primary and secondary PPL was independently recomputed
from saved likelihood sums with Decimal precision 60 and checked against both
Float64 exponential calculations and the training-time Decimal checks.

Exhaustive small-model enumeration independently verifies normalization,
conditional likelihood and EM updates. Tests passed on CPU and GPU; a real
full-vocabulary model's GPU likelihood also matched a Float64 CPU implementation.
All twelve final runs share the same recorded HMM implementation hash.

## Secondary result: validation-selected checkpoint

This protocol is recorded separately and does not replace the primary fixed
schedule after inspecting test results. Epoch zero was eligible; only validation
conditional perplexity selected these checkpoints.

| States | Random test PPL | BERT test PPL | Selected epoch: random / BERT |
|---|---:|---:|---:|
| 128 | 284.28 | 275.76 | 25 / 25 |
| 256 | 250.03 | 245.54 | 25 / 25 |
| 512 | 228.16 | 225.14 | 25 / 25 |
| 750 | 221.49 | 220.78 | 34 / 34 |
| 1024 | 217.07 | 215.54 | 34 / 35 |
| 1250 | 215.08 | 215.58 | 34 / 34 |

## Sources and records

- [Original LVD paper](https://arxiv.org/pdf/2210.04398v2), Section 2, Figure 2,
  Appendices B.1 and C. The stronger scaling claim is the paper's finding, not a
  conclusion reproduced by the present numbers.
- `paper_protocol.md`: primary-source audit and settings omitted by the paper.
- `README.md`: complete protocol, declared choices and repair history.
- `comparison.json` and `verified_metrics.json`: complete paired results and
  independently recalculated numerical values.
- `results/*/final.json`: final and validation-selected scores, settings, data
  provenance and source hashes; `progress.jsonl` records every completed epoch.
- `annotation_validation.json`: complete-label coverage and array hashes.
- `jobs.json` and the two final sweep logs: preserved attempts and successful
  completion. Existing unrelated user jobs, datasets and checkpoints were unchanged.
