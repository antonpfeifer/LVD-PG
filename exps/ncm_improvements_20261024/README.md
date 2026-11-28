# Bounded perplexity improvement suite

The user requested Palma jobs to test the proposed improvements and chose **a bounded suite with development screening**. Every change receives a separate development experiment. Beneficial changes are combined and screened once more; the strongest individual or combined model then receives a full original 8M fit and original 2M evaluation. This is not a factorial sweep and does not test-score every candidate.

| Trial | Change against the new screening control |
| --- | --- |
| baseline | Same frozen teacher, reconstructed VQ features, hard assignments, three epochs/stage |
| soft_em | Joint posterior responsibilities over global state, head and local latent states; all parameters updated |
| longer_training | Up to eight epochs/stage, development stopping with patience two |
| prequant_features | Contextual encoder representations before vector quantization for clustering/growing |
| diverse_trees | Balanced/chain topologies for new heads, retaining existing row sharing on unchanged edges |
| more_heads | Grow up to six heads per active global state |
| continued_teacher_control | Two further unmasked teacher epochs from the original checkpoint |
| padding_teacher | Equal continuation with padding masked in attention, global pooling, local EMA, and VQ loss |
| larger_codebook | Expand local teacher codes to 256 and continue equally; student uses the same 256 states |
| combined | Combine individually beneficial changes, then compare with the strongest individual trial |

The original NCM teacher code remains the implementation source (upstream commit `c70274273f489abc73832b2b98584a8483b6b203`). The padding experiment adds a scoped two-scale adapter using the author's codebooks, distance function, EMA buffers, restart function and straight-through estimator. It does not modify the original experiment. Decoder scopes remain independent `p(X_i|G,Y_i)` in teacher and student; emissions stay shared across positions and heads. Additional heads change the latent prior only.

One uniform random selection from the original training array provides 20,000 development rows and 200,000 disjoint screening-fit rows. Student screening starts fresh from teacher initialization, not from the old 8M-trained student. Teacher continuation screening excludes development IDs. The original teacher has already seen all original training rows, so all teacher branches inherit that exposure; the development split is not a completely unseen teacher benchmark. Every teacher branch uses the same fixed continuation duration of two additional epochs. Teacher reconstruction is diagnostic; student full-model marginal development likelihood selects the branch. Student longer-training stopping uses within-group development likelihood, and its final model is compared by full mixture likelihood. The previous test PPL is not a selection criterion.

Selected production budgets are frozen before all-8M fitting and any new original-test scoring. A soft-only production winner may explicitly warm-start from the previously verified 8M-trained student; this transfer is recorded as a parent artifact and does not masquerade as a fresh validation fit. Other selected configurations refit the student on all 8M. Continued production teachers start from the same original teacher and run their selected extra epoch budget on all 8M. The historical original teacher smoke scored 128 original test rows without model selection; that exposure remains disclosed.

All EM loops include final partial batches. Partial checkpoints retain immutable parameters, exact accumulated statistics, next-row offsets, and stochastic state. Teacher and student checkpoints bind configuration, source identity and input artifacts; code changes cannot silently resume them. Development candidates, frozen settings, final checkpoints, dataset hashes and per-sentence evidence are retained.

The final score is `PPL = exp(-sum(sentence_LL)/sum(nonpad_tokens))`, with all global/head/local latent assignments summed and padding marginalized. It uses the existing tokenizer and supplied lengths at 50 positions, without a separate sentence-length model. Python and Decimal independently check aggregate arithmetic; CPU log-domain replay checks GPU inference. Final reporting additionally requires successful Slurm accounting and complete 8M/2M counts.

Each phase waits for the preceding phase: source split → original teacher features → student screens → soft EM → teacher continuations → teacher screens → combination screen → production. Arrays run with concurrency two, so the suite uses at most two GPUs at once. Queued array/continuation/combination jobs use `gpu4090`, avoiding the express GPU QoS limit of four submitted tasks. The original feature job already runs on `gpuexpress-zen4`. Screening jobs have a 12-hour limit; production is a single GPU job with a 24-hour limit. Compatible checkpoints allow interrupted stages to resume. Job IDs and dependencies are saved in `jobs.json`. Only this experiment's jobs may be resumed or replaced. Prior jobs, code, caches, checkpoints and reports stay unchanged.

Remote root: `/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/ncm_improvements_20261024`.

## Accepted Palma jobs

| Stage | Slurm ID |
| --- | --- |
| prepare | `47465958` |
| original_features | `47465959` |
| student_screens | `47465998` |
| soft_screen | `47465999` |
| teacher_continuations | `47466000` |
| teacher_screens | `47466001` |
| combination_screen | `47466002` |
| production | `47466003` |

At launch verification, preparation and original feature extraction completed successfully; baseline and longer-training screens were running. Remaining stages were pending on their recorded dependencies. Completion heartbeat: `finish-ncm-improvement-suite` (quiet during normal progress). No new full-model test result was available at launch.

Production replacement: `47488902` resumes `47466003` after a verified scratch-quota recovery. See `StorageRecovery.md`; selected models and the original resume checkpoint remain on Palma, while the documented redundant screen intermediates are retained in a verified local lossless archive. `jobs.json` is authoritative for monitoring.

## Verified completion

Final full-model PPL **923.8**, independently checked on all original 2M test sentences after full 8M fitting. Final scoring job `47488902` completed with exit `0:0`. See `Results.md` for the development matrix, selected architecture, protocol limits, hashes and recovery history.
