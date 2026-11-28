# Original LVD WikiText/BERT protocol and reproduction limits

Research date: 2026-10-18. The synced PDFs in `sources/` were read only. This note distinguishes paper facts, external implementation conventions, and choices that the reproduction must declare.

## Primary sources

1. Liu, Zhang, Van den Broeck, *Scaling Up Probabilistic Circuits by Latent Variable Distillation*, ICLR 2023, Section 2, Figure 2, Appendix B.1 and Appendix C. [Paper v2](https://arxiv.org/pdf/2210.04398v2); local source `sources/2210.04398v2(1).pdf`. This is the original LVD method, despite this PDF version being revised in December 2024.
2. [Official original code URL](https://github.com/UCLA-StarAI/LVD). A follow-up audit covered its complete GitHub-listed commit history, branches, tags and releases, not only its current tree. Both listed commits contain only README.md (details below); no original HMM implementation was recovered. The current README points to [liebenxj/LVD-PG](https://github.com/liebenxj/LVD-PG), which identifies itself as the ICML 2023 implementation and whose public `exps` tree contains image experiments. This redirect is **not evidence that the present LVD-PG language code implements the original HMM experiment**.
3. [PyTorch official word-language-model preprocessing](https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data.py). This is an external benchmark convention, not original LVD source: whitespace words, add `<eos>` at every line, including blank lines, then concatenate; vocabulary dictionary is extended in order across train, valid and test. The corresponding reference text files are under [data/wikitext-2](https://github.com/pytorch/examples/tree/main/word_language_model/data/wikitext-2).
4. [Salesforce WikiText dataset card](https://huggingface.co/datasets/Salesforce/wikitext). The non-raw `wikitext-2-v1` variant is for word-level modeling and already replaces out-of-vocabulary words by `<unk>`; the raw variant does not. The data preserve case and punctuation.
5. Liu et al., *Understanding the Distillation Process from Deep Generative Models to Tractable Probabilistic Circuits*, ICML 2023, Sections 3–4; local source `sources/liu23x.pdf`; [official code](https://github.com/liebenxj/LVD-PG). This is the later PG method. Its claims concern image experiments and do not prove superiority or inferiority of a new sentence-annotated language pipeline.

## What the original experiment actually is

The language experiment is a **non-homogeneous HMM**, used as an illustrative TPM/PC. It is not the paper's image patch HCLT construction and does not progressively grow or prune a structure. There are 32 observed word variables and 32 hidden variables in a chain. Emission and transition distributions are different at every position: no sharing across positions. The paper's observed vocabulary is **33,278 words**, and the corpus is WikiText-2, roughly two million training tokens. Those are paper-reported inputs, not counts obtained from the current reproduction.

Construct each split independently: concatenate that split's tokens into one sequence and collect **every subsequence of length 32**, i.e. overlapping windows with stride one. No cross-split windows are permitted. The explicit intended prediction uses the previous 31 tokens as context. The paper does not say to keep only sentence-boundary-aligned sequences, to pad to 50 tokens, or to discard long sentences. [Source 1, Section 2.]

A forward factorization of this model family is

`p(x,z) = pi[z1] * prod_{i=2..32} A_i[z_{i-1},z_i] * prod_{i=1..32} B_i[z_i,x_i]`.

This is a mathematical specification inferred from the stated non-homogeneous HMM, rather than a recovered original implementation.

## Annotation and initialization

For each position `i`, construct a BERT representation corresponding to the suffix `X_i,...,X_32`. Figure 2 illustrates `i=30` using `X_30 X_31 X_32`, with one **768-dimensional vector per example**. Independently cluster that position's training representations by K-means into `h` groups, assigning `z_i` the cluster index. Repeat independently for all 32 positions. Each window therefore receives a whole hidden-state sequence, not a single global sentence topic. [Source 1, Section 2 and Figure 2.]

Optimize complete-data log likelihood `sum_n log p(x_n,z_n)` using the closed-form HMM count estimates. Then discard the observed status of the teacher labels and run ordinary EM on `sum_n log sum_z p(x_n,z)` to refine the same model parameters. Teacher labels guide training initialization; they are not needed to evaluate held-out text. [Source 1, Section 2.]

For an implementation, complete-data counts define the normalized initial prior, adjacent-state transition rows and state-to-word emission rows. Smoothing absent counts or unused states is a declared implementation choice: the paper does not give its pseudocount. Use exactly the same full-vocabulary support and smoothing for the random control's subsequent EM.

### What is not specified and must be recorded

The paper names BERT and shows width 768, but **does not specify a checkpoint name**, tokenizer configuration, hidden layer, pooling operation, whether suffixes are re-encoded independently or pooled from full-window contextual states, special-token treatment, handling of word-to-WordPiece alignment, seed, K-means initialization/restarts/iterations, mini-batch size, pseudocount, empty-state behavior, or the exact WikiText `<eos>`/vocabulary construction. A 768-dimensional feature alone does not uniquely identify BERT-base-uncased.

Thus `google-bert/bert-base-uncased` with independently re-encoded suffixes and final-layer mean pooling is a reasonable explicit reconstruction, but **not an exact recovered paper configuration**. Pooling suffix positions from an all-window BERT pass is another reasonable reconstruction and has left-context information; it must not silently be described as the uniquely original method. BERT's WordPiece IDs should be internal to feature extraction; replacing the HMM's word vocabulary with WordPiece IDs changes the benchmark.

The PyTorch convention in source 3 is a practical way to reproduce a standard WikiText-2 word stream. The claimed 33,278 vocabulary must be verified against actual downloaded files. Training-only and all-split vocabulary counts should both be recorded; using a benchmark-provided lexical vocabulary is distinct from fitting emissions or clusters on validation/test observations. Never fit probabilities or representations' cluster centers using validation/test data.

## Paper training schedule

| Hidden states h | Mini-batch EM phase 1 | Phase 2 |
|---|---|---|
| 128, 256, 512 | 20 epochs, learning rate 0.1 | 5 epochs, learning rate 0.01 |
| 750, 1024, 1250 | 30 epochs, learning rate 0.1 | 5 epochs, learning rate 0.01 |

The same schedule applies to the LVD-initialized and random-initialized HMMs. The appendix says epochs were chosen for convergence. Its mini-batch update is `theta_next = alpha * theta_EM_batch + (1-alpha) * theta_old`. Therefore paper learning rate 0.1 corresponds to inertia 0.9, and paper learning rate 0.01 to inertia 0.99. Do not accidentally use an optimizer's gradient learning rate as an EM mixing coefficient. [Source 1, Appendix B.1 and C.]

The main reported WikiText result is the **test perplexity curve** in Figure 1, across the six hidden-state sizes. The text reports that random initialization plateaus as size increases and LVD continues improving. It does not give a table of exact WikiText perplexities; this note does not claim graph-digitized exact values.

## Evaluation: distinguish two different measures

For each sliding test window, the paper's described next-token prediction should be evaluated by

`ell_n = log p(x_n[1:32]) - log p(x_n[1:31])`,

where the missing final observation is marginalized in the denominator and all hidden states are marginalized in both terms. Then

`PPL_31context = exp(-sum_n ell_n / N_windows)`.

This formula follows from the paper's explicit context statement; its numerical evaluation code is unavailable. Record this as the intended conditional interpretation, not a recovered source-code formula.

A useful secondary measure is

`BPT_joint = -sum_n log p(x_n[1:32]) / (32*N_windows*ln(2))`,

`PPL_joint = exp(-sum_n log p(x_n[1:32]) / (32*N_windows))`.

The joint-per-token measure averages positions with different effective context lengths. It is **not equal** to next-token perplexity with 31-token context. It cannot be compared directly to historical sentence scores that condition on embedding-based component assignments, or to scores based on a different tokenizer. Conditional probabilities must sum to one over the complete observed vocabulary. Evaluation must not select a component from the held-out BERT representation.

## What this can improve relative to the current sentence pipeline

These are mechanistic hypotheses and design advantages, not measured superiority:

- **Latent scope alignment:** each chain state summarizes a particular suffix, matching its role in a chain model. A single outer sentence label summarizes an entire sentence and may emphasize topic rather than the position-specific state required to explain adjacent word dependencies.
- **Dense supervision:** all 32 hidden states receive a position-specific teacher label, giving a complete-data optimum for initialization. Sentence partitioning alone does not reveal all latent states inside each sub-PC.
- **A direct token objective:** the original pipeline returns to true observed-word marginal likelihood after initialization. Existing experiments that optimize token-cluster IDs can leave a mismatch with actual token likelihood. The project's separate fixed-structure token-EM experiment already suggests this issue matters; it does not identify a special HMM advantage.
- **A standard benchmark and honest held-out likelihood:** a canonical WikiText-2 stream with full vocabulary and no padding gives a clearer language modeling benchmark. Existing Wikipedia sentence selection, word/WordPiece units, restricted support, and cluster-conditioned scores change the task.
- **A simpler diagnostic baseline:** fixed HMM structure and a same-size random control isolate what teacher initialization contributes. Removing PG reduces moving parts, but removes its potential to repair one-shot clustering, so performance need not improve.

The later PG paper explicitly motivates its method by information loss from one-shot discretization and introduces PC feedback for reclustering. It therefore offers no basis for claiming that omitting PG is intrinsically better. The original paper compares LVD against random initialization **within the same HMM family**, not against the user's current sentence LVD-PG system. A cross-system claim requires the same corpus split, word vocabulary/token unit, prediction context, evaluation marginalization and roughly controlled compute/capacity. [Sources 1 and 5.]

Existing local evidence: `analysis/sentence_vs_chunk_20261018/Vergleich.md` identifies historical ModernBERT sentence/chunk comparisons as confounded by different texts, lengths and assignments. `analysis/shared_token_em_20261018/Auswertung.md` isolates true-token EM within selected existing structures. Neither proves that the original HMM is better than the full current pipeline.

## Dense model sizing (derived, Python verified)

Assume 32 positions, vocabulary V=33,278, h states, Float32 parameters. Allocated normalized-table slots are `32*h*V + 31*h*h + h`; independent degrees of freedom are `(h-1) + 31*h*(h-1) + 32*h*(V-1)`. Parameter-only decimal GB is `4*slots/10^9`; it excludes EM accumulators, copies, features and activations.

| h | table slots | Float32 parameter GB (exact) |
|---:|---:|---:|
| 128 | 136814720 | 0.54725888 |
| 256 | 274645248 | 1.098580992 |
| 512 | 553353728 | 2.213414912 |
| 750 | 816110250 | 3.264441 |
| 1024 | 1122960384 | 4.491841536 |
| 1250 | 1379558750 | 5.518235 |

Computed using bundled Python and `decimal.Decimal`. Exact integer/decimal arithmetic; no rounding in this table. Large models' main practical obstacle can be matrix computation and repeated EM updates rather than parameter storage alone.


## Follow-up audit: historical code and original preprint

The [GitHub commits API](https://api.github.com/repos/UCLA-StarAI/LVD/commits) returned exactly two commits on the research date. Recursive tree queries are non-truncated:

- [Initial commit c37f6e35033c50bc0ab00422c1ebd393691d16d8](https://github.com/UCLA-StarAI/LVD/commit/c37f6e35033c50bc0ab00422c1ebd393691d16d8), February 28, 2023: [tree 401ae087171318aab2fd2dbaedc94d6a3f61af0f](https://api.github.com/repos/UCLA-StarAI/LVD/git/trees/401ae087171318aab2fd2dbaedc94d6a3f61af0f?recursive=1), only `README.md`, five bytes, containing `# LVD`. This commit has no parent.
- [Update efc8a2ae4ed1d92edabee95f57554063a9da4b3f](https://github.com/UCLA-StarAI/LVD/commit/efc8a2ae4ed1d92edabee95f57554063a9da4b3f), May 19, 2025: [tree 56a5cb435302e4827ce17eade61903fa45b9b60d](https://api.github.com/repos/UCLA-StarAI/LVD/git/trees/56a5cb435302e4827ce17eade61903fa45b9b60d?recursive=1), only `README.md`, 87 bytes, containing the LVD-PG redirect. Its sole parent is the initial commit above.

The [branches endpoint](https://api.github.com/repos/UCLA-StarAI/LVD/branches) returns only `main` at the second commit; [tags](https://api.github.com/repos/UCLA-StarAI/LVD/tags) and [releases](https://api.github.com/repos/UCLA-StarAI/LVD/releases) both return empty arrays. No original WikiText/HMM code is therefore present in the public history exposed by these refs. This does not exclude deleted/unreachable objects, private code, or code in an unlinked repository. Full API evidence is saved beside this note as `original_repo_history.json`, with downloaded historical READMEs as `original_readme_c37f6e35.md` and `original_readme_efc8a2ae.md`.

The [original arXiv v1 preprint](https://arxiv.org/pdf/2210.04398v1), submitted October 10, 2022, was independently downloaded and its full text searched. Section 2, Figure 2 and Appendix C give the same WikiText vocabulary, untied HMM, 32-token sliding-window/suffix-label procedure, hidden-state sweep and EM schedule described above. They also leave the same BERT checkpoint, pooling, suffix re-encoding, word alignment, smoothing and batch-size details unspecified. Searching the complete v1 text found no `bert-base` checkpoint name. The v1 check therefore recovers no missing implementation setting and causes no change to the reconstruction choices.
