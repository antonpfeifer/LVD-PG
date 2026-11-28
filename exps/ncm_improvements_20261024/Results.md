# Bounded NCM/HCLT improvement suite — verified results

**Full-model test perplexity: 923.8** (unrounded `923.815424090941874896910760794096432806167610498508060332261`). The selected model was fitted on all **8,000,000 original training sentences** and evaluated on all **2,000,000 original test sentences**. Against the previously verified HCLT PPL **1255.6** (unrounded `1255.5672049622024`), this is a **26.4% reduction** under the same tokenizer and supplied-length protocol. This comparison was made after selection and was not used to tune the model.

The winning development configuration combines a padding-aware VQ-VAE teacher, longer student training, capacity of six heads per active global state, and joint soft EM. Pre-quantization clustering, diverse trees and the larger codebook were tested separately but were not included in the winning combination. Their development results are below; they do not each have a new full-test result.

## Evaluation and independent verification

The score is token-normalized perplexity computed from complete sentence log-likelihoods:

`PPL = exp(-sum(sentence_LL) / sum(nonpad_tokens))`.

All represented global states, mixture heads and local latent assignments are marginalized. Padding is marginalized rather than scored, and no oracle code/head or conditional reconstruction score is substituted. This is an independent-position decoder conditioned on latent variables, with a tractable HCLT prior and full observed-token likelihood.

| Quantity | Verified value |
| --- | ---: |
| Training sentences | 8,000,000 |
| Training nonpad tokens | 206,063,879 |
| Test sentences | 2,000,000 |
| Test nonpad tokens | 51,453,783 |
| Sum of test sentence LL, Python `math.fsum` | -351352789.79912204 |
| Nats per test token | 6.828512294210 |
| Bits per test token | 9.8515 |
| Full-model PPL | 923.8 |

Local `verify_results.py` independently recomputed the aggregate from downloaded per-sentence arrays using both Python `math.fsum` and 60-digit `Decimal.from_float` accumulation/exponentiation. The exact Decimal sum of the saved float64 likelihoods is `-351352789.79912205189618035205967316869646310806274414062500`. Every saved likelihood is finite, every nonpad count is valid, and the evidence hashes match the remote result. This validates aggregation of saved float64 inference outputs; Decimal does not increase the precision of the underlying model inference.

The independently verified comparison uses `100 * (old_PPL - new_PPL) / old_PPL = 26.4224630557507737707317461889799574441224974410184267882742%`. Intermediate calculations retain full precision. Display PPL and percentage are rounded to one decimal, bits/token to four decimals, and the table's nats/token to twelve decimals, using nearest rounding with ties to even.

The GPU inference check agreed with independent CPU log-domain replay on eight training rows to maximum absolute LL error `2.2737367544323206e-13`. The all-missing normalization error was `8.881784197001252e-16`. Final root weights are finite, nonnegative, and sum to one; all 18 components are included. Final scoring job **47488902**, its batch/extern steps and scoring step all have **COMPLETED / 0:0** accounting. Full records are in `results/sacct.json`.

## Development screening and selection

A fixed uniform split from the original training array supplied **200,000 screening-fit sentences** and **20,000 disjoint development sentences** with **513,979 nonpad tokens**. Each student screen started fresh from its teacher initialization, not from the previous all-8M student. Candidate comparison uses complete marginal development NLL across all groups/heads. The independently recomputed evidence for all ten candidates is retained in `results/development/verification.json`.

| Candidate | Development nats/token | Development PPL | Comparison | Change |
| --- | ---: | ---: | --- | --- |
| baseline | 7.216993 | 1362.4 | control vs baseline | Screening control; original frozen teacher |
| soft_em | 7.149638 | 1273.6 | better vs baseline | Joint soft EM |
| longer_training | 7.149752 | 1273.8 | better vs baseline | Longer student training |
| prequant_features | 7.226697 | 1375.7 | not better vs baseline | Pre-quantization clustering features |
| diverse_trees | 7.221750 | 1368.9 | not better vs baseline | Diverse new-head trees |
| more_heads | 7.155432 | 1281.0 | better vs baseline | Six-head capacity |
| continued_teacher_control | 7.235910 | 1388.4 | not better vs baseline | Two further unmasked teacher epochs |
| padding_teacher | 7.189187 | 1325.0 | better vs continued_teacher_control | Two padding-aware teacher epochs |
| larger_codebook | 7.239348 | 1393.2 | not better vs continued_teacher_control | Two teacher epochs; 256 local codes in teacher/student |
| combined | 7.148621 | 1272.3 | better vs baseline | Padding-aware teacher + longer learning + six heads + soft EM |

PPLs in this table use the same sentence-likelihood/token-count formula and are rounded only for display. “Better” uses the predeclared minimum NLL improvement of `0.0001` against the listed control; the continued teacher is compared with the original teacher, and padding/larger-codebook changes with the equally continued teacher. The final winner is the lowest marginal development NLL among the individual trials and the screened combination. The combination's settings and budgets were frozen before full-data refitting and new test scoring (`outputs/frozen.json`).

Every continued teacher branch used the same **two extra epochs**, with screening continuation excluding development IDs. Reconstruction loss was diagnostic only. The combination used the padding-aware 128-code teacher; the 256-code teacher/student trial did not qualify for a combined padding-plus-larger teacher. This is a bounded set of individual screens plus one combination, not an exhaustive interaction sweep or a multiple-seed study.

## Selected architecture and actual full-data growing

The official NCM teacher implementation is retained as the source (upstream commit `c70274273f489abc73832b2b98584a8483b6b203`), with the explicitly tested padding adapter masking attention, global pooling, local EMA updates and VQ loss. Teacher and student share the decoder scope `p(X_i | G, Y_i)`, independently across positions. The decoder has no observed-token autoregressive context. The student models the observed vocabulary directly, shares emissions across positions/heads, and uses progressively grown HCLT heads for the latent prior. The selected teacher/student local alphabet remains **128**; the teacher's global codebook has eight possible entries.

The full-data teacher was continued from the original teacher for the frozen two-extra-epoch budget on all 8M training rows, then its codes/features were exported. The student was fitted fresh with the frozen longer-training budgets, flow pruning and growth from two to six heads. Root EM used the configured 20 iterations on training likelihoods. Two joint soft-EM epochs then updated emissions, transition parameters and the joint global/head weights on all 8M rows; neither production early stopping nor additional test-driven tuning was used.

Full-data teacher refitting changed global-code occupancy: the screening padding teacher occupied states **0, 1, 5, 6, 7**, whereas the full-data padding teacher occupied **3, 6, 7**. Global code labels are not persistent semantic clusters across these independently continued teachers. States absent from full training have zero prior mass in this fitted student. For full-data state 3, absent from the screening selection, the implementation used the predeclared configured default of eight epochs per growing stage. For states 6 and 7 it used their frozen selected stage budgets. This fallback was fixed in the implementation/configuration and did not consult production development or test scores. It is a limitation of transferring budgets by global-code index rather than matching clusters across refits.

| Full global state | Training sentences | Nonpad tokens | Heads | Epochs by head-count stage | Final global mass |
| --- | ---: | ---: | ---: | --- | ---: |
| 3 | 1,768,261 | 45,371,285 | 6 | 2: 8, 3: 8, 4: 8, 5: 8, 6: 8 | 0.446613 |
| 6 | 3,752,596 | 101,325,578 | 6 | 2: 8, 3: 1, 4: 1, 5: 1, 6: 1 | 0.249976 |
| 7 | 2,479,143 | 59,367,016 | 6 | 2: 8, 3: 4, 4: 1, 5: 1, 6: 1 | 0.303411 |

The final prior contains **18 heads across three active global states**, with all of them summed for every test sentence. The sum of training row counts and feature nonpad counts matches the original full training split. Conditional teacher likelihoods, selected-code likelihoods and best-head likelihoods are not reported as the model score.

## Protocol limits

- The original frozen teacher had already trained on all original 8M rows, including the newly drawn internal development IDs. Continued screening teachers excluded those IDs from new updates but inherited this exposure; the development set is not wholly unseen to the pretrained teacher.
- Student screens were fresh; the winning combined production student was also freshly fitted. The optional old-student warm start was reserved for a soft-only winner and was **not used** here.
- The original teacher's historical throwaway smoke scored **128 original test rows without model selection**. This exposure remains disclosed. The new suite's full-vocabulary GPU smoke used **32 training rows only**.
- The evaluation uses the existing vocabulary/tokenizer and fixed 50-position, supplied-sentence-length protocol, marginalizing padding without a separate sentence-length probability. Comparisons outside that protocol require care.
- Only the frozen selected production model received the new complete original-test score. The result supports the selected bundle under this protocol; it does not establish that each component independently improves full-data test PPL. There is one split/seed and no training-seed uncertainty estimate.
- Long-screen stopping used within-teacher-group development likelihood during growing; final candidate comparison and soft-EM selection used full marginal development likelihood.

## Execution and recovery

All source preparation, feature extraction, individual screens, teacher continuations and combined selection completed successfully. The initial production job `47466003` failed because the GPFS user hard quota prevented an atomic checkpoint write. Its previous resume file and accumulated EM statistics remained intact. After a size-matched save/reload reproduced the failure, **13 redundant completed-screen intermediates** were moved into a losslessly verified local archive, releasing **4344491673 bytes** of quota. Selected checkpoints and the full-data recovery checkpoint stayed on Palma; prior experiments and other jobs were unchanged.

Replacement `47488902` resumed the same compatible partial statistics and completed training and scoring with unchanged core implementation identity. The failed run, hash-checked recovery and verified archive are documented in `StorageRecovery.md`; retain `results/storage_recovery/completed_screen_intermediates.tar.gz` and its manifest, which preserve the released intermediates. The archive SHA256 is `f16e547bdebd9dabf142f3b516de8f8c8a718d566db06e3e171b882bbf6f8290`. A checkpoint-write failure and compatible retry are part of the recorded run history, not omitted from accounting.

## Provenance and evidence

Remote experiment: `/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/ncm_improvements_20261024`.

| Artifact | SHA256 |
| --- | --- |
| Core implementation identity | `e902df3e84a2efee7cbd9fcc189ed28626e77cd5fc1cb12239b0d0372f8d0db5` |
| Frozen development selection | `3a3025d2f8108b4873503202528a516aa198e5b6a5678fd6d3227f154c3c81a9` |
| Original teacher checkpoint | `f91503c31dc05a8d222851e3939e91c7490171646e44f767dfad40376dbb38f2` |
| Screened padding teacher checkpoint | `ffcb4f16770d7d7b5b36a90d1b0470a4ef26d03bcd7f24c3c84a8c85460e78c8` |
| Full-data padding teacher checkpoint | `a148419a802804f94f7de9f21306e6af01c8435313c7b1d4d9351734cb756592` |
| Final student bundle `outputs/full/combined/soft/best.pt` | `3825844ec982b5dcb86a3c017f94c45ccd88af9ecc1eb7a57221899908ff9842` |
| Original training array | `b35e86c8e7d648a1e5c05bb2acb273c1ac167a711438d9755832c0cccb7640a2` |
| Original test array | `cac42b701d4358c3c3288667a2ff6a5fb54e2880b73fc48760ea3d771bf8d6e7` |
| Full-data teacher codes | `a2bf39f056bb36f73600c7f0f4b25c2fa4128c7972424bce3b3e5c0164334597` |
| Full-data reconstructed features | `0750be736ad1843831aa3aaf450b4db73b1e38b18c137fc81adb30399f95e1d2` |
| Full-data pre-quantization features | `a08bb5980bab00571b2c123623892f1122ef78e616feb7c2e48cd63cbe925c31` |
| Downloaded result JSON | `a08809143e7c91ceaf629caeb493a3223df6556c82235b573e681a5e56ad2ae8` |
| Test sentence LL array | `8704c10b55710920ea0f5ff547961b7b8e5670033965edd768a1963deb329b46` |
| Test nonpad-token array | `6b7846c6937a6875d265a7a564a2212c3d413b59a2666675c75c023da0910dbf` |
| Final root weights | `6245a7cb07e5ab21a07cf049b1c2e6b5598ae314dc52da484df3a9dd126c7e54` |

`results/provenance_audit.json` rechecked recorded source hashes against the actual files, as well as original data arrays, original/final teacher checkpoints, full-data feature arrays, frozen selection and final student bundle. `results/full_evaluation/provenance.json` and `numerical_check.json` are extracted copies of the corresponding fields in the downloaded result. The audit includes the original teacher builder's source hash; per-file source hashes and full teacher/code-usage metadata are preserved with the result. `verification.json` records the independent local aggregate calculation and evidence hashes; `results/comparison.json` records the baseline comparison.
