# Review and launch evidence

The implementation skill and its code-review workflow were applied. Independent Standards and Spec reviews compared the implementation against baseline `69dc978` and `SPEC.md`. The reviewers checked the follow-up repairs before launch.

## Standards

The review identified three consequential recovery/provenance issues: preserve the terminal validation-stopping state when resuming soft EM, verify actual source data before returning a completed score, and bind teacher checkpoints to the original teacher and split artifacts. These were fixed in `f4942b2` and `5995b67`. The follow-up review found no remaining consequential regression.

## Spec

The review identified two consequential issues: resumption could advance past soft-EM stopping, and choosing different continuation durations per teacher branch would confound the padding/codebook comparisons. Soft EM now preserves stopping across recovery; all teacher branches use the same fixed two-extra-epoch continuation. These were fixed in `f4942b2` and `5995b67`. The follow-up review found no remaining consequential regression.

Both axes are resolved: Standards 3 fixed; Spec 2 fixed (one shared finding). No unresolved blocking finding remains on either axis.

## Verification

- Palma CPU suite: all 18 tests passed at implementation revision `32f1d66`. Coverage includes exact marginal likelihood and posterior/count conservation, fractional global/head responsibilities, joint EM monotonicity, padding invariance and EMA masking, local-codebook expansion, and interrupted partial/stopping-boundary recovery.
- Full-vocabulary GPU smoke: Slurm job `47465815`, `COMPLETED`, exit `0:0`, including every recorded step. The control, padding, larger-codebook, and combined teacher adapters each completed a finite teacher optimizer step and a fractional-responsibility student EM update.
- The new smoke used 32 original **training** rows only. Its teacher reconstruction losses are diagnostics, not comparable full-model PPLs or selection scores.
- The historical original teacher smoke exposure to 128 original test rows without model selection remains disclosed in `README.md`.

The first array submission hit the express GPU QoS limit (four submitted tasks). The already running feature job is preserved; subsequent jobs use `gpu4090` with the same GPU type and unchanged model semantics.

Training job IDs, limits and dependencies are recorded in `jobs.json`; logs and checkpoints belong only to this isolated experiment. Production was pending at launch; verified completion is recorded below.

Launch verification: source preparation `47465958` and original feature extraction `47465959` completed with exit `0:0`; baseline `47465998_0` and longer-training `47465998_2` were running and emitted finite training/development likelihoods. All later stages, through production `47466003`, were accepted with the intended `afterok` dependencies. Local and remote core SHA256 match `e902df3e84a2efee7cbd9fcc189ed28626e77cd5fc1cb12239b0d0372f8d0db5`.

## Production storage recovery

Job `47466003` hit the GPFS user hard quota during checkpoint writing. A size-matched write/reload reproduced the storage error. After verified lossless local archiving of redundant checkpoints from this suite only, the same full-size write/reload passed; the resume checkpoint and core hash were unchanged. Replacement `47488902` is running from the preserved partial statistics. Details and archive hashes are in `StorageRecovery.md`.

## Final verification

The full-data run completed and scored every original test sentence. Final job `47488902` and every recorded step are `COMPLETED / 0:0`; the initial quota failure remains in accounting. Local Python `math.fsum` and 60-digit Decimal checks agree on full-model PPL **923.8**, with exact requested sentence/token counts. Core/source, data, teacher/features, frozen-selection and final-checkpoint hashes were checked against actual remote artifacts. All ten development scores were independently recomputed locally. Results and limits are documented in `Results.md`; there are no remaining required training/evaluation stages.
