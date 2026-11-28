# Matched F2LLM original-style positional PG benchmark

Reuses the original full-token PG implementation from the ModernBERT reference experiment, with newly trained F2LLM models. It does not reuse that experiment's data or fitted weights.

Both arms use the existing F2LLM dataset: all training sentences for low-level learning; the exact same seed-0 shuffled 20,000/5,000 fitting/development rows for top-level training; final 10+10 EM phases with identical inertia schedule, pseudocount and batch size. The positional arm uses 200 representation groups per position, full categorical token distributions, two low-level latent categories and heads grown from two to four, followed by a 64-category chain HCLT.

A separate 20,000-sentence evaluation subset is selected from remaining existing validation rows. Exact duplicates of training, development and other evaluation sentences are excluded. Padding is missing evidence and is excluded from real-token denominators; every head and component is marginalized. Teacher assignments are not used at evaluation.

This is an exploratory, single-seed comparison of the fitted approaches. It is not capacity-matched and uses an existing validation pool already explored in prior experiments. No document IDs were recovered, so bootstrap intervals are over sentences and do not account for document dependence. No seed-robust or independent benchmark superiority claim is justified.

All models, caches and artifacts use a new isolated directory. Existing production jobs and checkpoints are reused read-only. Jobs are chained prepare+GPU smoke → positional low-level array → evidence array → chain top; production scoring additionally waits for production top job 47427879. A final report waits for both scores.

GPU smoke checks run actual original PG at the full F2LLM vocabulary, including IDs above 65,535, then compare CPU/GPU likelihoods, normalization, variable head alphabets and top-model EM. Full positional jobs are dependent on smoke success. Report calculations use Python/Decimal and independent Float64 checks. The initial comparison uses one end-to-end seed per architecture; additional repeats are not silently represented as completed.
