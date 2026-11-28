# Original parallel_PG.jl on the BERT-LVD HMM

User request: start with the existing 128-state-per-position WikiText-2 HMM,
reuse the same BERT suffix annotation, grow toward 256, reuse as much as possible
of parallel_PG.jl. User explicitly permits the original flow-based PG operator
to leave the HMM family. Consequently **256 is the number of conditional
full-window/suffix-0 heads**; the final general PC does not have exactly 256
HMM states at every position. This scope interpretation was stated to the user.

The earlier Python state-splitting draft in sibling hmm_pg_128_20261019 was never
uploaded or launched and is superseded by this implementation.

## What is reused

prepare.py reads the actual Palma exps/progressive_growing/parallel_PG.jl and
creates an isolated adaptation, its exact unified diff (reuse.patch) and hashes.
The original categorical kmeans.py is copied unchanged. A private Julia project
and VariationalJuice source snapshot retain the actual original operators.
Existing data, source, jobs and checkpoints remain read-only.

The original runner's calls and implementations remain in use for:

- mini_batch_em_for_multihead_pc;
- likelihood-based reassignment with the original 1-nat reluctance;
- low-likelihood cluster selection and 40%-of-examples selection threshold;
- grow_heads_by_flows with the original flow selection, sigma and cross terms;
- original K-means reclustering with retained old centroids and label remapping.

Pruning is disabled at the user's request. The PG runner does not call prune_pc.

Adapter seams are patched: supplied HMM PCs and cached initial labels,
isolated output paths, configurable epoch count, validation/checkpoint callback,
phase-boundary continuation, and an exact final head budget. The original
8000-examples heuristic cannot silently save an undersized K-named model;
nonempty groups may grow at least one head, and completion asserts exactly 256.
Top-level image/text loaders and automatic script entrypoint are bypassed.

## Model and teacher boundary

Convert the completed 25-epoch BERT-LVD HMM checkpoint (seed 20261018) to a
shared suffix PC without changing its distribution. Each head at time t is
emission(t,h) times the transition-weighted mixture of suffix heads at t+1.
The 128 outer heads are p(x1:32 | Z1=h); a root with the original pi reconstructs
the old HMM exactly. GPU and independent Float64 CPU checks compare both joint
and conditional word likelihoods before any PG training.

All 32 original BERT suffix annotations were used to initialize the reused HMM.
PG now refines its 128 full-suffix heads, so initial head labels are exactly
labels_h128[:,0] and reclustering uses exactly features_pos00.npy. Other suffix
positions are present inside the initial shared HMM-derived DAG, not separately
refitted as independent models. No BERT re-encoding or held-out teacher labels.

Same canonical WikiText-2, 33,278 original word IDs, 32-word sliding windows and
original splits. No mod 256, token-cluster targets, sentence filtering or padding.

## Training and evaluation

Ten conditional EM epochs per PG phase, using the historical inertia 0.9 -> 0.99
and pseudocount 0.1. These are original operator defaults except for the declared
pilot reduction from 50 to ten epochs and GPU batch size 256. Pruning is fully
disabled; the original node-growth settings remain. After reaching 256 heads, compose
the normalized mixture with smoothed training head frequencies, then ten
ordinary observed-word EM epochs, five at inertia 0.9 and five at 0.99,
pseudocount 0.001. This returns to the true marginal-word objective.

Primary result: final 256-head PC after that declared schedule. Secondary:
minimum validation conditional PPL among baseline, completed PG phases and
marginal-EM epochs; report its actual head count and phase. The test stream is
first opened only after model selection and the TRAINING_FINISHED marker.

For every window ell=log p(x1:32)-log p(x1:31), marginalizing the last word via
missing evidence for the prefix and every latent/mixture choice in both terms.
PPL=exp(-sum ell/N), with N=245538 test prediction targets. No best-head scoring.
Float64 per-example sums are independently aggregated with Python math.fsum;
Decimal precision 60 checks the exponential. Round final display only, nearest,
ties to even, two decimal places.

Existing h128 and h256 LVD HMMs are reference points with less optimization;
capacity/extra training confound any attribution of improvement specifically to
PG. One seed is not an uncertainty estimate.

## Execution and recovery

One H200 GPU job: 8 CPUs, 96 GB host memory, 12 hours; submit.py is idempotent.
run.sh freezes original source/runtime, executes a real original-PG 2->4-head
smoke on actual cached suffix vectors and original word IDs above 255, checks
CPU/GPU likelihood and normalization, then runs production. No production
training is allowed before that smoke passes.

PG checkpoints commit model and labels together at each completed phase;
resumption skips that phase's finished training before repeating the
deterministically seeded growth. Marginal EM checkpoints each completed epoch.
Partial phases repeat from the last committed checkpoint. Input streams are
hashed against the original manifest and cached-feature metadata/labels/baseline
identity are checked. Source reuse is recorded in reuse_manifest.json.

Palma directory:
/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/hmm_original_pg_20261019

## Diagnose der ersten Verschlechterung

Der erste Produktionslauf erreichte auf derselben Validierungsmenge 292.75 PPL als konvertierte HMM-Baseline, 493.24 nach bedingtem EM und Pruning bei 128 Köpfen, und 482.78 nach Wachstum sowie erneutem EM/Pruning bei 142 Köpfen. Der Einbruch tritt damit bereits vor dem ersten Wachstum auf. Bedingtes EM, Austausch der Kopfgewichte und Pruning waren bisher nicht getrennt gemessen; die neuen Messpunkte `before_em` und `after_em_before_prune` trennen diese Effekte in der ersten Phase. Das ist noch kein Nachweis einer einzelnen Ursache.

Die ursprünglichen Phasen-Checkpoints verwendeten `mktempdir` mit automatischer Bereinigung und wurden beim Ende des Julia-Prozesses gelöscht. `cleanup=false` erhält neue Checkpoints dauerhaft. Der wartende Folgejob 47369187 muss deshalb von der ursprünglichen HMM-Baseline starten. Fehlende Checkpointdateien werden explizit protokolliert, statt eine erfolgreiche Fortsetzung vorzutäuschen.

## Aktueller Versuch ohne Pruning

Auf Nutzerwunsch wurde der gesamte `prune_pc`-Aufruf aus dem angepassten Runner entfernt. Job 47369187 startet beim ursprünglichen HMM mit 128 Zuständen je Position und wächst bis 256 PC-Köpfen. Neue Metriken und Phasen-Checkpoints tragen `pruning: false`; ältere PG-Messwerte stammen aus dem vorherigen Lauf mit Pruning. Die neuen Diagnosepunkte heißen `before_em` und `after_em`. Checkpoints aus einem Lauf mit Pruning werden für diese Variante nicht fortgesetzt.
