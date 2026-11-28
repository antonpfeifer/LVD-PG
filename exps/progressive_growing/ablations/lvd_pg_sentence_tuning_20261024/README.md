# F2LLM sentence LVD-PG parameter search

Started on 24 October 2026. GPU smoke job **47465188 completed successfully**; the four-group seeded control **47465172** completed successfully. The parent sweep now has 30 configurations that passed the combined numerical/coverage audit; original tasks29/30 have completed. The historical comparison passed within the planned screening tolerance. The repaired cache probe is running; consult the latest jobs.json and sections below. Failed/unstarted work is now queued in a separate repaired namespace; consult the latest `jobs.json` and the repair section below. Complete control evidence, coverage and source identity passed checks, and its development aggregate was independently checked with SciPy and Decimal. `SMOKE_PASS.json` and the saved smoke log record the numerical and training checks. Baseline is the latest original F2LLM task
`pos50_token800_indep200_init2_final4_abl_sent200_tok800` on PALMA.
Its continuation job 47460093 was running when this search was prepared.
This new directory contains independent source snapshots and outputs. Existing
jobs, datasets, annotation caches and reference checkpoints are not modified.

The user authorized ablations followed by full-data training when there is
credible evidence for a near-optimal configuration. No improvement has yet been confirmed across
seeds and additional groups, and no near-optimal configuration has been established.

## First submitted sweep

`trials.json` contains 45 configurations, including a fresh seeded baseline.
The baseline settings were recovered from the actual continuation launcher:
K=800, S=200, HCLT states=16, heads 2 to 4, batch=256, growth fraction=0.4,
pruning=1e-4, emission alpha=1, 50 EM epochs per phase, pseudocount=0.1.
Early stopping, feature structure, adaptive K, head emissions and posterior
refitting are initially off. Default inertia is 0.9 to 0.99, initialization
perturbation 0.4, splitting sigma 0.2 and reassignment reluctance 1 nat.
FAISS uses 25 iterations, one restart and its default seed 1234.

The first sweep changes token K, HCLT capacity, initial/final heads, batch,
growth, node splitting fraction, pruning, smoothing, EM epochs/pseudocount,
inertia, initialization perturbation, split noise, reassignment reluctance,
feature topology, adaptive K/density, head-specific emissions, posterior
refitting, token EM, early stopping/patience and KMeans iterations/restarts.
See exact values in `trials.json`; this is a bounded local search, not every
combination of every setting. Inactive thresholds are tuned only if their
feature survives screening. S is deferred because changing its value changes
cluster identities and requires a complete fixed-text global comparison.

Four sentence groups span training-size quantiles 0.15/0.4/0.65/0.9 among
groups with at least 10,000 training and 500 validation sentences. Every trial
uses all original training sentences of those groups. Their IDs and exact
counts are recorded by the GPU preparation stage in `data_inventory.json`.
The same raw sentences and full native vocabulary are used by every trial.
Padding is missing evidence and is excluded from the token denominator.

Within each group's original validation row order, even zero-based rows form
development and odd rows form confirmation. Early stopping sees development
rows only. Confirmation results are not included in the screening summary.
Previous experiments used this historical validation data, so confirmation is
an additional search safeguard, not an untouched publication test set. Twelve
additional sentence groups are reserved for replication across seeds 0/1/2.
Teacher embeddings and the original outer/token label caches are inherited
from the baseline; no claim of teacher-independent held-out representations is
made. Newly fitted token labels use training features only.

## Selection metric and checks

`evidence.jl` saves unrounded per-sentence, per-head likelihood matrices and
real-token counts. `summarize.py` fits normalized inner-head weights on training
likelihoods only, then scores development by marginalizing all inner heads:

`BPT = -sum(logsumexp(head_ll + log(weight)))/(sum(real_tokens)*ln(2))`

`PPL = exp(NLL/sum(real_tokens))`.

Aggregate log losses and token counts before exponentiating. This first-stage
score is conditional on a common outer group; it is explicitly not a globally
marginalized model PPL. Different S must never be ranked using unrelated groups
or by best/assigned-head cluster scores. The native vocabulary is retained;
restricted-vocabulary and direct-token modes are fixed off because they change
the model family or target/support and are not scalar baseline parameters.

A small real GPU run must complete EM, growth, native-token conversion,
checkpoint writing, independent Float64 CPU/GPU likelihood agreement, and
all-missing normalization. The fresh baseline must finish before challengers
are released. Missing or nonfinite component evidence fails a trial rather
than disappearing from its average. Python performs all numerical aggregation;
JSON retains full float64 precision, with ties-to-even rounding for display only.

The isolated engine includes previously verified exact-root-growth and atomic
checkpoint helpers. It exposes formerly hardcoded settings, seeds Julia/CUDA
per group, and makes failed optional token EM visible. All candidates, including
the fresh baseline, share these implementation changes. Existing token labels
are copied, not refitted, when they match the baseline setting. New settings
write isolated caches protected by cross-process locks. Baseline reproduction
is needed to detect a material effect of those reliability fixes.

## Remaining search and full-data gate

After successful first-wave results, combine promising settings and check
interactions and local neighbors rather than declaring the best single-factor
arm optimal. Replicate finalists on the additional groups and seeds. Next
compare S=100/200/400 and neighboring token K on identical raw texts, using
complete pilot configurations and fully marginalized actual-token likelihood
across all outer groups and inner heads. Also tune top-level fitting sample
size, convergence/epoch budget, batch and latent settings using the same texts.
Expand a parameter range when its boundary wins materially. `plan.json` records
the initial ranges and practical improvement threshold, 0.01 BPT.

Promote only when required components have completed, numerical checks pass,
local improvements have saturated, and the gain survives confirmation and
seed/group variation (target positive paired-bootstrap probability at least
0.95, not a claim of a universal confidence guarantee). If the baseline remains
competitive within the tolerance, prefer it or the simpler tied configuration.
Full-data training means all original 8,000,000 training sentences, across every
selected sentence group, followed by normalized top-level fitting and global
actual-token evaluation. Preserve the original 2,000,000-row validation split;
do not relabel it as an untouched test set.

## Operations

Remote root:
`/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/lvd_pg_sentence_tuning_20261024`.

`jobs.json` records the smoke, baseline and two-worker challenger array.
`runs/<trial>/manifest.json` binds configuration, group IDs and source/data
hashes. `DONE.json` requires all expected evidence; `screen_results.json`
contains completed development scores and visible failures. Failed jobs may
be resumed in their own namespace; source/config changes require a new run
namespace. Do not alter unrelated jobs or original source files.

## Automatic continuation

The user explicitly approved a follow-up every two hours in this chat.
Automation `finish-sentence-lvd-pg-parameter-search` is active and will review
results, repair only this isolated experiment, continue the later search
stages and launch full-data training only after confirmation. It should stay
quiet during unchanged queues/progress and disable itself after completion.
The initial attempt to create this follow-up was rejected for missing explicit
schedule authorization; it was created only after the user approved it.

## Reference-run failure observed on 25 October 2026

The earlier full-data continuation **47460093** failed with a `short write`
inside the clustering-cache writer. Its existing top-level job **47427879** is
blocked by `DependencyNeverSatisfied`. Those separate jobs and their artifacts
were inspected only and were not altered. The new four-group control
**47465172** was pending for scheduling priority at that observation, and its challenger array
**47465173** was pending on that control. The small GPU smoke is still valid.

The read-only storage-quota check and its permitted retry both timed out in
automatic permission approval, so storage exhaustion has **not** been verified.
Do not infer the root cause from the write failure alone. Recheck storage before
starting or repairing this experiment's own jobs; preserve the restriction on
altering the original full-data reference run. See
`reference_failure_20261025.json` for the verified states and access limitation.

## Storage follow-up on 25 October 2026

The subsequent read-only quota check succeeded. Current scratch usage is above
the soft quota, with a reported five-day grace and remaining space below the
hard limit. This snapshot does not establish why the earlier write failed.
`storage_status_20261025.json` retains exact units, inputs and the Python
calculation; no unrelated files were removed.

The launch wrapper now checks live quota immediately before preparing/training,
requiring an operational reserve of 32 GiB after subtracting reported in-doubt
blocks from remaining hard-limit capacity. This is a conservative guard, not a
proved storage bound. It fails visibly and preserves outputs if capacity is
insufficient. Model code, training parameters and scoring are unchanged; the
four-cluster control had not started when this wrapper safeguard was added.
The old wrapper is preserved as `run.before_storage_preflight_20261025.py`.

## Control completion on 28 October 2026

The complete seeded control now has all four expected likelihood receipts and a
strict `DONE.json`. Small manifests, summary and the control log are mirrored
locally. `baseline_aggregate_check_20261028.json` records the independent Decimal
calculation; a separate SciPy logsumexp recomputation matched all four native
development loss sums. Confirmation scores were not summarized. These checks
establish an internally consistent control, not historical baseline reproduction
or a parameter improvement. The first two challengers are K=400 and K=1200;
the latter emits a FAISS advisory about recommended examples per centroid.
No trial has failed at this observation and no candidate can yet be ranked.

## First challenger result on 28 October 2026

The K=400 trial completed all four groups successfully. Its conditional
development BPT was higher than the seeded K=800 control in every group.
`completed_results_audit_20261028T0913Z.json` records the independent SciPy
likelihood and Decimal aggregate checks, formula, precision and display rounding.
This is preliminary single-seed screening evidence. Historical baseline
reproduction, additional settings and interactions, seed/group replication and
confirmation are still required before selecting parameters. K=1200 is still
running on its final group; remaining array tasks will continue automatically.

## Upper-boundary result and extension on 28 October 2026

K=1200 completed and improved conditional development BPT in every fixed group
at seed 0. `completed_results_audit_20261028T1116Z.json` independently verifies
coverage, native likelihood aggregation and the gain using SciPy and Decimal.
This is preliminary screening evidence, not confirmation or baseline
reproduction. Because the upper tested boundary improved materially, the range
now extends to K=1600 in `extensions/token_boundary_20261028`. The extension
reuses unchanged fitting code in a separate output/cache namespace. A fresh
real GPU smoke **47545421** waits for the original first-wave array **47465173**
to complete; extension trial **47545422** waits for that smoke to succeed.
The dependency chain was verified with the scheduler. This preserves the
first-wave two-worker limit. New runner syntax, source hashes, data identities
and live storage preflight passed; the new GPU smoke has not run yet.
Parent `jobs.json` records both extension IDs and its remote root.
At this observation original tasks 1/2 completed, 3-44 remain pending, and no
first-wave trial has failed. Later checks and full-data gates are unchanged.

## Capacity result and interaction checks on 28 October 2026

The L=32 capacity arm improved every fixed development group versus L=16,
while L=8 worsened every group at seed 0. Independent evidence/coverage checks,
SciPy likelihood aggregation and Decimal calculations passed in
`completed_results_audit_20261028T1711Z.json`. No confirmation scores were
summarized, and historical baseline reproduction is still outstanding.

The isolated `extensions/capacity_interactions_20261028` now queues L=64 at
K=800 and the combination K=1200/L=32. That combination completes a screening
interaction contrast with the parent baseline and existing single-factor arms;
no additive benefit is assumed. Its fresh GPU smoke **47560700** depends on
the earlier boundary trial **47545422**; its two-task array **47560701** depends
on successful smoke. Both dependencies were verified. The new real GPU smoke
has not yet run. This serializes extensions and preserves concurrency two.
Source/config hashes, runner syntax and storage preflight passed. Existing
model sources, active trial configurations and checkpoints were not changed.
All later replication, complete global-pilot and full-training gates remain.

## Concurrent status-writer repair on 29 October 2026

Original task **47465173_5** failed before training because simultaneous
launches shared `storage_preflight_latest.temporary.json`. The old writer also
produced invalid concurrent reads in a controlled PALMA scratch reproduction.
`atomic_status_concurrency_palma_20261029.json` records the old/new comparison;
the unique-temporary-file repair passed concurrent writing and payload-integrity
reads. The original wrapper, failed log and supersession evidence are preserved.

No existing training source or checkpoint was changed. Original completed runs
are retained; active tasks **47465173_29/30** are retained. The failed task and
unstarted original tasks **31-44** moved to the fresh root
`repairs/atomic_status_v2_20261029`. Its GPU smoke **47572331** waits for those
active original tasks, then repaired array **47572332_[0-14%2]** may run.
This smoke has not run yet. Parent `jobs.json.screen` now names that repaired
array; `initial_screen` retains the original array and `repairs` records exact
configuration mapping. Do not assume all original pending tasks were migrated:
more work completed during preparation, so the transition selected live states.

The token-boundary smoke **47545421** now waits for the repaired array. The
queued capacity extension was also migrated before fitting to
`repairs/capacity_atomic_v2_20261029`: smoke **47572333** waits for boundary
trial **47545422**, then capacity array **47572334_[0-1%2]** waits for its smoke.
Old capacity jobs **47560700/47560701** were cancelled while pending and remain
in supersession records. The scheduler verified all new dependencies and the
two-worker limits. Protected original-reference jobs were not changed.

Repaired roots preserve experiment-owned annotation snapshots with per-file
hashes in `cache_provenance.json`; this avoids recopying possibly changed shared
reference caches. Model engine, data inventory, settings and scoring remain the
same. Small receipts/configurations are mirrored locally; model files stay on
PALMA. Parent and repaired result summaries must be combined by original
configuration identity before reporting complete sweep coverage.

`completed_results_audit_20261029_repair.json` independently verified 28 parent
configurations using SciPy/Decimal. Stronger token-emission smoothing (alpha10)
is now the strongest aggregate single-factor observation; historical baseline
reproduction, alpha-boundary expansion/interactions and all confirmation/global
pilot gates remain outstanding. No near-optimal configuration or full-data
launch is justified. `continuation_after_atomic_repair_20261029.json` records
prioritized continuation details, including top-level parameter redundancy.

## Combined coverage and historical checkpoint audit on 29 October 2026

`combine_screen.py` now audits all 45 logical first-wave configurations across
parent and repaired roots, following the exact supersession mapping in
`jobs.json`. It validates configuration/source identities, strict completion,
row/token coverage and per-root smoke receipts; it independently recomputes
training-only head weights and development likelihoods with SciPy, then checks
aggregates using Decimal. `combined_screen_results.json` currently verifies
28 complete configurations without errors and retains every unfinished arm
explicitly. It does not double-count cancelled original jobs or treat a repaired
summary's missing local baseline as a valid comparison.

The four historical reference checkpoints exist, and all relevant current shared
annotation files match this experiment's fixed control snapshots byte for byte.
Their original training label hashes and training seeds were not recorded;
this provenance limitation remains. `audits/historical_baseline_20261029` freezes
checkpoint, cache, data and source identities for a read-only GPU comparison.
It reconstructs alpha1 native-token emissions from training data only and
compares historical and seeded-control checkpoints on the same four groups.
The control checkpoint must first reproduce its saved train/development
likelihoods. Independent Float64 CPU/GPU likelihood and all-missing normalization
checks run for both checkpoint families. Only development scores are aggregated.

Historical audit smoke **47573832** waits for original tasks **47465173_29/30**;
audit continuation **47573833** waits for that smoke. Repaired first-wave smoke
**47572331** additionally waits for the audit continuation. The scheduler verified
this insertion, preserving concurrency two and every protected reference job.
These new GPU audit jobs have not run yet. The audit's real GPU smoke must pass
before its remaining groups run; a material historical/control difference needs
investigation before promotion. No historical reproduction, new improvement,
near-optimality or full-data readiness is claimed from this preparation.

The current scratch quota guard still passes, with a declining reported soft
quota grace. Preserve the guard and inspect live quota before subsequent jobs;
do not delete unrelated data. `status_20261029_historical_audit_queued.json`
records scheduler states, raw quota output and Python/Decimal unit calculations.

## Storage-read wait observed at 12:11 UTC on 29 October 2026

The two preserved original tasks remain RUNNING, with unchanged training logs
while their Julia processes wait in kernel storage/network read channels.
Successive read-only resource samples show small read-counter and CPU movement;
this is slow progress, not a demonstrated code exception or a proved filesystem
outage. No additional jobs have failed. The historical GPU comparison and repaired
sweep remain queued in the verified serialized chain. Active jobs and all unrelated
artifacts were preserved. Inspect `status_20261029T1205Z.json` and
`slow_read_progress_20261029.json` before deciding any recovery action. The live
quota guard still has headroom; its declining grace remains recorded verbatim.

For subsequent smoothing work, `emission_parameter_reuse.md` and
`emission_reuse_plan_20261029.json` explain how shared-phi alpha values can be
compared on fixed trained cluster PCs instead of repeating cluster EM. The
proposed expansion/interactions are design only, not submitted or GPU tested.
`emission_alpha_checkpoint_identity_20261029.json` found that the separately
trained existing alpha arms are not byte-identical; serialization order versus
actual parameter variation has not been distinguished. Do not claim a seed
alone guarantees deterministic reproduction. A fixed-checkpoint alpha comparison,
control checkpoint re-evaluation, and the planned group/seed replication remain
required before interpreting small differences. No new improvement or selection
result is available at this observation.

## Cache-first I/O prototype on 29 October 2026

The source currently reads token embedding subsets before checking cached token
labels, even when those labels are already valid. This establishes avoidable I/O;
it does not prove the underlying cause of the current kernel waits. The isolated
`audits/cache_first_20261029` prototype checks the locked token-label cache first
and returns the same arrays on a valid hit; misses use the existing fallback.
Exact source reversal recovers the frozen parent engine, so its EM, growth,
pruning, emission conversion and scoring code remain unchanged. Existing fitting
engines and started trial artifacts were not edited.

`CPU_CACHE_PASS.json` verifies exact equality with direct reads for every K800
cache in the four screening groups and covers hit/miss, shape, support, corruption
and empty-validation cases. Real GPU smoke **47579443** waits for historical audit
continuation **47573833**. Repaired first-wave smoke **47572331** additionally waits
for this cache probe. Scheduler dependencies were verified; concurrency two is
preserved. The new GPU smoke has not run, so the optimization is not yet used by
any trial. Its full-group K800 case forbids a token-feature read on an unexpected
cache miss and must pass real EM/growth/checkpoint and numerical checks.

If the GPU probe passes, migrate only unfinished work into fresh namespaces,
preserve completed and active originals, and explicitly record the I/O-only
source transition and supersession mapping in the combined audit. Do not silently
relax source-identity checks or count the prototype as a parameter configuration.
The queued historical comparison, first wave, interaction/range expansion,
replication and full-data gates still apply. When collecting status, some audit
entries have only `smoke`, while others also have `full`; discover available job
keys from current `jobs.json`.

At 16:08 UTC, original tasks29/30 advanced through group18 to group130; all
later stages remain queued, with no additional failures or complete model results.
`status_20261029T1607Z.json` records this latest observation.
`status_20261029_cache_probe_queued.json` records the queue and live quota. Small
receipts and the prototype sources are mirrored locally; no model/data files were
copied locally.

## Historical baseline check and cache-probe repair on 29 October 2026

The historical/reference comparison completed all four screening groups and passed
native Float64 CPU/GPU, all-missing normalization, checkpoint re-evaluation and
strict source/data/coverage checks. Normalized head weights used training data only.
The control's conditional development BPT was slightly higher than the historical
reference, within the predeclared practical tolerance. Formula:
`difference = abs(BPT_control - BPT_historical)`, using identical development rows
and native support. The difference rounds to0.005BPT versus tolerance0.01BPT
(display rounding only:0.001BPT, ties to even). No confirmation scores were inspected.
The historical training seed/label hashes remain unrecorded; this comparison includes
stochastic and implementation differences and does not establish global PPL or
near-optimal parameters. `historical_baseline_independent_check_20261029.json`
records an independent local Decimal70 reaggregation of the full-precision summary;
`audits/historical_baseline_20261029/baseline_comparison.json` retains all group checks.

`combined_screen_results.json` now independently verifies30 completed parent
configurations without errors. The remaining15 logical arms are still queued.
The two new arms are below the practical improvement threshold; the strongest
observed single-factor aggregate remains alpha10. All interaction, boundary,
replication, confirmation and global pilot requirements remain in force.

Original cache probe **47579443** failed before any fitting manifest/checkpoint
because its package omitted the local `evidence.jl` expected by the wrapper.
The failed log/source snapshot are preserved. A complete fresh namespace
`audits/cache_first_v2_20261029` includes the unchanged helper and its hash; its
real-cache CPU equality/edge-case checks and source syntax passed. Replacement
GPU smoke **47590770** is running. Repaired sweep smoke **47572331** now waits
on that replacement, followed by array **47572332**. A stale dependency on the
already completed/purged historical job was omitted only after verifying its
strict completion receipt and successful scheduler accounting. The scheduler
verified the restored chain. No fitting trial has yet used the I/O optimization.
`supersessions/cache_probe_packaging_20261029/transition.json` preserves the repair.

The independent structural checkpoint audit found identical canonical initial
expressions across existing alpha arms in every fixed group, but different final
expressions and node counts. This rules out node ordering alone as the explanation
for their file differences, without proving general functional inequivalence or
quantifying a likelihood effect. It reinforces the need for the planned fixed-PC
alpha comparisons and seed/group replication. See
`emission_alpha_structure_audit_20261029.json`; no confirmation evidence was scored.

`status_20261029_historical_pass_cache_repair.json` records the latest successful
historical check, completed-trial coverage, running replacement probe and live quota.
Full-data training is still gated on the remaining search and confirmation.


## 2026-10-29 22:26 UTC: cache I/O GPU validation and unfinished-stage migration

The full-group cached K800 probe47590770 completed successfully. Its immutable source snapshot records exact reversal of engine6d5412a1... to parentcf7b... except the validated cache lookup before token embedding reads. CPU checks compared200 actual cache arrays exactly and covered8 edge fixtures. The real GPU log records all50 cache hits, actual EM, growth and checkpoint writing; the unchanged evidence routine asserted Float64 CPU/GPU native-token agreement and all-missing normalization. This validates an I/O path, not a parameter improvement.

All15 tasks in old repaired array47572332 and both capacity tasks47572334 were still pending with no fitting manifests. Only these unstarted tasks and the pending capacity smoke47572333 were superseded. The old atomic smoke47572331 completed and is preserved; completed original results are preserved. Fresh roots repairs/cache_screen_v1_20261029 and repairs/cache_capacity_v1_20261029 retain identical configurations, seeds, data and scoring, use engine6d5412a1..., and each has a new capped fallback smoke before fitting. Caches were copied only from this experiment's own snapshots, with SHA equality and provenance records.

Current chain: smoke47591477 -> first-wave47591478_[0-14%2] -> boundary smoke47545421 -> K1600 trial47545422 -> capacity smoke47591479 -> capacity47591480_[0-1%2]. Pending/cancellation receipts and exact scheduler dependencies are saved under supersessions/cache_stages_v1_20261029. No protected reference job or artifact was changed.

Use combine_screen_cache_v1.py for future incremental summaries. Its routing check validated all45 unique logical trials and the explicit I/O-only source transition; frozen combine_screen.py remains unchanged because it is hashed by the completed historical audit. Existing combined_screen_results.json still contains30 independently verified prior results; no new parameter scores were calculated in this follow-up. No near optimum or full-data readiness is claimed.

Latest exact quota receipt is status_20261029T2219Z.json: available KiB=hard-used-in_doubt, converted to GiB by division by1024^2, independently checked with Decimal60 without rounding. The32GiB operational reserve passed; raw soft-quota grace was6hours. Recheck live status before any new submission and retain the existing expiration guard.


## 2026-10-30: one-head initialization and prospective controls

The new cache-first capped fallback smoke47591477 passed actual EM/growth/checkpoint and native Float64 CPU/GPU/all-missing checks. First-wave tasks47591478_0/1 completed; combine_screen_cache_v1.py now independently verifies32 logical configurations without errors. The remaining first-wave tasks are queued.

Starting at one inner head, still finishing at four, improved each fixed development group at seed0. Gain=BPT_baseline-BPT_candidate, with BPT=sum(group NLL)/(sum(real nonpadding tokens)*ln2), normalized head weights fitted on training only, and identical even within-group validation rows. The independent local Decimal70 reaggregation gives0.090333014319809531...BPT, displayed0.090BPT (0.001BPT ROUND_HALF_EVEN). Per-group gains are positive. Reassignment margin2 gives only0.001913392323946898...BPT, below the declared0.01BPT tolerance and with mixed group signs. See init1_independent_check_20261030.json and combined_screen_results.json. These are conditional screening diagnostics, not global PPL or confirmation; historical validation exposure remains disclosed.

Initial head count also changes training phases. With early stopping off, maximum epochs=(final_heads-initial_heads+1)*epochs_per_phase. Baseline2/50 uses150, while init1/50 uses200. The prospective budget controls init1/37 and init1/38 use148 and152, bracketing150; init2/67 uses201, close to200. These diagnose the possible training-budget contribution without assuming it explains the gain. Initial head count1 is the integer lower boundary; a zero-head PC is not a valid neighboring configuration.

Fresh extension extensions/init_capacity_interactions_20261030 queues three interactions (init1+L32, init1+K1200, init1+K1200+L32) and the three budget controls. Together with baseline, existing singles and queued K1200/L32, the interaction arms complete the K/L/initial-head screening cube at seed0, without assuming additive gains. Alpha remains1; fixed-PC smoothing expansion is still required and should consider init1 once the rest of screening is reviewed.

New real GPU smoke47592648 waits for capacity array47591480; six-task array47592649_[0-5%2] waits for that smoke. The new smoke has not run. The scheduler verified the chain and concurrency two. Sources/data/configurations and copied experiment-owned cache labels have strict SHA receipts. Existing sources, completed results, checkpoints and protected reference artifacts were not changed; no job was cancelled this follow-up. Later replication, paired bootstrap, reserved-row confirmation, complete S/K global pilots, top-fitting checks and all8M-training gates remain mandatory. No near-optimal model is established.

status_20261030_init1_interactions_queued.json records the live queue, source receipts and quota. Headroom passed, with raw soft-quota grace4hours; recheck at the next follow-up and before any new submission, retaining the existing guard.

## 2026-10-30 02:25 UTC follow-up

No new completed parameter trials or failures. The first-wave remainder and all later smoke-gated dependencies remain queued; verified coverage remains32. Existing summaries were not recomputed without new results. status_20261030T0225Z.json preserves current receipts, log tails, scheduler accounting and independently checked exact quota arithmetic. The operational reserve still passes; reported soft-quota grace is2hours. Preserve the guard and inspect live status next time; no current user-action blocker is established.

## 2026-10-30 04:20 UTC follow-up

Queue and verified32-trial coverage remain unchanged, with no new failures. Current receipts/log tails/accounting and Python/Decimal quota calculation are saved in status_20261030T0420Z.json. The operational reserve passes; reported soft-quota grace is39minutes. It has not expired at this observation. Check live quota next time and retain the existing guard; no fitting sources, checkpoints, queued dependencies or parameter summaries were changed.
