"""Verify all paired results independently and produce the final research report."""
from decimal import Decimal as D, getcontext, ROUND_HALF_EVEN
import json
import math
from pathlib import Path

getcontext().prec = 60
root = Path(__file__).resolve().parent
comparison = json.loads((root / "comparison.json").read_text())
assert len(comparison["paired_completed"]) == comparison["expected_pairs"] == 6


def fmt(value):
    return str(D(value).quantize(D(".01"), rounding=ROUND_HALF_EVEN))


def checked_ppl(metric):
    ll, n = D(str(metric["sum_conditional_loglikelihood"])), D(metric["windows"])
    value = (-ll / n).exp()
    assert abs(value - D(metric["decimal_conditional_ppl"])) < D("1e-40")
    assert math.isclose(float(value), math.exp(-float(ll) / int(n)), rel_tol=1e-12)
    assert math.isclose(float(value), metric["conditional_ppl"], rel_tol=1e-12)
    return value


rows, secondary, records, hashes = [], [], [], set()
for paired in comparison["paired_completed"]:
    h = paired["states"]
    arms = {arm: json.loads((root / "results" / f"{arm}_h{h}_seed20261018" / "final.json").read_text())
            for arm in ("random", "lvd")}
    assert arms["random"]["data"] == arms["lvd"]["data"]
    for arm, run in arms.items():
        assert run["arm"] == arm and run["states"] == h and run["seed"] == 20261018
        assert run["epochs"] == (25 if h < 750 else 35)
        hashes.add(run["sources_sha256"]["hmm.py"])
        for key in ("batch_size", "eval_batch_size", "smoothing"):
            assert arms["random"]["configuration"][key] == arms["lvd"]["configuration"][key]
        for protocol in ("primary_final_schedule", "secondary_validation_selected"):
            assert run[protocol]["test"]["windows"] == 245538
            checked_ppl(run[protocol]["test"])
            checked_ppl(run[protocol]["validation"])
    a, b = [checked_ppl(arms[arm]["primary_final_schedule"]["test"]) for arm in ("random", "lvd")]
    gain = 100 * (1 - b / a)
    assert abs(gain - D(paired["ppl_reduction_percent"])) < D("1e-40")
    rows.append(f"| {h} | {fmt(a)} | {fmt(b)} | {fmt(gain)}% |")
    records.append({"states": h, "random_ppl": str(a), "lvd_ppl": str(b), "reduction_percent": str(gain)})
    sa, sb = [checked_ppl(arms[arm]["secondary_validation_selected"]["test"]) for arm in ("random", "lvd")]
    ea, eb = [arms[arm]["secondary_validation_selected"]["epoch"] for arm in ("random", "lvd")]
    secondary.append(f"| {h} | {fmt(sa)} | {fmt(sb)} | {ea} / {eb} |")
assert len(hashes) == 1, "The HMM mathematics must match across every arm and state count"
coverage = json.loads((root / "annotation_validation.json").read_text())
assert coverage["status"] == "passed" and coverage["all_training_windows_labelled"]
wins = sum(D(r["lvd_ppl"]) < D(r["random_ppl"]) for r in records)
largest = records[-1]
smallest = records[0]

report = f"""# Original LVD WikiText-2/BERT reproduction: completed results

Completed on Palma; both final sweep jobs, `47345000` (random) and `47345001`
(BERT LVD), ended with exit code 0. All six published state sizes finished in both
arms. The full annotations cover every training window and passed range/shape,
center-finiteness and hash validation.

The reconstructed BERT-initialized HMM has lower final test perplexity at {wins}
of the six matched sizes, but the gains shrink with size. At the largest size it
is slightly worse: **{fmt(D(largest['lvd_ppl']))} versus {fmt(D(largest['random_ppl']))}**.
This experiment does not establish superiority over the current sentence LVD-PG
pipeline and does not reproduce a strong scaling advantage from BERT initialization.

## Primary result: final epoch of the fixed paper schedule

Lower perplexity is better. Positive reduction favors BERT; negative reduction
means BERT is worse. No model size or stopping protocol was selected using test
performance.

| States per hidden position | Random initialization | BERT LVD initialization | PPL reduction from BERT |
|---|---:|---:|---:|
{chr(10).join(rows)}

The benefit is {fmt(D(smallest['reduction_percent']))}% at the smallest size and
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
{chr(10).join(secondary)}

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
"""
(root / "Results.md").write_text(report)
(root / "verified_metrics.json").write_text(json.dumps({
    "pairs": records, "decimal_precision": 60, "hmm_sha256": next(iter(hashes)),
    "checks": "All primary/secondary PPL recomputed from LL and N; Float64 and stored Decimal agree; configurations and coverage checked",
    "rounding": "Final display only, two decimals, ROUND_HALF_EVEN"}, indent=2) + "\n")
print("\n".join(rows))
print("Verified all six pairs and wrote Results.md and verified_metrics.json")
