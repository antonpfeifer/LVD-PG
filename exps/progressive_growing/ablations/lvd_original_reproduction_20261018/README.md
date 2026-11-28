# Original LVD WikiText-2/BERT reproduction on Palma

**Completed:** all six model sizes finished for both arms. The final jobs
`47345000` and `47345001` exited successfully. See `Results.md` for the outcome
and `verified_metrics.json` for independent numerical checks. The following
protocol and repair history are preserved for reproduction.

Purpose: reconstruct the original paper's language experiment, without progressive
growing, and test BERT initialization against random initialization of the same
HMM. This does not establish superiority over sentence LVD-PG.

Remote directory:
`/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/lvd_original_reproduction_20261018`.
All existing source files, data, checkpoints and unrelated jobs remain unchanged.
The local `sources/` PDFs were read-only.

## Paper protocol retained

- Canonical word-level WikiText-2; separate original train/valid/test streams.
- Actual downloaded vocabulary: 33,278 words, all present in training.
- Every length-32 sliding window, stride one; no padding or cross-split windows.
- An untied categorical HMM with 32 hidden states along the chain, each taking
  `h` values. The published sweep is `h=128,256,512,750,1024,1250`.
- Independent clustering of each position's BERT suffix representation, then
  complete-data count initialization of emissions, transitions and initial prior.
- Discard observed labels and run EM on marginal observed-word likelihood.
- Published schedule: 20 epochs at mixing coefficient 0.1 for h<750, otherwise
  30; then five epochs at 0.01. Same schedule for random and LVD arms.
- Update normalized parameters by
  `theta_new = (1-rate)*theta_old + rate*theta_EM_batch`, matching Appendix B.1.
- Primary final result uses the fixed schedule; a secondary checkpoint is selected
  by validation conditional PPL. Test data are first scored after training ends.

Verified corpus counts (computed in Python from downloaded files):

| Split | Stream words | Sliding windows / prediction targets |
|---|---:|---:|
| Train | 2088628 | 2088597 |
| Validation | 217646 | 217615 |
| Test | 245569 | 245538 |

Formula: windows = stream words − 32 + 1. Every prediction target has the previous
31 words as context. The first 31 words in each split are context only.

## Explicit reconstruction choices

The original language runner has not been recovered from the current official
code location. The paper omits these settings, so this is a documented
reconstruction, not an exact source-code replication:

- `google-bert/bert-base-uncased`, pinned cached revision
  `86b5e0934494bd15c9632b12f734a8a67f723594`.
- Re-encode each suffix independently and mean-pool final hidden subword states,
  excluding BERT special tokens and padding. WordPiece is internal to BERT only;
  the HMM retains case-sensitive WikiText word IDs.
- BERT mixed Float16 inference and stored Float16 features; pooling and clustering
  in Float32; HMM Float32 with TF32 disabled.
- If BERT normalization removes all content subwords, encode its explicit `[UNK]`
  teacher token. Original WikiText word IDs, windows and counts remain unchanged.
  The vocabulary audit found standalone combining marks and a byte-order mark;
  the initial final-position worker failed on division by zero when mean-pooling
  such a suffix. This was not FP16 overflow. CPU tokenization and replay of the
  actual failing GPU batch verify the repair; see `empty_suffix_audit.json` and
  `precision_probe.json`. Any otherwise nonfinite mixed-precision batch is retried
  in Float32 and must pass finite checks; every fallback is recorded.
- One k-means run, 20 Lloyd iterations, deterministic uniform initial centers;
  fit on at most 256 training vectors per state, then assign **all** training
  windows. Cluster fitting thus uses a sampled subset, not every training vector.
  Empty centers restart from deterministic training vectors. No held-out fitting.
- Minibatch size 1024; seed 20261018. Pseudocount 0.001 per categorical entry;
  batch expected counts are multiplied by total_training_windows/batch_size before
  adding the pseudocount. This makes smoothing use a corpus-count scale.
- Random baseline: independently draw every categorical entry from Uniform(0.1,1)
  and normalize. This random distribution is a declared choice, not specified
  by the paper. Both arms subsequently use identical smoothing and EM.
- One seed; no claim about across-seed uncertainty.

Canonical PyTorch source preprocessing adds `<eos>` to every line including empty
lines. Its train/valid/test dictionary enumeration was checked against the
training-only word set: both contain the same 33,278 words. File hashes and exact
counts are saved in `data/manifest.json`.

## Evaluation and numerical checks

For each window, score all latent states by the HMM forward algorithm. Do not
use held-out BERT labels or choose an embedding-derived component.

`ell = log p(x1,...,x32) - log p(x1,...,x31)`

`conditional_PPL = exp(-sum(ell)/number_of_windows)`

`conditional_BPT = -sum(ell)/(ln(2)*number_of_windows)`

The last forward normalization factor directly gives the same conditional
likelihood; exhaustive enumeration independently verifies this identity.
Secondary joint BPT divides full window log likelihood by `32*number_of_windows`;
it is a different measure. Do not compare it directly to conditional PPL.

Final aggregation uses Python Float64 sums and an independent Decimal check at
50-digit precision. JSON preserves precision. Displayed scores should round only
at presentation, to nearest with ties to even, and state the displayed precision.

`test_hmm.py` exhaustively enumerates every observation and hidden configuration
of a tiny model, checks normalization, conditional likelihood and every EM update
against independently accumulated posterior counts. Passed on CPU and GPU.
`smoke.py` also executes the real cached BERT, clustering, full-word-vocabulary
HMM likelihood, GPU-vs-Float64-CPU comparison, and paper-size h128 minibatch EM.
The initial direct smoke job `47342196` completed with exit code 0.

## Jobs and continuation

`jobs.json` is authoritative. The initial annotation array `47342200` failed
before computation because its wrapper used Slurm's spool working directory.
That attempt remains recorded as superseded. The wrapper now uses the absolute
experiment directory and is checked through an actual Slurm smoke launch.

Palma's per-user submission cap prevented submitting a large array plus training.
The current annotation array batches eight positions per worker, with four
workers and concurrency two. After all 32 completion markers exist, `submit.py`
submits one sequential six-size sweep per arm. It uses a lock and recorded job
IDs to avoid duplicates. Training is deferred until annotation frees submission
slots. If all annotations are complete but training is absent, rerun `submit.py`.
Training submission additionally gates on `validate_annotations.py`: every
training-window label and center array must be complete, finite and in range;
label-array hashes are recorded in `annotation_validation.json`.
The initial model jobs `47343887` and `47343888` passed CPU/GPU checks but failed
before opening `train.py`: nested `srun` inherited invalid CPU-binding masks on
Palma's A100 nodes. Model training now runs directly as the batch allocation's
single Python process; allocation and GPU visibility remain managed by Slurm.
These failed attempts are preserved as superseded in `jobs.json`.
Never rerun `retry_initial_launch.py` for a different failure.

Annotation jobs requested one GPU, eight CPUs and 32 GB host memory. The first
training sweeps reached the 32 GB host-memory limit at h512, after completing
h128/h256 and recording epoch21 of h512 in each arm. Training resumes with
96 GB host memory, retaining the completed results and saved checkpoints.
Each training job requests one GPU, eight CPUs and at most 12 hours.
Repeated memory growth was independently traced to checkpoint serialization:
`torch.save` retained CPU storages through reference cycles until garbage
collection. A small-tensor replay of the actual writer retained all 40 saved
storages with automatic GC disabled; explicit GC released all of them. The writer
now collects those cycles after every atomic save, and releases the loaded resume
dictionary after copying its values. The regression replay retains zero old
storages after every save and verifies the saved tensor contents. This changes
memory management only; EM, parameters, seeds and evaluation remain unchanged.
See `checkpoint_memory_probe_before.json`, `checkpoint_memory_probe.json` and
`probe_checkpoint_memory.py`. Both arms completed h512; remaining work resumes
from h750 checkpoints. Superseded 96 GB attempts remain recorded in `jobs.json`.
The resumed training scheduler can use gpuh200mini, gpua100, gpuh200 or gpu4090.
The express partition is excluded because its per-user 60000 MB memory policy
does not permit the larger training allocation.
Annotation workers reuse completed position features and skip completed positions.
Training resumes at the last completed epoch from `resume.pt`, including the
NumPy shuffle state. A timeout within an epoch repeats only that epoch from its
saved start state. A completed `final.json` prevents duplicate training.

An hourly follow-up is attached to this chat to verify execution, repair this
experiment's failures when safe, collect results and stop after reporting. It
stays quiet during ordinary progress. App-based follow-up needs the computer and
desktop app running; the submitted Palma jobs continue independently.

Run `summarize.py` when all final results exist. It reports only completed
same-state pairs and writes the number of completed pairs explicitly. Do not
present an incomplete sweep as finished.

## Interpretation relative to current sentence LVD-PG

The current sentence pipeline uses Wikipedia text, other token vocabularies,
length filtering/padding, outer sentence clusters, inner token features and PG.
Its existing diagnostic scores also differ from the paper's conditional metric.
These are confounders, not a fair HMM-versus-PG benchmark.

The original design has a clear mechanism to test: labels supervise every hidden
chain state with the corresponding suffix scope, and EM subsequently optimizes
actual marginal word likelihood. Sentence labels alone do not give those same
complete hidden-state assignments; existing inner token features are not absent,
but play a different role. Optimizing hard token-cluster IDs can additionally
create an objective mismatch with word likelihood. Scope-aligned supervision and
true-token EM are plausible transferable improvements. Neither requires the
claim that removing progressive growing improves performance.

See `paper_protocol.md` for primary citations and additional limitations.
