# Cache-first I/O prototype

The existing engine reads both token embedding subsets for every position before kmeans checks its annotation cache. This can cause unnecessary reads even with valid fixed labels. It is a source-level explanation for avoidable I/O; it does not establish the root cause of the current kernel waits.

This isolated prototype first reads the locked token cache and verifies training/validation row counts, integer support and dimensions. Valid labels are returned unchanged. A miss falls back to the existing feature-loading/kmeans path. Exact source reversal recovers the frozen parent engine byte for byte, so training, growth, pruning, emission mapping, seed logic and scoring code are unchanged. No active engine is edited.

CPU validation compares every K800 cache for the four fixed groups with a direct read and checks adversarial miss/shape/support/corruption/empty-validation cases. A separate real GPU smoke uses the full first group, cached K800, L2, EM1, heads2to3, and refuses any token-feature read caused by a cache miss. It must pass EM/growth/checkpoint IO, native CPU/GPU likelihood and all-missing normalization before any trial uses this optimization.

This is a prototype validation namespace only. No existing trial is migrated or marked complete by it, and no result is promoted. If GPU validation passes, create fresh namespaces for unfinished fitting work, preserve completed/active originals, record exact supersession and source/data/checkpoint provenance, and update combined numerical audit to recognize the I/O-only source transition explicitly. Historical baseline comparison and all later confirmation/global/full-data gates still apply.

## Packaging correction

This fresh namespace supersedes cache probe47579443, which failed before any fitting manifest or training because its wrapper expected a local evidence.jl copy. The complete package now contains that unchanged helper and records its hash. Engine/training behavior and the validated cache-first source are unchanged. Preserve the failed job/log/previous source snapshot; no existing fitting output was rewritten.
