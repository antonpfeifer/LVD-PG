# Random-parameter control on the existing LVD token-cluster target

This isolated experiment keeps the exact 200 saved non-PG cluster circuit
graphs, including shared nodes, the original token-cluster labels and outer
sentence groups. Every categorical and sum-node parameter is reset with the
same `init_parameters(...; perturbation=0.4)` rule used by the LVD arm.
Teacher-provided inner-head assignments are not used. Instead, every minibatch
infers head responsibilities `r_h(y)=p_h(y)/sum_j p_j(y)` under a fixed uniform
head mixture and updates the shared circuit parameters with those flows.

The original LVD arm also began with random parameters, but used supervised
head assignments. This is therefore a control for that LVD head supervision
on a fixed graph and fixed cluster target. The inherited graph and clusters
remain teacher-derived; this is not a fully teacher-free baseline. It cannot
isolate every aspect of LVD structure learning.

Each of three independent random seeds trains all 200 components for exactly
50 epochs, batch size min(256, group size), pseudocount 0.1, no soft regularizer,
and inertia `0.9 + (0.99-0.9)*(epoch-1)/50`. As in the original multihead LVD
optimizer, shuffled incomplete final minibatches are dropped. Training uses
the complete saved cluster-label rows, including the original padding-label
treatment; evaluation marginalizes padding and excludes it from the denominator.
There is no validation selection or early stopping: the final epoch is primary.
Three seeds provide a repeatability check; each seed receives the same epoch
budget as the original single LVD arm. The total control compute is larger.

The two fixed evaluation cohorts are exactly those already used for LVD:
20,000 matched validation sentences and the secondary 5,000-sentence native
validation cohort. The historical validation exposure is retained and disclosed.
All heads are marginalized uniformly at evaluation. The report checks exact
coverage, source hashes, labels, graph identity, finite scores, and normalization.
It reports each seed against the saved LVD, independent-frequency and uniform
baselines; it does not select the best control seed. A paired-sentence bootstrap
is conditional on each fitted model and is not training-seed/article uncertainty.

PPL = exp(-sum LL / N); BPT = -sum LL / (N ln 2), with N the number of
nonpadding positions. Python Decimal precision 60 and math.fsum cross-check
aggregation. Display rounding only: PPL 2 decimals, BPT 4, nearest ties to even.

A GPU smoke gate checks exact posterior responsibilities against independent
CPU probabilities, one minibatch against conventional mixture EM, complete
parameter reset, sharing/topology preservation, checkpoint round-trip, real-data
training, and independent Float64 CPU/GPU likelihood agreement including missing
positions. Full jobs require its successful completion. Array workers resume
from atomic epoch checkpoints; original data, models, caches and jobs stay intact.
Only small cluster checkpoints and likelihood arrays are produced. Storage is
checked before submission and before each component; no cleanup is performed.

Remote directory:
`/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/random_cluster_control_20261027`.
Submission IDs, source hashes, and supersessions are recorded in `jobs.json`.
