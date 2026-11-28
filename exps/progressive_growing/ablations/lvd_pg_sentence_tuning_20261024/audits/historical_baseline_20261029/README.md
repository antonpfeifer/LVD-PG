# Historical baseline diagnostic

Read-only checkpoint comparison using original reference and seeded control on the same four groups. Historical checkpoint/cache files are never rewritten. Emissions are fitted on training tokens only, using the control's fixed label snapshot, after checking it matches the current shared reference labels. Historical checkpoint training label hashes and seed were not recorded, so that provenance limitation remains.

The real GPU smoke evaluates both checkpoints on the first full group, checks native CPU/GPU likelihood and all-missing normalization, and reproduces the control likelihood from its saved checkpoint. The subsequent full diagnostic evaluates the remaining three groups, rechecks all identities, and scores development only. Historical validation exposure is disclosed. A numerical discrepancy blocks conclusions and requires investigation; a tie is not an optimality claim.

Source, input, annotation, checkpoint and output identities are frozen. `input_identity.json` is never overwritten. All output is isolated under this directory. The historical comparison is conditional on common outer groups, not global PPL. Alpha remains 1 for this comparison.
