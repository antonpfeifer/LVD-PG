# Atomic status writer repair, version 2

A parent task failed before preparing a model because concurrent launches used
the same temporary JSON pathname for the shared live-storage receipt. This
namespace gives every writer a unique temporary file and atomically replaces
the destination. Last-writer-wins semantics are appropriate for a live snapshot.

The Julia engine, fitting parameters, seeding, data inventory and scoring are
unchanged. The original Python wrapper is preserved beside the repaired copy.
All new manifests, checkpoints, evidence and caches belong to this repair root.
Completed and active parent models must not be replaced or retrained.

A concurrent multi-process file-write check and fresh real GPU smoke gate are
required before releasing the repaired array. This remains conditional native
likelihood screening, with even validation rows for development and odd rows
reserved for confirmation. Historical validation exposure is unchanged.
Parent K800/L16 remains the comparison control. Merge this root's completed
results with preserved parent runs using configuration and source/data identity.
