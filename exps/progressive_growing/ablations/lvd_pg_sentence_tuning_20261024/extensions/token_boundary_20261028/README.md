# Token-cluster upper-bound extension

K=1200 improved all four fixed development groups at seed 0 in the initial
screen. This isolated extension checks K=1600 with all other baseline settings
and the same raw fitting/development rows. It is preliminary conditional
screening, not global perplexity or confirmation. The historical validation
exposure disclosure still applies.

This reuses byte-identical, previously GPU-tested engine and launch logic;
all new manifests, caches, checkpoints and receipts belong to this child root.
Original model files and active trial definitions are unchanged. The engine's
absolute read-only includes/imports remain in the parent experiment; their
identity is recorded in source_snapshot.json. Do not edit those dependencies.

A new real GPU smoke is queued after the first-wave array finishes. K=1600
is gated on successful smoke completion. No larger sweep is released before
that check. Source/configuration changes after manifests require another
namespace. Parent K=800 is the comparison control; this child's summary has
no local baseline, so compare its evidence against that common parent control.
