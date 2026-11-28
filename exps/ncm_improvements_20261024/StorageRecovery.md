# Checkpoint storage failure and recovery

Production job `47466003` failed during the first full-data soft-EM epoch while atomically writing `resume.tmp.pt`. The saved `resume.pt` remained intact. The diagnosing-bugs workflow reproduced the failure with a size-matched save/reload; a tiny write passed, but writing the complete checkpoint failed. GPFS reported the user's scratch usage at the hard quota (6144 GB); the filesystem itself had free capacity and free inodes.

Only this isolated suite was changed. A verified lossless local archive retained 13 redundant intermediate checkpoints from completed development screens, totaling 4344491673 original bytes. Every uncompressed member's SHA256 was checked before releasing its remote copy. Selected screen/group models, full-model artifacts, teacher artifacts and the production recovery checkpoint stayed on Palma. No previous experiment or other user job was altered.

Archive: `results/storage_recovery/completed_screen_intermediates.tar.gz` (1713614842 bytes).
SHA256: `f16e547bdebd9dabf142f3b516de8f8c8a718d566db06e3e171b882bbf6f8290`.
The per-file paths, sizes and original SHA256 values are retained in `results/storage_recovery/plan.json` and the remote `outputs/storage_recovery_archive.json`. Preserve this archive and manifest: they are the recoverable copies of the released intermediates. Any future archive batch must use a separate destination and receipt. The archiving helper refuses to overwrite an existing verified archive. Its bounded batch and mandatory local-space reserve avoid exhausting the local workspace.

After releasing the archived copies, GPFS reported 6140 GB used against the 6144 GB hard limit. The original full-size checkpoint write/reload probe then passed, checking exact equality of all reloaded values and the unchanged original checkpoint hash. Stored joint posterior mass agrees with the saved row count within the declared tolerance. The failed 64-byte temporary checkpoint is preserved as `outputs/full/combined/soft/failed-47466003-resume.tmp.pt`.

Recovery checkpoint SHA256: `f77d706d7c233bf88ac1abc97e8034af3d4c44902f8c6319d0d273e59963ab44`.
Saved first-epoch rows: 4864000; saved nonpad tokens: 125309602.
Core implementation SHA256: `e902df3e84a2efee7cbd9fcc189ed28626e77cd5fc1cb12239b0d0372f8d0db5` (unchanged).
Verification receipt: `outputs/storage_recovery.json`; full failed-run log: `results/storage_recovery/failed-production-47466003.log`.

Replacement production job `47488902` resumed the compatible partial EM statistics with the same teacher, student, frozen budgets and code. It has a 24-hour limit on `gpu4090`. Launch verification confirmed RUNNING state and progress from the saved offset. The failed job and replacement are both recorded in `jobs.json`. Monitoring continues until complete scoring and independent PPL/accounting verification; no final test result is available yet.

## Subsequent verified completion

Replacement `47488902` completed training and all 2M test scores successfully. Local aggregate checks, exact split counts, provenance hashes and successful final accounting are recorded in `Results.md` and `verification.json`. The archive and its manifest remain required retained artifacts.
