"""Collate one ablation tag into a results TSV.

Usage: collate_ablation.py <temp_logs_dir> <ABL_TAG> <out_tsv>

Finds the task dir `*_abl_<ABL_TAG>` (plus `<task>_parallel.log` and
`tokens/<cid>.log` inside it) and writes one row per finished cid:
cid, trn_weight, val_weight, cluster trn/val bpd, token trn/val bpd+ppl.
Unfinished cids are skipped (rerun the tag to fill them in).
"""

import glob
import os
import re
import sys

logs_dir, abl_tag, out_tsv = sys.argv[1:4]

cands = sorted(glob.glob(os.path.join(logs_dir, f"*_abl_{abl_tag}")))
if not cands:
    print(f"no task dir for tag {abl_tag} in {logs_dir}")
    sys.exit(1)
task = cands[0]
print(f"task dir: {task}")

NUM = r"([\d.eE+-]+|NaN)"
ppat = re.compile(rf"cid:\s*(\d+)\s+trn:\s*{NUM}\s+(\d+);\s*val:\s*{NUM}\s+(\d+)")
tpat = re.compile(rf"trn:\s*{NUM}\({NUM}\)\s*val:\s*{NUM}\({NUM}\)")

rows = {}
parlog = os.path.join(os.path.dirname(task), os.path.basename(task) + "_parallel.log")
if os.path.isfile(parlog):
    for line in open(parlog):
        m = ppat.search(line)
        if m and "FAILED" not in line:
            cid = int(m.group(1))
            rows[cid] = [cid, m.group(3), m.group(5), m.group(2), m.group(4), "", "", "", ""]

for f in glob.glob(os.path.join(task, "tokens", "*.log")):
    cid = int(re.search(r"(\d+)\.log", f).group(1))
    m = tpat.search(open(f).read())
    if m and cid in rows:
        rows[cid][5:9] = [m.group(1), m.group(2), m.group(3), m.group(4)]

with open(out_tsv, "w") as io:
    io.write("cid\ttrn_weight\tval_weight\tcl_trn_bpd\tcl_val_bpd\ttok_trn_bpd\ttok_trn_ppl\ttok_val_bpd\ttok_val_ppl\n")
    for cid in sorted(rows):
        io.write("\t".join(map(str, rows[cid])) + "\n")
print(f"wrote {len(rows)} rows -> {out_tsv}")
