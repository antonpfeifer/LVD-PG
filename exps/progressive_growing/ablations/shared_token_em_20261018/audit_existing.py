"""Read-only audit of existing F2LLM sentence ablations on Palma."""
import json
import re
from pathlib import Path
import numpy as np

ROOT = Path('/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg')
TEMP = ROOT / 'exps/progressive_growing/temp/temp_wikitext'
DATA = ROOT / 'exps/LVD_for_wikitext/data/data_wikitext/10M'
meta = json.loads((DATA / 'model_metadata.json').read_text())
raw = np.load(DATA / 'data_test.npy', mmap_mode='r')
lengths = np.empty(len(raw), dtype=np.int64)
for start in range(0, len(raw), 20000):
    block = raw[start:start+20000]
    lengths[start:start+len(block)] = ((block != meta['pad_token_id']) & (block >= 0) & (block < meta['vocab_size'])).sum(1)
counts = {}
weights = {}
for s in (200, 400, 800):
    f = TEMP / 'global_indep_cls' / f'clusters_{s}_sentence.npz'
    if not f.exists():
        continue
    d = np.load(f)
    ids = d['sentence_cls_ids_val'].astype(np.int64)
    train_ids = d['sentence_cls_ids_trn'].astype(np.int64)
    assert len(ids) == len(lengths)
    counts[s] = np.bincount(ids, weights=lengths).astype(np.int64)
    weights[s] = np.bincount(train_ids).astype(np.int64)
num = r'([\d.eE+-]+|NaN)'
pat = re.compile(r'trn:\s*'+num+r'\('+num+r'\)\s*val:\s*'+num+r'\('+num+r'\)')
honest = re.compile(r'honest_tok_val_bpd:\s*'+num)
rows = []
for task in sorted((TEMP/'logs').iterdir()):
    if not task.is_dir() or task.name.startswith('d') or '_abl_' not in task.name:
        continue
    m = re.search(r'_indep(\d+)_', task.name)
    if not m or int(m[1]) not in counts:
        continue
    s = int(m[1]); cells = []
    for f in sorted((task/'tokens').glob('*.log')):
        cid = int(f.stem)
        t = f.read_text()
        matches = list(pat.finditer(t))
        if not matches:
            continue
        m = matches[-1]
        bpd = float(m[3]); corrected = list(honest.finditer(t))
        if '_rvocab' in task.name:
            if corrected:
                bpd = float(corrected[-1][1])
            else:
                continue  # shared OOV-bin scores cannot be ranked as token scores
        if not np.isfinite(bpd):
            continue
        cells.append(dict(cid=cid, train_sentences=int(weights[s][cid]),
                          val_tokens=int(counts[s][cid]), train_bpd=float(m[1]), val_bpd=bpd))
    nt = sum(c['val_tokens'] for c in cells)
    if not nt:
        continue
    bpt = sum(c['val_tokens']*c['val_bpd'] for c in cells)/nt
    rows.append(dict(task=task.name, clusters=s, n_cids=len(cells), val_tokens=nt,
                     conditional_bpt=bpt, conditional_ppl=2.**bpt, cells=cells))
for row in sorted(rows, key=lambda r:r['conditional_bpt']):
    print(json.dumps(row), flush=True)
