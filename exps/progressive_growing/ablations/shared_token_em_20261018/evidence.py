"""Exact fixed, shared token emissions as soft evidence for existing PCs.

No new clusters, no head-specific emissions and no restricted/OOV vocabulary.
Every vocabulary entry is retained in normalization, including unseen tokens.
"""
import json
from pathlib import Path
import numpy as np


def prepare(repo, cid, k=800, sentence_clusters=200, alpha=1.0):
    repo = Path(repo)
    data = repo / 'exps/LVD_for_wikitext/data/data_wikitext/10M'
    cache = repo / 'exps/progressive_growing/temp/temp_wikitext/global_indep_cls'
    meta = json.loads((data / 'model_metadata.json').read_text())
    v, pad = int(meta['vocab_size']), int(meta['pad_token_id'])
    outer = np.load(cache / f'clusters_{sentence_clusters}_sentence.npz')
    raw = []
    for split, key in [('train', 'trn'), ('test', 'val')]:
        all_raw = np.load(data / f'data_{split}.npy', mmap_mode='r')
        idx = np.flatnonzero(outer[f'sentence_cls_ids_{key}'] == cid)
        raw.append(np.asarray(all_raw[idx], dtype=np.int32))
    trn, val = raw
    p = trn.shape[1]
    valid_train = (trn != pad) & (trn >= 0) & (trn < v)
    valid_val = (val != pad) & (val >= 0) & (val < v)
    backoff = np.bincount(trn[valid_train], minlength=v).astype(np.float64)
    backoff = (backoff / backoff.sum()).astype(np.float32)
    evidence = [np.zeros((len(x), p, k), dtype=np.float32) for x in raw]
    token_ids = []
    for pos in range(p):
        tag = f'cid{cid}_s{sentence_clusters}' if sentence_clusters != 400 else f'cid{cid}'
        f = cache / f'clusters_{k}_token_pos{pos+1}_{tag}.npz'
        d = np.load(f)
        labels = d['sentence_cls_ids_trn'].astype(np.int64) - 1
        assert len(labels) == len(trn)
        assert labels.min() >= 0 and labels.max() < k
        token_ids.append(labels)
        counts = np.zeros((k, v), dtype=np.float32)
        keep = valid_train[:, pos]
        np.add.at(counts, (labels[keep], trn[keep, pos]), np.float32(1))
        n = counts.sum(1, dtype=np.float32)
        counts += np.float32(alpha) * backoff[None, :]
        counts /= (n + np.float32(alpha))[:, None]
        np.maximum(counts, np.float32(1e-9), out=counts)
        counts /= counts.sum(1, dtype=np.float32)[:, None]
        np.log(counts, out=counts)
        for ev, x, mask in zip(evidence, raw, [valid_train, valid_val]):
            ids = np.flatnonzero(mask[:, pos])
            # Chunk the gather to avoid another full [N,K] temporary.
            for start in range(0, len(ids), 2048):
                rows = ids[start:start+2048]
                ev[rows, pos, :] = counts[:, x[rows, pos]].T
        print(f'cid={cid} evidence position={pos+1}/{p}', flush=True)
    return (evidence[0], evidence[1], valid_train.sum(1).astype(np.int32),
            valid_val.sum(1).astype(np.int32), np.stack(token_ids, axis=1).astype(np.int32))
