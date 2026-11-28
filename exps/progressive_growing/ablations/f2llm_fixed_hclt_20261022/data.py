"""Read-only reference data; all new caches live in the experiment directory."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np

ROOT = Path(os.environ['BASE_PATH'])
EXP = Path(os.environ['FIXED_EXP'])
DATA = ROOT / 'exps/LVD_for_wikitext/data/data_wikitext/10M'
CACHE = ROOT / 'exps/progressive_growing/temp/temp_wikitext/global_indep_cls'


def raw(split, cid=0, limit=0):
    x = np.load(DATA / f'data_{split}.npy', mmap_mode='r')
    if cid:
        labels = np.load(CACHE / 'clusters_200_sentence.npz')
        key = 'sentence_cls_ids_trn' if split == 'train' else 'sentence_cls_ids_val'
        idx = np.flatnonzero(labels[key] == cid)
        x = x[idx[:limit] if limit else idx]
    elif limit:
        x = x[:limit]
    # PyCall requests a writable buffer; mmap sources remain read only.
    return np.array(x, dtype=np.int32, order='C', copy=True)


def metadata():
    return json.loads((DATA / 'model_metadata.json').read_text())


def labels(cid, out):
    """Reuse exact reference annotations where present; never refit a saved cache."""
    from kmeans import train_kmeans_model, pred_kmeans_clusters
    path = Path(out) / 'labels.npz'
    if path.exists():
        z = np.load(path)
        return z['tokens'], z['heads']
    outer = np.load(CACHE / 'clusters_200_sentence.npz')['sentence_cls_ids_trn']
    idx = np.flatnonzero(outer == cid)
    k = min(800, len(idx))
    features = np.load(DATA / 'tokenfeat_train.npy', mmap_mode='r')
    tokens = []
    provenance = []
    for p in range(features.shape[1]):
        f = CACHE / f'clusters_{k}_token_pos{p+1}_cid{cid}_s200.npz'
        if f.exists():
            z = np.load(f)['sentence_cls_ids_trn']
            assert len(z) == len(idx), f'Stale reference cache: {f}'
            provenance.append({'path': str(f), 'sha256': hashlib.sha256(f.read_bytes()).hexdigest()})
        else:
            subset = np.ascontiguousarray(features[idx, p], dtype=np.float32)
            centers = train_kmeans_model(subset, k)
            z = pred_kmeans_clusters(centers, subset)
            np.save(Path(out) / f'centers_pos{p+1}.npy', centers)
            provenance.append({'position': p + 1, 'fit': 'training only, reference helper'})
        assert np.min(z) >= 1 and np.max(z) <= k
        tokens.append(np.asarray(z, dtype=np.int32) - 1)
    sentence = np.load(DATA / 'sentencefeat_train.npy', mmap_mode='r')
    subset = np.ascontiguousarray(sentence[idx], dtype=np.float32)
    centers = train_kmeans_model(subset, min(4, len(idx)))
    heads = np.asarray(pred_kmeans_clusters(centers, subset), dtype=np.int32)
    # Populate an empty head from a large head, using training rows only.
    for h in range(1, min(4, len(idx)) + 1):
        if not np.any(heads == h):
            counts = np.bincount(heads)
            donor = np.flatnonzero(heads == np.argmax(counts))[0]
            heads[donor] = h
    tokens = np.stack(tokens, axis=1)
    np.savez(path, tokens=tokens, heads=heads)
    (Path(out) / 'annotation_sources.json').write_text(json.dumps(provenance, indent=2))
    return tokens, heads


def phi(raw_tokens, token_labels, position, k):
    m = metadata()
    v, pad = m['vocab_size'], m['pad_token_id']
    keep = (raw_tokens >= 0) & (raw_tokens < v) & (raw_tokens != pad)
    backoff = np.bincount(raw_tokens[keep], minlength=v).astype(np.float64)
    backoff /= backoff.sum()
    p = int(position) - 1
    counts = np.zeros((int(k), v), dtype=np.float32)
    rows = keep[:, p]
    np.add.at(counts, (token_labels[rows, p], raw_tokens[rows, p]), np.float32(1))
    n = counts.sum(axis=1, dtype=np.float32)
    counts += backoff.astype(np.float32)[None, :]  # reference alpha = 1
    counts /= (n + np.float32(1))[:, None]
    np.maximum(counts, np.float32(1e-9), out=counts)
    counts /= counts.sum(axis=1, keepdims=True, dtype=np.float32)
    return counts


def raw_tree(sample=200000):
    """Sparse empirical token MI; no teacher labels/features are read."""
    from scipy.sparse.csgraph import minimum_spanning_tree
    from scipy.sparse import csr_matrix
    path = EXP / 'random' / 'raw_tree.npz'
    if path.exists():
        return np.load(path)['edges']
    x = np.load(DATA / 'data_train.npy', mmap_mode='r')
    rng = np.random.default_rng(20261022)
    idx = np.sort(rng.choice(len(x), min(sample, len(x)), replace=False))
    x = np.asarray(x[idx], dtype=np.int64)
    m = metadata()
    v, pad = m['vocab_size'], m['pad_token_id']
    d = x.shape[1]
    mi = np.zeros((d, d), dtype=np.float64)
    for a in range(d):
        for b in range(a + 1, d):
            keep = (x[:, a] >= 0) & (x[:, a] < v) & (x[:, a] != pad)
            keep &= (x[:, b] >= 0) & (x[:, b] < v) & (x[:, b] != pad)
            left, right = x[keep, a], x[keep, b]
            if len(left):
                pairs, counts = np.unique(left * v + right, return_counts=True)
                ca = np.bincount(left, minlength=v)
                cb = np.bincount(right, minlength=v)
                score = np.sum((counts / len(left)) * np.log(counts * len(left) / (ca[pairs // v] * cb[pairs % v])))
                mi[a, b] = mi[b, a] = max(0, score)
        print(f'raw-token MI position {a+1}/{d}', flush=True)
    tree = minimum_spanning_tree(csr_matrix(-(mi + 1e-12))).tocoo()
    edges = np.column_stack((tree.row + 1, tree.col + 1)).astype(np.int32)
    assert len(edges) == d - 1
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, edges=edges, mutual_information=mi, training_row_ids=idx)
    return edges


def inventory():
    result = {'metadata': metadata(), 'files': {}}
    for name in ['data_train.npy', 'data_test.npy', 'model_metadata.json']:
        f = DATA / name
        sha = hashlib.sha256()
        with f.open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                sha.update(block)
        row = {'path': str(f), 'sha256': sha.hexdigest(), 'bytes': f.stat().st_size}
        if name.endswith('.npy'):
            row['shape'] = list(np.load(f, mmap_mode='r').shape)
        result['files'][name] = row
    result['outer_cache_sha256'] = hashlib.sha256((CACHE / 'clusters_200_sentence.npz').read_bytes()).hexdigest()
    (EXP / 'data_inventory.json').write_text(json.dumps(result, indent=2))
    return result
