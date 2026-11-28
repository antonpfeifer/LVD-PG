"""Normalized Float64 reference diagnostics; no training/cache mutation."""
from pathlib import Path
import gzip
import hashlib
import json
import math
import os
import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def atomic_npz(path, **values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **values)
    tmp.replace(path)


def lse(values, axis=0):
    return np.logaddexp.reduce(values, axis=axis)


class Circuit:
    def __init__(self, path):
        self.nodes = []
        scopes = []
        self.leaves = {}
        self.max_normalization_correction = 0.0
        for line in (gzip.open(path,"rt") if str(path).endswith(".gz") else Path(path).open()):
            w = line.split()
            if not w or w[0] in ('c', 'jpc'):
                continue
            kind, idx = w[0], int(w[1])
            assert idx == len(self.nodes), ('non-topological checkpoint', path, idx)
            if kind == 'C':
                key, params = int(w[3]) - 1, np.asarray(w[4:], dtype=np.float64)
                assert np.isfinite(params).any() and not np.isnan(params).any()
                correction = float(lse(params))
                self.max_normalization_correction = max(self.max_normalization_correction, abs(correction))
                params = params - correction
                scope = frozenset([key])
                self.leaves.setdefault(key, []).append(idx)
            else:
                assert kind in ('S', 'P'), kind
                key = np.asarray(w[4::2] if kind == 'S' else w[4:], dtype=np.int64)
                assert len(key) == int(w[3]) and len(key) > 0 and np.all(key < idx)
                if kind == 'S':
                    params = np.asarray(w[5::2], dtype=np.float64)
                    correction = float(lse(params))
                    self.max_normalization_correction = max(self.max_normalization_correction, abs(correction))
                    params = params - correction
                    assert all(scopes[k] == scopes[key[0]] for k in key), 'non-smooth sum'
                    scope = scopes[key[0]]
                else:
                    params = None
                    allvars = [v for k in key for v in scopes[k]]
                    assert len(set(allvars)) == len(allvars), 'non-decomposable product'
                    scope = frozenset(allvars)
            scopes.append(scope)
            self.nodes.append((kind, key, params))
        assert self.nodes[-1][0] == 'S', 'expected multi-head JPC wrapper'
        self.heads = self.nodes[-1][1]
        assert self.max_normalization_correction < 1e-3
        expected = frozenset(self.leaves)
        assert all(scopes[h] == expected for h in self.heads)

    def evaluate(self, labels, token_leaf_values=None, batch=128):
        """labels=-1 means missing. token_leaf_values maps leaf IDs to log values."""
        out = np.empty((len(labels), len(self.heads)), dtype=np.float64)
        for start in range(0, len(labels), batch):
            end = min(start + batch, len(labels))
            block = labels[start:end]
            values = np.empty((len(self.nodes), len(block)), dtype=np.float64)
            for idx, (kind, key, params) in enumerate(self.nodes):
                if kind == 'C':
                    if token_leaf_values is not None:
                        values[idx] = token_leaf_values[idx][start:end]
                    else:
                        y = block[:, key]
                        assert np.all((y >= -1) & (y < len(params)))
                        values[idx] = np.where(y >= 0, params[np.maximum(y, 0)], 0.0)
                elif kind == 'P':
                    values[idx] = values[key].sum(axis=0)
                else:
                    values[idx] = lse(values[key] + params[:, None], axis=0)
            out[start:end] = values[self.heads].T
        assert np.isfinite(out).all()
        return out


class Emission:
    """Sparse exact Float64 version of count/backoff/floor/renormalization.

    alpha must be positive. All empty categories fall back to the same empirical
    backoff as the original alpha=1 pipeline. Labels and token IDs are zero-based.
    """
    def __init__(self, x, y, k, backoff, alpha=1.0, floor=1e-9):
        self.k, self.v = int(k), len(backoff)
        self.b = np.asarray(backoff, dtype=np.float64)
        self.alpha, self.floor = float(alpha), float(floor)
        assert self.alpha > 0 and np.isclose(self.b.sum(), 1)
        x, y = np.asarray(x, dtype=np.int64), np.asarray(y, dtype=np.int64)
        assert np.all((x >= 0) & (x < self.v)) and np.all((y >= 0) & (y < k))
        self.keys, self.counts = np.unique(y * self.v + x, return_counts=True)
        self.counts = self.counts.astype(np.float64)
        self.ky, self.kx = self.keys // self.v, self.keys % self.v
        self.n = np.bincount(y, minlength=k).astype(np.float64)
        self.den = self.n + self.alpha
        # At n=0 the original uses b directly, including when alpha != 1.
        self.den[self.n == 0] = self.alpha
        sb = np.sort(self.b)
        prefix = np.r_[0.0, np.cumsum(sb)]
        threshold = self.floor * self.den / self.alpha
        nf = np.searchsorted(sb, threshold, side='left')
        extra = nf * self.floor - self.alpha * prefix[nf] / self.den
        # Counted tokens are above the floor for the production data. Handle
        # the general case by subtracting the baseline floor and adding the
        # counted-token correction explicitly.
        base = self.alpha * self.b[self.kx] / self.den[self.ky]
        actual = (self.counts + self.alpha * self.b[self.kx]) / self.den[self.ky]
        adjustments = np.maximum(actual, self.floor) - np.maximum(base, self.floor)
        base_mass = self.alpha / self.den + extra
        self.norm = base_mass + np.bincount(self.ky, weights=adjustments, minlength=k)
        assert np.isfinite(self.norm).all() and np.all(self.norm > 0)

    def lookup(self, tokens):
        tokens = np.asarray(tokens, dtype=np.int64)
        query = np.arange(self.k, dtype=np.int64)[:, None] * self.v + tokens[None, :]
        found = np.searchsorted(self.keys, query)
        counts = np.zeros(query.shape, dtype=np.float64)
        if len(self.keys):
            present = (found < len(self.keys)) & (self.keys[np.minimum(found, len(self.keys)-1)] == query)
            counts[present] = self.counts[found[present]]
        return np.maximum((counts + self.alpha * self.b[tokens][None, :]) / self.den[:, None], self.floor) / self.norm[:, None]

    def maximum(self):
        # Exact max over all labels without allocating a K by V dense table.
        best = np.maximum(self.alpha * self.b * np.max(1 / (self.den * self.norm)),
                          self.floor * np.max(1 / self.norm))
        seen = np.maximum((self.counts + self.alpha * self.b[self.kx]) / self.den[self.ky], self.floor) / self.norm[self.ky]
        np.maximum.at(best, self.kx, seen)
        return best

    def check_dense(self, labels):
        """Independent dense rows and Float32 legacy arithmetic on real inputs."""
        errors, float32_errors = [], []
        for label in labels:
            counts = np.zeros(self.v, dtype=np.float64)
            take = self.ky == label
            counts[self.kx[take]] = self.counts[take]
            row = (counts + self.alpha * self.b) / self.den[label]
            row = np.maximum(row, self.floor)
            row /= row.sum()
            actual = self.lookup(np.arange(self.v))[label] if self.v < 100 else None
            if actual is None:
                ids = np.unique(np.r_[self.kx[take][:32], [0, self.v-1]])
                actual = self.lookup(ids)[label]
                row = row[ids]
            else:
                ids = np.arange(self.v)
            errors.append(float(np.max(np.abs(row - actual))))
            b32 = self.b.astype(np.float32)
            raw32 = (counts.astype(np.float32) + np.float32(self.alpha) * b32) / np.float32(self.den[label])
            raw32 = np.maximum(raw32, np.float32(self.floor))
            raw32 /= raw32.sum(dtype=np.float32)
            float32_errors.append(float(np.max(np.abs(raw32[ids].astype(np.float64) - actual))))
        assert max(errors, default=0) < 1e-10
        assert max(float32_errors, default=0) < 2e-6
        return {'dense_float64_max_abs_error': max(errors, default=0),
                'legacy_float32_max_abs_probability_error': max(float32_errors, default=0)}


def metrics(logp, lengths):
    tokens = int(np.sum(lengths, dtype=np.int64))
    nll = -math.fsum(map(float, logp))
    assert tokens > 0 and math.isfinite(nll)
    return {'sentences': len(lengths), 'real_tokens': tokens, 'nll_nats': nll,
            'bpt': nll / tokens / math.log(2), 'perplexity_units': math.exp(nll / tokens)}
