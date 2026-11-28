"""Train a normalized outer mixture, then compare on identical validation rows."""
import json
import os
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from data import raw, metadata

exp = Path(os.environ['FIXED_EXP'])
files = [exp / 'evidence' / f'cid{cid}.npz' for cid in range(1, 201)]
assert all(p.is_file() for p in files), 'All 200 components must be complete'
tr = np.column_stack([np.load(p)['train'] for p in files])
va = np.column_stack([np.load(p)['validation'] for p in files])
assert np.isfinite(tr).all() and np.isfinite(va).all()
weights = np.full(tr.shape[1], 1 / tr.shape[1], dtype=np.float64)
history = []
for epoch in range(100):
    logits = tr + np.log(weights)[None, :]
    posterior = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
    updated = (posterior.sum(axis=0) + 0.1 / len(weights)) / (len(tr) + 0.1)
    history.append(float(logsumexp(tr + np.log(updated)[None, :], axis=1).sum()))
    delta = np.max(np.abs(updated - weights))
    weights = updated
    if delta < 1e-8:
        break
ll = logsumexp(va + np.log(weights)[None, :], axis=1)
ids = np.load(exp / 'evidence' / 'validation_ids.npy')
tokens = raw('test')[ids]
m = metadata()
nt = int(((tokens >= 0) & (tokens < m['vocab_size']) & (tokens != m['pad_token_id'])).sum())
total = float(ll.sum(dtype=np.float64))
score = {'n_sentences': len(ids), 'n_tokens': nt, 'sum_loglikelihood': total,
         'bpt': -total / (np.log(2) * nt), 'ppl': float(np.exp(-total / nt))}
# A separate arithmetic identity checks likelihood conversion.
assert np.isclose(score['ppl'], 2 ** score['bpt'], rtol=1e-12)
result = {'lvd_no_pg': score, 'random_restarts': [], 'metric': 'global marginal native-token likelihood on shared validation rows'}
for f in sorted((exp / 'random').glob('seed*/result.json')):
    result['random_restarts'].append({'seed_directory': str(f.parent), **json.loads(f.read_text())})
assert len(result['random_restarts']) == 3
result['selected_random'] = min(result['random_restarts'], key=lambda x: x['bpt'])
result['selection_note'] = 'Validation selects checkpoints and random seed; these are validation scores, not untouched test estimates.'
np.savez(exp / 'lvd' / 'outer_mixture.npz', weights=weights, training_loglikelihood=np.asarray(history))
(exp / 'results.json').write_text(json.dumps(result, indent=2))
(exp / 'DONE').write_text('complete\n')
print(json.dumps(result, indent=2))
