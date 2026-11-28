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

from decimal import Decimal, localcontext, ROUND_HALF_EVEN
with localcontext() as context:
    context.prec=50
    checked_bpt=-Decimal.from_float(total)/(Decimal(nt)*Decimal(2).ln())
    checked_ppl=(-Decimal.from_float(total)/Decimal(nt)).exp()
assert abs(float(checked_bpt)-score['bpt'])<1e-10
assert abs(float(checked_ppl)-score['ppl'])<1e-8
result={'lvd_no_pg':score,'metric':'global marginal native-token likelihood on shared validation rows',
 'selection_note':'Validation selects checkpoints; these are validation scores, not untouched test estimates.',
 'formula':{'bpt':'-sum(log p)/(N_tokens*ln(2))','ppl':'exp(-sum(log p)/N_tokens)'},
 'completed_components':200,'growing':False}
np.savez(exp/'lvd/outer_mixture.npz',weights=weights,training_loglikelihood=np.asarray(history))
(exp/'results_lvd_only.json').write_text(json.dumps(result,indent=2))
def fmt(value):return str(Decimal(str(value)).quantize(Decimal('0.0001'),rounding=ROUND_HALF_EVEN))
text='# F2LLM LVD without progressive growing\n\n'
text+='Global marginal validation PPL: '+fmt(score['ppl'])+'; BPT: '+fmt(score['bpt'])+'.\n\n'
text+='All 200 components and latent heads are marginalized. The outer mixture is fitted on the shared training rows. Checkpoint selection uses validation data; this is not an untouched test estimate.\n\n'
text+='PPL = exp(-sum(log p)/N_tokens); BPT = -sum(log p)/(N_tokens ln 2). Full precision is retained until display; four decimals, ties to even.\n'
(exp/'Results_LVD_only.md').write_text(text)
(exp/'LVD_ONLY_DONE').write_text('verified\n')
print(json.dumps(result,indent=2))
