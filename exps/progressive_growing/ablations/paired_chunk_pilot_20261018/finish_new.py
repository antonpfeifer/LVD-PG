import json
import math
import os
from pathlib import Path
import sys
import numpy as np

EXP = Path(os.environ.get('PAIR_EXP', Path(__file__).resolve().parent))


def logsumexp(x, axis=1):
    m = np.max(x, axis=axis, keepdims=True)
    return np.squeeze(m + np.log(np.exp(x-m).sum(axis=axis, keepdims=True)), axis=axis)


def summarize(ll):
    total = math.fsum(map(float, ll))
    nt = len(ll)*32
    return {'n_chunks': len(ll), 'n_tokens': nt, 'sum_loglikelihood': total,
            'bpt': -total/(math.log(2)*nt), 'ppl': math.exp(-total/nt)}


def fit_weights(train, dev):
    weights = np.full(train.shape[1], 1/train.shape[1], dtype=np.float64)
    best_score = math.inf
    best = weights.copy()
    best_iter = 0
    trace = []
    for i in range(201):
        if i:
            z = train + np.log(weights)
            r = np.exp(z-logsumexp(z)[:, None])
            weights = np.maximum(r.mean(0), 1e-8)
            weights /= weights.sum()
        score = summarize(logsumexp(dev+np.log(weights)))['bpt']
        trace.append({'iteration': i, 'dev_bpt': score})
        if score < best_score-1e-5:
            best_score, best_iter, best = score, i, weights.copy()
    return best, best_iter, trace


def main(arm):
    assert arm in ['cluster', 'direct']
    scores = EXP/'scores'
    train = np.load(scores/f'{arm}_train_heads.npy')
    dev = np.load(scores/f'{arm}_dev_heads.npy')
    weights, step, trace = fit_weights(train, dev)
    result = {'arm': arm, 'kind': 'final', 'seed': 20261018,
              'evaluation': 'full normalized mixture over ALL outer clusters and inner heads; original Int32 tokens',
              'best_weight_iteration': step, 'weights': weights.tolist(), 'splits': {}, 'trace': trace}
    # Test scores have not entered weight fitting or checkpoint selection.
    for split in ['train', 'dev', 'test']:
        lls = np.load(scores/f'{arm}_{split}_heads.npy')
        ll = logsumexp(lls+np.log(weights))
        assert np.isfinite(ll).all()
        np.save(scores/f'{arm}_{split}_ll.npy', ll)
        result['splits'][split] = summarize(ll)
    target = scores/f'{arm}_final.json'
    temp = target.with_suffix('.tmp')
    temp.write_text(json.dumps(result, indent=2))
    temp.replace(target)
    print(json.dumps({k: v for k, v in result.items() if k != 'trace'}, indent=2))


if __name__ == '__main__':
    main(sys.argv[1])
