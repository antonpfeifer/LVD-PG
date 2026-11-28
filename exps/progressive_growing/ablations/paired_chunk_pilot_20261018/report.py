"""Aggregate independent arms and, once complete, compute paired uncertainty."""
import json
import math
from pathlib import Path
import os
from decimal import Decimal, localcontext
import numpy as np

EXP = Path(os.environ.get('PAIR_EXP', Path(__file__).resolve().parent))
ARMS = ['old', 'cluster', 'direct']


def main():
    results = {}
    for arm in ARMS:
        f = EXP/'scores'/f'{arm}_final.json'
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        test = np.load(EXP/'scores'/f'{arm}_test_ll.npy')
        assert len(test) == 2048 and np.isfinite(test).all()
        # Independent exact-decimal sum of the serialized Float64 scores.
        with localcontext() as ctx:
            ctx.prec = 50
            ds = sum((Decimal.from_float(float(x)) for x in test), Decimal(0))
            d_bpt = -ds/(Decimal(2).ln()*Decimal(test.size*32))
        assert abs(float(d_bpt)-r['splits']['test']['bpt']) < 1e-9
        progress = EXP/f'{arm}_progress.jsonl'
        completed = {}
        for line in progress.read_text().splitlines():
            record = json.loads(line)
            if record.get('kind') == 'trained':
                completed[record.get('task', record.get('cid'))] = record
        assert len(completed) == (256 if arm == 'old' else 4)
        r['low_level_model_stats'] = {key: sum(z['model_stats'][key] for z in completed.values())
            for key in ['unique_nodes','categorical_leaves','categorical_parameters','sum_parameters']}
        results[arm] = r
        print(arm, r['splits'])
    if len(results) != len(ARMS):
        print('Other arm outputs not complete yet; all outputs retained per arm.')
        return
    intervals = {}
    for arm in ['cluster', 'direct']:
        old = np.load(EXP/'scores/old_test_ll.npy')
        new = np.load(EXP/'scores'/f'{arm}_test_ll.npy')
        delta = (old-new)/(32*math.log(2))
        rng = np.random.default_rng(20261018)
        boots = np.array([delta[rng.integers(0,len(delta),len(delta))].mean() for _ in range(5000)])
        lo, hi = np.quantile(boots,[0.025,0.975])
        intervals[arm+'_minus_old'] = {'delta_bpt': float(delta.mean()),
            'paired_chunk_bootstrap_95_percent': [float(lo),float(hi)],
            'ppl_ratio': float(2**delta.mean())}
    summary = {'results': {a: {k:v for k,v in r.items() if k != 'trace'} for a,r in results.items()},
               'comparisons': intervals, 'bootstrap_unit': 'complete 32-token chunk',
               'replicates': 5000,'seed': 20261018,
               'limitations': ['single seed','reduced dataset','different parameter budgets',
                   'pre-existing exploratory validation pool','architecture AND training objectives differ between old and cluster']}
    # Atomic replace: independent arm jobs may finish simultaneously.
    target=EXP/'comparison.json'
    temp=EXP/f'comparison.{os.getpid()}.tmp'
    temp.write_text(json.dumps(summary,indent=2));temp.replace(target)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
