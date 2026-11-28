"""Aggregate paired final scores from raw likelihood sums, not mean PPL."""
import argparse
import json
import math
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('results',type=Path)
args = parser.parse_args()
paired = []
for f in sorted(args.results.glob('cid*.jsonl')):
    rows = [json.loads(x) for x in f.read_text().splitlines() if x]
    baseline = next((r for r in rows if r['kind']=='baseline'),None)
    final = next((r for r in rows if r['kind']=='final'),None)
    if baseline is None or final is None:
        continue
    assert baseline['test']['n_tokens']==final['test']['n_tokens']
    assert baseline['test']['n_sentences']==final['test']['n_sentences']
    paired.append((baseline,final))

def score(parts):
    n = sum(p['n_tokens'] for p in parts)
    ll = math.fsum(p['sum_loglikelihood'] for p in parts)
    return {'n_tokens':n,'sum_loglikelihood':ll,'bpt':-ll/(math.log(2)*n),'ppl':math.exp(-ll/n)}

summary = {'formula_bpt':'-sum(loglikelihood) / (log(2) * sum(nonpad_tokens))',
           'formula_ppl':'exp(-sum(loglikelihood) / sum(nonpad_tokens))',
           'scope':'paired conditional score on selected outer sentence clusters; exploratory holdout within previously used validation data',
           'rounding':'Full Float64 precision for aggregation; display uses Python round-to-nearest, ties-to-even.',
           'clusters':[]}
for b,f in paired:
    before=score([b['test']]); after=score([f['test']])
    summary['clusters'].append({'cid':b['cid'],'best_epoch':f['best_epoch'],
        'before':before,'after':after,'delta_bpt':after['bpt']-before['bpt'],
        'baseline_train':b['train'],'selected_train':f['train'],
        'baseline_monitor':b['monitor'],'selected_monitor':f['monitor'],
        'cpu_gpu_max_error':b['cpu_gpu_max_error']})
if paired:
    before=score([b['test'] for b,f in paired]);after=score([f['test'] for b,f in paired])
    summary['aggregate']={'before':before,'after':after,'delta_bpt':after['bpt']-before['bpt'],
        'relative_ppl_change':after['ppl']/before['ppl']-1}
print(json.dumps(summary,indent=2))
