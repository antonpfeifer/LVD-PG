import argparse
import json
import math
from pathlib import Path
from decimal import Decimal, localcontext

ap=argparse.ArgumentParser()
ap.add_argument('token_results',type=Path)
ap.add_argument('cluster_results',type=Path)
args=ap.parse_args()

def read(folder):
    out={}
    for f in folder.glob('cid*.jsonl'):
        rows=[json.loads(l) for l in f.read_text().splitlines() if l]
        b=next((r for r in rows if r['kind']=='baseline'),None)
        z=next((r for r in rows if r['kind']=='final'),None)
        if b and z:
            out[b['cid']]=(b,z)
    return out

def metric(parts):
    n=sum(p['n_tokens'] for p in parts)
    ll=math.fsum(p['sum_loglikelihood'] for p in parts)
    bpt=-ll/(math.log(2)*n);ppl=math.exp(-ll/n)
    # Independent high-precision check of the reported aggregates.
    with localcontext() as ctx:
        ctx.prec=50
        dll=sum((Decimal(str(p['sum_loglikelihood'])) for p in parts),Decimal(0))
        dbpt=-dll/(Decimal(2).ln()*Decimal(n))
        dppl=(-dll/Decimal(n)).exp()
        assert abs(float(dbpt)-bpt)<1e-10
        assert abs(float(dppl)/ppl-1)<1e-10
    return dict(n_tokens=n,sum_loglikelihood=ll,bpt=bpt,ppl=ppl)

token=read(args.token_results);cluster=read(args.cluster_results)
assert set(token)==set(cluster)=={61,24,14}, 'All three paired clusters must finish'
rows=[]
for cid in [61,24,14]:
    b,t=token[cid];bc,c=cluster[cid]
    assert b['source_sha256']==bc['source_sha256']
    assert b['seed']==bc['seed']
    for split in ['train','monitor','test']:
        assert b[split]['n_tokens']==bc[split]['n_tokens']
        assert b[split]['n_sentences']==bc[split]['n_sentences']
        assert abs(b[split]['bpt']-bc[split]['bpt'])<1e-6
    rows.append(dict(cid=cid,baseline=metric([b['test']]),
                     cluster_em=metric([c['test']]),token_em=metric([t['test']]),
                     token_best_epoch=t['best_epoch'],cluster_best_epoch=c['best_epoch'],
                     training_sentences=b['train']['n_sentences']))
base=metric([token[c][0]['test'] for c in token])
tok=metric([token[c][1]['test'] for c in token])
ctl=metric([cluster[c][1]['test'] for c in token])
out=dict(clusters=rows,aggregate=dict(baseline=base,cluster_em=ctl,token_em=tok,
    token_vs_baseline_relative_ppl=tok['ppl']/base['ppl']-1,
    token_vs_control_relative_ppl=tok['ppl']/ctl['ppl']-1),
    formula='BPT=-sum(LL)/(ln(2)*sum(nonpad_tokens)); PPL=exp(-sum(LL)/sum(nonpad_tokens))',
    scope='Selected outer sentence clusters only; held-out half of previously used validation data; no whole-model benchmark claim',
    rounding='Full precision aggregation; display rounds to nearest with ties to even')
out['independent_decimal_check']='Passed for every per-cluster and aggregate BPT/PPL calculation (50-digit precision).'
print(json.dumps(out,indent=2))
