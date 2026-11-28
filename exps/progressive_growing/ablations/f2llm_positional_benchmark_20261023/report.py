import os,json,math
from pathlib import Path
from decimal import Decimal,localcontext,ROUND_HALF_EVEN
import numpy as np
E=Path(os.environ['TOKEN_REF_EXP']);C=json.loads((E/'config.json').read_text());rows={}
assert (E/'tops/DONE').exists() and (E/'scores/PRODUCTION_DONE').exists()
for model in ['original','production']:
 rows[model]={}
 for split in ['dev','test']:
  ll=np.load(E/'scores'/f'{model}_{split}_ll.npy');lens=np.load(E/'data/sentence'/f'{split}_lengths.npy')
  assert len(ll)==len(lens) and np.isfinite(ll).all();total=math.fsum(ll.tolist());nt=int(lens.sum())
  with localcontext() as ctx:
   ctx.prec=60;rate=-Decimal.from_float(total)/Decimal(nt);bpt=rate/Decimal(2).ln();ppl=rate.exp()
  assert abs(float(bpt)+total/(math.log(2)*nt))<1e-10
  rows[model][split]={'sentences':len(ll),'real_tokens':nt,'sum_loglikelihood':total,'bpt':str(bpt),'ppl':str(ppl)}
a=np.load(E/'scores/original_test_ll.npy');b=np.load(E/'scores/production_test_ll.npy');n=np.load(E/'data/sentence/test_lengths.npy')
rng=np.random.default_rng(20261023);boots=[]
for _ in range(50):
 idx=rng.integers(0,len(n),size=(100,len(n)));boots.extend((-(a[idx]-b[idx]).sum(1)/(n[idx].sum(1)*math.log(2))).tolist())
ci=np.quantile(boots,[.025,.975]).tolist();delta=Decimal(rows['original']['test']['bpt'])-Decimal(rows['production']['test']['bpt'])
result={'models':rows,'original_minus_production_bpt':str(delta),'paired_sentence_bootstrap_95_percent':ci,
 'bootstrap_replicates':5000,'scope':'matched exploratory validation-pool benchmark, not fresh independent document test; conditioned on supplied sentence lengths',
 'limitations':['one end-to-end training seed per architecture','different parameter budgets and objectives','no document IDs available: sentence bootstrap is descriptive and ignores within-document dependence','evaluation pool has prior ablation exposure'],
 'formulas':{'BPT':'-sum(loglikelihood)/(real_tokens*ln(2))','PPL':'exp(-sum(loglikelihood)/real_tokens)','delta':'BPT_original-BPT_production'}}
(E/'comparison.json').write_text(json.dumps(result,indent=2))
def f(x,k):return str(Decimal(x).quantize(Decimal(1).scaleb(-k),rounding=ROUND_HALF_EVEN))
text='# F2LLM positional versus sentence PG: matched exploratory benchmark\n\n'
text+='Both arms use the same F2LLM token IDs and training sentences, identical sampled top-level fitting/development rows, and fully marginalized non-padding token likelihood. Primary checkpoint: final fixed 10+10 top epochs.\n\n'
text+='| Model | Test BPT | Test PPL | Test sentences | Real test tokens |\n|---|---:|---:|---:|---:|\n'
for m in rows:
 z=rows[m]['test'];text+=f"| {m} | {f(z['bpt'],4)} | {f(z['ppl'],1)} | {z['sentences']} | {z['real_tokens']} |\n"
text+=f'\nOriginal minus production: {f(delta,4)} BPT; negative favors original. Paired sentence-bootstrap interval: {ci}. This is not an interval over independent training runs or documents.\n\n'
text+='Original low-level PCs train on all valid token occurrences from all 8,000,000 training sentences, with 200 representation groups per position and heads grown 2→4. Production uses S=200/K=800 sentence PCs. Both top models use 20,000 fitting sentences, 5,000 development sentences, 64 latent categories, the same two-phase EM schedule and batch size. The test contains 20,000 separate validation-pool sentences, with exact training/dev/test sentence duplicates excluded.\n\n'
text+='This tests the fitted approaches, with different capacities and objectives. It does not isolate architecture at equal parameter counts, provide an independent benchmark test, or establish seed-robust superiority. Exact inputs and counts are in data_manifest.json; checks and model statistics are in tops/manifest.json, models/sentence/pos*/manifest.json, scores/production_checks.json and smoke/checks.json.\n\n'
text+='All numerical aggregation uses Python, Decimal precision 60 and an independent Float64 check. BPT is rounded to four decimals and PPL to one, ties to even.\n'
(E/'REPORT.md').write_text(text);(E/'DONE').write_text('verified\n');print(text)
