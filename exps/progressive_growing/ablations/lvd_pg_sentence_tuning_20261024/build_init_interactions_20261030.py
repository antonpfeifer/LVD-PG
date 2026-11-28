"""Complete the K / low-level L / initial-head screening interaction cube."""
from pathlib import Path
import hashlib
import json

P = Path(__file__).resolve().parent
SOURCE = P / 'repairs/cache_screen_v1_20261029'
NAME = 'init_capacity_interactions_20261030'
ROOT = P / 'extensions' / NAME
REMOTE = '/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/lvd_pg_sentence_tuning_20261024'

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

assert not (ROOT/'jobs.json').exists() and not (ROOT/'runs').exists(), 'Never replace submitted or started sources'
baseline = json.loads((P/'plan.json').read_text())['baseline']
settings = [
    ('init1_latents32', {'PG_INIT_CLUSTERS':'1', 'PG_HCLT_LATENTS':'32'}),
    ('init1_token1200', {'PG_INIT_CLUSTERS':'1', 'PG_TOKEN_CLUSTERS':'1200'}),
    ('init1_token1200_latents32', {'PG_INIT_CLUSTERS':'1', 'PG_TOKEN_CLUSTERS':'1200', 'PG_HCLT_LATENTS':'32'}),
    ('init1_epochs37', {'PG_INIT_CLUSTERS':'1', 'PG_EM_EPOCHS':'37'}),
    ('init1_epochs38', {'PG_INIT_CLUSTERS':'1', 'PG_EM_EPOCHS':'38'}),
    ('init2_epochs67', {'PG_EM_EPOCHS':'67'}),
]
ROOT.mkdir(parents=True, exist_ok=True)
(ROOT/'engine').mkdir(exist_ok=True)
for f in ['engine/pg.jl','run.py','evidence.jl','data_inventory.json','summarize.py','cache_validation.json']:
    (ROOT/f).write_bytes((SOURCE/f).read_bytes())
trials = [{'name':name, 'env':baseline|change, 'changes':change} for name,change in settings]
(ROOT/'trials.json').write_text(json.dumps(trials,indent=2)+'\n')
for f in ['env.sh','gpu.sh','smoke.sh']:
    text=(SOURCE/f).read_text().replace('/repairs/cache_screen_v1_20261029','/extensions/'+NAME)
    (ROOT/f).write_text(text)
snapshot = {
    'parent_namespace':REMOTE+'/repairs/cache_screen_v1_20261029',
    'source_sha256':sha(ROOT/'engine/pg.jl'),
    'run_sha256':sha(ROOT/'run.py'),
    'files_sha256':{f:sha(ROOT/f) for f in ['engine/pg.jl','run.py','evidence.jl','data_inventory.json','summarize.py','cache_validation.json','trials.json','env.sh','gpu.sh','smoke.sh']},
    'reason':'Investigate the newly completed init1 arm jointly with promising K1200 and low-level L32, without assuming additive gains. Alpha remains1; fixed-PC alpha expansion remains a separate required stage.',
    'comparison':'Together with baseline, init1, L32, K1200 and queued K1200/L32, these complete the 2x2x2 screening interaction design at seed0 on identical four development groups.',
    'budget_control':'Full phase budget=(final_heads-initial_heads+1)*epochs, early stopping off. Init1/37 and init1/38 bracket the baseline2/50 budget; init2/67 nearly matches init1/50. These diagnose extra training phases rather than assuming the entire init1 gain is architectural.',
    'gates':'Freeze only after independent audit of init1; own new GPU smoke before fitting, dependency after the existing capacity extension, concurrency2. All replication/confirmation/global-pilot/full-data gates remain.',
}
(ROOT/'source_snapshot.json').write_text(json.dumps(snapshot,indent=2)+'\n')
(ROOT/'README.md').write_text(snapshot['reason']+'\n\n'+snapshot['comparison']+'\n\n'+snapshot['gates']+'\n')
print(json.dumps({'root':str(ROOT),'trials':[t['name'] for t in trials],'engine':snapshot['source_sha256']}))
