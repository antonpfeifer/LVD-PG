"""Build an isolated I/O-only prototype; leave every started engine unchanged."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parents[1]
REMOTE = '/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/lvd_pg_sentence_tuning_20261024'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


old = (PARENT / 'engine/pg.jl').read_text()
assert sha(PARENT / 'engine/pg.jl') == 'cf7b74e62346881b020b879c9254e6468207bc55339e836682d1f65b1e1a8875'
helper = (ROOT / 'cache_ids.jl').read_text()
anchor = 'function main(;'
assert old.count(anchor) == 1
new = old.replace(anchor, helper + '\n' + anchor, 1)
start = '''            tokens_cid_pos_trn_features = Array(py"subset_token_pos_1based"(token_trn_features, trn_idx, pos)) # tokens from sentence cid at pos
            tokens_cid_pos_val_features = Array(py"subset_token_pos_1based"(token_val_features, val_idx, pos))

'''
assert new.count(start) == 1
new = new.replace(start, '', 1)
call = '            pos_cids_trn, pos_cids_val = kmeans(tokens_cid_pos_trn_features, tokens_cid_pos_val_features, pos_token_keffs[pos], dataset, "token", pos; cache_tag=token_cache_tag)'
replacement = '''            cache_file = "temp/temp_$(dataset)/global_indep_cls/clusters_$(pos_token_keffs[pos])_token_pos$(pos)_$(token_cache_tag).npz"
            cached = tuning_cached_token_ids(cache_file, trn_weight, val_weight, pos_token_keffs[pos])
            if cached === nothing
                @assert get(ENV,"TUNE_CACHE_ASSERT_HIT","0") != "1" "Expected cache hit before embedding reads"
                tokens_cid_pos_trn_features = Array(py"subset_token_pos_1based"(token_trn_features, trn_idx, pos))
                tokens_cid_pos_val_features = Array(py"subset_token_pos_1based"(token_val_features, val_idx, pos))
                pos_cids_trn, pos_cids_val = kmeans(tokens_cid_pos_trn_features, tokens_cid_pos_val_features, pos_token_keffs[pos], dataset, "token", pos; cache_tag=token_cache_tag)
            else
                pos_cids_trn, pos_cids_val = cached
                println("Token cache hit before feature access: cid $(cid), position $(pos)")
            end'''
assert new.count(call) == 1
new = new.replace(call, replacement, 1)
# Exact reversal establishes that EM, growth, pruning, emission conversion and
# evidence code were not changed by this prototype.
reversed_source = new.replace(helper + '\n' + anchor, anchor, 1).replace(replacement, call, 1)
tag_anchor = '            # Namespace token caches by sentence decomposition (2026-10-08):'
assert reversed_source.count(tag_anchor) == 1
reversed_source = reversed_source.replace(tag_anchor, start + tag_anchor, 1)
assert reversed_source == old
(ROOT / 'engine').mkdir(exist_ok=True)
(ROOT / 'engine/pg.jl').write_text(new)
run = (PARENT / 'repairs/atomic_status_v2_20261029/run.py').read_text()
smoke_old = "item={'name':'smoke_'+digest(P/'engine/pg.jl')[:8],'env':trials[0]['env']|{'PG_TOKEN_CLUSTERS':'8','PG_HCLT_LATENTS':'2','PG_EM_EPOCHS':'1','PG_FINAL_CLUSTERS':'3'}}\n        cids=[inventory['smoke_cid']]"
smoke_new = "item={'name':'smoke_'+digest(P/'engine/pg.jl')[:8],'env':trials[0]['env']|{'PG_HCLT_LATENTS':'2','PG_EM_EPOCHS':'1','PG_FINAL_CLUSTERS':'3'}}\n        cids=[inventory['screen_cids'][0]]"
assert run.count(smoke_old) == 1
run = run.replace(smoke_old, smoke_new, 1)
assert run.count("TUNE_SMOKE='1' if mode=='smoke' else '0'") == 1
run = run.replace("TUNE_SMOKE='1' if mode=='smoke' else '0'", "TUNE_SMOKE='0',TUNE_CACHE_ASSERT_HIT='1' if mode=='smoke' else '0'")
(ROOT / 'run.py').write_text(run)
for name in ['data_inventory.json', 'summarize.py', 'evidence.jl']:
    (ROOT / name).write_bytes((PARENT / name).read_bytes())
(ROOT / 'trials.json').write_text(json.dumps([json.loads((PARENT / 'trials.json').read_text())[0]], indent=2) + '\n')
remote_root = REMOTE + '/audits/' + ROOT.name
(ROOT / 'env.sh').write_text('#!/bin/bash\nset -eo pipefail\nsource ' + REMOTE + '/env.sh\nexport TUNE_ROOT=' + remote_root + '\ncd "$TUNE_ROOT"\n')
(ROOT / 'smoke.sh').write_text(f'''#!/bin/bash
#SBATCH --partition=gpuh200mini,gpuh200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=192G
#SBATCH --time=01:00:00
#SBATCH --job-name=lvd_tune_cache_probe
#SBATCH --output={remote_root}/logs/smoke-%j.log
source {remote_root}/env.sh
"$PYTHON" run.py smoke
''')
receipt = {'parent_engine_sha256': sha(PARENT / 'engine/pg.jl'),
           'prototype_engine_sha256': sha(ROOT / 'engine/pg.jl'),
           'exact_source_reversal_to_parent': True,
           'change': 'Look up locked/validated cached token IDs before reading token embeddings; unchanged legacy fallback on a miss.',
           'scope': 'Prototype only, no production/trial source migration and no GPU pass yet.',
           'gpu_case': 'Full first screen group, cached K800, L2, EM1, heads2to3. TUNE_CACHE_ASSERT_HIT=1 forbids token-feature reads on a cache miss.',
           'files_sha256': {name: sha(ROOT / name) for name in ['build.py', 'check_cache.jl', 'cache_ids.jl', 'engine/pg.jl', 'run.py', 'data_inventory.json', 'trials.json', 'summarize.py', 'evidence.jl', 'env.sh', 'smoke.sh']}}
(ROOT / 'source_snapshot.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
