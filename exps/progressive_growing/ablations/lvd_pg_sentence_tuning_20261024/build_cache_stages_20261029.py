"""Package fresh fitting namespaces; never modify an existing fitting engine."""
from pathlib import Path
import hashlib
import json

P = Path(__file__).resolve().parent
REMOTE = '/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/lvd_pg_sentence_tuning_20261024'
PROBE = P / 'audits/cache_first_v2_20261029'
ENGINE = '6d5412a1d630903868af47de124c806e59fc27d06eacebc3884dc6a648d4d920'

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

assert sha(PROBE / 'engine/pg.jl') == ENGINE
stages = [('atomic_status_v2_20261029', 'cache_screen_v1_20261029'),
          ('capacity_atomic_v2_20261029', 'cache_capacity_v1_20261029')]
for prior, name in stages:
    old = P / 'repairs' / prior
    new = P / 'repairs' / name
    new.mkdir(exist_ok=False)
    (new / 'engine').mkdir()
    (new / 'engine/pg.jl').write_bytes((PROBE / 'engine/pg.jl').read_bytes())
    for f in ['trials.json', 'data_inventory.json', 'evidence.jl', 'summarize.py']:
        (new / f).write_bytes((old / f).read_bytes())
    run = (old / 'run.py').read_text()
    # Keep the ordinary capped, cache-miss smoke in addition to the completed
    # full-group cache-hit probe. Neither test substitutes for the other.
    anchor = "    if mode=='prepare':print(json.dumps(inventory,indent=2));return\n"
    gate = '''    if mode=='trial':
        proof=json.loads((P/'cache_validation.json').read_text())
        assert proof['source_sha256']==digest(P/'engine/pg.jl')
        for desc in proof['receipts']:
            assert digest(Path(desc['path']))==desc['sha256'], 'Cache validation receipt changed'
        smoke=json.loads((P/'SMOKE_PASS.json').read_text())
        assert smoke['source_sha256']==digest(P/'engine/pg.jl')
        assert np.isfinite(smoke['cpu_max_error']) and smoke['cpu_max_error']<0.005
'''
    assert run.count(anchor) == 1
    (new / 'run.py').write_text(run.replace(anchor, anchor + gate, 1))
    for f in ['env.sh', 'gpu.sh', 'smoke.sh']:
        (new / f).write_text((old / f).read_text().replace('/repairs/' + prior, '/repairs/' + name))
    snapshot = {
        'parent_namespace': REMOTE + '/repairs/' + prior,
        'source_sha256': ENGINE,
        'parent_engine_sha256': sha(old / 'engine/pg.jl'),
        'change': 'Validated cache lookup before token embedding access; unchanged numerical training and native likelihood code. Unique atomic JSON writer retained.',
        'trial_configs_identical': json.loads((new/'trials.json').read_text()) == json.loads((old/'trials.json').read_text()),
        'files_sha256': {str(f.relative_to(new)): sha(f) for f in new.rglob('*') if f.is_file()},
    }
    (new / 'source_snapshot.json').write_text(json.dumps(snapshot, indent=2) + '\n')
    print(name, snapshot['files_sha256'])
