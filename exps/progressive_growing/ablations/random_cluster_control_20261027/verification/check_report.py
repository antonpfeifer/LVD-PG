"""Exercise full seed/coverage aggregation with known probabilities and lengths."""
from pathlib import Path
import json, math, sys, tempfile
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import control as c
import numpy as np
from core import atomic_json, atomic_npz, sha256

with tempfile.TemporaryDirectory() as temporary:
    c.EXP = Path(temporary) / 'experiment'; c.EXP.mkdir()
    c.REF = Path(temporary) / 'reference'; c.REF.mkdir()
    (c.REF/'lvd_results.json').write_text('{}')
    lengths = np.arange(200,dtype=np.int64)%3+1
    atomic_npz(c.REF/'evaluation_rows.npz', lengths=lengths,
               primary_offsets=np.arange(200),native_offsets=np.arange(0,200,2))
    m = {'seeds': c.SEEDS, 'conditioning':'Synthetic coverage test', 'selection':'Final epoch',
        'reference_results_sha256':sha256(c.REF/'lvd_results.json'),
        'components':[{'source_sha256':{'input':'identity'},'topology_sha256':'same-graph'} for _ in range(200)]}
    atomic_json(c.EXP/'PREPARED.json',m)
    for seed in c.SEEDS:
        for cid in range(1,201):
            p=c.EXP/'runs'/str(seed)/str(cid); p.mkdir(parents=True)
            (p/'last.jpc.gz').write_bytes(b'test-checkpoint')
            n=lengths[cid-1:cid]
            atomic_npz(p/'scores.npz',offsets=np.array([cid-1]),lengths=n,
                random=-n*math.log(4),lvd=-n*math.log(2),independent=-n*math.log(8),label_uniform=-n*math.log(800))
            atomic_json(p/'DONE.json',{'seed':seed,'cid':cid,'epochs':50,
                'manifest_sha256':sha256(c.EXP/'PREPARED.json'),'source_sha256':{'input':'identity'},
                'topology_sha256':'same-graph','scores_sha256':sha256(p/'scores.npz'),
                'checkpoint_sha256':sha256(p/'last.jpc.gz')})
    missing=c.EXP/'runs'/str(c.SEEDS[-1])/'200'/'DONE.json'
    receipt=missing.read_bytes(); missing.unlink()
    try:
        c.report()
    except FileNotFoundError:
        pass
    else:
        raise AssertionError('Incomplete experiment produced a report')
    assert not (c.EXP/'DONE.json').exists()
    missing.write_bytes(receipt)
    c.report()
    result=json.loads((c.EXP/'results.json').read_text())
    for seed in c.SEEDS:
        for cohort in ['matched_20000','native_validation_5000']:
            value=result['seeds'][str(seed)][cohort]['metrics']
            assert math.isclose(float(value['random']['perplexity']),4,rel_tol=1e-13)
            assert math.isclose(float(value['random']['bpt']),2,rel_tol=1e-13)
            assert math.isclose(float(value['lvd']['perplexity']),2,rel_tol=1e-13)
    # Tampered scores must fail identity checks.
    damaged=c.EXP/'runs'/str(c.SEEDS[0])/'1'/'scores.npz'
    damaged.write_bytes(b'tampered')
    try:
        c.report()
    except AssertionError:
        pass
    else:
        raise AssertionError('Tampered score arrays accepted')
print('PASS: complete paired three-seed report matches known probabilities and nonuniform lengths; missing components and tampered scores rejected')
