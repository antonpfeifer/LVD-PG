"""Read-only inputs, independent scoring, and complete paired reporting."""
from pathlib import Path
import argparse, hashlib, json, math, os, subprocess, sys
from decimal import Decimal, localcontext, ROUND_HALF_EVEN
import numpy as np

ROOT = Path('/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg')
BASE = ROOT / 'exps/progressive_growing/ablations'
EXP = Path(os.environ.get('RANDOM_CLUSTER_EXP', Path(__file__).resolve().parent))
REF = BASE / 'lvd_cluster_evaluation_20261027'
FIX = BASE / 'f2llm_fixed_hclt_20261022'
sys.path.insert(0, str(REF))
from core import Circuit, atomic_json, atomic_npz, sha256, lse
from evaluate import metric, paired_gain

SEEDS = [20261027, 20271027, 20281027]

def checkpoint(cid):
    p = FIX / 'lvd' / str(cid) / 'cluster.jpc.gz'
    return p if p.exists() else p.with_suffix('')

def topology(pc):
    rows = [(kind, int(key) if kind == 'C' else key.tolist(),
             len(params) if params is not None else None)
            for kind, key, params in pc.nodes]
    return hashlib.sha256(json.dumps(rows, separators=(',', ':')).encode()).hexdigest()

def storage():
    output = subprocess.check_output(
        ['/usr/lpp/mmfs/bin/mmlsquota', '-u', 'mpfeife3', 'scratch'], text=True)
    row = next(line.split() for line in output.splitlines() if line.startswith('scratch'))
    used, hard, doubtful = int(row[2]), int(row[4]), int(row[5])
    reserve = 8 * 1024**2
    available = hard - used - doubtful
    assert available > reserve, 'Insufficient hard-quota headroom for isolated control'
    assert row[6] != 'expired', 'Scratch soft-quota grace has expired'
    return {'used_KiB': used, 'hard_KiB': hard, 'in_doubt_KiB': doubtful,
            'available_KiB': available, 'required_reserve_KiB': reserve,
            'formula': 'available=hard-used-in_doubt; reserve=8*1024^2 KiB',
            'reserve_assumption': 'Operational allowance for cluster checkpoints, not a worst-case proof.',
            'quota_raw': output}

def prepare():
    EXP.mkdir(parents=True, exist_ok=True)
    components = []
    for cid in range(1, 201):
        prior = REF / 'lvd' / str(cid)
        done = json.loads((prior / 'DONE.json').read_text())
        labels = FIX / 'lvd' / str(cid) / 'labels.npz'
        path = checkpoint(cid)
        assert sha256(path) == done['sources'][str(path)]
        assert sha256(labels) == done['sources'][str(labels)]
        with np.load(labels) as z:
            shape = z['tokens'].shape
        pc = Circuit(path)
        assert shape[1] == 50 and len(pc.heads) == min(4, shape[0])
        components.append({'cid': cid, 'n_train': shape[0], 'heads': len(pc.heads),
            'k': min(800, shape[0]), 'checkpoint': str(path), 'labels': str(labels),
            'evaluation': str(prior / 'scores.npz'), 'topology_sha256': topology(pc),
            'source_sha256': {str(p): sha256(p) for p in [path, labels, prior / 'scores.npz', prior / 'DONE.json']}})
    manifest = {'seeds': SEEDS, 'epochs': 50, 'batch_size': 256, 'pseudocount': 0.1,
        'initialization_perturbation': 0.4, 'inertia_start': 0.9, 'inertia_end': 0.99,
        'inertia_formula': 'start+(end-start)*(epoch-1)/epochs; matches original LVD',
        'training_head_rule': 'Posterior responsibilities from the current model; uniform fixed prior; no supervised inner-head labels.',
        'conditioning': 'Same teacher-derived outer groups, token-cluster labels, and fixed LVD graph. Not a fully teacher-free control.',
        'selection': 'Final epoch; no early stopping or seed selection.',
        'components': components, 'reference_rows_sha256': sha256(REF / 'evaluation_rows.npz'),
        'reference_results_sha256': sha256(REF / 'lvd_results.json'),
        'reference_prepared_sha256': sha256(REF / 'PREPARED.json'),
        'runtime_source_sha256': {str(p): sha256(p) for p in sorted(EXP.iterdir())
            if p.suffix in ['.py', '.jl', '.sh']} | {str(REF/name): sha256(REF/name) for name in ['core.py','evaluate.py']},
        'storage': storage()}
    target = EXP / 'PREPARED.json'
    if target.exists():
        old = json.loads(target.read_text())
        assert {k:v for k,v in old.items() if k != 'storage'} == {k:v for k,v in manifest.items() if k != 'storage'}
    else:
        atomic_json(target, manifest)
    print(json.dumps({'prepared_components': len(components), 'seeds': SEEDS, 'storage': manifest['storage']}), flush=True)

def inputs(cid):
    m = json.loads((EXP / 'PREPARED.json').read_text())
    c = m['components'][cid - 1]
    assert c['cid'] == cid
    for path, expected in m['runtime_source_sha256'].items():
        assert sha256(path) == expected, ('Runtime source changed', path)
    for path, expected in c['source_sha256'].items():
        assert sha256(path) == expected, ('Source changed', path)
    assert sha256(REF / 'evaluation_rows.npz') == m['reference_rows_sha256']
    storage()
    with np.load(c['labels']) as z:
        # The saved supervised `heads` field is deliberately never read.
        train = z['tokens'].astype(np.int32)
    with np.load(c['evaluation']) as z:
        evaluation = z['labels'].astype(np.int32)
    assert train.shape == (c['n_train'], 50)
    assert train.min() >= 0 and train.max() < c['k']
    return np.ascontiguousarray(train), np.ascontiguousarray(evaluation), c

def verify_checkpoint(cid, path, data, gpu_heads, require_original=True):
    m = json.loads((EXP / 'PREPARED.json').read_text())
    c = m['components'][cid - 1]
    pc = Circuit(path)
    if require_original:
        assert topology(pc) == c['topology_sha256'], 'Circuit graph or sharing changed'
    assert len(pc.heads) == c['heads']
    actual = pc.evaluate(np.asarray(data, dtype=np.int32))
    expected = np.asarray(gpu_heads, dtype=np.float64)
    assert actual.shape == expected.shape
    error = float(np.max(np.abs(actual - expected)))
    assert error < 0.02, ('Independent CPU/GPU disagreement', error)
    norm = float(np.max(np.abs(pc.evaluate(np.full((1, 50), -1, dtype=np.int32)))))
    assert norm < 1e-10
    return {'cpu_gpu_max_log_error': error, 'cpu_normalization_max_log_error': norm,
            'normalization_correction': pc.max_normalization_correction,
            'topology_sha256': topology(pc), 'checkpoint_sha256': sha256(path)}

def score(cid, seed, folder):
    folder = Path(folder)
    m = json.loads((EXP / 'PREPARED.json').read_text())
    c = m['components'][cid - 1]
    state = json.loads((folder / 'state.json').read_text())
    assert state['epoch'] == m['epochs'] and state['seed'] == seed
    assert state['manifest_sha256'] == sha256(EXP / 'PREPARED.json')
    assert sha256(folder / state['checkpoint']) == state['checkpoint_sha256']
    validated = json.loads((folder / 'VALIDATED.json').read_text())
    assert validated['cpu_gpu_max_log_error'] < 0.02
    assert validated['cpu_normalization_max_log_error'] < 1e-10
    assert validated['checkpoint_sha256'] == sha256(folder / 'last.jpc.gz')
    pc = Circuit(folder / 'last.jpc.gz')
    assert topology(pc) == c['topology_sha256']
    with np.load(c['evaluation']) as z:
        y, indices, offsets, lengths = (z[name] for name in ['labels', 'indices', 'offsets', 'lengths'])
        baseline = {name: z[name] for name in ['uniform', 'independent', 'label_uniform']}
    scores = lse(pc.evaluate(y), axis=1) - math.log(len(pc.heads)) if len(y) else np.empty(0)
    assert np.isfinite(scores).all()
    atomic_npz(folder / 'scores.npz', indices=indices, offsets=offsets, lengths=lengths,
               random=scores, lvd=baseline['uniform'], independent=baseline['independent'], label_uniform=baseline['label_uniform'])
    atomic_json(folder / 'DONE.json', {'cid': cid, 'seed': seed, 'epochs': state['epoch'],
        'rows': len(y), 'source_sha256': c['source_sha256'], 'checkpoint_sha256': sha256(folder / 'last.jpc.gz'),
        'topology_sha256': topology(pc), 'manifest_sha256': state['manifest_sha256'],
        'scores_sha256': sha256(folder / 'scores.npz'), 'validation': validated})

def report():
    m = json.loads((EXP / 'PREPARED.json').read_text())
    assert sha256(REF / 'lvd_results.json') == m['reference_results_sha256']
    with np.load(REF / 'evaluation_rows.npz') as z:
        lengths = z['lengths']; cohorts = {'matched_20000': z['primary_offsets'], 'native_validation_5000': z['native_offsets']}
    result = {'scope': m['conditioning'], 'selection': m['selection'], 'seeds': {},
        'formulas': {'ppl': 'exp(-sum LL/N)', 'bpt': '-sum LL/(N*ln(2))', 'gain': 'BPT_random-BPT_LVD; positive favors LVD'},
        'rounding': 'Decimal60; display nearest ties-to-even, PPL2/BPT4 decimals; full precision JSON retained.'}
    for seed in m['seeds']:
        names = ['random', 'lvd', 'independent', 'label_uniform']
        arrays = {name: np.full(len(lengths), np.nan) for name in names}
        covered = np.zeros(len(lengths), bool)
        for cid in range(1, 201):
            folder = EXP / 'runs' / str(seed) / str(cid)
            done = json.loads((folder / 'DONE.json').read_text())
            assert done['seed'] == seed and done['cid'] == cid and done['epochs'] == 50
            assert done['manifest_sha256'] == sha256(EXP / 'PREPARED.json')
            assert done['source_sha256'] == m['components'][cid-1]['source_sha256']
            assert done['topology_sha256'] == m['components'][cid-1]['topology_sha256']
            assert sha256(folder / 'scores.npz') == done['scores_sha256']
            assert sha256(folder / 'last.jpc.gz') == done['checkpoint_sha256']
            with np.load(folder / 'scores.npz') as z:
                take = z['offsets']; assert not covered[take].any(); covered[take] = True
                assert np.array_equal(z['lengths'], lengths[take])
                for name in names: arrays[name][take] = z[name]
        assert covered.all() and all(np.isfinite(x).all() for x in arrays.values())
        atomic_npz(EXP / f'scores_seed{seed}.npz', lengths=lengths, **cohorts, **arrays)
        result['seeds'][str(seed)] = {name: {
            'metrics': {key: metric(value[ids], lengths[ids]) for key, value in arrays.items()},
            'lvd_gain_vs_random': paired_gain(arrays['lvd'][ids], arrays['random'][ids], lengths[ids], seed=seed)
        } for name, ids in cohorts.items()}
    with localcontext() as ctx:
        ctx.prec = 60
        # Mean BPT across seeds is a repeatability summary, not an ensemble PPL.
        result['mean_bpt_over_seeds'] = {
            cohort: str(sum((Decimal(v[cohort]['metrics']['random']['bpt']) for v in result['seeds'].values()), Decimal(0)) / Decimal(len(m['seeds'])))
            for cohort in cohorts}
    atomic_json(EXP / 'results.json', result)
    fmt = lambda x,n: str(Decimal(x).quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_EVEN))
    text = '# Random initialization versus LVD on fixed token-cluster targets\n\n' + m['conditioning'] + '\n\n'
    for cohort in cohorts:
        text += f'## {cohort}\n\n| Arm | Cluster PPL | BPT |\n|---|---:|---:|\n'
        for seed, values in result['seeds'].items():
            value = values[cohort]['metrics']['random']
            text += f'| Random, seed {seed} | {fmt(value["perplexity"],2)} | {fmt(value["bpt"],4)} |\n'
        for arm in ['lvd', 'independent', 'label_uniform']:
            value = next(iter(result['seeds'].values()))[cohort]['metrics'][arm]
            text += f'| {arm} | {fmt(value["perplexity"],2)} | {fmt(value["bpt"],4)} |\n'
        text += '\n'
    text += 'Final epoch per seed; no best-seed selection. All heads marginalized uniformly; original outer sentence group supplied; padding marginalized and excluded. These are historical validation-pool diagnostics, not untouched test results. PPL=exp(-sum LL/N); BPT=-sum LL/(N ln2). Decimal60; only display rounded, nearest ties-to-even. See results.json for full precision and paired-sentence uncertainty, which does not account for article or training-seed dependence.\n'
    (EXP / 'Results.md').write_text(text)
    atomic_json(EXP / 'DONE.json', {'seeds': m['seeds'], 'components_per_seed': 200, 'epochs': 50, 'results_sha256': sha256(EXP / 'results.json')})
    print(json.dumps(result), flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('stage', choices=['prepare', 'report']); args = parser.parse_args()
    prepare() if args.stage == 'prepare' else report()
