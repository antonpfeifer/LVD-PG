"""Historical baseline diagnostic, isolated outputs and immutable input receipts."""
from pathlib import Path
from decimal import Decimal, localcontext, ROUND_HALF_EVEN
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parents[1]


def read(path):
    return json.loads(path.read_text())


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


helper = module('combined_screen_helpers', PARENT / 'combine_screen.py')
digest, atomic_json = helper.digest, helper.atomic_json


def initial_identity():
    inventory = read(ROOT / 'data_inventory.json')
    cache = PARENT / 'caches/25_1_1234'
    original = Path(os.environ['BASE_PATH']) / 'exps/progressive_growing/temp/temp_wikitext'
    task = 'pos50_token800_indep200_init2_final4_abl_sent200_tok800'
    control = PARENT / 'runs/baseline'
    manifest = read(control / 'manifest.json')
    assert manifest['trial'] == read(PARENT / 'trials.json')[0]
    assert read(control / 'DONE.json')['source_sha256'] == digest(PARENT / 'engine/pg.jl')
    assert manifest['data_inventory_sha256'] == digest(ROOT / 'data_inventory.json')
    identities = {'checkpoints': {}, 'caches': {}, 'sources': {}, 'data_inventory_sha256': digest(ROOT / 'data_inventory.json'),
                  'historical_training_seed': 'Not recorded; comparison includes stochastic training differences',
                  'historical_task': task, 'cids': inventory['screen_cids'],
                  'emission_alpha': 1, 'native_vocab': inventory['metadata']['vocab_size'],
                  'metric': 'Conditional native-token development likelihood with training-fitted normalized head weights'}
    dependencies = list((PARENT / 'reference').rglob('*.jl'))
    for path in [ROOT / 'evaluate.jl', ROOT / 'run.py', PARENT / 'engine/pg.jl',
                 PARENT / 'evidence.jl', PARENT / 'summarize.py', PARENT / 'combine_screen.py',
                 PARENT / 'engine/src/kmeans.py', *dependencies]:
        identities['sources'][str(path)] = digest(path)
    cache_names = ['clusters_200_sentence.npz']
    for cid in inventory['screen_cids']:
        control_paths = list((control / 'temp/temp_wikitext/final_pcs').glob(f'*/{cid}/final_pc_4.jpc'))
        assert len(control_paths) == 1
        identities['checkpoints'][str(cid)] = {}
        for kind, path in [('historical', original / 'final_pcs' / task / str(cid) / 'final_pc_4.jpc'),
                           ('control', control_paths[0])]:
            st = path.stat()
            identities['checkpoints'][str(cid)][kind] = {'path': str(path), 'sha256': digest(path),
                                                         'bytes': st.st_size, 'mtime_ns': st.st_mtime_ns}
        cache_names += [f'clusters_800_token_pos{pos}_cid{cid}_s200.npz' for pos in range(1, 51)]
    for name in cache_names:
        own, old = cache / name, original / 'global_indep_cls' / name
        sha = digest(own)
        # Different labels invalidate a checkpoint comparison, even if shapes agree.
        assert digest(old) == sha, f'Historical/shared annotation differs from control snapshot: {name}'
        identities['caches'][name] = {'path': str(own), 'sha256': sha}
    return identities


def check_inputs(identity):
    assert digest(ROOT / 'data_inventory.json') == identity['data_inventory_sha256']
    for path, sha in identity['sources'].items():
        assert digest(Path(path)) == sha, f'Source changed; create new namespace: {path}'
    for entry in identity['caches'].values():
        assert digest(Path(entry['path'])) == entry['sha256']
    for pair in identity['checkpoints'].values():
        for entry in pair.values():
            path = Path(entry['path'])
            assert path.stat().st_mtime_ns == entry['mtime_ns'] and path.stat().st_size == entry['bytes']
            assert digest(path) == entry['sha256'], f'Checkpoint changed: {path}'
    inventory = read(ROOT / 'data_inventory.json')
    for name, desc in inventory['files'].items():
        st = (Path(inventory['data_source']) / name).stat()
        assert st.st_size == desc['size'] and st.st_mtime_ns == desc['mtime_ns']


def verify_group(cid, identity):
    outputs = {}
    inventory = read(ROOT / 'data_inventory.json')
    sizes = inventory['screen_counts'][str(cid)]
    for kind in ['historical', 'control']:
        path = ROOT / 'runs' / kind / 'evidence' / f'{cid}.npz'
        with np.load(path, allow_pickle=False) as z:
            assert int(z['cid']) == cid
            assert all(np.isfinite(z[key]).all() for key in z.files)
            assert z['train_ll'].shape == (sizes['train'], 4)
            assert z['validation_ll'].shape == (sizes['validation'], 4)
            assert float(z['cpu_max_error']) < 0.005
            for split in ['train', 'validation']:
                assert z[f'{split}_lengths'].shape == (sizes['train' if split == 'train' else 'validation'],)
            if kind == 'control':
                original = np.load(PARENT / 'runs/baseline/evidence' / f'{cid}.npz')
                for split, section in [('train', slice(None)), ('validation', slice(None, None, 2))]:
                    assert np.array_equal(z[f'{split}_lengths'], original[f'{split}_lengths'])
                    error = float(np.max(np.abs(z[f'{split}_ll'][section].astype(np.float64) - original[f'{split}_ll'][section])))
                    assert error < 0.005, f'Checkpoint re-evaluation mismatch: cid{cid} {split} {error}'
                    outputs[f'control_{split}_max_abs_error'] = error
            outputs[kind] = {'evidence_sha256': digest(path), 'cpu_max_error': float(z['cpu_max_error'])}
    return {'cid': cid, 'input_identity_sha256': digest(ROOT / 'input_identity.json'), **outputs}


def main():
    os.environ['TUNE_ROOT'] = str(ROOT)
    guard = module('repaired_storage_guard', PARENT / 'repairs/atomic_status_v2_20261029/run.py')
    guard.require_storage_headroom()
    mode = sys.argv[1]
    if mode == 'prepare':
        assert not (ROOT / 'input_identity.json').exists(), 'Never replace a frozen identity'
        identity = initial_identity()
        atomic_json(ROOT / 'input_identity.json', identity)
        print(json.dumps({'prepared': True, 'cids': identity['cids']}))
        return
    identity = read(ROOT / 'input_identity.json')
    check_inputs(identity)
    inventory = read(ROOT / 'data_inventory.json')
    if mode == 'smoke':
        cids = identity['cids'][:1]
    else:
        assert mode == 'full' and (ROOT / 'SMOKE_PASS.json').exists()
        assert read(ROOT / 'SMOKE_PASS.json')['input_identity_sha256'] == digest(ROOT / 'input_identity.json')
        cids = identity['cids'][1:]
    for kind in ['historical', 'control']:
        work = ROOT / 'runs' / kind
        work.mkdir(parents=True, exist_ok=True)
        manifest = {'kind': kind, 'input_identity_sha256': digest(ROOT / 'input_identity.json')}
        if (work / 'manifest.json').exists():
            assert read(work / 'manifest.json') == manifest
        else:
            atomic_json(work / 'manifest.json', manifest)
    env = os.environ.copy()
    env.update(AUDIT_ROOT=str(ROOT), PARENT_TUNE_ROOT=str(PARENT), TUNE_WORK=str(ROOT),
               PG_NO_MAIN='1', TUNE_VERIFY='1')
    subprocess.run([str(Path(os.environ['CONDA_PREFIX']) / 'bin/julia'),
                    '--project=' + os.environ['BASE_PATH'], str(ROOT / 'evaluate.jl'),
                    *map(str, cids)], cwd=ROOT, env=env, check=True)
    check_inputs(identity)
    receipts = [verify_group(cid, identity) for cid in cids]
    if mode == 'smoke':
        atomic_json(ROOT / 'SMOKE_PASS.json', {'input_identity_sha256': digest(ROOT / 'input_identity.json'),
                    'checked_unix': time.time(), 'checks': 'Real GPU, both historical/control checkpoint reads, native full-vocabulary train-only emission reconstruction, Float64 CPU/GPU likelihood, all-missing normalization, control checkpoint/evidence reproduction.', 'groups': receipts})
    else:
        receipts = [verify_group(cid, identity) for cid in identity['cids']]
        scoring = module('screen_score', PARENT / 'summarize.py')
        scores = {kind: scoring.score_run(ROOT / 'runs' / kind, identity['cids']) for kind in ['historical', 'control']}
        independent_losses = {}
        for kind, result in scores.items():
            independent_losses[kind] = []
            for group in result['per_cluster']:
                with np.load(ROOT / 'runs' / kind / 'evidence' / f"{group['cid']}.npz") as z:
                    weights, _ = helper.independent_weights(z['train_ll'])
                    assert np.allclose(weights, group['head_weights'], rtol=1e-7, atol=1e-10)
                    ll = z['validation_ll'][::2].astype(np.float64)
                    nll = -math.fsum(logsumexp(ll + np.log(weights), axis=1))
                    assert math.isclose(nll, group['negative_log_likelihood_nats'], rel_tol=1e-12)
                    independent_losses[kind].append(Decimal(str(nll)))
        with localcontext() as ctx:
            ctx.prec = 60
            exact = {kind: sum(independent_losses[kind]) /
                     (Decimal(result['tokens']) * Decimal(2).ln()) for kind, result in scores.items()}
            gain = exact['historical'] - exact['control']
            report = {'scores': scores, 'bpt_decimal': {kind: str(value) for kind, value in exact.items()},
                      'gain_seeded_control_vs_historical_bpt_decimal': str(gain),
                      'gain_display_3dp': str(gain.quantize(Decimal('0.001'), rounding=ROUND_HALF_EVEN)),
                      'within_practical_tolerance_0p01_bpt': abs(gain) <= Decimal('0.01'),
                      'formula': 'BPT=NLL/(real_tokens*ln2); gain=BPT_historical-BPT_seeded_control.',
                      'rounding': 'Full Float64 likelihood/weight fitting and math.fsum, independent Decimal60 aggregation; display ROUND_HALF_EVEN to 0.001 BPT.',
                      'assumptions': 'Identical rows and native support; alpha1 emissions from training labels only; normalized head weights fit on training only. Historical seed unrecorded, so includes stochastic and implementation differences. Historical validation exposure; conditional fixed outer-group diagnostic, not global PPL.',
                      'confirmation_scores_inspected': False, 'groups': receipts,
                      'input_identity_sha256': digest(ROOT / 'input_identity.json'),
                      'promotion_allowed': False, 'interpretation': 'A discrepancy needs investigation before promotion; a tie is not evidence of near-optimal parameters.'}
        atomic_json(ROOT / 'baseline_comparison.json', report)
        atomic_json(ROOT / 'DONE.json', {'input_identity_sha256': digest(ROOT / 'input_identity.json'),
                                        'completed_unix': time.time(), 'cids': identity['cids']})
    print(json.dumps({'mode': mode, 'verified_cids': cids}))


if __name__ == '__main__':
    main()
