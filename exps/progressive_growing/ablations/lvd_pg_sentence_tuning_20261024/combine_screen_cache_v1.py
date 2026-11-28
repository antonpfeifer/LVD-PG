"""Audit logical first-wave coverage across superseded runner namespaces.

Reads model evidence on PALMA. Only the small JSON report should be mirrored.
This analysis does not change fitting sources, manifests, or checkpoint files.
"""
from decimal import Decimal, localcontext, ROUND_HALF_EVEN
from pathlib import Path
import argparse
import fcntl
import hashlib
import importlib.util
import json
import math
import os
import tempfile
import time

import numpy as np
from scipy.special import logsumexp


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def atomic_json(path, value):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent,
                                         prefix=path.name + '.', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def independent_weights(train):
    """Same declared estimator, using SciPy rather than the fitting implementation."""
    take = np.random.default_rng(0).choice(len(train), min(20000, len(train)), replace=False)
    ll = np.asarray(train[take], dtype=np.float64)
    weights = np.full(ll.shape[1], 1 / ll.shape[1], dtype=np.float64)
    for epoch in range(500):
        joint = ll + np.log(weights)
        responsibilities = np.exp(joint - logsumexp(joint, axis=1, keepdims=True))
        updated = responsibilities.sum(axis=0) + 1e-6
        updated /= updated.sum()
        converged = np.max(np.abs(updated - weights)) < 1e-9
        weights = updated
        if converged:
            break
    return weights, epoch + 1


def build(root, routing_only=False):
    jobs = read(root / 'jobs.json')
    trials = read(root / 'trials.json')
    inventory = read(root / 'data_inventory.json')
    cids = inventory['screen_cids']
    old_repair = jobs['repairs']['atomic_status_v2_20261029']
    repair = jobs['repairs'].get('cache_screen_v1_20261029', old_repair)
    repaired = Path(repair['root'])
    migrated = repair['migrated_original_indices']
    assert len(migrated) == len(set(migrated)) and 0 not in migrated
    assert read(repaired / 'trials.json') == [trials[i] for i in migrated]
    spec = importlib.util.spec_from_file_location('screen_score', root / 'summarize.py')
    scoring = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scoring)
    identities = {}
    namespaces = list(dict.fromkeys([root, Path(old_repair['root']), repaired]))
    for namespace in namespaces:
        expected = {
            'source_sha256': digest(namespace / 'engine/pg.jl'),
            'evidence_sha256': digest(namespace / 'evidence.jl'),
            'data_inventory_sha256': digest(namespace / 'data_inventory.json'),
        }
        identities[str(namespace)] = expected
    assert identities[str(root)] == identities[old_repair['root']], 'Original atomic repair changed numerical identity'
    if repaired != Path(old_repair['root']):
        assert identities[str(root)]['source_sha256'] == 'cf7b74e62346881b020b879c9254e6468207bc55339e836682d1f65b1e1a8875'
        assert identities[str(repaired)]['source_sha256'] == '6d5412a1d630903868af47de124c806e59fc27d06eacebc3884dc6a648d4d920'
        for key in ['evidence_sha256', 'data_inventory_sha256']:
            assert identities[str(root)][key] == identities[str(repaired)][key]
        snapshot = read(repaired / 'source_snapshot.json')
        assert snapshot['parent_engine_sha256'] == identities[str(root)]['source_sha256']
        assert snapshot['source_sha256'] == identities[str(repaired)]['source_sha256']
        for name, expected_sha in snapshot['files_sha256'].items():
            assert digest(repaired / name) == expected_sha, name
        proof = read(repaired / 'cache_validation.json')
        assert proof['source_sha256'] == identities[str(repaired)]['source_sha256']
        assert proof['old_engine_sha256'] == identities[str(root)]['source_sha256']
        assert proof['hit_path_real_gpu_passed']
        for item in proof['receipts']:
            assert digest(Path(item['path'])) == item['sha256']
        probe = Path(jobs['audits']['cache_first_20261029']['root'])
        assert read(probe / 'source_snapshot.json')['exact_source_reversal_to_parent']
        assert read(probe / 'CPU_CACHE_PASS.json')['cached_files_checked'] == 200
        assert read(probe / 'CPU_CACHE_PASS.json')['fixture_cases_passed'] == 8
        transition = read(Path(repair['transition_receipt']))
        assert transition['new_jobs']['screen'] == repair['screen']
        assert all(row.endswith('|PENDING') for rows in transition['held_pending'].values() for row in rows)

    reference_lengths = {}
    coverage, results, errors = [], [], []
    for index, trial in enumerate(trials):
        namespace = repaired if index in migrated else root
        local_index = migrated.index(index) if index in migrated else index
        job = (repair['screen'] if index in migrated else
               (jobs['baseline'] if index == 0 else jobs['initial_screen']))
        if index != 0:
            job += '_' + str(local_index)
        work = namespace / 'runs' / trial['name']
        entry = {'original_index': index, 'name': trial['name'], 'namespace': str(namespace),
                 'job': job, 'run': str(work), 'status': 'not_started'}
        coverage.append(entry)
        if routing_only:
            continue
        try:
            expected = {'trial': trial, 'cids': cids, 'seed': 0, **identities[str(namespace)]}
            if (work / 'manifest.json').exists():
                assert read(work / 'manifest.json') == expected, 'Configuration/source identity mismatch'
                entry['status'] = 'started_without_completion_marker'
            if not (work / 'DONE.json').exists():
                continue
            done = read(work / 'DONE.json')
            assert {k: v for k, v in done.items() if k != 'completed_unix'} == expected
            assert math.isfinite(done['completed_unix'])
            smoke = read(namespace / 'SMOKE_PASS.json')
            assert smoke['source_sha256'] == expected['source_sha256']
            assert math.isfinite(smoke['cpu_max_error']) and smoke['cpu_max_error'] < 0.005
            scores = scoring.score_run(work, cids)
            losses, tokens, groups = [], [], []
            for group in scores['per_cluster']:
                cid = group['cid']
                path = work / 'evidence' / f'{cid}.npz'
                with np.load(path, allow_pickle=False) as z:
                    count = inventory['screen_counts'][str(cid)]
                    assert int(z['cid']) == cid
                    train = z['train_ll']
                    validation = z['validation_ll']
                    assert train.ndim == validation.ndim == 2
                    assert train.shape[0] == count['train']
                    assert validation.shape == (count['validation'], train.shape[1])
                    assert train.shape[1] > 0
                    assert all(np.isfinite(z[k]).all() for k in z.files)
                    for split, size in [('train', count['train']), ('validation', count['validation'])]:
                        lengths = z[f'{split}_lengths']
                        assert lengths.shape == (size,)
                        assert np.equal(lengths, np.floor(lengths)).all()
                        assert ((lengths >= 0) & (lengths <= 50)).all()
                        key = (cid, split)
                        if key not in reference_lengths:
                            reference_lengths[key] = lengths.copy()
                        assert np.array_equal(lengths, reference_lengths[key]), 'Row/token coverage differs'
                    weights, epochs = independent_weights(train)
                    assert abs(math.fsum(weights) - 1) < 1e-12 and (weights > 0).all()
                    assert np.allclose(weights, group['head_weights'], rtol=1e-7, atol=1e-10)
                    # Never score odd validation rows during screening.
                    dev = np.asarray(validation[::2], dtype=np.float64)
                    nll = -math.fsum(logsumexp(dev + np.log(weights), axis=1))
                    n = int(z['validation_lengths'][::2].sum())
                    assert n == group['tokens'] and n > 0
                    assert math.isclose(nll, group['negative_log_likelihood_nats'], rel_tol=1e-12)
                losses.append(Decimal(str(nll)))
                tokens.append(n)
                groups.append({'cid': cid, 'nll_nats': nll, 'tokens': n,
                               'head_weights': weights.tolist(), 'root_em_iterations': epochs,
                               'evidence_sha256': digest(path)})
            assert [g['cid'] for g in groups] == cids
            with localcontext() as ctx:
                ctx.prec = 60
                total = sum(losses)
                n = sum(tokens)
                bpt = total / (Decimal(n) * Decimal(2).ln())
                assert n == scores['tokens']
                assert math.isclose(float(bpt), scores['development_bpt'], rel_tol=1e-12)
                results.append({'name': trial['name'], 'original_index': index,
                                'changes': trial['changes'], 'run': str(work),
                                'bpt_decimal': str(bpt), 'nll_nats_decimal': str(total),
                                'tokens': n, 'per_cluster': groups,
                                'manifest_sha256': digest(work / 'manifest.json'),
                                'done_sha256': digest(work / 'DONE.json')})
            entry['status'] = 'complete_verified'
        except Exception as error:
            entry['status'] = 'audit_error'
            errors.append({'name': trial['name'], 'run': str(work), 'error': repr(error)})
    if routing_only:
        return {'coverage': coverage, 'source_identities': identities, 'routing_verified': True, 'scores_recomputed': False}
    baseline = next((r for r in results if r['name'] == 'baseline'), None)
    if baseline:
        with localcontext() as ctx:
            ctx.prec = 60
            for row in results:
                assert row['tokens'] == baseline['tokens']
                gain = Decimal(baseline['bpt_decimal']) - Decimal(row['bpt_decimal'])
                row['gain_vs_control_bpt_decimal'] = str(gain)
                row['gain_display_3dp'] = str(gain.quantize(Decimal('0.001'), rounding=ROUND_HALF_EVEN))
    else:
        errors.append({'name': 'baseline', 'error': 'No verified baseline; gains unavailable'})
    results.sort(key=lambda r: Decimal(r['bpt_decimal']))
    return {
        'observed_unix': time.time(), 'expected_trials': len(trials),
        'completed_verified_trials': len(results), 'complete': len(results) == len(trials) and not errors,
        'errors': errors, 'coverage': coverage, 'results': results,
        'source_identities': identities,
        'supersession': 'Only migrated unstarted indices use the current repaired namespace; source transition explicitly validated against real GPU cache probe and exact source reversal. No duplicate completions.',
        'formula': 'NLL=-sum(logsumexp(head_LL+log(training_fitted_weights))); BPT=NLL/(nonpadding_tokens*ln(2)); gain=BPT_control-BPT_candidate.',
        'assumptions': 'Same raw rows, token counts, fixed outer groups and seed0. Normalized weights fit on up to 20000 training rows per group only, seed0, 500 EM iterations, floor1e-6, max weight delta1e-9. Conditional outer-group screening, not global PPL. Historical validation exposure.',
        'numerical_check': 'Scoring implementation cross-checked against SciPy logsumexp and an independent training-weight EM; math.fsum and independent 60-digit Decimal aggregate.',
        'rounding': 'Full Float64 row computations, Decimal60 aggregate, display only ROUND_HALF_EVEN to 0.001 BPT.',
        'confirmation_scores_inspected': False, 'historical_baseline_reproduction_established': False,
        'promotion_allowed': False,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--validate-routing', action='store_true')
    args = parser.parse_args()
    if args.validate_routing:
        print(json.dumps(build(args.root, routing_only=True), indent=2))
        raise SystemExit(0)
    with (args.root / 'combined_summary.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        report = build(args.root)
        atomic_json(args.root / 'combined_screen_results.json', report)
    print(json.dumps({k: report[k] for k in ['expected_trials', 'completed_verified_trials', 'complete', 'errors']}))
    if report['errors']:
        raise SystemExit(1)
