"""Read-only comparison of JPC expressions, independent of node IDs/order.

This checks representation equality, not general functional equivalence.
No training, likelihood aggregation, or confirmation inspection occurs here.
"""
from collections import Counter
from decimal import Decimal, localcontext
from pathlib import Path
import hashlib
import json
import os
import time


def hash_value(value):
    return hashlib.sha256(json.dumps(value, separators=(',', ':')).encode()).hexdigest()


def numeric(value):
    with localcontext() as context:
        context.prec = 80
        d = Decimal(value)
        return '0' if d == 0 else str(d.normalize())


def expression(path):
    full, structure, types = {}, {}, Counter()
    declared = None
    with path.open() as stream:
        for line in stream:
            fields = line.split()
            if not fields or fields[0] == 'c':
                continue
            if fields[0] == 'jpc':
                assert declared is None and len(fields) == 2
                declared = int(fields[1])
                continue
            kind, node, vtree = fields[0], int(fields[1]), int(fields[2])
            assert node not in full
            types[kind] += 1
            if kind == 'C':
                variable = int(fields[3])
                values = [numeric(x) for x in fields[4:]]
                full[node] = hash_value([kind, vtree, variable, values])
                structure[node] = hash_value([kind, vtree, variable, len(values)])
            elif kind == 'P':
                n = int(fields[3])
                children = list(map(int, fields[4:]))
                assert len(children) == n and all(child < node and child in full for child in children)
                full[node] = hash_value([kind, vtree, sorted(full[child] for child in children)])
                structure[node] = hash_value([kind, vtree, sorted(structure[child] for child in children)])
            elif kind == 'S':
                n = int(fields[3])
                children = list(map(int, fields[4::2]))
                weights = list(map(numeric, fields[5::2]))
                assert len(fields) == 4 + 2 * n and len(children) == len(weights) == n
                assert all(child < node and child in full for child in children)
                full[node] = hash_value([kind, vtree, sorted(zip((full[child] for child in children), weights))])
                structure[node] = hash_value([kind, vtree, sorted(structure[child] for child in children)])
            else:
                raise ValueError(f'Unsupported node kind {kind}; do not guess checkpoint grammar')
    assert declared and len(full) == declared and set(full) == set(range(declared))
    return {'path': str(path), 'file_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'declared_nodes': declared, 'node_types': dict(types),
            'canonical_parameterized_expression_sha256': full[declared - 1],
            'canonical_structure_sha256': structure[declared - 1]}


def main():
    root = Path(os.environ.get('TUNE_ROOT', Path(__file__).resolve().parent))
    inventory = json.loads((root / 'data_inventory.json').read_text())
    results = []
    for cid in inventory['screen_cids']:
        arms = {}
        for arm in ['baseline', 'token_alpha_0p1', 'token_alpha_10']:
            arms[arm] = {}
            for phase, pattern in [('initial', f'init_pcs/*/{cid}/init_pc_2.jpc'),
                                   ('final', f'final_pcs/*/{cid}/final_pc_4.jpc')]:
                files = list((root / 'runs' / arm / 'temp/temp_wikitext').glob(pattern))
                assert len(files) == 1
                arms[arm][phase] = expression(files[0])
        comparisons = {}
        for arm in ['token_alpha_0p1', 'token_alpha_10']:
            comparisons[arm] = {}
            for phase in ['initial', 'final']:
                base, other = arms['baseline'][phase], arms[arm][phase]
                comparisons[arm][phase] = {
                    'same_parameterized_expression': base['canonical_parameterized_expression_sha256'] == other['canonical_parameterized_expression_sha256'],
                    'same_structure_expression': base['canonical_structure_sha256'] == other['canonical_structure_sha256'],
                    'same_node_counts': base['node_types'] == other['node_types'],
                }
        results.append({'cid': cid, 'arms': arms, 'comparisons_vs_control': comparisons})
    out = {'observed_unix': time.time(), 'results': results,
           'method': 'Bottom-up SHA256 of exact-decimal parameters and variable/category support; product children and sum (child,logweight) pairs sorted to ignore IDs and commutative child ordering. A second hash omits parameters. Node-type counts independently checked.',
           'assumptions': 'JPC categorical/product/sum grammar explicitly checked. The serialized final node is the root; these files include a uniform artificial multi-head root. This is expression equality only: distinct hashes do not prove general functional inequivalence or quantify likelihood differences.',
           'rounding': 'No numeric rounding; parsed decimal strings normalized with Decimal precision80; all counts exact Python integers.',
           'confirmation_scores_inspected': False, 'likelihoods_scored': False,
           'promotion_allowed': False}
    target = root / 'emission_alpha_structure_audit_20261029.json'
    # This analysis is a single writer, separate from fitting status files.
    temporary = target.with_name(target.name + '.analysis.tmp')
    temporary.write_text(json.dumps(out, indent=2) + '\n')
    temporary.replace(target)
    print(json.dumps([{'cid': row['cid'], 'comparisons': row['comparisons_vs_control']} for row in results], indent=2))


if __name__ == '__main__':
    main()
