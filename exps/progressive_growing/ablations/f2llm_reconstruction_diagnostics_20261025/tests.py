import tempfile
import unittest
from pathlib import Path
import numpy as np
from core import Circuit, Emission


class DiagnosticsTests(unittest.TestCase):
    def test_sparse_floor_backoff_matches_dense_including_empty_labels(self):
        rng = np.random.default_rng(7)
        for v, k in [(9, 5), (31, 8)]:
            x = rng.integers(0, v-2, 43)
            y = rng.integers(0, k-2, len(x))
            b = np.bincount(x, minlength=v).astype(float)
            b /= b.sum()
            for alpha in [0.1, 1.0, 10.0]:
                e = Emission(x, y, k, b, alpha=alpha, floor=0.001)
                counts = np.zeros((k, v))
                np.add.at(counts, (y, x), 1)
                expected = counts + alpha * b[None, :]
                expected /= (counts.sum(1) + alpha)[:, None]
                expected = np.maximum(expected, 0.001)
                expected /= expected.sum(1)[:, None]
                actual = e.lookup(np.arange(v))
                np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)
                np.testing.assert_allclose(e.maximum(), expected.max(0), rtol=1e-12)
                np.testing.assert_allclose(actual.sum(1), 1, atol=1e-12)
                e.check_dense(list(range(k)))

    def test_native_token_ids_above_uint16(self):
        v = 70002
        x = np.array([0, 65536, 70001, 65536])
        y = np.array([0, 1, 1, 2])
        b = np.bincount(x, minlength=v).astype(float) / len(x)
        e = Emission(x, y, 4, b)
        self.assertGreater(e.lookup([65536])[1, 0], e.lookup([65536])[0, 0])
        np.testing.assert_allclose(e.maximum()[x], e.lookup(x).max(0), rtol=1e-12)

    def test_joint_circuit_missing_evidence_and_emission_bound(self):
        # Two correlated product components, plus a one-head file wrapper.
        p, q = np.log([0.9, 0.1]), np.log([0.1, 0.9])
        lines = [f'C 0 1 1 {p[0]} {p[1]}', f'C 1 1 2 {p[0]} {p[1]}',
                 f'C 2 1 1 {q[0]} {q[1]}', f'C 3 1 2 {q[0]} {q[1]}',
                 'P 4 2 2 0 1', 'P 5 2 2 2 3',
                 f'S 6 2 2 4 {np.log(0.5)} 5 {np.log(0.5)}', 'S 7 2 1 6 0.0']
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / 'toy.jpc'
            f.write_text('\n'.join(lines))
            c = Circuit(f)
            states = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
            joint = np.exp(c.evaluate(states)[:, 0])
            expected = 0.5 * np.exp(p)[states[:, 0]] * np.exp(p)[states[:, 1]]
            expected += 0.5 * np.exp(q)[states[:, 0]] * np.exp(q)[states[:, 1]]
            np.testing.assert_allclose(joint, expected)
            self.assertGreater(joint[0], joint[1])
            np.testing.assert_allclose(c.evaluate(np.full((1, 2), -1)), 0, atol=1e-12)
            phi = np.array([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]])
            rows = np.array([[a, b] for a in range(3) for b in range(3)])
            leaves = {}
            for pos, ids in c.leaves.items():
                for leaf in ids:
                    leaves[leaf] = np.log(np.exp(c.nodes[leaf][2]) @ phi)[rows[:, pos]]
            token_ll = c.evaluate(np.zeros_like(rows), leaves)[:, 0]
            oracle = np.log(phi.max(0)[rows]).sum(1)
            self.assertTrue(np.all(token_ll <= oracle + 1e-12))
            self.assertAlmostEqual(float(np.exp(token_ll).sum()), 1.0)
            # Missing the second variable returns the first marginal.
            labels = np.array([[0, -1], [1, -1]])
            np.testing.assert_allclose(np.exp(c.evaluate(labels)[:, 0]), [0.5, 0.5])


if __name__ == '__main__':
    unittest.main()
