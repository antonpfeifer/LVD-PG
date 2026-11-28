import itertools
import math
import unittest

import torch

from circuit import HCLTGroup


class HCLTTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.original_phi = torch.rand(2, 3, dtype=torch.float64).softmax(-1)
        self.model = HCLTGroup(self.original_phi, seed=42)
        for parents in [[-1, 0, 0], [-1, 0, 1]]:
            self.model.add_head(parents, torch.tensor([0.3, 0.7], dtype=torch.float64),
                                {i: torch.rand(2, 2, dtype=torch.float64).softmax(-1) for i in [1, 2]})

    def brute(self, x):
        total = 0.0
        for hi, head in enumerate(self.model.heads):
            for y in itertools.product(range(2), repeat=3):
                value = self.model.weights[hi] * head.initial[y[0]]
                for node, parent in enumerate(head.parents):
                    if parent != -1:
                        value = value * self.model.pool[head.rows[node, y[parent]], y[node]]
                    if x[node] is not None:
                        value = value * self.model.phi[y[node], x[node]]
                total += float(value)
        return total

    def test_exact_latent_sum(self):
        for values in [[0, 1, 2], [1, None, 0], [None, 2, None], [None, None, None]]:
            x = torch.tensor([[value if value is not None else -1 for value in values]])
            ll, _ = self.model.infer(x, x >= 0)
            self.assertAlmostEqual(ll.item(), math.log(self.brute(values)), places=12)

    def test_normalization(self):
        x = torch.tensor(list(itertools.product(range(3), repeat=3)))
        ll, _ = self.model.infer(x, x >= 0)
        self.assertAlmostEqual(ll.exp().sum().item(), 1.0, places=12)

    def test_observed_em_and_teacher_unchanged(self):
        x = torch.tensor([[0, 1, 2], [1, -1, 0], [0, 0, 0], [2, 2, -1]])
        valid = x >= 0
        teacher_before = self.original_phi.clone()
        before_phi = self.model.phi.clone()
        before = self.model.infer(x, valid)[0].sum().item()
        for _ in range(3):
            counts = self.model.empty_counts()
            self.model.infer(x, valid, counts)
            self.model.update(counts, torch.ones(3, dtype=torch.float64) / 3, alpha=0.0)
            after = self.model.infer(x, valid)[0].sum().item()
            self.assertGreaterEqual(after + 1e-10, before)
            before = after
        self.assertFalse(torch.equal(before_phi, self.model.phi))
        self.assertTrue(torch.equal(self.original_phi, teacher_before))

    def test_growing_changes_structure_and_retains_sharing(self):
        x = torch.tensor([[0, 1, 2], [1, 1, 0], [0, 0, 0]])
        counts = self.model.empty_counts()
        self.model.infer(x, x >= 0, counts, assignments=torch.zeros(len(x), dtype=torch.long))
        old_rows = self.model.heads[0].rows.clone()
        before = len(self.model.pool)
        info = self.model.grow(0, counts, fraction=0.5)
        new_rows = self.model.heads[-1].rows
        self.assertGreater(len(self.model.pool), before)
        self.assertEqual(len(self.model.heads), 3)
        self.assertGreater(info["shared_rows"], 0)
        self.assertTrue(((new_rows == old_rows) & (old_rows >= 0)).any())
        self.assertTrue(((new_rows != old_rows) & (old_rows >= 0)).any())
        self.test_normalization()
        self.model.prune(self.model.empty_counts(), threshold=1e-6)
        self.test_normalization()

    def test_high_degree_tree_does_not_underflow(self):
        phi = torch.full((2, 3), 1e-20, dtype=torch.float64)
        phi[:, 0] = 1
        model = HCLTGroup(phi)
        parents = [-1] + [0] * 20
        model.add_head(parents, torch.tensor([0.4, 0.6], dtype=torch.float64),
                       {i: torch.ones(2, 2, dtype=torch.float64) / 2 for i in range(1, 21)})
        x = torch.ones(1, 21, dtype=torch.long)
        ll, _ = model.infer(x, x >= 0)
        self.assertAlmostEqual(ll.item(), 21 * math.log(1e-20), places=10)

    def test_roundtrip_preserves_parameter_sharing(self):
        counts = self.model.empty_counts()
        self.model.grow(0, counts, fraction=0.5)
        clone = HCLTGroup.from_state(self.model.state_dict(), dtype=torch.float64)
        x = torch.tensor([[1, 2, 0]])
        self.assertTrue(torch.equal(self.model.infer(x, x >= 0)[0], clone.infer(x, x >= 0)[0]))
        self.assertTrue(torch.equal(self.model.heads[-1].rows, clone.heads[-1].rows))

    def test_posterior_sufficient_statistics_against_enumeration(self):
        x = torch.tensor([[0, -1, 2], [1, 2, 1]])
        expected = self.model.empty_counts()
        for row in x.tolist():
            z = self.brute([value if value >= 0 else None for value in row])
            for hi, head in enumerate(self.model.heads):
                for y in itertools.product(range(2), repeat=3):
                    p = float(self.model.weights[hi] * head.initial[y[0]])
                    for node, parent in enumerate(head.parents):
                        if parent != -1:
                            p *= float(self.model.pool[head.rows[node, y[parent]], y[node]])
                        if row[node] >= 0:
                            p *= float(self.model.phi[y[node], row[node]])
                    posterior = p / z
                    expected["weights"][hi] += posterior
                    expected["initial"][hi, y[0]] += posterior
                    for node, parent in enumerate(head.parents):
                        if parent != -1:
                            expected["pool"][head.rows[node, y[parent]], y[node]] += posterior
                        if row[node] >= 0:
                            expected["phi"][y[node], row[node]] += posterior
        counts = self.model.empty_counts()
        self.model.infer(x, x >= 0, counts)
        for name in counts:
            self.assertTrue(torch.allclose(counts[name], expected[name], atol=1e-12, rtol=0), name)

    def test_em_with_shared_transition_rows(self):
        self.model.grow(0, self.model.empty_counts(), fraction=0.5)
        x = torch.tensor([[0, 1, 2], [1, -1, 0], [0, 0, 0], [2, 2, -1]])
        before = self.model.infer(x, x >= 0)[0].sum().item()
        counts = self.model.empty_counts()
        self.model.infer(x, x >= 0, counts)
        self.model.update(counts, torch.ones(3, dtype=torch.float64) / 3, alpha=0)
        after = self.model.infer(x, x >= 0)[0].sum().item()
        self.assertGreaterEqual(after + 1e-10, before)

    def test_log_replay_recovers_rare_states_needed_by_later_evidence(self):
        for dtype, rare in [(torch.float32, 1e-30), (torch.float64, 1e-100)]:
            phi = torch.tensor([[1.0, rare], [rare, 1.0]], dtype=dtype)
            model = HCLTGroup(phi)
            parents = [-1] + [0] * 7
            model.add_head(parents, torch.tensor([0.5, 0.5], dtype=dtype),
                           {i: torch.eye(2, dtype=dtype) for i in range(1, 8)})
            x = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]])
            counts = model.empty_counts()
            ll, _ = model.infer(x, x >= 0, counts)
            expected = 4 * math.log(float(model.phi[0, 1]))
            self.assertAlmostEqual(ll.item(), expected, places=9)
            self.assertAlmostEqual(counts["phi"].sum().item(), 8.0, places=9)
            self.assertTrue(torch.allclose(counts["initial"], torch.tensor([[0.5, 0.5]], dtype=torch.float64), atol=1e-10))

    def test_log_replay_with_exact_zero_support(self):
        model = HCLTGroup(torch.eye(2, dtype=torch.float64))
        model.add_head([-1, 0], torch.tensor([0.5, 0.5], dtype=torch.float64), {1: torch.eye(2, dtype=torch.float64)})
        x = torch.tensor([[0, 0], [1, 1]])
        counts = model.empty_counts()
        ll, _ = model.infer(x, x >= 0, counts)
        self.assertTrue(torch.allclose(ll, torch.full((2,), math.log(0.5), dtype=torch.float64)))
        self.assertTrue(torch.equal(counts["phi"], 2 * torch.eye(2, dtype=torch.float64)))
        self.assertTrue(torch.equal(counts["pool"], torch.eye(2, dtype=torch.float64)))
        # One head can be impossible for a row while the full mixture remains valid.
        model.add_head([-1, 0], torch.tensor([0.5, 0.5], dtype=torch.float64), {1: 1 - torch.eye(2, dtype=torch.float64)})
        counts = model.empty_counts()
        mixed = torch.tensor([[0, 0], [0, 1]])
        ll, _ = model.infer(mixed, mixed >= 0, counts)
        self.assertTrue(torch.isfinite(ll).all())
        self.assertTrue(all(torch.isfinite(value).all() for value in counts.values()))


if __name__ == "__main__":
    unittest.main()
