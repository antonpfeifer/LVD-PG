import unittest

import numpy as np

from scoring import fit_weights, marginal


class ScoringTests(unittest.TestCase):
    def test_complete_mixture_not_best_head_or_mean_perplexity(self):
        p = np.array([[0.1, 0.2], [0.7, 0.3], [0.001, 0.1]])
        weights = np.array([0.25, 0.75])
        actual = marginal(np.log(p), weights)
        np.testing.assert_allclose(actual, np.log(p @ weights), rtol=1e-14)

    def test_root_em_uses_all_rows_and_improves_likelihood(self):
        p = np.array([[0.1, 0.8], [0.5, 0.2], [0.05, 0.7], [0.2, 0.3], [0.9, 0.1]])
        ll = np.log(p)
        before = marginal(ll, np.array([0.5, 0.5])).sum()
        weights = fit_weights(ll, iterations=20, chunk=2)
        reference = fit_weights(ll, iterations=20, chunk=100)
        np.testing.assert_allclose(weights, reference, atol=1e-15)
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=14)
        self.assertGreaterEqual(marginal(ll, weights).sum(), before)


if __name__ == "__main__":
    unittest.main()
