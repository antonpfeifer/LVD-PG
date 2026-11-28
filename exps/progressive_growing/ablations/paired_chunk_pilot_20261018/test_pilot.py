import unittest
import numpy as np
from finish_new import logsumexp, fit_weights, summarize
from prepare import unique_rows


class PilotChecks(unittest.TestCase):
    def test_same_raw_ids_and_no_duplicate_chunks(self):
        a = np.array([[1,256],[1,512],[1,256],[4,50367]], dtype=np.int32)
        excluded=set()
        tr=unique_rows(a,2,np.random.default_rng(4),excluded)
        te=unique_rows(a,1,np.random.default_rng(5),excluded)
        self.assertFalse(set(map(bytes,a[tr])).intersection(set(map(bytes,a[te]))))
        self.assertTrue(a.max()>255)
        self.assertEqual(len(excluded),3)

    def test_full_vocabulary_mixture_normalizes(self):
        components=np.array([[0.2,0.3,0.5],[0.6,0.3,0.1]])
        weights=np.array([0.4,0.6])
        ll=logsumexp(np.log(components.T)+np.log(weights))
        self.assertAlmostEqual(float(np.exp(ll).sum()),1.0,places=12)
        np.testing.assert_allclose(np.exp(ll),weights@components)

    def test_weight_fit_uses_train_and_dev_only(self):
        train=np.log(np.array([[0.9,0.1],[0.8,0.2],[0.9,0.1]]))
        dev=np.log(np.array([[0.9,0.1],[0.7,0.3]]))
        weights,step,_=fit_weights(train,dev)
        self.assertAlmostEqual(weights.sum(),1.0)
        self.assertGreater(weights[0],0.99)
        self.assertGreater(step,0)

    def test_ppl_from_likelihood_sum_not_arithmetic_ppl_mean(self):
        ll=np.array([-32*np.log(2),-96*np.log(2)])
        result=summarize(ll)
        self.assertAlmostEqual(result['bpt'],2.0)
        self.assertAlmostEqual(result['ppl'],4.0)
        self.assertEqual(result['n_tokens'],64)


if __name__=='__main__':
    unittest.main()
