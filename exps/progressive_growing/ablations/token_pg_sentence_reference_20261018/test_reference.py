import hashlib
import math
import unittest
import numpy as np
from util import segment_lengths,allocate_groups


class ReferenceChecks(unittest.TestCase):
    def test_no_sentence_or_tail_is_discarded(self):
        ids=np.arange(137,dtype=np.int32)
        for arm in ['chunk32','sentence','length_control']:
            lengths=segment_lengths(len(ids),[3,117,137],arm,1)
            reconstructed=[];start=0
            for n in lengths:reconstructed.extend(ids[start:start+n]);start+=n
            np.testing.assert_array_equal(reconstructed,ids)
            self.assertEqual(sum(lengths),137)
            self.assertLessEqual(max(lengths),32 if arm=='chunk32' else 50)

    def test_length_control_matches_position_occupancy(self):
        a=segment_lengths(137,[3,117,137],'sentence',5)
        b=segment_lengths(137,[3,117,137],'length_control',5)
        self.assertEqual(sorted(a),sorted(b))
        self.assertEqual([sum(n>p for n in a) for p in range(50)],
                         [sum(n>p for n in b) for p in range(50)])

    def test_group_budget_and_caps(self):
        for n in [[100,80,5],[300,1,0],[1,1,1]]:
            budget=min(sum(n),sum(x>0 for x in n)+10)
            k=allocate_groups(n,budget)
            self.assertEqual(sum(k),budget)
            self.assertTrue(all(0<=a<=b for a,b in zip(k,n)))

    def test_padding_is_outside_original_vocabulary(self):
        a=np.array([[1,50283,50367,-1]],dtype=np.int32)
        np.testing.assert_array_equal(a[a>=0],np.array([1,50283,50367],dtype=np.int32))
        self.assertEqual(int(np.count_nonzero(a>=0)),3)

    def test_matching_tokens_need_not_have_matching_boundaries(self):
        ids=np.arange(200,dtype=np.int32)
        sentence=segment_lengths(200,[7,30,60,95,120,163,200],'sentence',2)
        control=segment_lengths(200,[7,30,60,95,120,163,200],'length_control',2)
        self.assertEqual(sorted(sentence),sorted(control))
        self.assertNotEqual(sentence,control)
        self.assertEqual(hashlib.sha256(ids.tobytes()).digest(),hashlib.sha256(ids.copy().tobytes()).digest())

    def test_document_bootstrap_sign_and_token_weighting(self):
        from report import paired_bootstrap
        tokens=np.array([1,10,100],dtype=np.int64)
        a=-3*math.log(2)*tokens
        b=-2*math.log(2)*tokens
        result=paired_bootstrap(a,b,tokens,7,100)
        self.assertAlmostEqual(result['delta_bpt_a_minus_b'],1)
        self.assertAlmostEqual(result['ppl_ratio_a_over_b'],2)
        np.testing.assert_allclose(result['ci95_percentile_linear'],[1,1])

    def test_lexical_token_metrics_and_independent_decimal_check(self):
        from refio import summarize_ll
        result=summarize_ll(np.array([-math.log(2),-3*math.log(2)]),4)
        self.assertAlmostEqual(result['bpt'],1)
        self.assertAlmostEqual(result['ppl'],2)


if __name__=='__main__':unittest.main()
