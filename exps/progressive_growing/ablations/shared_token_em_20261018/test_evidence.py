import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

spec = importlib.util.spec_from_file_location('evidence', Path(__file__).with_name('evidence.py'))
evidence = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evidence)


class FullVocabularyEvidenceTest(unittest.TestCase):
    def test_normalized_token_probabilities_and_missing_padding(self):
        # Validation enumerates all vocabulary entries, including tokens never
        # observed in training. This catches OOV-bin/normalization shortcuts.
        train = np.array([[0, 1], [1, 6], [0, 2], [2, 1]], dtype=np.int32)
        valid = np.stack([np.arange(6), np.arange(6)], axis=1).astype(np.int32)
        labels = [np.array([1, 1, 2, 2]), np.array([1, 2, 1, 2])]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data = root/'exps/LVD_for_wikitext/data/data_wikitext/10M'
            cache = root/'exps/progressive_growing/temp/temp_wikitext/global_indep_cls'
            data.mkdir(parents=True); cache.mkdir(parents=True)
            (data/'model_metadata.json').write_text(json.dumps({'vocab_size':6,'pad_token_id':6}))
            np.save(data/'data_train.npy',train); np.save(data/'data_test.npy',valid)
            np.savez(cache/'clusters_200_sentence.npz',sentence_cls_ids_trn=np.ones(4),sentence_cls_ids_val=np.ones(6))
            for pos in range(2):
                np.savez(cache/f'clusters_2_token_pos{pos+1}_cid1_s200.npz',sentence_cls_ids_trn=labels[pos])
            et,ev,lt,lv,clusters = evidence.prepare(root,1,k=2)
        backoff = np.array([2,3,2,0,0,0],dtype=np.float64)/7
        for pos in range(2):
            for c in range(2):
                values = [int(train[i,pos]) for i in range(4) if labels[pos][i]==c+1 and train[i,pos]!=6]
                counts = np.array([values.count(v) for v in range(6)],dtype=np.float64)
                expected = np.maximum((counts+backoff)/(len(values)+1),1e-9)
                expected /= expected.sum()
                np.testing.assert_allclose(np.exp(ev[:,pos,c]),expected,rtol=2e-6,atol=1e-10)
                self.assertAlmostEqual(float(np.exp(ev[:,pos,c]).sum()),1.0,places=6)
        np.testing.assert_array_equal(et[1,1,:],0.0)
        np.testing.assert_array_equal(lt,[2,1,2,2])
        np.testing.assert_array_equal(lv,np.full(6,2))
        np.testing.assert_array_equal(clusters,np.stack(labels,axis=1)-1)


if __name__=='__main__':
    unittest.main()
