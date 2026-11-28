"""Interrupted sufficient-statistic accumulation must not repeat/omit rows."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from hclt import HCLTGroup
from train import fit_group


class ResumeTests(unittest.TestCase):
    def test_partial_epoch_matches_uninterrupted_fit(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        model = HCLTGroup(torch.rand(2, 3).softmax(-1))
        model.add_head([-1, 0, 0], torch.tensor([0.3, 0.7]),
                       {i: torch.rand(2, 2).softmax(-1) for i in [1, 2]})
        initial = copy.deepcopy(model.state_dict())
        x = torch.tensor([[0, 1, 2], [1, -1, 0], [0, 0, 0], [2, 2, -1], [1, 2, 0]])

        class FakeSource:
            backoff = np.ones(3) / 3

            def __init__(self, *args):
                pass

            def rows(self, *args):
                return np.arange(len(x)), np.empty(0, dtype=np.int64)

            def raw_batch(self, rows, device):
                return x[rows], x[rows] >= 0

        def make_model(*args):
            return HCLTGroup.from_state(copy.deepcopy(initial)), np.zeros(len(x), dtype=np.int64)

        cfg = {"seed": 17, "epochs_per_stage": 1, "batch_size": 2, "checkpoint_batches": 1,
               "smoothing_mass": 0.0, "prune_threshold": 0.0, "final_heads": 1}
        original_infer = HCLTGroup.infer
        calls = 0

        def interrupted_infer(self, *args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise InterruptedError("Simulated preemption after a partial EM checkpoint")
            return original_infer(self, *args, **kwargs)

        with tempfile.TemporaryDirectory() as temporary, patch("train.Source", FakeSource), \
                patch("train.make_model", make_model), patch("train.implementation_id", return_value="test"):
            full, resumed = Path(temporary) / "full", Path(temporary) / "resumed"
            fit_group(full, cfg, 0, "full", "mi", "cpu")
            with patch.object(HCLTGroup, "infer", interrupted_infer):
                with self.assertRaises(InterruptedError):
                    fit_group(resumed, cfg, 0, "full", "mi", "cpu")
            partial = torch.load(resumed / "outputs/full_mi/group0/resume.pt", weights_only=False)
            self.assertEqual(partial["rows_processed"], 2)
            fit_group(resumed, cfg, 0, "full", "mi", "cpu")
            states = [torch.load(path / "outputs/full_mi/group0/heads1.pt", weights_only=False)["model"]
                      for path in [full, resumed]]
            for key in ["phi", "pool", "allowed", "weights"]:
                self.assertTrue(torch.equal(states[0][key], states[1][key]), key)
            self.assertTrue(torch.equal(states[0]["heads"][0]["initial"], states[1]["heads"][0]["initial"]))


if __name__ == "__main__":
    unittest.main()
