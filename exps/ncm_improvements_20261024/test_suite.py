import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from circuit import HCLTGroup
from student import bundle_state, fit_group, fit_soft, load_bundle
from common import save
from teacher import build, masked_quantize


ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "suite.json").read_text())


def tiny_model(seed=10):
    torch.manual_seed(seed)
    model = HCLTGroup(torch.rand(2, 3, dtype=torch.float64).softmax(-1), seed=seed)
    model.add_head([-1, 0, 0], torch.tensor([0.4, 0.6], dtype=torch.float64),
                   {i: torch.rand(2, 2, dtype=torch.float64).softmax(-1) for i in [1, 2]})
    return model


class WeightedEMTests(unittest.TestCase):
    def test_fractional_group_mass_is_not_renormalized(self):
        model = tiny_model()
        x = torch.tensor([[0, 1, 2], [2, 1, 0]])
        ordinary, weighted = model.empty_counts(), model.empty_counts()
        model.infer(x, x >= 0, ordinary)
        model.infer(x, x >= 0, weighted, head_responsibilities=torch.full((2, 1), 0.25))
        for key in ordinary:
            self.assertTrue(torch.allclose(weighted[key], ordinary[key] * 0.25, atol=1e-12), key)

    def test_joint_global_em_is_monotone_without_smoothing(self):
        models = {0: tiny_model(10), 1: tiny_model(20)}
        weights = torch.tensor([0.3, 0.7], dtype=torch.float64)
        x = torch.tensor([[0, 1, 2], [2, 1, 0], [0, 0, 0], [1, 2, 1]])
        raw = torch.cat([m.infer(x, x >= 0)[1] for m in models.values()], 1)
        joint = raw + weights.log()[None]
        before = joint.logsumexp(1)
        posterior = (joint - before[:, None]).exp()
        masses = []
        for group, model in models.items():
            counts = model.empty_counts()
            model.infer(x, x >= 0, counts, head_responsibilities=posterior[:, group:group + 1])
            masses.append(counts["weights"].sum())
            model.update(counts, torch.ones(3, dtype=torch.float64) / 3, alpha=0)
        weights = torch.stack(masses) / sum(masses)
        after = (torch.cat([m.infer(x, x >= 0)[1] for m in models.values()], 1) + weights.log()[None]).logsumexp(1)
        self.assertGreaterEqual(after.sum().item() + 1e-10, before.sum().item())


class PaddingTests(unittest.TestCase):
    def test_pad_embedding_cannot_change_real_token_features_or_codes(self):
        model, _ = build(CFG, "padding", "cpu")
        model.eval()
        x = torch.full((2, 50), CFG["pad_id"], dtype=torch.long)
        x[0, :3], x[1, :5] = torch.tensor([1, 2, 3]), torch.tensor([4, 5, 6, 7, 8])
        valid = x != CFG["pad_id"]
        with torch.no_grad():
            z1 = model._encode_pre_quant(x)
            c1 = masked_quantize(model.vq, z1, valid)[2]
            model.encoder.wte.weight[CFG["pad_id"]].add_(100)
            z2 = model._encode_pre_quant(x)
            c2 = masked_quantize(model.vq, z2, valid)[2]
        self.assertTrue(torch.allclose(z1[valid], z2[valid], atol=1e-6, rtol=0))
        self.assertTrue(torch.equal(c1[:, 0], c2[:, 0]))
        self.assertTrue(torch.equal(c1[:, 1:][valid], c2[:, 1:][valid]))

    def test_padding_does_not_enter_local_ema_or_vq_loss(self):
        model, _ = build(CFG, "padding", "cpu")
        vq1, vq2 = copy.deepcopy(model.vq), copy.deepcopy(model.vq)
        vq1.restart_threshold = vq2.restart_threshold = 0
        torch.manual_seed(3)
        z1 = torch.randn(2, 50, 128, requires_grad=True)
        valid = torch.zeros(2, 50, dtype=torch.bool)
        valid[0, :3], valid[1, :5] = True, True
        z2 = z1.detach().clone()
        z2[~valid] += 100
        _, loss1, c1 = masked_quantize(vq1, z1, valid, update=True)
        _, loss2, c2 = masked_quantize(vq2, z2, valid, update=True)
        self.assertTrue(torch.equal(c1[:, 0], c2[:, 0]))
        self.assertTrue(torch.equal(c1[:, 1:][valid], c2[:, 1:][valid]))
        self.assertTrue(torch.allclose(vq1.ema_cluster_size_1, vq2.ema_cluster_size_1))
        self.assertTrue(torch.allclose(vq1.ema_w_1, vq2.ema_w_1))
        self.assertAlmostEqual(loss1.item(), loss2.item(), places=6)
        loss1.backward()
        self.assertTrue(torch.equal(z1.grad[~valid], torch.zeros_like(z1.grad[~valid])))

    def test_codebook_expansion_preserves_encoder_and_decoder(self):
        model, config = build(CFG, "larger", "cpu")
        original, _ = build(CFG, "original", "cpu")
        self.assertEqual(config["local_codes"], 256)
        self.assertEqual(len(model.vq.embeddings[1].weight), 256)
        for key, value in original.state_dict().items():
            if not key.startswith(("vq.embeddings.1", "vq.ema_cluster_size_1", "vq.ema_w_1", "vq.codebook_hit_1")):
                self.assertTrue(torch.equal(value, model.state_dict()[key]), key)
        self.assertTrue(torch.equal(original.vq.embeddings[1].weight, model.vq.embeddings[1].weight[:128]))


class ResumeTests(unittest.TestCase):
    def test_hard_epoch_and_stopping_boundary_resume(self):
        x = np.array([[0, 1, 2], [2, 1, 0], [0, 0, 0], [1, 2, 1], [2, -1, 1]])
        class Source:
            fit = np.arange(len(x))
            dev = np.array([0, 1])
            groups = np.zeros(len(x), dtype=np.int64)
            train = x
            cfg = {"pad_id": -1}
            backoff = np.ones(3) / 3
            def batch(self, ids, device):
                values = torch.tensor(x[ids], device=device)
                return values, values >= 0
        cfg = {"seed": 17, "student_batch": 2, "score_batch": 2, "checkpoint_batches": 1,
               "smoothing_mass": 0.0, "min_delta_nats": 0.0, "patience": 2,
               "base_head_caps": {"0": 1}, "default_heads": 1, "baseline_stage_epochs": 1,
               "long_stage_epochs": 8, "flow_rows": 4, "prune_threshold": 0.0}
        initial = tiny_model().state_dict()
        def make(*args):
            return HCLTGroup.from_state(copy.deepcopy(initial)), np.zeros(len(x), dtype=np.int64)
        original_infer, calls = HCLTGroup.infer, 0
        def interrupt(self, *args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise InterruptedError("partial hard epoch")
            return original_infer(self, *args, **kwargs)
        with tempfile.TemporaryDirectory() as folder, patch("student.identity", return_value={"test": 1}), patch("student.make_group", make):
            root = Path(folder)
            variant = {"name": "hard", "teacher": "original"}
            full, _ = fit_group(root, cfg, variant, Source(), 0, "full", root / "full", "cpu")
            with patch.object(HCLTGroup, "infer", interrupt):
                with self.assertRaises(InterruptedError):
                    fit_group(root, cfg, variant, Source(), 0, "full", root / "partial", "cpu")
            resumed, _ = fit_group(root, cfg, variant, Source(), 0, "full", root / "partial", "cpu")
            self.assertTrue(torch.equal(full.phi, resumed.phi))
            self.assertTrue(torch.equal(full.pool, resumed.pool))
            # Resume after terminal long-training snapshot, before stage finalization.
            variant = {"name": "long", "teacher": "original", "long": True}
            nll = iter([4.0, 2.0, 3.0, 3.0])
            def fake_scores(*args, **kwargs):
                return np.full((2, 1), -next(nll))
            original_prune = HCLTGroup.prune
            def stop_before_stage(self, *args, **kwargs):
                raise InterruptedError("after terminal epoch snapshot")
            with patch("student.head_scores", fake_scores), patch.object(HCLTGroup, "prune", stop_before_stage):
                with self.assertRaises(InterruptedError):
                    fit_group(root, cfg, variant, Source(), 0, "screen", root / "long", "cpu")
            with patch("student.head_scores", side_effect=AssertionError("must not train another validation epoch")):
                model, selected = fit_group(root, cfg, variant, Source(), 0, "screen", root / "long", "cpu")
            self.assertEqual(selected["budgets"], {"1": 2})

    def test_soft_stopping_boundary_does_not_run_another_epoch(self):
        models = {0: tiny_model(10), 1: tiny_model(20)}
        x = np.array([[0, 1, 2], [2, 1, 0], [0, 0, 0]])
        class Source:
            fit = np.arange(len(x))
            dev = np.array([0, 1])
            train = x
            cfg = {"pad_id": -1}
            backoff = np.ones(3) / 3
            def batch(self, ids, device):
                values = torch.tensor(x[ids], device=device)
                return values, values >= 0
        cfg = {"student_batch": 2, "score_batch": 2, "checkpoint_batches": 10,
               "soft_epochs": 4, "smoothing_mass": 0.0, "min_delta_nats": 0.0, "patience": 2}
        variant = {"name": "soft", "teacher": "original"}
        original_save = save
        def interrupt(path, value):
            original_save(path, value)
            if path.name == "resume.pt" and value["next_epoch"] == 2:
                raise InterruptedError("terminal soft snapshot")
        with tempfile.TemporaryDirectory() as folder, patch("student.identity", return_value={"test": 1}):
            root = Path(folder)
            parent = root / "parent.pt"
            save(parent, bundle_state(models, np.array([0.5, 0.5]), {}))
            with patch("student.development", side_effect=[1.0, 1.1, 1.2]), patch("student.save", interrupt):
                with self.assertRaises(InterruptedError):
                    fit_soft(root, cfg, variant, Source(), "screen", parent, device="cpu")
            with patch("student.development", side_effect=AssertionError("must retain terminal stopping decision")):
                _, _, _, selected = fit_soft(root, cfg, variant, Source(), "screen", parent, device="cpu")
            self.assertEqual(selected["selected_epochs"], 0)

    def test_soft_em_resume_preserves_exact_partial_statistics(self):
        models = {0: tiny_model(10), 1: tiny_model(20)}
        x = np.array([[0, 1, 2], [2, 1, 0], [0, 0, 0], [1, 2, 1], [2, -1, 1]])
        class Source:
            fit = np.arange(len(x))
            dev = np.array([0, 1])
            train = x
            cfg = {"pad_id": -1}
            backoff = np.ones(3) / 3
            def batch(self, ids, device):
                values = torch.tensor(x[ids], device=device)
                return values, values >= 0
        cfg = {"student_batch": 2, "score_batch": 2, "checkpoint_batches": 1, "soft_epochs": 1,
               "smoothing_mass": 0.0, "min_delta_nats": 0.0, "patience": 2}
        variant = {"name": "soft", "teacher": "original"}
        original = HCLTGroup.infer
        calls = 0
        def interrupt(self, *args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 7:
                raise InterruptedError("simulated preemption")
            return original(self, *args, **kwargs)
        with tempfile.TemporaryDirectory() as folder, patch("student.identity", return_value={"test": 1}):
            root = Path(folder)
            parent = root / "parent.pt"
            save(parent, bundle_state(models, np.array([0.5, 0.5]), {}))
            full_path, full, w1, _ = fit_soft(root / "a", cfg, variant, Source(), "full", parent, 1, "cpu")
            with patch.object(HCLTGroup, "infer", interrupt):
                with self.assertRaises(InterruptedError):
                    fit_soft(root / "b", cfg, variant, Source(), "full", parent, 1, "cpu")
            _, resumed, w2, _ = fit_soft(root / "b", cfg, variant, Source(), "full", parent, 1, "cpu")
            np.testing.assert_array_equal(w1, w2)
            for g in full:
                for key in ["phi", "pool", "weights"]:
                    self.assertTrue(torch.equal(full[g].state_dict()[key], resumed[g].state_dict()[key]), (g, key))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
