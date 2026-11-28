import itertools
import math
import unittest

import torch

from model import ChainPC, build_teacher, decoder_table


class ExactModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.pc = ChainPC(2, 2, 3, dtype=torch.float64)
        self.phi = torch.rand(2, 3, 4, dtype=torch.float64).softmax(-1)

    def brute(self, tokens):
        total = 0.0
        for g in range(2):
            for hidden in itertools.product(range(2), repeat=len(tokens)):
                for codes in itertools.product(range(3), repeat=len(tokens)):
                    p = self.pc.prior[g] * self.pc.initial[g, hidden[0]]
                    for t, x in enumerate(tokens):
                        if t:
                            p = p * self.pc.transition[g, hidden[t - 1], hidden[t]]
                        p = p * self.pc.code[g, hidden[t], codes[t]]
                        if x is not None:
                            p = p * self.phi[g, codes[t], x]
                    total += float(p)
        return total

    def test_marginal_matches_independent_enumeration(self):
        for tokens in [[0, 2], [1, None], [None, 2], [None, None]]:
            x = torch.tensor([[t if t is not None else -1 for t in tokens]])
            valid = x >= 0
            result = self.pc.infer(x, valid, self.pc.token_table(self.phi))
            self.assertAlmostEqual(result.item(), math.log(self.brute(tokens)), places=12)

    def test_normalized_over_all_sentences(self):
        x = torch.tensor(list(itertools.product(range(4), repeat=2)))
        p = self.pc.infer(x, torch.ones_like(x, dtype=torch.bool), self.pc.token_table(self.phi)).exp().sum()
        self.assertAlmostEqual(p.item(), 1.0, places=12)

    def test_token_em_non_decreasing_and_shared_decoder_fixed(self):
        x = torch.tensor([[0, 1], [2, 3], [0, 0], [1, -1]])
        valid = x >= 0
        original_phi = self.phi.clone()
        previous = self.pc.infer(x, valid, self.pc.token_table(self.phi)).sum().item()
        for _ in range(4):
            counts = self.pc.empty_counts(4)
            self.pc.infer(x, valid, self.pc.token_table(self.phi), counts)
            self.pc.update(counts, self.phi, pseudocount=0.0)
            current = self.pc.infer(x, valid, self.pc.token_table(self.phi)).sum().item()
            self.assertGreaterEqual(current + 1e-10, previous)
            previous = current
        self.assertTrue(torch.equal(original_phi, self.phi))

    def test_padding_suffix_does_not_change_likelihood(self):
        x = torch.tensor([[1, 2]])
        a = self.pc.infer(x, x >= 0, self.pc.token_table(self.phi))
        padded = torch.tensor([[1, 2, -1, -1]])
        b = self.pc.infer(padded, padded >= 0, self.pc.token_table(self.phi))
        self.assertTrue(torch.allclose(a, b, atol=1e-12, rtol=0))

    def test_author_vq_with_local_decoder(self):
        config = {"vocab_size": 7, "positions": 3, "width": 8, "attention_heads": 2,
                  "encoder_layers": 1, "global_codes": 2, "local_codes": 3}
        teacher = build_teacher(config).eval()
        codes = torch.tensor([[0, 0, 1, 2], [1, 2, 1, 0]])
        with torch.no_grad():
            logits = teacher.decode(codes)
            phi = decoder_table(teacher)
            expected = phi[codes[:, :1], codes[:, 1:]]
        self.assertTrue(torch.allclose(logits.softmax(-1), expected, atol=1e-7))
        changed = codes.clone()
        changed[0, 3] = 0
        self.assertTrue(torch.equal(teacher.decode(codes)[0, :2], teacher.decode(changed)[0, :2]))
        teacher.train()
        logits, loss, *_ = teacher(torch.tensor([[0, 1, 2], [3, 4, 5]]))
        (logits.square().mean() + loss).backward()
        self.assertGreater(teacher.encoder.wte.weight.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
