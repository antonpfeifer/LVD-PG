"""Untied categorical HMM; no progressive growing or teacher at inference."""
import torch


class HMM:
    def __init__(self, length, states, vocab, device="cpu", smoothing=0.001,
                 dtype=torch.float32):
        self.length, self.states, self.vocab = length, states, vocab
        self.smoothing = smoothing
        opts = dict(device=device, dtype=dtype)
        self.emission = torch.full((length, vocab, states), smoothing, **opts)
        self.transition = torch.full((length - 1, states, states), smoothing, **opts)
        self.initial = torch.full((states,), smoothing, **opts)
        self.refresh()

    def refresh(self):
        self.emission_sum = self.emission.sum(1)
        self.A = self.transition / self.transition.sum(-1, keepdim=True)
        self.pi = self.initial / self.initial.sum()

    def normalize(self):
        self.refresh()
        self.emission.div_(self.emission_sum[:, None, :])
        self.transition.copy_(self.A)
        self.initial.copy_(self.pi)
        self.refresh()

    def random_initialize(self):
        # Independent positive uniform draws for all categorical parameters.
        self.emission.uniform_(0.1, 1.)
        self.transition.uniform_(0.1, 1.)
        self.initial.uniform_(0.1, 1.)
        self.normalize()

    @torch.no_grad()
    def initialize_batch(self, x, z):
        for i in range(self.length):
            flat = x[:, i] * self.states + z[:, i]
            self.emission[i].view(-1).scatter_add_(0, flat, torch.ones_like(flat, dtype=self.emission.dtype))
            if i:
                flat_a = z[:, i - 1] * self.states + z[:, i]
                self.transition[i - 1].view(-1).scatter_add_(0, flat_a, torch.ones_like(flat_a, dtype=self.emission.dtype))
        self.initial.scatter_add_(0, z[:, 0], torch.ones_like(z[:, 0], dtype=self.initial.dtype))

    @torch.no_grad()
    def forward(self, x, backward=False):
        emissions = [self.emission[i, x[:, i]] / self.emission_sum[i] for i in range(self.length)]
        alphas, scales = [], []
        a = self.pi.expand(x.shape[0], -1)
        for i, e in enumerate(emissions):
            if i:
                a = a @ self.A[i - 1]
            a = a * e
            c = a.sum(-1, keepdim=True)
            if not bool(torch.all(c > 0)):
                raise FloatingPointError("Nonpositive HMM scale")
            a = a / c
            alphas.append(a)
            scales.append(c)
        logs = torch.cat(scales, 1).log()
        if not backward:
            return logs
        betas = [None] * self.length
        betas[-1] = torch.ones_like(a)
        for i in range(self.length - 2, -1, -1):
            betas[i] = ((emissions[i + 1] * betas[i + 1]) @ self.A[i].T) / scales[i + 1]
        return logs, emissions, alphas, betas, scales

    @torch.no_grad()
    def em_batch(self, x, rate, total_samples):
        logs, emissions, alphas, betas, scales = self.forward(x, backward=True)
        multiplier = total_samples / x.shape[0]
        # Parameter-space interpolation, matching Appendix B.1. Batch expected
        # counts are scaled to corpus size before the fixed pseudocount.
        # The forward/backward pass above uses the unmodified old parameters.
        for i in range(self.length):
            gamma = alphas[i] * betas[i]
            gamma = gamma / gamma.sum(-1, keepdim=True)
            update = torch.full_like(self.emission[i], self.smoothing)
            update.index_add_(0, x[:, i], gamma * multiplier)
            update.div_(update.sum(0, keepdim=True))
            self.emission[i].mul_(1 - rate).add_(update, alpha=rate)
            if i == 0:
                prior_update = gamma.sum(0) * multiplier + self.smoothing
                prior_update.div_(prior_update.sum())
                self.initial.mul_(1 - rate).add_(prior_update, alpha=rate)
            if i < self.length - 1:
                right = emissions[i + 1] * betas[i + 1] / scales[i + 1]
                xi = (alphas[i].T @ right) * self.A[i]
                a_update = xi * multiplier + self.smoothing
                a_update.div_(a_update.sum(-1, keepdim=True))
                self.transition[i].mul_(1 - rate).add_(a_update, alpha=rate)
        self.refresh()
        return logs.sum().item()

    def state_dict(self):
        return {k: getattr(self, k).cpu() for k in ("emission", "transition", "initial")}

    def load_state_dict(self, state):
        for k, v in state.items():
            getattr(self, k).copy_(v)
        self.refresh()

    def check(self):
        torch.testing.assert_close((self.emission / self.emission_sum[:, None, :]).sum(1),
                                   torch.ones_like(self.emission_sum))
        torch.testing.assert_close(self.A.sum(-1), torch.ones_like(self.A[:, :, 0]))
        torch.testing.assert_close(self.pi.sum(), torch.ones_like(self.pi.sum()))
        assert all(bool(torch.isfinite(t).all()) for t in (self.emission, self.A, self.pi))
