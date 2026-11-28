"""Author NCM VQ-VAE with local decoding and an exactly marginalizable PC.

The PC is a mixture (global G) of HMM chains. Each HMM state emits a local
VQ code Y, which emits a real token through the frozen teacher decoder.
No encoder, observed cluster assignment, or best-head choice is used to score x.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

UPSTREAM = Path(__file__).resolve().parent / "upstream"
sys.path.insert(0, str(UPSTREAM))
from omegaconf import OmegaConf
from models.vqvae import VQVAE
from models.vae import LayerNorm, MLP


class LocalBlock(nn.Module):
    """Author feed-forward components, without cross-position attention."""

    def __init__(self, width: int):
        super().__init__()
        self.norm = LayerNorm(width, bias=True)
        config = type("Config", (), {"n_embd": width, "bias": True, "dropout": 0.0})
        self.mlp = MLP(config)

    def forward(self, z):
        return z + self.mlp(self.norm(z))


def build_teacher(config: dict) -> VQVAE:
    """Use the actual upstream encoder, residual quantizer, and decoder shell.

    Exactly two scales [1, P]. The global contribution is a repeated vector;
    the finest contribution is local. Spatial residual convolutions are off.
    """
    model = VQVAE(
        in_vocab_size=config["vocab_size"], context_length=config["positions"],
        embed_dim=config["width"], vqvae_vocab_size=[config["global_codes"], config["local_codes"]],
        n_layers=config["attention_heads"], compression_factor=1,
        dropout=0.0, enc_layers=config["encoder_layers"], dec_layers=1,
        pre_quant_groupnorm=1, pre_quant_norm_type="layer", enc_positional=True,
        dec_positional=False,
        vector_quantizer_config=OmegaConf.create({
            "clss": "multiscale_residual_vector_quantizer",
            "decay": config.get("vq_decay", 0.99), "commitment_cost": 0.25,
            "levels": {"use_manual_levels": True, "manual_levels": [1, config["positions"]]},
            "quant_resi": {"enabled": False}, "restart_threshold": 0.1,
            "aux": {"fine_drop": {"prob": 0.0}},
        }),
    )
    model.decoder.middle_block = LocalBlock(config["width"])
    return model


@torch.no_grad()
def decoder_table(model: VQVAE, chunk: int = 64):
    """Compile all (G,Y) token distributions; independent of position."""
    model.eval()
    global_vectors = model.vq.embeddings[0].weight
    local_vectors = model.vq.embeddings[1].weight
    rows = []
    for global_vector in global_vectors:
        parts = []
        for start in range(0, len(local_vectors), chunk):
            z = global_vector + local_vectors[start:start + chunk]
            logits = model.decoder(z[None])[0].float()
            parts.append(logits.softmax(-1))
        rows.append(torch.cat(parts))
    return torch.stack(rows)


def normalize_rows(x):
    return x / x.sum(-1, keepdim=True).clamp_min(torch.finfo(x.dtype).tiny)


class ChainPC:
    """Finite sum/product circuit implemented by scaled forward/backward.

    p(x) = sum_g p(g) sum_h p(h1|g) prod_t p(ht|hprev,g)
           prod_t sum_y p(y|ht,g) phi(g,y,xt).
    Transitions and code emissions are shared across positions, not across g.
    """

    def __init__(self, global_codes, states, local_codes, device="cpu", dtype=torch.float32, seed=0):
        generator = torch.Generator(device=device).manual_seed(seed)
        def random(*shape):
            return normalize_rows(torch.rand(shape, device=device, dtype=dtype, generator=generator) + 0.1)
        self.prior = random(global_codes)
        self.initial = random(global_codes, states)
        self.transition = random(global_codes, states, states)
        self.code = random(global_codes, states, local_codes)

    def state_dict(self):
        return {key: getattr(self, key).cpu() for key in ["prior", "initial", "transition", "code"]}

    def load_state_dict(self, state):
        for key, value in state.items():
            setattr(self, key, value.to(device=self.prior.device, dtype=self.prior.dtype))

    def token_table(self, phi):
        return torch.bmm(self.code, phi)

    def empty_counts(self, alphabet):
        g, h, _ = self.code.shape
        options = {"device": self.prior.device, "dtype": torch.float64}
        return {"prior": torch.zeros(g, **options), "initial": torch.zeros(g, h, **options),
                "transition": torch.zeros(g, h, h, **options),
                "emission": torch.zeros(g, h, alphabet, **options)}

    @torch.no_grad()
    def infer(self, observations, valid, emission, counts=None, assigned_global=None):
        """Return per-sentence natural log likelihoods and optionally E counts.

        valid is evidence availability, not a modeled length variable. Missing
        tokens have likelihood one and remain exactly marginalized.
        assigned_global is used ONLY for initialization on training VQ codes.
        """
        b, length = observations.shape
        g, h, alphabet = emission.shape
        safe = torch.where(valid, observations, torch.zeros_like(observations))
        if ((safe < 0) | (safe >= alphabet)).any():
            raise ValueError("Observed ID outside emission alphabet")
        alpha = self.initial[None].expand(b, -1, -1)
        history, potentials, scales = [], [], []
        ll = torch.zeros(b, g, device=emission.device, dtype=torch.float64)
        for position in range(length):
            if position:
                alpha = torch.einsum("bgi,gij->bgj", alpha, self.transition)
            potential = emission[:, :, safe[:, position]].permute(2, 0, 1)
            potential = torch.where(valid[:, position, None, None], potential, 1.0)
            alpha = alpha * potential
            scale = alpha.sum(-1).clamp_min(torch.finfo(alpha.dtype).tiny)
            alpha = alpha / scale[:, :, None]
            ll += scale.double().log()
            if counts is not None:
                history.append(alpha)
                potentials.append(potential)
                scales.append(scale)
        joint = ll + self.prior.double().log()[None]
        if assigned_global is None:
            result = joint.logsumexp(-1)
            global_resp = (joint - result[:, None]).exp().to(emission.dtype)
        else:
            result = joint.gather(1, assigned_global[:, None]).squeeze(1)
            global_resp = F.one_hot(assigned_global, g).to(emission.dtype)
        if counts is None:
            return result
        # No prior/state counts from empty sentences: their marginal is one.
        nonempty = valid.any(1)
        counts["prior"] += (global_resp * nonempty[:, None]).sum(0).double()
        beta = torch.ones_like(alpha)
        for position in reversed(range(length)):
            gamma = normalize_rows(history[position] * beta) * global_resp[:, :, None]
            if position == 0:
                counts["initial"] += (gamma * nonempty[:, None, None]).sum(0).double()
            # Scatter sufficient statistics in the observation alphabet.
            index = safe[:, position][None, None, :].expand(g, h, b)
            weight = (gamma * valid[:, position, None, None]).permute(1, 2, 0).double()
            counts["emission"].scatter_add_(2, index, weight)
            if position:
                right = potentials[position] * beta / scales[position][:, :, None]
                xi = torch.einsum("bgi,gij,bgj->bgij", history[position - 1], self.transition, right)
                xi *= global_resp[:, :, None, None] * valid[:, position, None, None, None]
                counts["transition"] += xi.sum(0).double()
                beta = torch.einsum("gij,bgj->bgi", self.transition, right)
        return result

    @torch.no_grad()
    def update(self, counts, phi=None, pseudocount=0.01):
        def fit(old, new):
            # Keep unused distributions rather than replacing them with noise.
            enough = new.sum(-1, keepdim=True) > 0
            fitted = normalize_rows(new + pseudocount / new.shape[-1])
            return torch.where(enough, fitted, old.double()).to(old.dtype)
        self.prior = fit(self.prior, counts["prior"])
        self.initial = fit(self.initial, counts["initial"])
        self.transition = fit(self.transition, counts["transition"])
        if phi is None:
            code_counts = counts["emission"]
        else:
            # Expected latent Y counts given token counts and fixed phi.
            # The same local decoder remains shared throughout token EM.
            table = self.token_table(phi).double().clamp_min(1e-300)
            ratio = (counts["emission"] / table).to(self.code.dtype)
            code_counts = self.code * torch.bmm(ratio, phi.transpose(1, 2))
        self.code = fit(self.code, code_counts.double())
