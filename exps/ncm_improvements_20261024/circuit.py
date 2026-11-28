"""Observed-token HCLTs with tied emissions and flow-guided structural growth.

Each hidden Y_i has the SAME alphabet as the teacher's local VQ code. Given
G,Y_i, observed X_i has a learned categorical distribution phi_G(Y_i,X_i).
The HCLT is the conventional latent Chow-Liu tree with an observed child at
every hidden node. Its sum/product evaluation is implemented in tensors.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


def normalize(x):
    return x / x.sum(-1, keepdim=True).clamp_min(torch.finfo(x.dtype).tiny)


def order_tree(parents):
    roots = [i for i, parent in enumerate(parents) if parent == -1]
    if len(roots) != 1:
        raise ValueError("A tree needs exactly one root")
    root = roots[0]
    children = [[] for _ in parents]
    for node, parent in enumerate(parents):
        if parent != -1:
            if parent < 0 or parent >= len(parents) or parent == node:
                raise ValueError("Invalid parent")
            children[parent].append(node)
    preorder, seen = [], set()
    def visit(node):
        if node in seen:
            raise ValueError("Cycle in latent tree")
        seen.add(node)
        preorder.append(node)
        for child in children[node]:
            visit(child)
    visit(root)
    if len(seen) != len(parents):
        raise ValueError("Disconnected latent tree")
    return root, preorder


@dataclass
class Head:
    parents: list[int]
    rows: torch.Tensor
    initial: torch.Tensor


class HCLTGroup:
    """Mixture of latent trees conditional on one fixed global teacher code.

    Transition rows may be shared by heads. Growing duplicates only selected
    high-flow rows; other rows retain exactly the same parameter IDs. Emissions
    are learned from observed tokens and shared across positions and heads.
    """

    def __init__(self, phi, seed=0):
        self.phi = normalize(phi.clone())
        self.pool = torch.empty(0, len(phi), dtype=phi.dtype, device=phi.device)
        self.allowed = torch.empty(0, len(phi), dtype=torch.bool, device=phi.device)
        self.heads: list[Head] = []
        self.weights = torch.empty(0, dtype=phi.dtype, device=phi.device)
        self.seed = seed
        self.evaluated_head_rows = 0
        self.log_replay_head_rows = 0

    @property
    def states(self):
        return len(self.phi)

    def add_head(self, parents, initial, transitions):
        root, _ = order_tree(parents)
        rows = torch.full((len(parents), self.states), -1, dtype=torch.long, device=self.phi.device)
        new_rows = []
        offset = len(self.pool)
        for node in range(len(parents)):
            if node != root:
                matrix = normalize(transitions[node].to(self.phi))
                rows[node] = torch.arange(offset, offset + self.states, device=self.phi.device)
                new_rows.append(matrix)
                offset += self.states
        self.pool = torch.cat([self.pool, *new_rows])
        self.allowed = torch.cat([self.allowed, torch.ones(offset - len(self.allowed), self.states,
                                                         dtype=torch.bool, device=self.phi.device)])
        self.heads.append(Head(list(parents), rows, normalize(initial.to(self.phi))))
        self.weights = torch.ones(len(self.heads), dtype=self.phi.dtype, device=self.phi.device) / len(self.heads)

    def state_dict(self):
        return {"phi": self.phi.cpu(), "pool": self.pool.cpu(), "allowed": self.allowed.cpu(),
                "weights": self.weights.cpu(), "seed": self.seed,
                "heads": [{"parents": h.parents, "rows": h.rows.cpu(), "initial": h.initial.cpu()}
                          for h in self.heads]}

    @classmethod
    def from_state(cls, state, device="cpu", dtype=None):
        phi = state["phi"].to(device=device, dtype=dtype)
        model = cls(phi, state["seed"])
        model.phi = phi  # Preserve checkpoint probabilities without renormalizing again.
        model.pool = state["pool"].to(phi)
        model.allowed = state["allowed"].to(device)
        model.weights = state["weights"].to(phi)
        model.heads = [Head(h["parents"], h["rows"].to(device), h["initial"].to(phi))
                       for h in state["heads"]]
        return model

    def empty_counts(self):
        opts = {"device": self.phi.device, "dtype": torch.float64}
        return {"phi": torch.zeros(self.phi.shape, **opts), "pool": torch.zeros(self.pool.shape, **opts),
                "initial": torch.zeros(len(self.heads), self.states, **opts),
                "weights": torch.zeros(len(self.heads), **opts)}

    def potentials(self, x, valid):
        safe = torch.where(valid, x, 0)
        if ((safe < 0) | (safe >= self.phi.shape[1])).any():
            raise ValueError("Observed token outside full vocabulary")
        values = self.phi[:, safe.reshape(-1)].T.reshape(*safe.shape, self.states)
        return torch.where(valid[:, :, None], values, 1.0)

    def forward_head(self, head, potential):
        root, preorder = order_tree(head.parents)
        # Normalize after EVERY child multiplication, avoiding underflow at
        # high-degree tree nodes. Saved u is the normalized subtree message.
        scale = potential.sum(-1)
        u = potential / scale[:, :, None]
        total = scale.double().log().sum(1)
        messages = [None] * len(head.parents)
        for node in reversed(preorder[1:]):
            parent = head.parents[node]
            matrix = self.pool[head.rows[node]]
            message = u[:, node] @ matrix.T
            messages[node] = message
            updated = u[:, parent] * message
            factor = updated.sum(-1).clamp_min(torch.finfo(u.dtype).tiny)
            u[:, parent] = updated / factor[:, None]
            total += factor.double().log()
        final = (u[:, root] * head.initial).sum(-1)
        total += final.double().log()
        return total, u, messages

    def forward_log(self, head, potential):
        """Exact log-domain fallback for extreme evidence/near-deterministic trees."""
        root, preorder = order_tree(head.parents)
        u = potential.double().log()
        messages = [None] * len(head.parents)
        for node in reversed(preorder[1:]):
            parent = head.parents[node]
            log_matrix = self.pool[head.rows[node]].double().log()
            message = torch.logsumexp(log_matrix[None] + u[:, node, None, :], dim=2)
            messages[node] = message
            u[:, parent] += message
        ll = torch.logsumexp(u[:, root] + head.initial.double().log(), dim=1)
        return ll, u, messages

    def accumulate_scaled(self, head, u, messages, x, valid, resp, counts):
        root, preorder = order_tree(head.parents)
        gamma = [None] * len(head.parents)
        gamma[root] = normalize(u[:, root] * head.initial) * resp[:, None]
        counts["initial_current"] += gamma[root].sum(0).double()
        for node in preorder[1:]:
            parent = head.parents[node]
            matrix = self.pool[head.rows[node]]
            left = gamma[parent] / messages[node]
            edge_counts = matrix * (left.T @ u[:, node])
            counts["pool"].index_add_(0, head.rows[node], edge_counts.double())
            posterior = u[:, node] * (left @ matrix)
            gamma[node] = normalize(posterior) * resp[:, None]
        for node in preorder:
            safe = torch.where(valid[:, node], x[:, node], 0)
            index = safe[None].expand(self.states, -1)
            values = (gamma[node] * valid[:, node, None]).T.double()
            counts["phi"].scatter_add_(1, index, values)

    def accumulate_log(self, head, output, x, valid, resp, counts):
        ll, u, messages = output
        root, preorder = order_tree(head.parents)
        gamma = [None] * len(head.parents)
        gamma[root] = u[:, root] + head.initial.double().log() - ll[:, None] + resp.double().log()[:, None]
        counts["initial_current"] += gamma[root].exp().sum(0)
        for node in preorder[1:]:
            parent = head.parents[node]
            matrix = self.pool[head.rows[node]].double().log()
            left = torch.where(torch.isfinite(messages[node]), gamma[parent] - messages[node], -torch.inf)
            pair = left[:, :, None] + matrix[None] + u[:, node, None, :]
            counts["pool"].index_add_(0, head.rows[node], pair.exp().sum(0))
            gamma[node] = torch.logsumexp(pair, dim=1)
        for node in preorder:
            safe = torch.where(valid[:, node], x[:, node], 0)
            values = (gamma[node].exp() * valid[:, node, None]).T
            counts["phi"].scatter_add_(1, safe[None].expand(self.states, -1), values)

    @torch.no_grad()
    def infer(self, x, valid, counts=None, assignments=None, head_responsibilities=None):
        potential = self.potentials(x, valid)
        outputs = [self.forward_head(head, potential) for head in self.heads]
        self.evaluated_head_rows += len(x) * len(self.heads)
        # Scaled messages are fast, but can lose rare states before later
        # evidence makes them important. Replay such rows in the log domain.
        floor = torch.finfo(potential.dtype).tiny ** 0.5
        unstable, fallbacks, head_ll = [], [], []
        for head, (ll, u, messages) in zip(self.heads, outputs):
            bad = (u < floor).any(dim=(1, 2)) | ~torch.isfinite(ll)
            for message in messages:
                if message is not None:
                    bad |= (message < floor).any(dim=1)
            fallback = None
            if bad.any():
                self.log_replay_head_rows += int(bad.sum())
                fallback = self.forward_log(head, potential[bad])
                ll = ll.clone()
                ll[bad] = fallback[0]
            unstable.append(bad)
            fallbacks.append(fallback)
            head_ll.append(ll)
        lls = torch.stack(head_ll, dim=1)
        joint = lls + self.weights.double().log()[None]
        mixture_ll = joint.logsumexp(1)
        if counts is None:
            return mixture_ll, lls
        if head_responsibilities is not None:
            if assignments is not None or head_responsibilities.shape != lls.shape:
                raise ValueError("Supply either assignments or correctly shaped joint responsibilities")
            if (not torch.isfinite(head_responsibilities).all() or (head_responsibilities < 0).any()
                    or (head_responsibilities.sum(1) > 1 + 1e-8).any()):
                raise ValueError("Invalid joint responsibilities")
            # A group's mass may be less than one: these are the full-model
            # posterior probabilities p(G=g, head=h | x), not renormalized p(h|g,x).
            responsibilities = head_responsibilities.to(self.phi.dtype).clone()
        elif assignments is None:
            responsibilities = (joint - mixture_ll[:, None]).exp().to(self.phi.dtype)
        else:
            responsibilities = F.one_hot(assignments, len(self.heads)).to(self.phi.dtype)
        nonempty = valid.any(1)
        responsibilities *= nonempty[:, None]
        counts["weights"] += responsibilities.sum(0).double()
        for hi, head in enumerate(self.heads):
            resp = responsibilities[:, hi]
            if not resp.any():
                continue
            _, u, messages = outputs[hi]
            bad = unstable[hi]
            current = {**counts, "initial_current": counts["initial"][hi]}
            good = ~bad
            if good.any():
                self.accumulate_scaled(head, u[good], [m[good] if m is not None else None for m in messages],
                                       x[good], valid[good], resp[good], current)
            if bad.any():
                active = resp[bad] > 0
                if active.any():
                    ll_log, u_log, messages_log = fallbacks[hi]
                    selected = (ll_log[active], u_log[active],
                                [m[active] if m is not None else None for m in messages_log])
                    if not torch.isfinite(selected[0]).all():
                        raise ValueError("Assigned head has zero probability for an observed sentence")
                    self.accumulate_log(head, selected, x[bad][active], valid[bad][active], resp[bad][active], current)
        return mixture_ll, lls

    @torch.no_grad()
    def update(self, counts, backoff, alpha=1.0, inertia=0.0):
        if any(not torch.isfinite(value).all() for value in counts.values()):
            raise FloatingPointError("Nonfinite EM statistics; refusing to overwrite parameters")
        def fit(old, mass, prior, allowed=None):
            enough = mass.sum(-1, keepdim=True) > 0
            value = mass + alpha * prior
            if allowed is not None:
                value *= allowed
            value = normalize(value)
            value = torch.where(enough, value, old.double())
            return normalize(inertia * old + (1 - inertia) * value.to(old))
        prior = normalize(backoff.to(self.phi)).double()
        self.phi = fit(self.phi, counts["phi"], prior[None])
        self.pool = fit(self.pool, counts["pool"], self.allowed.double() /
                        self.allowed.sum(-1, keepdim=True), self.allowed)
        for hi, head in enumerate(self.heads):
            head.initial = fit(head.initial, counts["initial"][hi], torch.ones_like(head.initial).double() / self.states)
        self.weights = fit(self.weights, counts["weights"], torch.ones_like(self.weights).double() / len(self.heads))

    @torch.no_grad()
    def prune(self, counts, threshold=1e-6):
        total = counts["weights"].sum().clamp_min(1)
        keep = (counts["pool"] >= threshold * total) & self.allowed
        best = self.pool.argmax(-1)
        keep[torch.arange(len(keep), device=keep.device), best] = True
        self.allowed &= keep
        self.pool = normalize(self.pool * self.allowed)

    @torch.no_grad()
    def grow(self, selected, flows, fraction=0.4, sigma=0.1):
        """Add one head, duplicating important transition rows, sharing others."""
        old = self.heads[selected]
        new = Head(list(old.parents), old.rows.clone(), old.initial.clone())
        ids = torch.unique(old.rows[old.rows >= 0])
        usage = flows["pool"][ids].sum(-1)
        count = max(1, int(len(ids) * fraction))
        selected_ids = ids[torch.topk(usage, count).indices]
        generator = torch.Generator(device=self.phi.device).manual_seed(self.seed + len(self.heads))
        copied = self.pool[selected_ids].clone()
        noise = torch.randn(copied.shape, device=copied.device, dtype=copied.dtype, generator=generator)
        copied = normalize(copied * (sigma * noise).exp())
        offset = len(self.pool)
        self.pool = torch.cat([self.pool, copied])
        self.allowed = torch.cat([self.allowed, self.allowed[selected_ids].clone()])
        mapping = torch.arange(offset, device=self.phi.device)
        mapping[selected_ids] = torch.arange(offset, offset + count, device=self.phi.device)
        nonroot = new.rows >= 0
        new.rows[nonroot] = mapping[new.rows[nonroot]]
        noise = torch.randn(new.initial.shape, device=new.initial.device, dtype=new.initial.dtype, generator=generator)
        new.initial = normalize(new.initial * (sigma * noise).exp())
        weight = self.weights[selected] / 2
        self.weights[selected] = weight
        self.weights = torch.cat([self.weights, weight[None]])
        self.heads.append(new)
        return {"new_head": len(self.heads) - 1, "duplicated_rows": count,
                "shared_rows": len(ids) - count, "pool_rows": len(self.pool)}

    def stats(self):
        return {"heads": len(self.heads), "states": self.states, "transition_rows": len(self.pool),
                "active_transition_entries": int(self.allowed.sum()),
                "observed_emission_parameters": self.phi.numel(),
                "evaluated_head_rows": self.evaluated_head_rows,
                "log_replay_head_rows": self.log_replay_head_rows}
