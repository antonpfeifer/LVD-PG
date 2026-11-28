"""Independent exhaustive likelihood and EM check, including unseen words."""
import itertools
import json
import torch
from hmm import HMM


def enumerate_model(model, x, observed=None):
    if observed is None:
        observed = model.length
    total = torch.zeros((), dtype=model.emission.dtype, device=model.emission.device)
    ecount = torch.zeros_like(model.emission)
    acount = torch.zeros_like(model.transition)
    pcount = torch.zeros_like(model.initial)
    for states in itertools.product(range(model.states), repeat=model.length):
        prob = model.pi[states[0]].clone()
        for i, state in enumerate(states):
            if i < observed:
                prob *= model.emission[i, x[i], state] / model.emission_sum[i, state]
            if i:
                prob *= model.A[i - 1, states[i - 1], state]
        total += prob
        pcount[states[0]] += prob
        for i, state in enumerate(states):
            ecount[i, x[i], state] += prob
            if i:
                acount[i - 1, states[i - 1], state] += prob
    return total, ecount / total, acount / total, pcount / total


def run(device="cpu"):
    torch.manual_seed(31)
    m = HMM(3, 2, 4, device, smoothing=.01, dtype=torch.float64)
    m.emission.add_(torch.rand_like(m.emission) * 2)
    m.transition.add_(torch.rand_like(m.transition) * 2)
    m.initial.add_(torch.rand_like(m.initial))
    m.normalize()
    m.check()
    joint_total = 0.
    for words in itertools.product(range(4), repeat=3):
        x = torch.tensor(words, device=device)
        logs = m.forward(x[None])[0]
        p, *_ = enumerate_model(m, x)
        prefix, *_ = enumerate_model(m, x, observed=2)
        torch.testing.assert_close(logs.sum(), p.log(), rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(logs[-1], (p / prefix).log(), rtol=1e-10, atol=1e-10)
        joint_total += p.item()
    assert abs(joint_total - 1) < 1e-10
    x = torch.tensor([[0, 1, 3], [2, 0, 1]], device=device)
    expected = [enumerate_model(m, row)[1:] for row in x]
    before = {k: v.to(device).clone() for k, v in m.state_dict().items()}
    rate, n = .1, 17
    m.em_batch(x, rate, n)
    for key, idx in [("emission", 0), ("transition", 1), ("initial", 2)]:
        update = .01 + n * torch.stack([v[idx] for v in expected]).mean(0)
        axis = 1 if key == "emission" else -1
        update /= update.sum(axis, keepdim=True)
        oracle = before[key] * (1 - rate) + rate * update
        torch.testing.assert_close(getattr(m, key), oracle, rtol=1e-10, atol=1e-10)
    m.check()
    print(json.dumps({"device": device, "exhaustive_joint_normalization": joint_total,
                      "conditional_vs_joint_ratio": "passed", "em_vs_exhaustive_posterior": "passed"}))


if __name__ == "__main__":
    run()
    if torch.cuda.is_available():
        run("cuda")
