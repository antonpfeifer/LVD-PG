"""Full-vocabulary GPU exercise using original TRAINING rows only."""
import json
from pathlib import Path
import time

import numpy as np
import torch

from data import Source
from scoring import write_json
from train import make_model


def main():
    root = Path(__file__).resolve().parent
    cfg = json.loads((root / "config.json").read_text())
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    source = Source(cfg, root)
    group = source.prepared["active_groups"][0]
    fit = np.flatnonzero(source.groups == group)[:512]
    model, assignments = make_model(source, cfg, group, fit, "cuda", "mi")
    x, valid = source.raw_batch(fit[:cfg["batch_size"]], "cuda")
    teacher_phi = torch.tensor(np.load(root / "prepared" / f"teacher_phi_{group}.npy"), device="cuda")
    before = model.phi.clone()
    counts = model.empty_counts()
    torch.cuda.synchronize()
    tick = time.monotonic()
    ll, _ = model.infer(x, valid, counts, torch.tensor(assignments[:len(x)], device="cuda"))
    torch.cuda.synchronize()
    seconds = time.monotonic() - tick
    model.update(counts, torch.tensor(source.backoff, device="cuda"), cfg["smoothing_mass"])
    change = (model.phi - before).abs().max().item()
    assert change > 0 and torch.isfinite(ll).all()
    assert torch.equal(teacher_phi, torch.tensor(np.load(root / "prepared" / f"teacher_phi_{group}.npy"), device="cuda"))
    info = model.grow(0, counts, cfg["grow_fraction"])
    assert torch.isfinite(model.infer(x, valid)[0]).all()
    empty = model.infer(x[:1], torch.zeros_like(valid[:1]))[0].item()
    assert abs(empty) < 1e-4
    write_json(root / "outputs" / "smoke.json", {"training_rows_only": True, "batch_sentences": len(x),
               "batch_tokens": int(valid.sum()), "batch_em_seconds": seconds,
               "phi_max_change": change, "all_missing_ll": empty,
               "cuda_peak_bytes": torch.cuda.max_memory_allocated(), "grow": info, "stats": model.stats()})
    print((root / "outputs" / "smoke.json").read_text(), flush=True)


if __name__ == "__main__":
    main()
