"""Real-vocabulary training-only GPU smoke for each new code path."""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from circuit import HCLTGroup
from common import write_json
from teacher import build, masked_quantize


def main():
    root = Path(__file__).resolve().parent
    cfg = json.loads((root / "suite.json").read_text())
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    data = np.load(cfg["train_path"], mmap_mode="r")
    x = torch.tensor(np.array(data[:32], dtype=np.int64), device="cuda")
    valid = x != cfg["pad_id"]
    evidence = []
    for kind in ["control", "padding", "larger", "padding_larger"]:
        model, teacher_cfg = build(cfg, kind)
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["teacher_learning_rate"])
        optimizer.zero_grad(set_to_none=True)
        z = model._encode_pre_quant(x)
        q, vq_loss, *_ = model.vq(z)
        vectors, target = q[valid], x[valid]
        reconstruction = 0.0
        for start in range(0, len(target), 128):
            logits = model.decoder(vectors[None, start:start + 128])[0]
            loss = F.cross_entropy(logits, target[start:start + len(logits)], reduction="sum") / len(target)
            reconstruction += loss.item()
            loss.backward(retain_graph=True)
        vq_loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        optimizer.step()
        # Full-vocabulary student and fractional p(G,head|x) statistics.
        model.eval()
        with torch.no_grad():
            global_vector = model.vq.embeddings[0].weight[6]
            pieces = []
            for start in range(0, teacher_cfg["local_codes"], 32):
                pieces.append(model.decoder((global_vector + model.vq.embeddings[1].weight[start:start + 32])[None])[0].softmax(-1))
            phi = torch.cat(pieces).double()
        pc = HCLTGroup(phi)
        k = teacher_cfg["local_codes"]
        pc.add_head([-1] + list(range(49)), torch.ones(k, device="cuda") / k,
                    {i: torch.ones(k, k, device="cuda") / k for i in range(1, 50)})
        counts = pc.empty_counts()
        ll, _ = pc.infer(x, valid, counts, head_responsibilities=torch.full((len(x), 1), 0.25, device="cuda", dtype=torch.float64))
        assert torch.isfinite(ll).all()
        expected = valid.sum().double() * 0.25
        assert torch.allclose(counts["phi"].sum(), expected, atol=1e-6)
        backoff = torch.ones(cfg["vocab_size"], device="cuda", dtype=torch.float64) / cfg["vocab_size"]
        pc.update(counts, backoff)
        assert torch.isfinite(pc.infer(x, valid)[0]).all()
        evidence.append({"teacher": kind, "local_codes": k, "training_rows_only": True,
                         "sentences": len(x), "tokens": int(valid.sum()), "reconstruction_nats": reconstruction,
                         "weighted_student_token_mass": float(counts["phi"].sum())})
        del model, optimizer, pc, counts, phi, pieces, logits, loss, z, q, vectors
        torch.cuda.empty_cache()
    write_json(root / "outputs/smoke.json", {"tests": evidence, "cuda_peak_bytes": torch.cuda.max_memory_allocated()})
    print(json.dumps(evidence), flush=True)


if __name__ == "__main__":
    main()
