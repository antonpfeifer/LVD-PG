"""Training-array-only teacher code and pre/post-quantization feature export."""
import json
from pathlib import Path

import numpy as np
import torch

from common import code_id, digest, write_json
from teacher import build, masked_quantize


@torch.no_grad()
def extract(root, cfg, kind, mode, checkpoint):
    if kind == "original" and mode == "full":
        return extract(root, cfg, kind, "screen", checkpoint)
    out = root / "teachers" / mode / kind / "features"
    out.mkdir(parents=True, exist_ok=True)
    identity = {"config": cfg, "code_id": code_id(root), "teacher_sha256": digest(checkpoint),
                "teacher": kind, "mode": mode}
    if (out / "manifest.json").exists():
        result = json.loads((out / "manifest.json").read_text())
        if result["identity"] != identity:
            raise ValueError("Feature/checkpoint identity differs")
        return result
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model, teacher_cfg = build(cfg, kind, state=state["model"])
    del state
    model.eval()
    train = np.load(cfg["train_path"], mmap_mode="r")
    n, length = train.shape
    width, states = teacher_cfg["width"], teacher_cfg["local_codes"]
    marker = out / "progress.json"
    offset, global_counts, local_counts, token_counts = 0, np.zeros(8, dtype=np.int64), np.zeros(states, dtype=np.int64), np.zeros(8, dtype=np.int64)
    if marker.exists():
        progress = json.loads(marker.read_text())
        if progress["identity"] != identity:
            raise ValueError("Partial feature identity differs")
        offset = progress["rows"]
        global_counts = np.array(progress["global_counts"], dtype=np.int64)
        local_counts = np.array(progress["local_counts"], dtype=np.int64)
        token_counts = np.array(progress["token_counts"], dtype=np.int64)
    def mmap(name, dtype, shape):
        return np.lib.format.open_memmap(out / name, mode="r+" if marker.exists() else "w+", dtype=dtype, shape=shape)
    codes = mmap("codes.npy", np.uint16, (n, length + 1))
    prequant = mmap("prequant.npy", np.float16, (n, width))
    reconstructed = mmap("reconstructed.npy", np.float16, (n, width))
    batch = cfg["score_batch"]
    for start in range(offset, n, batch):
        end = min(n, start + batch)
        raw = np.array(train[start:end], dtype=np.int64)
        x = torch.tensor(raw, device="cuda")
        valid = x != cfg["pad_id"]
        z = model._encode_pre_quant(x)
        if getattr(model, "padding_adapter", False):
            idx = masked_quantize(model.vq, z, valid, update=False)[2]
        else:
            idx = model.vq.z_to_idx(z)
        values = idx.cpu().numpy()
        codes[start:end] = values
        prequant[start:end] = ((z * valid[:, :, None]).sum(1) / valid.sum(1)[:, None]).cpu().numpy()
        local = model.vq.embeddings[1](idx[:, 1:])
        global_vector = model.vq.embeddings[0](idx[:, 0])
        reconstructed[start:end] = ((local * valid[:, :, None]).sum(1) / valid.sum(1)[:, None] + global_vector).cpu().numpy()
        global_counts += np.bincount(values[:, 0], minlength=8)
        local_counts += np.bincount(values[:, 1:][raw != cfg["pad_id"]], minlength=states)
        token_counts += np.bincount(values[:, 0], weights=(raw != cfg["pad_id"]).sum(1), minlength=8).astype(np.int64)
        if (start // batch) % 200 == 0 or end == n:
            for array in [codes, prequant, reconstructed]:
                array.flush()
            write_json(marker, {"identity": identity, "rows": end, "global_counts": global_counts.tolist(),
                                "local_counts": local_counts.tolist(), "token_counts": token_counts.tolist()})
            print(json.dumps({"stage": "features", "teacher": kind, "mode": mode, "rows": end}), flush=True)
    for group in np.flatnonzero(global_counts):
        path = out / f"phi_{group}.npy"
        if path.exists():
            continue
        pieces = []
        global_vector = model.vq.embeddings[0].weight[int(group)]
        for j in range(0, states, 64):
            z = global_vector + model.vq.embeddings[1].weight[j:j + 64]
            pieces.append(model.decoder(z[None])[0].float().softmax(-1).cpu().numpy())
        temporary = out / f"phi_{group}.tmp.npy"
        np.save(temporary, np.concatenate(pieces))
        temporary.replace(path)
    if kind == "original":
        old_codes = np.load(Path(cfg["teacher_root"]) / "runs/full/codes_train.npy", mmap_mode="r")
        if not np.array_equal(codes[:16], old_codes[:16]):
            raise ValueError("Official original teacher codes changed")
    result = {"identity": identity, "sentences": n, "nonpad_tokens": int(token_counts.sum()),
              "positions": length, "width": width, "local_codes": states,
              "global_counts": global_counts.tolist(), "local_counts": local_counts.tolist(),
              "group_token_counts": token_counts.tolist(),
              "prequant_features": "masked mean of contextual encoder outputs before vector quantization",
              "reconstructed_features": "masked mean of local VQ embeddings plus global VQ embedding",
              "sha256": {name: digest(out / name) for name in ["codes.npy", "prequant.npy", "reconstructed.npy"]}}
    assert result["sentences"] == cfg["train_sentences"] and result["nonpad_tokens"] == cfg["train_tokens"]
    write_json(out / "manifest.json", result)
    return result
