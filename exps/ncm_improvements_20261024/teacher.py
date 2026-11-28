"""Official NCM teacher with isolated, explicit padding adapters and continuation."""
import importlib.util
import json
from pathlib import Path
import time
import types

import numpy as np
import torch
import torch.nn.functional as F

from common import code_id, digest, emit, save, write_json


def author_module(cfg):
    path = Path(cfg["teacher_root"]) / "model.py"
    spec = importlib.util.spec_from_file_location("ncm_original_teacher", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def teacher_options(kind):
    return {"padding": kind in ["padding", "padding_larger"],
            "local_codes": 256 if kind in ["larger", "padding_larger"] else 128}


def masked_attention(self, x):
    b, length, width = x.shape
    q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
    def heads(value):
        return value.view(b, length, self.n_head, width // self.n_head).transpose(1, 2)
    q, k, v = map(heads, (q, k, v))
    if self.use_qk_norm:
        q, k = self.q_norm(q), self.k_norm(k)
    mask = self.valid[:, None, None, :]
    if self.attn_window > 0:
        mask = mask & self._window_mask(length, x.device)[None, None]
    value = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                         dropout_p=self.dropout if self.training else 0)
    return self.resid_dropout(self.c_proj(value.transpose(1, 2).contiguous().view(b, length, width)))


def masked_quantize(vq, z, valid, update=False):
    """The author's two-scale residual EMA VQ, masking every padding statistic.

    Uses official distance/restart functions and embedding/EMA buffers. The
    adapter supports precisely our [global, token] levels and disabled spatial
    convolutions, retaining the original straight-through estimator.
    """
    if len(vq.levels) != 2 or vq.levels[0] != 1 or vq.quant_resi_enabled:
        raise ValueError("Padding adapter requires two scales and no residual convolution")
    z = z.float()
    b, length, width = z.shape
    if not valid.any(1).all():
        raise ValueError("Empty teacher training rows are unsupported")
    residual = z.detach().clone()
    reconstructed = torch.zeros_like(z)
    codes, loss = [], torch.zeros((), device=z.device)
    for level in range(2):
        if level == 0:
            values = (residual * valid[:, :, None]).sum(1) / valid.sum(1)[:, None]
            values = values[:, None]
            active = torch.ones(b, 1, dtype=torch.bool, device=z.device)
        else:
            values, active = residual, valid
        flat = values.reshape(-1, width)
        embedding = vq.embeddings[level]
        indices = vq._distances(flat, embedding.weight).argmin(1).view(values.shape[:2])
        if update:
            samples = flat[active.reshape(-1)]
            assigned = indices[active]
            counts = torch.bincount(assigned, minlength=len(embedding.weight)).to(z.dtype)
            sums = torch.zeros_like(embedding.weight).index_add_(0, assigned, samples)
            decay = vq._get_ema_decay_level(level)
            ema_cs, ema_w = getattr(vq, f"ema_cluster_size_{level}"), getattr(vq, f"ema_w_{level}")
            with torch.no_grad():
                ema_cs.mul_(decay).add_(counts, alpha=1 - decay)
                total = ema_cs.sum()
                smoothed = (ema_cs + vq.epsilon) / (total + len(embedding.weight) * vq.epsilon) * total
                ema_w.mul_(decay).add_(sums, alpha=1 - decay)
                embedding.weight.copy_(ema_w / smoothed[:, None])
                if vq.restart_threshold > 0:
                    vq._restart_dead_codes(samples, ema_cs, ema_w, embedding)
        quantized = embedding(indices)
        if level == 0:
            quantized = quantized.expand(-1, length, -1)
        reconstructed = reconstructed + quantized
        residual = residual - quantized
        difference = (reconstructed.detach() - z)[valid]
        loss = loss + vq.commitment_cost * difference.square().mean()
        loss = loss + (reconstructed - z.detach())[valid].square().mean()
        getattr(vq, f"codebook_hit_{level}")[indices[active]] = 1
        codes.append(indices)
    value = z + (reconstructed - z).detach()
    return value, loss / 2, torch.cat(codes, dim=1)


def install_padding(model, pad_id):
    original_encode = model._encode_pre_quant
    attentions = [block.attn for block in model.encoder.blocks]
    for attention in attentions:
        attention.forward = types.MethodType(masked_attention, attention)
    def encode(self, x):
        valid = x != pad_id
        self.vq.valid = valid
        for attention in attentions:
            attention.valid = valid
        return original_encode(x)
    model._encode_pre_quant = types.MethodType(encode, model)
    def quantize(self, z):
        value, loss, _ = masked_quantize(self, z, self.valid, update=self.training)
        return value, loss, [], 0.0, 0.0
    model.vq.forward = types.MethodType(quantize, model.vq)
    model.padding_adapter = True


def build(cfg, kind, device="cuda", state=None):
    module = author_module(cfg)
    teacher_cfg = json.loads((Path(cfg["teacher_root"]) / "config.json").read_text())
    teacher_cfg["local_codes"] = teacher_options(kind)["local_codes"]
    torch.manual_seed(cfg["seed"])
    model = module.build_teacher(teacher_cfg).to(device)
    if state is not None:
        model.load_state_dict(state)
    else:
        original = torch.load(Path(cfg["teacher_root"]) / "runs/full/teacher.pt", map_location="cpu", weights_only=False)["model"]
        target = model.state_dict()
        for name, value in target.items():
            if value.shape == original[name].shape:
                target[name] = original[name]
        if teacher_cfg["local_codes"] != original["vq.embeddings.1.weight"].shape[0]:
            old = original["vq.embeddings.1.weight"]
            generator = torch.Generator().manual_seed(cfg["seed"] + 17)
            centers = old.repeat(2, 1).clone()
            centers[len(old):] += 0.01 * old.std() * torch.randn(old.shape, generator=generator)
            mass = original["vq.ema_cluster_size_1"].repeat(2) / 2
            target["vq.embeddings.1.weight"] = centers
            target["vq.ema_cluster_size_1"] = mass
            target["vq.ema_w_1"] = centers * mass[:, None]
            target["vq.codebook_hit_1"] = torch.zeros(len(centers), dtype=torch.long)
        model.load_state_dict(target)
    if teacher_options(kind)["padding"]:
        install_padding(model, cfg["pad_id"])
    model.pad_id = cfg["pad_id"]
    return model, teacher_cfg


@torch.no_grad()
def encode_codes(model, x):
    if getattr(model, "padding_adapter", False):
        z = model._encode_pre_quant(x)
        return masked_quantize(model.vq, z, x != model.pad_id, update=False)[2]
    return model.encode(x)


@torch.no_grad()
def reconstruction(model, array, ids, cfg):
    model.eval()
    total, tokens = 0.0, 0
    for start in range(0, len(ids), cfg["teacher_batch"]):
        x = torch.tensor(np.array(array[ids[start:start + cfg["teacher_batch"]]], dtype=np.int64), device=next(model.parameters()).device)
        valid = x != cfg["pad_id"]
        z = model._encode_pre_quant(x)
        q = model.vq(z)[0]
        selected = q[valid]
        target = x[valid]
        for j in range(0, len(target), cfg["teacher_logit_chunk"]):
            logits = model.decoder(selected[None, j:j + cfg["teacher_logit_chunk"]])[0].float()
            total += F.cross_entropy(logits, target[j:j + len(logits)], reduction="sum").item()
        tokens += len(target)
    return total / tokens


def fit(root, cfg, kind, mode="screen", epochs=None):
    if kind == "original":
        return Path(cfg["teacher_root"]) / "runs/full/teacher.pt"
    out = root / "teachers" / mode / kind
    out.mkdir(parents=True, exist_ok=True)
    maximum = cfg["teacher_extra_epochs"] if epochs is None else epochs
    split_path = root / "prepared/manifest.json"
    split = json.loads(split_path.read_text())
    parent_hash = digest(Path(cfg["teacher_root"]) / "runs/full/teacher.pt")
    if split["config"] != cfg or parent_hash != split["initial_teacher_sha256"]:
        raise ValueError("Teacher continuation source changed")
    for name, key in [("teacher_fit.npy", "teacher_fit_sha256"), ("development.npy", "development_sha256")]:
        if digest(root / "prepared" / name) != split[key]:
            raise ValueError("Teacher continuation IDs changed")
    if digest(cfg["train_path"]) != split["train_sha256"]:
        raise ValueError("Teacher continuation training array changed")
    identity = {"config": cfg, "kind": kind, "mode": mode, "code_id": code_id(root), "maximum_epochs": maximum,
                "initial_teacher_sha256": parent_hash, "split_sha256": digest(split_path)}
    selected = out / "selected.json"
    if selected.exists():
        metadata = json.loads(selected.read_text())
        if metadata["identity"] != identity:
            raise ValueError("Teacher selection identity changed")
        return out / metadata["checkpoint"]
    path = out / "resume.pt"
    resume = torch.load(path, map_location="cpu", weights_only=False) if path.exists() else None
    if resume is not None and resume["identity"] != identity:
        raise ValueError("Teacher checkpoint identity changed")
    model, teacher_cfg = build(cfg, kind, state=None if resume is None else resume["model"])
    model.pad_id = cfg["pad_id"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["teacher_learning_rate"], weight_decay=0.01)
    if resume is not None:
        optimizer.load_state_dict(resume["optimizer"])
        torch.set_rng_state(resume["rng"])
        torch.cuda.set_rng_state_all(resume["cuda_rng"])
    array = np.load(cfg["train_path"], mmap_mode="r")
    ids = np.load(root / "prepared/teacher_fit.npy") if mode == "screen" else np.arange(len(array))
    dev = np.load(root / "prepared/development.npy")
    epoch0, offset = (resume["epoch"], resume["offset"]) if resume else (0, 0)
    history = resume["history"] if resume else []
    def snapshot(epoch, offset):
        save(path, {"identity": identity, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "teacher_config": teacher_cfg, "epoch": epoch, "offset": offset, "history": history,
                    "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()})
    for epoch in range(epoch0, maximum):
        model.train()
        order = np.random.default_rng(cfg["seed"] + epoch).permutation(ids)
        tick = time.monotonic()
        for start in range(offset, len(order), cfg["teacher_batch"]):
            x = torch.tensor(np.array(array[order[start:start + cfg["teacher_batch"]]], dtype=np.int64), device="cuda")
            valid = x != cfg["pad_id"]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = model._encode_pre_quant(x)
                q, vq_loss, *_ = model.vq(z)
            target, vectors = x[valid], q[valid]
            for j in range(0, len(target), cfg["teacher_logit_chunk"]):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model.decoder(vectors[None, j:j + cfg["teacher_logit_chunk"]])[0]
                    loss = F.cross_entropy(logits.float(), target[j:j + len(logits)], reduction="sum") / len(target)
                loss.backward(retain_graph=True)
            vq_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            end = min(start + len(x), len(order))
            if start % (cfg["teacher_batch"] * 500) == 0:
                emit(out / "progress.jsonl", kind="teacher", teacher=kind, mode=mode, epoch=epoch,
                     rows=end, total_rows=len(order), seconds=time.monotonic() - tick)
            if (start // cfg["teacher_batch"] + 1) % cfg["checkpoint_batches"] == 0:
                snapshot(epoch, end)
        offset = 0
        validation = reconstruction(model, array, dev, cfg) if mode == "screen" else None
        history.append({"extra_epochs": epoch + 1, "development_reconstruction_nats": validation})
        save(out / f"epoch{epoch + 1}.pt", {"identity": identity, "model": model.state_dict(),
                                          "teacher_config": teacher_cfg, "extra_epochs": epoch + 1})
        snapshot(epoch + 1, 0)
        emit(out / "progress.jsonl", kind="teacher_epoch", teacher=kind, mode=mode,
             epoch=epoch + 1, sentences=len(ids), development_reconstruction_nats=validation)
    # Match continuation duration in every teacher-control comparison. Teacher
    # reconstruction is diagnostic; downstream student development selects the branch.
    chosen = maximum
    write_json(selected, {"identity": identity, "checkpoint": f"epoch{chosen}.pt", "extra_epochs": chosen,
                          "history": history, "initial_teacher_sha256": digest(Path(cfg["teacher_root"]) / "runs/full/teacher.pt")})
    return out / f"epoch{chosen}.pt"
