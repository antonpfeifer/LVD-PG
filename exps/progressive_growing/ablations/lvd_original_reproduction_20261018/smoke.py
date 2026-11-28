"""Real BERT/corpus smoke and CPU Float64 vs GPU likelihood check."""
import json
import time
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from hmm import HMM
from prepare import ROOT, DATA, BERT_REVISION, cluster
from train import batch, evaluate
from test_hmm import run

assert torch.cuda.is_available()
torch.set_num_threads(8)
torch.backends.cuda.matmul.allow_tf32 = False
run("cpu")
run("cuda")
train = np.load(DATA / "train.npy", mmap_mode="r")
words = json.loads((DATA / "vocab.json").read_text())
tok = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased", revision=BERT_REVISION)
bert = AutoModel.from_pretrained("google-bert/bert-base-uncased", revision=BERT_REVISION).to("cuda").eval()
texts = [" ".join(words[int(t)] for t in train[s:s + 32]) for s in range(64)]
inputs = tok(texts, padding=True, return_special_tokens_mask=True, return_tensors="pt")
special = inputs.pop("special_tokens_mask").to("cuda")
inputs = {key: value.to("cuda") for key, value in inputs.items()}
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
    hidden = bert(**inputs).last_hidden_state.float()
    mask = inputs["attention_mask"] * (1 - special)
    pooled = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
assert bool(torch.isfinite(pooled).all())
# Do not write smoke centers into the actual experiment namespace.
import prepare
smoke_dir = ROOT / "smoke_artifacts"
smoke_dir.mkdir(exist_ok=True)
prepare.DATA = smoke_dir
labels, stats = cluster(pooled.cpu().numpy(), 4, 0, 31)
assert len(labels) == 64 and labels.min() >= 0 and labels.max() < 4
del bert, inputs, hidden, pooled
torch.cuda.empty_cache()
m = HMM(32, 8, len(words), "cuda")
m.random_initialize()
x = batch(train, np.arange(16), "cuda")
cpu = HMM(32, 8, len(words), dtype=torch.float64)
cpu.load_state_dict(m.state_dict())
gpu_log = m.forward(x).double().cpu()
cpu_log = cpu.forward(x.cpu())
torch.testing.assert_close(gpu_log, cpu_log, rtol=1e-5, atol=1e-5)
m.em_batch(x, .1, len(train) - 31)
m.check()
assert all(np.isfinite(v) for v in m.forward(x).cpu().numpy().flat)
del m, cpu
torch.cuda.empty_cache()
# Benchmark the actual smallest paper-size model for a full training minibatch.
m = HMM(32, 128, len(words), "cuda")
m.random_initialize()
x = batch(train, np.arange(1024), "cuda")
torch.cuda.synchronize()
started = time.time()
for _ in range(3):
    m.em_batch(x, .1, len(train) - 31)
torch.cuda.synchronize()
seconds_per_batch = (time.time() - started) / 3
result = {"gpu": torch.cuda.get_device_name(), "bert_shape": [64, 768],
          "clustering": stats, "gpu_cpu_float64_likelihood": "passed",
          "h128_seconds_per_1024_window_em_batch": seconds_per_batch,
          "timing_assumption": "Three GPU-synchronized batches; no runtime guarantee"}
(ROOT / "smoke.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result), flush=True)
