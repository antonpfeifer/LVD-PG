"""Replay the exact batch range of the suffix-31 mixed-precision failure."""
import json
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from prepare import DATA, ROOT, BERT_REVISION, encode_suffix_batch, tokenize_suffix_batch

torch.set_num_threads(8)
torch.backends.cuda.matmul.allow_tf32 = False
stream = np.load(DATA / "train.npy", mmap_mode="r")
words = json.loads((DATA / "vocab.json").read_text())
tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased", revision=BERT_REVISION)
model = AutoModel.from_pretrained("google-bert/bert-base-uncased", revision=BERT_REVISION).to("cuda").eval()
failures = []
for start in range(102400, 153600, 512):
    texts = [words[int(stream[s + 31])] for s in range(start, start + 512)]
    encoded = tokenizer(texts, padding=True, truncation=False, return_special_tokens_mask=True, return_tensors="pt")
    special = encoded.pop("special_tokens_mask").to("cuda")
    inputs = {key: value.to("cuda") for key, value in encoded.items()}
    mask = inputs["attention_mask"] * (1 - special)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        hidden = model(**inputs).last_hidden_state.float()
        pooled = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
    if not bool(torch.isfinite(pooled).all()):
        bad = (~torch.isfinite(pooled).all(1)).nonzero().flatten().cpu().tolist()
        evidence = {"start": start, "bad_texts": [texts[i] for i in bad],
                    "nonempty_masks": bool((mask.sum(1) > 0).all()),
                    "nonfinite_hidden": int((~torch.isfinite(hidden)).sum().item())}
        repaired = tokenize_suffix_batch(tokenizer, texts)
        special_fixed = repaired.pop("special_tokens_mask").to("cuda")
        inputs_fixed = {key: value.to("cuda") for key, value in repaired.items()}
        fixed = encode_suffix_batch(model, inputs_fixed, special_fixed)
        assert bool(torch.isfinite(fixed).all())
        evidence["teacher_unk_repair_finite"] = True
        failures.append(evidence)
        break
result = {"gpu": torch.cuda.get_device_name(), "replayed_start": 102400,
          "replayed_end": 153600, "failures": failures,
          "status": "failure_reproduced_and_empty_token_repair_passed" if failures else "not_reproduced_on_this_gpu"}
(ROOT / "precision_probe.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result), flush=True)
