"""Find benchmark words removed completely by BERT's Unicode normalizer."""
import json
import numpy as np
from transformers import AutoTokenizer
from prepare import DATA, ROOT, BERT_REVISION, tokenize_suffix_batch

tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased", revision=BERT_REVISION)
words = json.loads((DATA / "vocab.json").read_text())
pieces = tokenizer(words, add_special_tokens=False)["input_ids"]
empty = [i for i, ids in enumerate(pieces) if not ids]
stream = np.load(DATA / "train.npy", mmap_mode="r")
records = [{"id": i, "word": words[i], "repr": ascii(words[i]),
            "codepoints": [f"U+{ord(c):04X}" for c in words[i]],
            "train_occurrences": int(np.count_nonzero(stream == i))} for i in empty]
fixed = tokenize_suffix_batch(tokenizer, [words[i] for i in empty])
assert bool(((fixed["attention_mask"] * (1 - fixed["special_tokens_mask"])).sum(1) > 0).all())
result = {"empty_vocabulary_words": records,
          "unk_encoding": dict(tokenizer([tokenizer.unk_token], return_special_tokens_mask=True)),
          "tokenizer_repair": "passed; every formerly empty word has a poolable teacher UNK",
          "cause": "Mean-pooling zero subwords divides by zero; not evidence of FP16 overflow"}
(ROOT / "empty_suffix_audit.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2), flush=True)
