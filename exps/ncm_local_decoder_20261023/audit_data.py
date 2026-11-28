"""Verify the exact existing arrays, padding invariant, and source provenance."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def inspect(path, pad, vocab):
    array = np.load(path, mmap_mode="r")
    tokens, empty, bad_padding, out_of_range = 0, 0, 0, 0
    maximum = -1
    for start in range(0, len(array), 100000):
        rows = array[start:start + 100000]
        valid = rows != pad
        tokens += int(valid.sum())
        empty += int((~valid.any(1)).sum())
        bad_padding += int(((~valid).cumsum(1) > 0)[valid].sum())
        out_of_range += int(((rows < 0) | (rows >= vocab)).sum())
        maximum = max(maximum, int(rows.max()))
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path.resolve()), "shape": list(array.shape), "dtype": str(array.dtype),
            "nonpad_tokens": tokens, "empty_sentences": empty,
            "real_tokens_after_first_pad": bad_padding, "out_of_range_ids": out_of_range,
            "maximum_id": maximum, "sha256": digest.hexdigest()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = {name: inspect(args.data / f"data_{name}.npy", 151643, 151669)
               for name in ["train", "test"]}
    for name, rows in [("train", 8000000), ("test", 2000000)]:
        record = results[name]
        if record["shape"] != [rows, 50] or record["real_tokens_after_first_pad"] or record["out_of_range_ids"]:
            raise ValueError(f"Data invariant failed: {record}")
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results))


if __name__ == "__main__":
    main()
