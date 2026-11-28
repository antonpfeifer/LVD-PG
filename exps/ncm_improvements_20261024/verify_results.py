"""Independent local aggregate verification; standard library, no model imports."""
from array import array
import ast
from decimal import Decimal, localcontext, ROUND_HALF_EVEN
import hashlib
import json
import math
from pathlib import Path
import struct
import sys


def read_npy(path, descriptor, typecode):
    with path.open("rb") as handle:
        if handle.read(6) != b"\x93NUMPY":
            raise ValueError("Not a NumPy array")
        version = tuple(handle.read(2))
        if version == (1, 0):
            length = struct.unpack("<H", handle.read(2))[0]
        elif version in [(2, 0), (3, 0)]:
            length = struct.unpack("<I", handle.read(4))[0]
        else:
            raise ValueError(f"Unsupported NumPy version: {version}")
        header = ast.literal_eval(handle.read(length).decode("utf-8"))
        if header["descr"] != descriptor or header["fortran_order"] or len(header["shape"]) != 1:
            raise ValueError(f"Unexpected saved evidence format: {header}")
        values = array(typecode)
        values.fromfile(handle, header["shape"][0])
        if sys.byteorder != "little":
            values.byteswap()
        if handle.read(1):
            raise ValueError("Trailing evidence bytes")
        return values


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def main():
    root = Path(__file__).resolve().parent
    out = root / "results" / "full_evaluation"
    result = json.loads((out / "result.json").read_text())
    accounting = json.loads((root / "results" / "sacct.json").read_text())
    job = str(result["slurm_job_id"])
    records = [row for row in accounting if row["JobID"] == job or row["JobID"].startswith(job + ".")]
    if not records or not any(row["JobID"] == job for row in records):
        raise ValueError("Final scoring job accounting missing")
    if any(row["State"] != "COMPLETED" or row["ExitCode"] != "0:0" for row in records):
        raise ValueError("Final scoring job is not fully successful")
    ll = read_npy(out / "sentence_ll.npy", "<f8", "d")
    tokens = read_npy(out / "nonpad_tokens.npy", "<u2", "H")
    assert len(ll) == len(tokens) == result["test_sentences"] == 2000000
    assert all(math.isfinite(value) and value <= 1e-5 for value in ll)
    assert all(0 < count <= 50 for count in tokens)
    n_tokens = sum(tokens)
    assert n_tokens == result["test_nonpad_tokens"] == 51453783
    assert result["training_sentences"] == 8000000
    assert result["training_nonpad_tokens"] == 206063879
    for name, expected in result["artifacts_sha256"].items():
        assert digest(out / name) == expected, name
    total_ll = math.fsum(ll)
    assert abs(total_ll - result["sum_sentence_ll"]) < 1e-6
    nll = -total_ll / n_tokens
    ppl = math.exp(nll)
    with localcontext() as context:
        context.prec = 60
        exact_sum = sum((Decimal.from_float(value) for value in ll), Decimal(0))
        decimal_nll = -exact_sum / Decimal(n_tokens)
        decimal_ppl = decimal_nll.exp()
        decimal_bpt = decimal_nll / Decimal(2).ln()
        assert abs(float(decimal_ppl) - ppl) / ppl < 1e-12
        assert abs(ppl - result["full_model_perplexity"]) / ppl < 1e-12
        verification = {"sentences": len(ll), "nonpad_tokens": n_tokens,
                        "float64_fsum_sentence_ll": total_ll, "decimal_exact_float_sum_sentence_ll": str(exact_sum),
                        "perplexity_math": ppl, "perplexity_decimal": str(decimal_ppl),
                        "bits_per_token_decimal": str(decimal_bpt),
                        "display_perplexity": str(decimal_ppl.quantize(Decimal("0.1"), rounding=ROUND_HALF_EVEN)),
                        "display_bits_per_token": str(decimal_bpt.quantize(Decimal("0.0001"), rounding=ROUND_HALF_EVEN)),
                        "formula": "PPL=exp(-sum(sentence_ll)/sum(nonpad_tokens))",
                        "assumptions": "Original tokenizer, supplied sentence lengths, padding marginalized; all G/head/Y summed.",
                        "rounding": "Only display values rounded, nearest with ties to even",
                        "slurm_job": job, "slurm_records": records,
                        "evidence_sha256": {name: digest(out / name) for name in
                                            ["result.json", "sentence_ll.npy", "nonpad_tokens.npy", "root_weights.npy"]}}
    (root / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
