"""Generate a comparison only from completed paired, same-state final runs."""
from decimal import Decimal, localcontext
import json
from pathlib import Path

root = Path(__file__).resolve().parent
rows = []
for h in [128, 256, 512, 750, 1024, 1250]:
    paths = [root / "results" / f"{a}_h{h}_seed20261018" / "final.json" for a in ("random", "lvd")]
    if not all(p.exists() for p in paths):
        continue
    random, lvd = [json.loads(p.read_text()) for p in paths]
    assert random["data"] == lvd["data"]
    a, b = [x["primary_final_schedule"]["test"] for x in (random, lvd)]
    assert a["windows"] == b["windows"]
    with localcontext() as ctx:
        ctx.prec = 50
        improvement = (1 - Decimal(b["decimal_conditional_ppl"]) / Decimal(a["decimal_conditional_ppl"])) * 100
    rows.append({"states": h, "random_test": a, "lvd_test": b,
                 "ppl_reduction_percent": str(improvement)})
result = {"paired_completed": rows, "expected_pairs": 6,
          "formulas": {"conditional_ppl": "exp(-sum(log p(x32|x1:31))/number_of_windows)",
                       "bpt": "-sum(log p(x32|x1:31))/(ln(2)*number_of_windows)",
                       "reduction_percent": "100*(1-PPL_LVD/PPL_random)"},
          "assumptions": "Same WikiText-2 splits, word vocabulary, HMM state count and EM schedule; single seed. No PG sentence comparator.",
          "rounding": "JSON retains precision. Any displayed values must round only at final presentation, ties to even."}
(root / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
