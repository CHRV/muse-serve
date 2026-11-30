"""Patch vs stock on two loadgen results: exact output tokens per load, and timing ratios patch / stock.

    python3 compare.py stock/loadgen.json patch/loadgen.json [-o compare.json]

Equality is a rig check, not a proof. In a load with more than one user the server batches requests by arrival
time, so batch composition can change a result even stock against stock; only single-user loads are deterministic
by construction. Each load therefore reports its own equality and says whether it is a single-user load.
"""

import argparse
import json
import math
import sys
from pathlib import Path

RATIOS = {  # name -> path in a load summary
    "output_tokens_per_s": ("output_tokens_per_s",),
    "ttft_first_p50": ("ttft_first_turns_s", "p50"),
    "ttft_first_p90": ("ttft_first_turns_s", "p90"),
    "ttft_later_p50": ("ttft_later_turns_s", "p50"),
    "ttft_later_p90": ("ttft_later_turns_s", "p90"),
}
TTFT_LIMIT = 2.0  # RULES.md: time to first token at most 2x stock's at each load (judged on later turns here)


def dig(summary, path):
    for key in path:
        summary = (summary or {}).get(key)
    return summary


def ratio(patch, stock):
    return patch / stock if patch is not None and stock else None


def same_tokens(a, b):
    """(equal, position of the first difference, stock value there, patch value there, compared by)."""
    if a["output_ids"] and b["output_ids"]:
        x, y, how = a["output_ids"], b["output_ids"], "ids"
    else:
        x, y, how = a["text"], b["text"], "text"
    if x == y:
        return True, None, None, None, how
    pos = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
    return False, pos, x[pos] if pos < len(x) else None, y[pos] if pos < len(y) else None, how


def compare_load(index, stock, patch):
    s, p = ({(r["user"], r["turn"]): r for r in load["requests"]} for load in (stock, patch))
    mismatches, first, how_count = 0, None, {"ids": 0, "text": 0}
    for key in sorted(set(s) | set(p)):
        if key not in s or key not in p:
            ok, pos, a, b, how = False, None, None, None, "missing"
        else:
            ok, pos, a, b, how = same_tokens(s[key], p[key])
        how_count[how] = how_count.get(how, 0) + 1
        if not ok:
            mismatches += 1
            first = first or {"load": index, "user": key[0], "turn": key[1], "position": pos, "stock": a, "patch": b, "compared_by": how}
    ss, ps = stock["summary"], patch["summary"]
    ratios = {name: ratio(dig(ps, path), dig(ss, path)) for name, path in RATIOS.items()}
    later = ratios["ttft_later_p90"]
    return {
        "load": index, "users": stock["users"], "single_user": stock["users"] == 1,
        "tokens_equal": mismatches == 0, "mismatching_requests": mismatches, "requests": len(set(s) | set(p)),
        "compared_by": how_count, "first_mismatch": first,
        "errors": {"stock": ss["errors"], "patch": ps["errors"]},
        "wrong_length": {"stock": ss["wrong_length"], "patch": ps["wrong_length"]},
        "ratios_patch_over_stock": ratios,
        "ttft_later_p90_within_2x": None if later is None else later <= TTFT_LIMIT,
    }


def compare(stock, patch):
    """Different workloads or load counts are refused with an {"error": ...} entry, not an exception."""
    if stock.get("workload") != patch.get("workload"):
        keys = set(stock.get("workload") or {}) | set(patch.get("workload") or {})
        diff = {k: [(stock.get("workload") or {}).get(k), (patch.get("workload") or {}).get(k)] for k in sorted(keys)
                if (stock.get("workload") or {}).get(k) != (patch.get("workload") or {}).get(k)}
        return {"error": "workloads differ: results are not comparable", "differences": diff}
    if len(stock["loads"]) != len(patch["loads"]):
        return {"error": "different number of loads"}
    loads = [compare_load(i, s, p) for i, (s, p) in enumerate(zip(stock["loads"], patch["loads"]))]
    rates = [x["ratios_patch_over_stock"]["output_tokens_per_s"] for x in loads]
    rates = [r for r in rates if r]
    first = next((x["first_mismatch"] for x in loads if x["first_mismatch"]), None)
    return {
        "workload": stock["workload"], "loads": loads,
        "tokens_equal": all(x["tokens_equal"] for x in loads),
        "tokens_equal_single_user_loads": all(x["tokens_equal"] for x in loads if x["single_user"]),
        "first_mismatch": first,
        "ttft_later_p90_within_2x_all_loads": all(x["ttft_later_p90_within_2x"] is not False for x in loads),
        "rig_number_not_a_score": {
            "geomean_output_tokens_per_s_ratio": math.exp(sum(map(math.log, rates)) / len(rates)) if rates else None,
            "note": "plain tokens/s ratio on the rig's rank subset; the judge's score uses throughput at stock's per-user speed",
        },
        "note": "loads with more than one user can differ on batch composition alone (see module docstring)",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stock")
    p.add_argument("patch")
    p.add_argument("-o", "--out")
    a = p.parse_args()
    result = compare(json.loads(Path(a.stock).read_text()), json.loads(Path(a.patch).read_text()))
    text = json.dumps(result, indent=2)
    if a.out:
        Path(a.out).write_text(text)
    print(text)
    sys.exit(1 if "error" in result else 0)


if __name__ == "__main__":
    main()
