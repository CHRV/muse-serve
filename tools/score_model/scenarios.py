"""Scenarios on top of the calibrated model (model.py). Throughput corrected per load by measured/identity."""
import math
from model import O, N, LOADS, OURS, STOCK, t_target, calibrate, score

S, d, _ = calibrate()
# per-load correction: measured tput / identity c*N/(8T) (e2e speed averaging), applied to every scenario
corr = {c: OURS[c][1] / (c * N / (8 * O / OURS[c][0])) for c in LOADS}
# split of S: first turn vs 12 later turns, from c1 TTFT (no queue): later p90 0.19 s -> ~0.17 s mean
LATER = 12 * 0.17
FIRST_T = S - LATER

def run(pf=1.0, pl=1.0, acc_mul=1.0, cyc_mul=1.0, overlap=0.0, label=""):
    pts = {}
    for c in LOADS:
        acc = OURS[c][2] * acc_mul
        C = O / acc
        dec = C * (t_target(c) * cyc_mul + d) / 1e3
        pre = c * (FIRST_T / pf + LATER / pl)
        hidden = overlap * min(dec, pre) if c > 1 else 0.0  # decode riding in prefill batches
        T = pre + dec - hidden
        pts[c] = (O / T, corr[c] * c * N / (8 * T))
    sc, r = score(pts)
    print(f"{label:58} {sc:5.2f}x  " + " ".join(f"c{c} {v:4.2f}" for c, v in r.items()))
    return sc

print(f"S = {S:.2f} s (first turn {FIRST_T:.2f} + later {LATER:.2f}), cycle overhead {d:.1f} ms")
run(label="E calibrated (measured 1.447)")
# stock check: fit stock T with same structure
for c in LOADS:
    print(f"  stock c{c}: T = {O / STOCK[c][0]:6.1f} s ; ours {O / OURS[c][0]:6.1f} s")
print("\n-- prefill only --")
for pf in (1.5, 2, 3, 4):
    run(pf=pf, pl=pf, label=f"prefill (first + later) x{pf}")
run(pf=2, pl=1, label="first turn x2 only")
run(pf=1, pl=3, label="later turns x3 only (overhead ~0.17 s -> 0.06 s)")
print("\n-- decode only --")
run(acc_mul=2, label="acceptance x2 (prompt lookup, wide verify)")
run(cyc_mul=0.5, label="verify cycle x2 faster (target part)")
print("\n-- combinations --")
run(pf=2, pl=2, acc_mul=1.5, label="prefill x2, acceptance x1.5")
run(pf=2, pl=3, acc_mul=1.5, overlap=0.7, label="prefill x2, later x3, acc x1.5, mixed 70%")
run(pf=3, pl=3, acc_mul=1.5, overlap=0.7, label="prefill x3, later x3, acc x1.5, mixed 70%")
run(pf=3, pl=4, acc_mul=2, overlap=0.8, label="prefill x3, later x4, acc x2, mixed 80%")
run(pf=4, pl=4, acc_mul=2, overlap=0.8, label="prefill x4, later x4, acc x2, mixed 80%")
