"""Score model for the OKC serving track (CPU only), calibrated on the scored runs.

Workload (run JSON `shape`): 13 turns, first prompt 74 160 tokens, +753 new tokens and 220 output tokens per turn.
Facts reproduced from the judge's numbers (see frontier_fit.py):
  tok/s/GPU = c * N / (8 T)   (N = presented tokens per conversation, cached prefix included)
  speed     = O / T           (tok_s_per_user_e2e, O = output tokens per conversation)
  frontier  = log-log interpolation of (speed, tok/s/GPU) over our loads at stock's speeds, clamped at our c32.
Time model per load c (node shared by c conversations):
  T(c) = c * S + C * t(c),  S = serial prefill work per conversation (first turn + 12 later turns),
                            C = O / acc verify cycles, t(c) = verify-cycle time with c requests in the batch.
"""
import math

TURNS, FIRST, NEW, OUT = 13, 74160, 753, 220
O = TURNS * OUT
N = sum(FIRST + k * (NEW + OUT) for k in range(TURNS)) + O
LOADS = (1, 4, 16, 32)

# Measured (run 200f9134, E poolag0, 1.447x): speed e2e, tok/s/GPU, acceptance.
OURS = {1: (182.3, 8276, 3.8), 4: (75.9, 13524, 3.8), 16: (24.4, 17346, 4.0), 32: (12.7, 17920, 4.1)}
# Stock (frontier points of run 57 = stock's own rungs): speed, tok/s/GPU.
STOCK = {1: (140.9, 6472.3), 4: (56.6, 9949.4), 16: (17.3, 12286.4), 32: (9.0, 12653.2)}
# Target-only verify step (62 layers, us -> ms) from the 1-H200 layer bench (a layer-bench table not included here), patch E-like.
TGT_VERIFY_MS = {1: (46 * 173.1 + 16 * 173.5) / 1e3, 16: (46 * 306.6 + 16 * 478.4) / 1e3,
                 32: (46 * 349.7 + 16 * 720.9) / 1e3}


def t_target(c):
    if c in TGT_VERIFY_MS:
        return TGT_VERIFY_MS[c]
    xs = sorted(TGT_VERIFY_MS)
    for a, b in zip(xs, xs[1:]):
        if a <= c <= b:
            return TGT_VERIFY_MS[a] + (c - a) / (b - a) * (TGT_VERIFY_MS[b] - TGT_VERIFY_MS[a])


def frontier(points, stock=STOCK):
    """points: {c: (speed, tput)}; returns {c: ratio} at stock's speeds (log-log, clamped)."""
    cs = sorted(points)
    out = {}
    for c in LOADS:
        s_speed, s_tput = stock[c]
        xs = [points[k][0] for k in cs]
        ys = [points[k][1] for k in cs]
        if s_speed >= xs[0]:
            # slower than stock even at c1: our c1 point read at a higher speed, scaled down (approximation)
            v = ys[0] * (xs[0] / s_speed)
        elif s_speed <= xs[-1]:
            v = ys[-1]
        else:
            for i in range(len(xs) - 1):
                if xs[i + 1] <= s_speed <= xs[i]:
                    t = (math.log(xs[i]) - math.log(s_speed)) / (math.log(xs[i]) - math.log(xs[i + 1]))
                    v = math.exp(math.log(ys[i]) + t * (math.log(ys[i + 1]) - math.log(ys[i])))
                    break
        out[c] = v / s_tput
    return out


def score(points):
    r = frontier(points)
    return math.exp(sum(math.log(v) for v in r.values()) / len(r)), r


def calibrate():
    """T(c) measured; solve S (s/conversation) and overhead d (ms/cycle) by least squares."""
    rows = []
    for c, (speed, tput, acc) in OURS.items():
        T = O / speed
        C = O / acc
        rows.append((c, T, C, t_target(c) / 1e3))
    # T = c*S + C*(tt + d)  ->  T - C*tt = c*S + C*d
    sxx = sum(c * c for c, *_ in rows); sxy = sum(c * C for c, T, C, tt in rows); syy = sum(C * C for c, T, C, tt in rows)
    bx = sum(c * (T - C * tt) for c, T, C, tt in rows); by = sum(C * (T - C * tt) for c, T, C, tt in rows)
    det = sxx * syy - sxy * sxy
    S = (bx * syy - by * sxy) / det
    d = (sxx * by - sxy * bx) / det * 1e3
    return S, d, rows


def predict(S, d_ms, acc, tt=t_target, loads=LOADS, overlap=0.0):
    """overlap: fraction of decode time hidden under prefill at loads where prefill dominates (mixed batches)."""
    pts = {}
    for c in loads:
        C = O / acc(c)
        dec = C * (tt(c) + d_ms) / 1e3
        pre = c * S
        T = pre + dec * (1 - overlap * min(1.0, pre / max(dec, 1e-9)) if c > 1 else 1)
        pts[c] = (O / T, c * N / (8 * T))
    return pts


if __name__ == "__main__":
    print(f"N = {N} presented tokens, O = {O} output tokens per conversation, N/O = {N / O:.1f}")
    for c, (speed, tput, acc) in OURS.items():
        print(f"c{c}: T = {O / speed:6.1f} s, c*N/(8T) = {c * N / (8 * O / speed):7.0f} vs measured {tput}")
    S, d, rows = calibrate()
    print(f"\ncalibrated: S = {S:.2f} s serial prefill per conversation, cycle overhead d = {d:.1f} ms")
    base = predict(S, d, lambda c: OURS[c][2])
    for c in LOADS:
        T = O / OURS[c][0]
        Tm = O / base[c][0]
        print(f"  c{c}: T meas {T:6.1f}  model {Tm:6.1f}  prefill share {c * S / Tm:5.1%}")
    sc, r = score(base)
    print(f"model score {sc:.3f} (measured 1.447)  " + " ".join(f"c{c} {v:.3f}" for c, v in r.items()))
