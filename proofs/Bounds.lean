/-
Checked bounds of the serving score model (tools/score_model/model.py), calibrated on run 200f9134.
Times in centiseconds per conversation: T = P + D, P = c * S (serial prefill work), D = decode.
  c1 : T 1569, P  637, D  946      c4 : T 3768, P  2549, D 1112
  c16: T 11721, P 10198, D 1687    c32: T 22520, P 20396, D 2055
Speedups are scaled by 100 (p = 300 means x3). Only linear integer arithmetic: `omega` checks every case.
-/

-- 1. Decode alone cannot move the high loads: whatever the new decode time D' >= 0,
--    the load's time stays >= P, so the speedup is < 1.11 at c32 and < 1.15 at c16.
theorem decode_only_c32 (D' : Nat) : 100 * 22520 < 111 * (20396 + D') := by omega
theorem decode_only_c16 (D' : Nat) : 100 * 11721 < 115 * (10198 + D') := by omega

-- 2. Reaching x3.83 at c32 from x1.42 needs a time speedup of x2.70 at c32. With decode unchanged,
--    a prefill speedup p <= x3.24 is not enough:  100*T*p < 270*(100*P + D*p).
theorem prefill_needed_c32 (p : Nat) (h : p ≤ 324) :
    100 * 22520 * p < 270 * (100 * 20396 + 2055 * p) := by omega

-- 3. ... and x3.30 is enough (decode unchanged).
theorem prefill_enough_c32 : 100 * 22520 * 330 ≥ 270 * (100 * 20396 + 2055 * 330) := by decide

-- 4. With decode halved (acceptance x2 or faster verify), x2.70 at c32 still needs prefill >= x2.79
--    (Lean refuted the first version, which claimed > x3.0: x2.79 is the exact integer threshold).
theorem prefill_needed_c32_dec2 (p : Nat) (h : p ≤ 278) :
    100 * 22520 * p < 270 * (100 * 20396 + 1028 * p) := by omega
theorem prefill_enough_c32_dec2 : 100 * 22520 * 279 ≥ 270 * (100 * 20396 + 1028 * 279) := by decide

-- 5. At c1 decode dominates: prefill alone, even infinitely fast, gives at most x1.66 of time at c1
--    (the frontier then reads the stock c1 point further along our curve, which the score model adds).
theorem prefill_only_c1 (P' : Nat) : 100 * 1569 ≤ 166 * (946 + P') := by omega
