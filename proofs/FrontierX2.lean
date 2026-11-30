import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith

/-!
# x2 with the judge's frontier interpolation (amplification included)

The judge reads our curve at stock's per-user speed `s` by log-log interpolation between two of our loads
(fast point (x1, y1), slower point (x2, y2), y1 ≤ y2): value `y1 ^ (1 - t) * y2 ^ t` with `t ∈ [0, 1]`
(a fit of this interpolation reproduces run 57 within 0.5 %). Beyond our slowest load it is clamped to it.
Lemma: that value is ≥ y1, i.e. ≥ the throughput of our slowest load still faster than stock.

Plan D (model `tools/score_model/model.py`, components calibrated on run 200f9134): first turn x1.5, later turns x1.6,
decode x1.35 gives our points (speed tok/s/user, throughput tok/s/GPU):
  c1 (255.95, 11619)  c4 (114.88, 20470)  c16 (36.15, 25697)  c32 (19.26, 27180)
Stock (run 57 frontier): c1 (140.9, 6472.3)  c4 (56.6, 9949.4)  c16 (17.3, 12286.4)  c32 (9.0, 12653.2).
-/

namespace FrontierX2

/-- Log-log interpolation never falls below the faster endpoint's throughput. -/
theorem interp_ge_left (y1 y2 t : ℝ) (h1 : 0 < y1) (h12 : y1 ≤ y2) (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    y1 ≤ y1 ^ (1 - t) * y2 ^ t := by
  have hsplit : y1 = y1 ^ (1 - t) * y1 ^ t := by
    rw [← Real.rpow_add h1]; simp
  have hle : y1 ^ t ≤ y2 ^ t := Real.rpow_le_rpow h1.le h12 ht0
  have hnn : 0 ≤ y1 ^ (1 - t) := Real.rpow_nonneg h1.le _
  calc y1 = y1 ^ (1 - t) * y1 ^ t := hsplit
    _ ≤ y1 ^ (1 - t) * y2 ^ t := mul_le_mul_of_nonneg_left hle hnn

/-- Plan D: at each stock point, our slowest load still faster than stock is the one used below
(c1 → our c1, c4 → our c4, c16 → our c32, c32 → clamp at our c32). -/
theorem planD_speeds : (140.9 : ℝ) ≤ 255.95 ∧ (56.6 : ℝ) ≤ 114.88 ∧ (17.3 : ℝ) ≤ 19.26 ∧ (9.0 : ℝ) ≤ 19.26 := by
  norm_num

/-- Plan D: the product of the four lower-bound ratios is ≥ 16, so the geometric mean (score) is ≥ 2. -/
theorem planD_product :
    (16 : ℝ) ≤ (11619 / 6472.3) * (20470 / 9949.4) * (27180 / 12286.4) * (27180 / 12653.2) := by
  norm_num

/-- Fourth root step: score ^ 4 = product of ratios ≥ 16 ⇒ score ≥ 2. -/
theorem two_le_of_pow4 (x : ℝ) (hx : 0 ≤ x) (h : 16 ≤ x ^ 4) : 2 ≤ x := by
  by_contra hc
  push Not at hc
  have h2 : x ^ 2 < 4 := by nlinarith
  nlinarith [sq_nonneg (x ^ 2)]

/-- Assembling: ratios r_i ≥ lower bounds b_i ≥ 0 with b1 b2 b3 b4 ≥ 16 and score^4 = r1 r2 r3 r4 ⇒ score ≥ 2. -/
theorem score_ge_two (s r1 r2 r3 r4 b1 b2 b3 b4 : ℝ) (hs : 0 ≤ s) (hdef : s ^ 4 = r1 * r2 * r3 * r4)
    (p1 : 0 ≤ b1) (p2 : 0 ≤ b2) (p3 : 0 ≤ b3) (p4 : 0 ≤ b4)
    (e1 : b1 ≤ r1) (e2 : b2 ≤ r2) (e3 : b3 ≤ r3) (e4 : b4 ≤ r4) (hb : 16 ≤ b1 * b2 * b3 * b4) : 2 ≤ s := by
  apply two_le_of_pow4 s hs
  have a2 : b1 * b2 ≤ r1 * r2 := mul_le_mul e1 e2 p2 (le_trans p1 e1)
  have a3 : b1 * b2 * b3 ≤ r1 * r2 * r3 := mul_le_mul a2 e3 p3 (by nlinarith)
  have a4 : b1 * b2 * b3 * b4 ≤ r1 * r2 * r3 * r4 := mul_le_mul a3 e4 p4 (by nlinarith)
  linarith

end FrontierX2
