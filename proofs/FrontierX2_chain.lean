import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith

/-!
# The chain from the judge's log-log frontier to score ≥ 2, with every model input as a hypothesis

`FrontierX2.lean` proves `interp_ge_left` but no theorem applies it, and its numbers are literals inside the
statements. This file closes the chain:

  judge's frontier (log-log interpolation, clamped at our slowest load)
    → each ratio ≥ (throughput of our slowest load still faster than stock) / stock's throughput   [proved]
    → score ^ 4 ≥ product of those four bounds                                                     [proved]
    → score ≥ 2 when that product is ≥ 16                                                          [proved]

`interp_ge_left` is restated here word for word: a standalone file cannot import `FrontierX2.lean`.

What stays ASSUMED (hypotheses of the theorems, never proved):
* the judge's frontier is `frontier` below (reproduced within 0.75 % on five scored runs, once excluded rungs are
  dropped; the clamp has only been observed for stock's c32 point);
* no rung is excluded by the TTFT rule;
* the score is the geometric mean of the four ratios (`hdef`);
* our four points after the plan, `(x_c, y_c)`: these are OUTPUTS OF THE PYTHON TIME MODEL (`model.py`,
  `portfolio_mc.evaluate`), i.e. the time model and every brick's effect;
* stock's four points `(s_c, z_c)`: run 57's frontier points.
-/

namespace FrontierChain

/-- `FrontierX2.interp_ge_left`, restated: log-log interpolation never falls below the faster endpoint's
throughput. -/
theorem interp_ge_left (y1 y2 t : ℝ) (h1 : 0 < y1) (h12 : y1 ≤ y2) (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    y1 ≤ y1 ^ (1 - t) * y2 ^ t := by
  have hsplit : y1 = y1 ^ (1 - t) * y1 ^ t := by
    rw [← Real.rpow_add h1]; simp
  have hle : y1 ^ t ≤ y2 ^ t := Real.rpow_le_rpow h1.le h12 ht0
  have hnn : 0 ≤ y1 ^ (1 - t) := Real.rpow_nonneg h1.le _
  calc y1 = y1 ^ (1 - t) * y1 ^ t := hsplit
    _ ≤ y1 ^ (1 - t) * y2 ^ t := mul_le_mul_of_nonneg_left hle hnn

/-- Interpolation weight of stock's speed `s` between our fast point (speed `x1`) and slow point (speed `x2`),
in log speed. -/
noncomputable def weight (x1 x2 s : ℝ) : ℝ :=
  (Real.log x1 - Real.log s) / (Real.log x1 - Real.log x2)

/-- The weight is in [0, 1] when `x2 ≤ s ≤ x1`: this is derived, not assumed. -/
theorem weight_mem (x1 x2 s : ℝ) (hx2 : 0 < x2) (h21 : x2 < x1) (hs2 : x2 ≤ s) (hs1 : s ≤ x1) :
    0 ≤ weight x1 x2 s ∧ weight x1 x2 s ≤ 1 := by
  have hs : 0 < s := lt_of_lt_of_le hx2 hs2
  have hden : 0 < Real.log x1 - Real.log x2 := sub_pos.mpr (Real.log_lt_log hx2 h21)
  have h1 : Real.log s ≤ Real.log x1 := Real.log_le_log hs hs1
  have h2 : Real.log x2 ≤ Real.log s := Real.log_le_log hx2 hs2
  unfold weight
  constructor
  · exact div_nonneg (by linarith) hden.le
  · rw [div_le_one hden]; linarith

/-- Log-log interpolation of throughput between (x1, y1) and (x2, y2), read at speed `s`. -/
noncomputable def loglog (x1 y1 x2 y2 s : ℝ) : ℝ :=
  y1 ^ (1 - weight x1 x2 s) * y2 ^ weight x1 x2 s

/-- `interp_ge_left` applied: between two of our loads, the interpolated throughput is at least the faster
load's throughput. -/
theorem loglog_ge_left (x1 y1 x2 y2 s : ℝ) (hx2 : 0 < x2) (h21 : x2 < x1) (hs2 : x2 ≤ s) (hs1 : s ≤ x1)
    (hy1 : 0 < y1) (hy : y1 ≤ y2) : y1 ≤ loglog x1 y1 x2 y2 s := by
  obtain ⟨h0, h1⟩ := weight_mem x1 x2 s hx2 h21 hs2 hs1
  unfold loglog
  exact interp_ge_left y1 y2 (weight x1 x2 s) hy1 hy h0 h1

/-- The judge's frontier over our four loads c1, c4, c16, c32 (speeds x1 > x4 > x16 > x32), read at a stock
speed `s`: clamped at our c32 below `x32`, log-log interpolated between neighbours above. (Above `x1` the value
is not used by the theorems below.) -/
noncomputable def frontier (x1 y1 x4 y4 x16 y16 x32 y32 s : ℝ) : ℝ :=
  if s ≤ x32 then y32
  else if s ≤ x16 then loglog x16 y16 x32 y32 s
  else if s ≤ x4 then loglog x4 y4 x16 y16 s
  else if s ≤ x1 then loglog x1 y1 x4 y4 s
  else y1

/-- Stock slower than our c32: the frontier is our c32 throughput. -/
theorem frontier_clamp (x1 y1 x4 y4 x16 y16 x32 y32 s : ℝ) (h : s ≤ x32) :
    frontier x1 y1 x4 y4 x16 y16 x32 y32 s = y32 := by
  unfold frontier
  rw [if_pos h]

/-- Stock's speed between our c4 and our c1: the frontier is at least our c1 throughput. -/
theorem frontier_ge_c1 (x1 y1 x4 y4 x16 y16 x32 y32 s : ℝ)
    (hx32 : 0 < x32) (hx3216 : x32 < x16) (hx164 : x16 < x4) (hx41 : x4 < x1)
    (hy1 : 0 < y1) (hy14 : y1 ≤ y4) (hlo : x4 < s) (hhi : s ≤ x1) :
    y1 ≤ frontier x1 y1 x4 y4 x16 y16 x32 y32 s := by
  have n1 : ¬ s ≤ x32 := not_le.mpr (by linarith)
  have n2 : ¬ s ≤ x16 := not_le.mpr (by linarith)
  have n3 : ¬ s ≤ x4 := not_le.mpr hlo
  unfold frontier
  rw [if_neg n1, if_neg n2, if_neg n3, if_pos hhi]
  exact loglog_ge_left x1 y1 x4 y4 s (by linarith) hx41 hlo.le hhi hy1 hy14

/-- Stock's speed between our c16 and our c4: the frontier is at least our c4 throughput. -/
theorem frontier_ge_c4 (x1 y1 x4 y4 x16 y16 x32 y32 s : ℝ)
    (hx32 : 0 < x32) (hx3216 : x32 < x16) (hx164 : x16 < x4)
    (hy4 : 0 < y4) (hy416 : y4 ≤ y16) (hlo : x16 < s) (hhi : s ≤ x4) :
    y4 ≤ frontier x1 y1 x4 y4 x16 y16 x32 y32 s := by
  have n1 : ¬ s ≤ x32 := not_le.mpr (by linarith)
  have n2 : ¬ s ≤ x16 := not_le.mpr hlo
  unfold frontier
  rw [if_neg n1, if_neg n2, if_pos hhi]
  exact loglog_ge_left x4 y4 x16 y16 s (by linarith) hx164 hlo.le hhi hy4 hy416

/-- Fourth root step. -/
theorem two_le_of_pow4 (x : ℝ) (hx : 0 ≤ x) (h : 16 ≤ x ^ 4) : 2 ≤ x := by
  by_contra hc
  push Not at hc
  have h2 : x ^ 2 < 4 := by nlinarith
  nlinarith [sq_nonneg (x ^ 2)]

/-- A product of four lower bounds is a lower bound of the product. -/
theorem prod4 (b1 b2 b3 b4 r1 r2 r3 r4 : ℝ) (p1 : 0 ≤ b1) (p2 : 0 ≤ b2) (p3 : 0 ≤ b3) (p4 : 0 ≤ b4)
    (e1 : b1 ≤ r1) (e2 : b2 ≤ r2) (e3 : b3 ≤ r3) (e4 : b4 ≤ r4) :
    b1 * b2 * b3 * b4 ≤ r1 * r2 * r3 * r4 := by
  have a2 : b1 * b2 ≤ r1 * r2 := mul_le_mul e1 e2 p2 (le_trans p1 e1)
  have a3 : b1 * b2 * b3 ≤ r1 * r2 * r3 := mul_le_mul a2 e3 p3 (le_trans (mul_nonneg p1 p2) a2)
  exact mul_le_mul a3 e4 p4 (le_trans (mul_nonneg (mul_nonneg p1 p2) p3) a3)

/-- **The chain.** Our points `(x_c, y_c)`, stock's points `(s_c, z_c)`, all as hypotheses. If
* our speeds decrease and our throughputs do not decrease with the load,
* stock's c1 speed lies between our c4 and c1, stock's c4 speed between our c16 and c4, and stock's c16 and c32
  speeds are below our c32 (clamp),
* the score is the geometric mean of the four frontier ratios,
* the product of the four endpoint bounds is ≥ 16,
then the score is ≥ 2. The interpolation itself is never evaluated: `interp_ge_left` bounds it. -/
theorem score_ge_two_of_frontier
    (x1 y1 x4 y4 x16 y16 x32 y32 s1 z1 s4 z4 s16 z16 s32 z32 score : ℝ)
    (hx32 : 0 < x32) (hx3216 : x32 < x16) (hx164 : x16 < x4) (hx41 : x4 < x1)
    (hy1 : 0 < y1) (hy14 : y1 ≤ y4) (hy416 : y4 ≤ y16) (hy1632 : y16 ≤ y32)
    (hz1 : 0 < z1) (hz4 : 0 < z4) (hz16 : 0 < z16) (hz32 : 0 < z32)
    (h1lo : x4 < s1) (h1hi : s1 ≤ x1) (h4lo : x16 < s4) (h4hi : s4 ≤ x4)
    (h16 : s16 ≤ x32) (h32 : s32 ≤ x32)
    (hscore : 0 ≤ score)
    (hdef : score ^ 4 =
      (frontier x1 y1 x4 y4 x16 y16 x32 y32 s1 / z1) * (frontier x1 y1 x4 y4 x16 y16 x32 y32 s4 / z4) *
      (frontier x1 y1 x4 y4 x16 y16 x32 y32 s16 / z16) * (frontier x1 y1 x4 y4 x16 y16 x32 y32 s32 / z32))
    (hprod : 16 ≤ (y1 / z1) * (y4 / z4) * (y32 / z16) * (y32 / z32)) : 2 ≤ score := by
  have hy4 : 0 < y4 := lt_of_lt_of_le hy1 hy14
  have hy32 : 0 < y32 := lt_of_lt_of_le (lt_of_lt_of_le hy4 hy416) hy1632
  have e1 : y1 / z1 ≤ frontier x1 y1 x4 y4 x16 y16 x32 y32 s1 / z1 :=
    div_le_div_of_nonneg_right
      (frontier_ge_c1 x1 y1 x4 y4 x16 y16 x32 y32 s1 hx32 hx3216 hx164 hx41 hy1 hy14 h1lo h1hi) hz1.le
  have e4 : y4 / z4 ≤ frontier x1 y1 x4 y4 x16 y16 x32 y32 s4 / z4 :=
    div_le_div_of_nonneg_right
      (frontier_ge_c4 x1 y1 x4 y4 x16 y16 x32 y32 s4 hx32 hx3216 hx164 hy4 hy416 h4lo h4hi) hz4.le
  have e16 : y32 / z16 ≤ frontier x1 y1 x4 y4 x16 y16 x32 y32 s16 / z16 := by
    rw [frontier_clamp x1 y1 x4 y4 x16 y16 x32 y32 s16 h16]
  have e32 : y32 / z32 ≤ frontier x1 y1 x4 y4 x16 y16 x32 y32 s32 / z32 := by
    rw [frontier_clamp x1 y1 x4 y4 x16 y16 x32 y32 s32 h32]
  apply two_le_of_pow4 score hscore
  rw [hdef]
  exact le_trans hprod
    (prod4 _ _ _ _ _ _ _ _ (div_nonneg hy1.le hz1.le) (div_nonneg hy4.le hz4.le)
      (div_nonneg hy32.le hz16.le) (div_nonneg hy32.le hz32.le) e1 e4 e16 e32)

/-- Plan D (first turn x1.5, later turns x1.6, decode x1.35). The model's points and run 57's stock points are
hypotheses; only their consequences are computed here. -/
theorem planD_score_ge_two
    (x1 y1 x4 y4 x16 y16 x32 y32 s1 z1 s4 z4 s16 z16 s32 z32 score : ℝ)
    (model_c1 : x1 = 255.95 ∧ y1 = 11619) (model_c4 : x4 = 114.88 ∧ y4 = 20470)
    (model_c16 : x16 = 36.15 ∧ y16 = 25697) (model_c32 : x32 = 19.26 ∧ y32 = 27180)
    (stock_c1 : s1 = 140.9 ∧ z1 = 6472.3) (stock_c4 : s4 = 56.6 ∧ z4 = 9949.4)
    (stock_c16 : s16 = 17.3 ∧ z16 = 12286.4) (stock_c32 : s32 = 9.0 ∧ z32 = 12653.2)
    (hscore : 0 ≤ score)
    (hdef : score ^ 4 =
      (frontier x1 y1 x4 y4 x16 y16 x32 y32 s1 / z1) * (frontier x1 y1 x4 y4 x16 y16 x32 y32 s4 / z4) *
      (frontier x1 y1 x4 y4 x16 y16 x32 y32 s16 / z16) * (frontier x1 y1 x4 y4 x16 y16 x32 y32 s32 / z32)) :
    2 ≤ score := by
  obtain ⟨rfl, rfl⟩ := model_c1
  obtain ⟨rfl, rfl⟩ := model_c4
  obtain ⟨rfl, rfl⟩ := model_c16
  obtain ⟨rfl, rfl⟩ := model_c32
  obtain ⟨rfl, rfl⟩ := stock_c1
  obtain ⟨rfl, rfl⟩ := stock_c4
  obtain ⟨rfl, rfl⟩ := stock_c16
  obtain ⟨rfl, rfl⟩ := stock_c32
  exact score_ge_two_of_frontier _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ score
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) hscore hdef (by norm_num)

/-- The central prefill program of `PrefillProgram.lean` (first turn x1.57, later turns x2.47, decode unchanged),
same chain. -/
theorem central_score_ge_two
    (x1 y1 x4 y4 x16 y16 x32 y32 s1 z1 s4 z4 s16 z16 s32 z32 score : ℝ)
    (model_c1 : x1 = 219.16 ∧ y1 = 9949) (model_c4 : x4 = 112.3 ∧ y4 = 20010)
    (model_c16 : x16 = 38.52 ∧ y16 = 27383) (model_c32 : x32 = 21.14 ∧ y32 = 29825)
    (stock_c1 : s1 = 140.9 ∧ z1 = 6472.3) (stock_c4 : s4 = 56.6 ∧ z4 = 9949.4)
    (stock_c16 : s16 = 17.3 ∧ z16 = 12286.4) (stock_c32 : s32 = 9.0 ∧ z32 = 12653.2)
    (hscore : 0 ≤ score)
    (hdef : score ^ 4 =
      (frontier x1 y1 x4 y4 x16 y16 x32 y32 s1 / z1) * (frontier x1 y1 x4 y4 x16 y16 x32 y32 s4 / z4) *
      (frontier x1 y1 x4 y4 x16 y16 x32 y32 s16 / z16) * (frontier x1 y1 x4 y4 x16 y16 x32 y32 s32 / z32)) :
    2 ≤ score := by
  obtain ⟨rfl, rfl⟩ := model_c1
  obtain ⟨rfl, rfl⟩ := model_c4
  obtain ⟨rfl, rfl⟩ := model_c16
  obtain ⟨rfl, rfl⟩ := model_c32
  obtain ⟨rfl, rfl⟩ := stock_c1
  obtain ⟨rfl, rfl⟩ := stock_c4
  obtain ⟨rfl, rfl⟩ := stock_c16
  obtain ⟨rfl, rfl⟩ := stock_c32
  exact score_ge_two_of_frontier _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ score
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) hscore hdef (by norm_num)

#print axioms interp_ge_left
#print axioms score_ge_two_of_frontier
#print axioms planD_score_ge_two
#print axioms central_score_ge_two

end FrontierChain
