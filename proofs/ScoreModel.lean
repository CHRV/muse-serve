import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.GCongr

/-!
# Bounds of the serving score model (tools/score_model/model.py), general over the reals

Per load c, a conversation's node time is `T = P + D` (+ residual), with `P = c * S` the serial prefill work and
`D` the decode time. A change divides prefill by `p` and decode by `q`. Calibrated on run 200f9134 (seconds):
c32: T = 225.20, P = 203.96, D = 20.55 ; c1: T = 15.69, P = 6.37, D = 9.46.
-/

namespace ScoreModel

/-- Decode alone (prefill unchanged) cannot give a time speedup above `(P + D) / P`, whatever `q`. -/
theorem decode_only_bound (P D q : ℝ) (hP : 0 < P) (hD : 0 ≤ D) (hq : 0 < q) :
    (P + D) / (P + D / q) ≤ (P + D) / P := by
  have hDq : 0 ≤ D / q := div_nonneg hD hq.le
  have hnum : 0 ≤ P + D := by linarith
  exact div_le_div_of_nonneg_left hnum hP (by linarith)

/-- Prefill alone (decode unchanged) cannot give a time speedup above `(P + D) / D`, whatever `p`. -/
theorem prefill_only_bound (P D p : ℝ) (hP : 0 ≤ P) (hD : 0 < D) (hp : 0 < p) :
    (P + D) / (P / p + D) ≤ (P + D) / D := by
  have hPp : 0 ≤ P / p := div_nonneg hP hp.le
  have hnum : 0 ≤ P + D := by linarith
  exact div_le_div_of_nonneg_left hnum hD (by linarith)

/-- To speed a load of time `T` up by `F` with new decode time `D'`, the prefill speedup must be at least
`F * P / (T - F * D')`. -/
theorem prefill_needed (T P D' p F : ℝ) (hp : 0 < p) (hgap : 0 < T - F * D')
    (h : F * (P / p + D') ≤ T) : F * P / (T - F * D') ≤ p := by
  rw [div_le_iff₀ hgap]
  have h2 : F * (P / p) ≤ T - F * D' := by nlinarith
  have h3 : F * (P / p) * p = F * P := by field_simp
  have h4 := mul_le_mul_of_nonneg_right h2 hp.le
  rw [h3] at h4
  linarith

/-- ... and that prefill speedup is enough. -/
theorem prefill_enough (T P D' p F : ℝ) (hp : 0 < p) (hgap : 0 < T - F * D')
    (h : F * P / (T - F * D') ≤ p) : F * (P / p + D') ≤ T := by
  rw [div_le_iff₀ hgap] at h
  have h3 : F * (P / p) * p = F * P := by field_simp
  have h5 : F * (P / p) ≤ T - F * D' := by
    by_contra hc
    push Not at hc
    have := mul_lt_mul_of_pos_right hc hp
    rw [h3] at this
    linarith
  linarith

/-- c32: from 1.42 to 3.83 (an external figure) is a time speedup of 2.70. Decode unchanged: prefill must be > x3.24. -/
theorem c32_decode_unchanged : (3.24 : ℝ) < 2.7 * 203.96 / (225.20 - 2.7 * 20.55) := by norm_num

/-- c32 with decode halved: prefill must still be > x2.78. -/
theorem c32_decode_halved : (2.78 : ℝ) < 2.7 * 203.96 / (225.20 - 2.7 * (20.55 / 2)) := by norm_num

/-- c32: decode alone, even free, gives at most x1.11 of time. -/
theorem c32_decode_alone : (225.20 : ℝ) / 203.96 < 1.11 := by norm_num

/-- c1: prefill alone, even free, gives at most x1.66 of time (the frontier then amplifies the score at c1). -/
theorem c1_prefill_alone : (15.69 : ℝ) / 9.46 < 1.66 := by norm_num

end ScoreModel
