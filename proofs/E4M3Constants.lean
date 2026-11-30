/-
  Certificate of the FP32 constants of the E4M3 exp2 rounding (THR2, see E4M3Exp2.lean and NOTES.md).

  For each threshold t (an FP32 value) and its FP32 predecessor p, the real threshold log2(mid) lies in (p, t):
    2^p < mid < 2^t   (S0: 2^p = mid exactly, the tie x = -10, sent to 0 by round-to-nearest-even).
  Thresholds are stated after an exact integer shift s, f = t + s ∈ [0, 1), mid' = mid * 2^s.
  Method: 2^f = exp(log 2 * f); log 2 is bracketed by LO < log 2 < HI (proved below from the exp series), exp by the
  13-term Taylor bound `Real.exp_bound` (error < 2e-12 here); the closing rational inequalities are decided by norm_num.
  Smallest relative margin to certify: 8e-10 (R7, T0); bracket and series cost ~1e-10.
-/
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.Complex.Exponential
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

open Real Finset

noncomputable def S13 (x : ℝ) : ℝ := ∑ m ∈ range 13, x ^ m / m.factorial

/-- Taylor bracket of exp on [0, 1], 13 terms. -/
lemma exp_lo (x : ℝ) (h0 : 0 ≤ x) (h1 : x ≤ 1) : S13 x - x ^ 13 * (14 / (13 * 6227020800)) ≤ exp x := by
  have h := Real.exp_bound (x := x) (by rw [abs_of_nonneg h0]; exact h1) (n := 13) (by norm_num)
  rw [abs_of_nonneg h0] at h
  have h' := (abs_sub_le_iff.1 h).2
  simp only [S13]
  norm_num [Nat.factorial] at h' ⊢
  linarith

lemma exp_hi (x : ℝ) (h0 : 0 ≤ x) (h1 : x ≤ 1) : exp x ≤ S13 x + x ^ 13 * (14 / (13 * 6227020800)) := by
  have h := Real.exp_bound (x := x) (by rw [abs_of_nonneg h0]; exact h1) (n := 13) (by norm_num)
  rw [abs_of_nonneg h0] at h
  have h' := (abs_sub_le_iff.1 h).1
  simp only [S13]
  norm_num [Nat.factorial] at h' ⊢
  linarith

noncomputable def LO : ℝ := 287209 / 414355 - 1 / 10 ^ 10
noncomputable def HI : ℝ := 287209 / 414355 + 1 / 10 ^ 10

theorem log_two_gt : LO < log 2 := by
  rw [Real.lt_log_iff_exp_lt (by norm_num)]
  calc exp LO ≤ S13 LO + LO ^ 13 * (14 / (13 * 6227020800)) := exp_hi LO (by norm_num [LO]) (by norm_num [LO])
    _ < 2 := by norm_num [S13, LO, Finset.sum_range_succ, Nat.factorial]

theorem log_two_lt : log 2 < HI := by
  rw [Real.log_lt_iff_lt_exp (by norm_num)]
  calc (2:ℝ) < S13 HI - HI ^ 13 * (14 / (13 * 6227020800)) := by
        norm_num [S13, HI, Finset.sum_range_succ, Nat.factorial]
    _ ≤ exp HI := exp_lo HI (by norm_num [HI]) (by norm_num [HI])

/-- r < 2^f, certified by the lower bracket at LO * f. -/
lemma gt_of (f r : ℝ) (hf0 : 0 ≤ f) (hf1 : f ≤ 1)
    (h : r < S13 (LO * f) - (LO * f) ^ 13 * (14 / (13 * 6227020800))) : r < (2:ℝ) ^ f := by
  rw [Real.rpow_def_of_pos (by norm_num)]
  have hlo : (0:ℝ) ≤ LO * f := mul_nonneg (by norm_num [LO]) hf0
  have hle : LO * f ≤ 1 := by
    have : LO ≤ 1 := by norm_num [LO]
    nlinarith
  calc r < _ := h
    _ ≤ exp (LO * f) := exp_lo _ hlo hle
    _ ≤ exp (log 2 * f) := by
      apply Real.exp_le_exp.mpr
      exact mul_le_mul_of_nonneg_right log_two_gt.le hf0

/-- 2^p < r, certified by the upper bracket at HI * p. -/
lemma lt_of (p r : ℝ) (hp0 : 0 ≤ p) (hp1 : p ≤ 1)
    (h : S13 (HI * p) + (HI * p) ^ 13 * (14 / (13 * 6227020800)) < r) : (2:ℝ) ^ p < r := by
  rw [Real.rpow_def_of_pos (by norm_num)]
  have hhi : (0:ℝ) ≤ HI * p := mul_nonneg (by norm_num [HI]) hp0
  have hle : HI * p ≤ 1 := by
    have : HI ≤ 1 := by norm_num [HI]
    nlinarith
  calc exp (log 2 * p) ≤ exp (HI * p) := by
        apply Real.exp_le_exp.mpr
        exact mul_le_mul_of_nonneg_right log_two_lt.le hp0
    _ ≤ _ := exp_hi _ hhi hle
    _ < r := h

macro "cert" : tactic => `(tactic| norm_num [S13, LO, HI, Finset.sum_range_succ, Nat.factorial])

/-- T0 = 1467383 / 2^24, predecessor 11739063 / 2^27, mid 17/16. -/
theorem T0_ok : (2:ℝ) ^ ((11739063:ℝ) / 134217728) < 17 / 16 ∧ (17:ℝ) / 16 < (2:ℝ) ^ ((1467383:ℝ) / 16777216) :=
  ⟨lt_of _ _ (by norm_num) (by norm_num) (by cert), gt_of _ _ (by norm_num) (by norm_num) (by cert)⟩

/-- Shift: r < 2^(t + s) gives r / 2^s < 2^t; 2^(t + s) < r gives 2^t < r / 2^s (s natural, exact). -/
lemma shift_gt (t f r : ℝ) (s : ℕ) (hf : t + s = f) (h : r < (2:ℝ) ^ f) : r / 2 ^ s < (2:ℝ) ^ t := by
  rw [← hf, Real.rpow_add (by norm_num), Real.rpow_natCast] at h
  rw [div_lt_iff₀ (by positivity)]
  linarith

lemma shift_lt (t f r : ℝ) (s : ℕ) (hf : t + s = f) (h : (2:ℝ) ^ f < r) : (2:ℝ) ^ t < r / 2 ^ s := by
  rw [← hf, Real.rpow_add (by norm_num), Real.rpow_natCast] at h
  rw [lt_div_iff₀ (by positivity)]
  linarith

/-- T1, mantissa threshold of f = x - floor x: t = 8319067/33554432, predecessor 16638133/67108864, midpoint 19/16. -/
theorem T1_ok : (2:ℝ) ^ ((16638133:ℝ) / 67108864) < ((19:ℝ) / 16) ∧ ((19:ℝ) / 16) < (2:ℝ) ^ ((8319067:ℝ) / 33554432) :=
  ⟨lt_of _ _ (by norm_num) (by norm_num) (by cert), gt_of _ _ (by norm_num) (by norm_num) (by cert)⟩

/-- T2, mantissa threshold of f = x - floor x: t = 13163989/33554432, predecessor 3290997/8388608, midpoint 21/16. -/
theorem T2_ok : (2:ℝ) ^ ((3290997:ℝ) / 8388608) < ((21:ℝ) / 16) ∧ ((21:ℝ) / 16) < (2:ℝ) ^ ((13163989:ℝ) / 33554432) :=
  ⟨lt_of _ _ (by norm_num) (by norm_num) (by cert), gt_of _ _ (by norm_num) (by norm_num) (by cert)⟩

/-- T3, mantissa threshold of f = x - floor x: t = 8783913/16777216, predecessor 1097989/2097152, midpoint 23/16. -/
theorem T3_ok : (2:ℝ) ^ ((1097989:ℝ) / 2097152) < ((23:ℝ) / 16) ∧ ((23:ℝ) / 16) < (2:ℝ) ^ ((8783913:ℝ) / 16777216) :=
  ⟨lt_of _ _ (by norm_num) (by norm_num) (by cert), gt_of _ _ (by norm_num) (by norm_num) (by cert)⟩

/-- T4, mantissa threshold of f = x - floor x: t = 10802115/16777216, predecessor 5401057/8388608, midpoint 25/16. -/
theorem T4_ok : (2:ℝ) ^ ((5401057:ℝ) / 8388608) < ((25:ℝ) / 16) ∧ ((25:ℝ) / 16) < (2:ℝ) ^ ((10802115:ℝ) / 16777216) :=
  ⟨lt_of _ _ (by norm_num) (by norm_num) (by cert), gt_of _ _ (by norm_num) (by norm_num) (by cert)⟩

/-- T5, mantissa threshold of f = x - floor x: t = 12664911/16777216, predecessor 6332455/8388608, midpoint 27/16. -/
theorem T5_ok : (2:ℝ) ^ ((6332455:ℝ) / 8388608) < ((27:ℝ) / 16) ∧ ((27:ℝ) / 16) < (2:ℝ) ^ ((12664911:ℝ) / 16777216) :=
  ⟨lt_of _ _ (by norm_num) (by norm_num) (by cert), gt_of _ _ (by norm_num) (by norm_num) (by cert)⟩

/-- T6, mantissa threshold of f = x - floor x: t = 14394533/16777216, predecessor 3598633/4194304, midpoint 29/16. -/
theorem T6_ok : (2:ℝ) ^ ((3598633:ℝ) / 4194304) < ((29:ℝ) / 16) ∧ ((29:ℝ) / 16) < (2:ℝ) ^ ((14394533:ℝ) / 16777216) :=
  ⟨lt_of _ _ (by norm_num) (by norm_num) (by cert), gt_of _ _ (by norm_num) (by norm_num) (by cert)⟩

/-- T7, mantissa threshold of f = x - floor x: t = 8004379/8388608, predecessor 16008757/16777216, midpoint 31/16. -/
theorem T7_ok : (2:ℝ) ^ ((16008757:ℝ) / 16777216) < ((31:ℝ) / 16) ∧ ((31:ℝ) / 16) < (2:ℝ) ^ ((8004379:ℝ) / 8388608) :=
  ⟨lt_of _ _ (by norm_num) (by norm_num) (by cert), gt_of _ _ (by norm_num) (by norm_num) (by cert)⟩

/-- R3, x-domain threshold on [-0.5, 0) (mid 23/16 of binade n = -1): t = -15986607/33554432, predecessor -999163/2097152, midpoint 23/32 (certified at shift 2^1: f = t + 1). -/
theorem R3_ok : (2:ℝ) ^ ((-999163:ℝ) / 2097152) < ((23:ℝ) / 16) / 2 ^ 1 ∧ ((23:ℝ) / 16) / 2 ^ 1 < (2:ℝ) ^ ((-15986607:ℝ) / 33554432) :=
  ⟨shift_lt _ ((1097989:ℝ) / 2097152) _ 1 (by norm_num) (lt_of _ _ (by norm_num) (by norm_num) (by cert)),
   shift_gt _ ((17567825:ℝ) / 33554432) _ 1 (by norm_num) (gt_of _ _ (by norm_num) (by norm_num) (by cert))⟩

/-- R4, x-domain threshold on [-0.5, 0) (mid 25/16 of binade n = -1): t = -11950203/33554432, predecessor -2987551/8388608, midpoint 25/32 (certified at shift 2^1: f = t + 1). -/
theorem R4_ok : (2:ℝ) ^ ((-2987551:ℝ) / 8388608) < ((25:ℝ) / 16) / 2 ^ 1 ∧ ((25:ℝ) / 16) / 2 ^ 1 < (2:ℝ) ^ ((-11950203:ℝ) / 33554432) :=
  ⟨shift_lt _ ((5401057:ℝ) / 8388608) _ 1 (by norm_num) (lt_of _ _ (by norm_num) (by norm_num) (by cert)),
   shift_gt _ ((21604229:ℝ) / 33554432) _ 1 (by norm_num) (gt_of _ _ (by norm_num) (by norm_num) (by cert))⟩

/-- R5, x-domain threshold on [-0.5, 0) (mid 27/16 of binade n = -1): t = -16449221/67108864, predecessor -8224611/33554432, midpoint 27/32 (certified at shift 2^1: f = t + 1). -/
theorem R5_ok : (2:ℝ) ^ ((-8224611:ℝ) / 33554432) < ((27:ℝ) / 16) / 2 ^ 1 ∧ ((27:ℝ) / 16) / 2 ^ 1 < (2:ℝ) ^ ((-16449221:ℝ) / 67108864) :=
  ⟨shift_lt _ ((25329821:ℝ) / 33554432) _ 1 (by norm_num) (lt_of _ _ (by norm_num) (by norm_num) (by cert)),
   shift_gt _ ((50659643:ℝ) / 67108864) _ 1 (by norm_num) (gt_of _ _ (by norm_num) (by norm_num) (by cert))⟩

/-- R6, x-domain threshold on [-0.5, 0) (mid 29/16 of binade n = -1): t = -4765367/33554432, predecessor -9530735/67108864, midpoint 29/32 (certified at shift 2^1: f = t + 1). -/
theorem R6_ok : (2:ℝ) ^ ((-9530735:ℝ) / 67108864) < ((29:ℝ) / 16) / 2 ^ 1 ∧ ((29:ℝ) / 16) / 2 ^ 1 < (2:ℝ) ^ ((-4765367:ℝ) / 33554432) :=
  ⟨shift_lt _ ((57578129:ℝ) / 67108864) _ 1 (by norm_num) (lt_of _ _ (by norm_num) (by norm_num) (by cert)),
   shift_gt _ ((28789065:ℝ) / 33554432) _ 1 (by norm_num) (gt_of _ _ (by norm_num) (by norm_num) (by cert))⟩

/-- R7, x-domain threshold on [-0.5, 0) (mid 31/16 of binade n = -1): t = -6147667/134217728, predecessor -12295335/268435456, midpoint 31/32 (certified at shift 2^1: f = t + 1). -/
theorem R7_ok : (2:ℝ) ^ ((-12295335:ℝ) / 268435456) < ((31:ℝ) / 16) / 2 ^ 1 ∧ ((31:ℝ) / 16) / 2 ^ 1 < (2:ℝ) ^ ((-6147667:ℝ) / 134217728) :=
  ⟨shift_lt _ ((256140121:ℝ) / 268435456) _ 1 (by norm_num) (lt_of _ _ (by norm_num) (by norm_num) (by cert)),
   shift_gt _ ((128070061:ℝ) / 134217728) _ 1 (by norm_num) (gt_of _ _ (by norm_num) (by norm_num) (by cert))⟩

/-- S1, subnormal / first-binade threshold in x: t = -4411903/524288, predecessor -8823807/1048576, midpoint 3/1024 (certified at shift 2^9: f = t + 9). -/
theorem S1_ok : (2:ℝ) ^ ((-8823807:ℝ) / 1048576) < ((3:ℝ) / 2) / 2 ^ 9 ∧ ((3:ℝ) / 2) / 2 ^ 9 < (2:ℝ) ^ ((-4411903:ℝ) / 524288) :=
  ⟨shift_lt _ ((613377:ℝ) / 1048576) _ 9 (by norm_num) (lt_of _ _ (by norm_num) (by norm_num) (by cert)),
   shift_gt _ ((306689:ℝ) / 524288) _ 9 (by norm_num) (gt_of _ _ (by norm_num) (by norm_num) (by cert))⟩

/-- S2, subnormal / first-binade threshold in x: t = -16102083/2097152, predecessor -4025521/524288, midpoint 5/1024 (certified at shift 2^8: f = t + 8). -/
theorem S2_ok : (2:ℝ) ^ ((-4025521:ℝ) / 524288) < ((5:ℝ) / 4) / 2 ^ 8 ∧ ((5:ℝ) / 4) / 2 ^ 8 < (2:ℝ) ^ ((-16102083:ℝ) / 2097152) :=
  ⟨shift_lt _ ((168783:ℝ) / 524288) _ 8 (by norm_num) (lt_of _ _ (by norm_num) (by norm_num) (by cert)),
   shift_gt _ ((675133:ℝ) / 2097152) _ 8 (by norm_num) (gt_of _ _ (by norm_num) (by norm_num) (by cert))⟩

/-- S3, subnormal / first-binade threshold in x: t = -7542035/1048576, predecessor -15084071/2097152, midpoint 7/1024 (certified at shift 2^8: f = t + 8). -/
theorem S3_ok : (2:ℝ) ^ ((-15084071:ℝ) / 2097152) < ((7:ℝ) / 4) / 2 ^ 8 ∧ ((7:ℝ) / 4) / 2 ^ 8 < (2:ℝ) ^ ((-7542035:ℝ) / 1048576) :=
  ⟨shift_lt _ ((1693145:ℝ) / 2097152) _ 8 (by norm_num) (lt_of _ _ (by norm_num) (by norm_num) (by cert)),
   shift_gt _ ((846573:ℝ) / 1048576) _ 8 (by norm_num) (gt_of _ _ (by norm_num) (by norm_num) (by cert))⟩

/-- S4, subnormal / first-binade threshold in x: t = -14323705/2097152, predecessor -7161853/1048576, midpoint 9/1024 (certified at shift 2^7: f = t + 7). -/
theorem S4_ok : (2:ℝ) ^ ((-7161853:ℝ) / 1048576) < ((9:ℝ) / 8) / 2 ^ 7 ∧ ((9:ℝ) / 8) / 2 ^ 7 < (2:ℝ) ^ ((-14323705:ℝ) / 2097152) :=
  ⟨shift_lt _ ((178179:ℝ) / 1048576) _ 7 (by norm_num) (lt_of _ _ (by norm_num) (by norm_num) (by cert)),
   shift_gt _ ((356359:ℝ) / 2097152) _ 7 (by norm_num) (gt_of _ _ (by norm_num) (by norm_num) (by cert))⟩

/-- S5, subnormal / first-binade threshold in x: t = -6858283/1048576, predecessor -13716567/2097152, midpoint 11/1024 (certified at shift 2^7: f = t + 7). -/
theorem S5_ok : (2:ℝ) ^ ((-13716567:ℝ) / 2097152) < ((11:ℝ) / 8) / 2 ^ 7 ∧ ((11:ℝ) / 8) / 2 ^ 7 < (2:ℝ) ^ ((-6858283:ℝ) / 1048576) :=
  ⟨shift_lt _ ((963497:ℝ) / 2097152) _ 7 (by norm_num) (lt_of _ _ (by norm_num) (by norm_num) (by cert)),
   shift_gt _ ((481749:ℝ) / 1048576) _ 7 (by norm_num) (gt_of _ _ (by norm_num) (by norm_num) (by cert))⟩

/-- S6, subnormal / first-binade threshold in x: t = -13211135/2097152, predecessor -25803/4096, midpoint 13/1024 (certified at shift 2^7: f = t + 7). -/
theorem S6_ok : (2:ℝ) ^ ((-25803:ℝ) / 4096) < ((13:ℝ) / 8) / 2 ^ 7 ∧ ((13:ℝ) / 8) / 2 ^ 7 < (2:ℝ) ^ ((-13211135:ℝ) / 2097152) :=
  ⟨shift_lt _ ((2869:ℝ) / 4096) _ 7 (by norm_num) (lt_of _ _ (by norm_num) (by norm_num) (by cert)),
   shift_gt _ ((1468929:ℝ) / 2097152) _ 7 (by norm_num) (gt_of _ _ (by norm_num) (by norm_num) (by cert))⟩

/-- S7, subnormal / first-binade threshold in x: t = -199659/32768, predecessor -12778177/2097152, midpoint 15/1024 (certified at shift 2^7: f = t + 7). -/
theorem S7_ok : (2:ℝ) ^ ((-12778177:ℝ) / 2097152) < ((15:ℝ) / 8) / 2 ^ 7 ∧ ((15:ℝ) / 8) / 2 ^ 7 < (2:ℝ) ^ ((-199659:ℝ) / 32768) :=
  ⟨shift_lt _ ((1901887:ℝ) / 2097152) _ 7 (by norm_num) (lt_of _ _ (by norm_num) (by norm_num) (by cert)),
   shift_gt _ ((29717:ℝ) / 32768) _ 7 (by norm_num) (gt_of _ _ (by norm_num) (by norm_num) (by cert))⟩

/-- S0: the single tie. Predecessor -10 gives exactly the midpoint 1/1024 (rounded to 0, the even code); every FP32
  x > -10, from t = -10485759/1048576 on, is above it. -/
theorem S0_ok : (2:ℝ) ^ ((-10:ℝ)) = 1 / 1024 ∧ (1:ℝ) / 1024 < (2:ℝ) ^ ((-10485759:ℝ) / 1048576) := by
  constructor
  · rw [show ((-10:ℝ)) = ((-10:ℤ):ℝ) by norm_num, Real.rpow_intCast]; norm_num
  · have h : (2:ℝ) ^ ((-10:ℝ)) < (2:ℝ) ^ ((-10485759:ℝ) / 1048576) := Real.rpow_lt_rpow_of_exponent_lt (by norm_num) (by norm_num)
    rw [show ((-10:ℝ)) = ((-10:ℤ):ℝ) by norm_num, Real.rpow_intCast] at h
    norm_num at h ⊢
    linarith


#print axioms T0_ok
#print axioms T1_ok
#print axioms T2_ok
#print axioms T3_ok
#print axioms T4_ok
#print axioms T5_ok
#print axioms T6_ok
#print axioms T7_ok
#print axioms R3_ok
#print axioms R4_ok
#print axioms R5_ok
#print axioms R6_ok
#print axioms R7_ok
#print axioms S1_ok
#print axioms S2_ok
#print axioms S3_ok
#print axioms S4_ok
#print axioms S5_ok
#print axioms S6_ok
#print axioms S7_ok
#print axioms S0_ok
