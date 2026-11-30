/-
  Correctly rounded E4M3 exp2 by threshold counting (no MUFU): the mathematical core.

  E4M3 normal binade [2^n, 2^(n+1)): grid 2^n (1 + j/8), j = 0..8; its midpoints are 2^n (17 + 2k)/16, k = 0..7.
  Subnormals: grid j / 2^9, midpoints (2j + 1) / 2^10.

  1. `no_tie_normal`, `no_tie_sub`: 2^x (x rational) is never a midpoint, except x = -10 = log2 (1/2^10), the single
     subnormal tie (round-to-nearest-even sends it to 0). So "nearest" never needs a tie rule elsewhere.
  2. `count_nearest`: in a binade, the number m of midpoints below y gives the nearest grid point 1 + m/8 (scaled), and it
     is at least as close as ANY E4M3 value, in or out of the binade (`nearest_all`). Hence the method's P is, element by
     element, at least as close to the exact 2^x as FA3's P = RN(ex2.approx(x)), whatever ex2.approx's error.
  3. `threshold_exact`: an FP32 threshold T with 2^T > mid and 2^P < mid for its FP32 predecessor P decides
     "2^f > mid" exactly as "f ≥ T" for every f of a set S (S = the values the compare can see). It needs f EXACT:
     f = x - floor x is exact in FP32 except for x in [-0.5, 0), where x has a finer grid than 1 + x; there the compare
     is made on x itself (S = FP32 x, mid/2, thresholds R_k). The concrete constants T_k, S_j, R_k are checked
     exhaustively over every FP32 x in [-16, 0] in exhaustive.py (0 mismatch with the correctly rounded value).
-/
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.IntervalCases

open Real

/-- If 2^(p/q) = r with r = a/b, then 2^p * b^q = a^q (all naturals, q > 0). -/
lemma rpow_rat_eq {p q a b : ℕ} (hq : 0 < q) (hb : 0 < b)
    (h : (2:ℝ) ^ ((p:ℝ) / q) = (a:ℝ) / b) : 2 ^ p * b ^ q = a ^ q := by
  have hpow : ((2:ℝ) ^ ((p:ℝ) / q)) ^ q = (2:ℝ) ^ p := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul (by norm_num)]
    have : (p:ℝ) / q * q = p := by field_simp
    rw [this, Real.rpow_natCast]
  rw [h, div_pow] at hpow
  have hbq : (0:ℝ) < (b:ℝ) ^ q := by positivity
  have key : (a:ℝ) ^ q = (2:ℝ) ^ p * (b:ℝ) ^ q := by
    field_simp at hpow
    linarith
  exact_mod_cast key.symm

/-- An odd number equal to a power of two times a positive power of 16 is impossible. -/
lemma odd_ne_pow_two_mul (p q c : ℕ) (hq : 0 < q) : 2 ^ p * 16 ^ q ≠ (2 * c + 1) ^ q := by
  intro h
  have hodd : Odd ((2 * c + 1) ^ q) := (odd_two_mul_add_one c).pow
  have heven : Even (2 ^ p * 16 ^ q) := by
    apply Even.mul_left
    obtain ⟨r, rfl⟩ : ∃ r, q = r + 1 := ⟨q - 1, by omega⟩
    rw [pow_succ]
    exact Even.mul_left (by decide) _
  rw [h] at heven
  exact (Nat.not_even_iff_odd.mpr hodd) heven

/-- Normal range: for f = p/q ≥ 0 rational, 2^f is never the midpoint (17 + 2k)/16. -/
theorem no_tie_normal (p q k : ℕ) (hq : 0 < q) :
    (2:ℝ) ^ ((p:ℝ) / q) ≠ ((17 + 2 * k : ℕ) : ℝ) / (16 : ℕ) := by
  intro h
  have := rpow_rat_eq hq (by norm_num) h
  have h2 : 17 + 2 * k = 2 * (k + 8) + 1 := by ring
  rw [h2] at this
  exact odd_ne_pow_two_mul p q (k + 8) hq this

/-- Subnormal range, scaled by 2^10: 2^r (r = p/q ≥ 0) equals the odd number 2j + 1 only if j = 0 (so r = 0, x = -10).
  (A negative r gives 2^r < 1 ≤ 2j + 1, no tie either.) -/
theorem no_tie_sub (p q j : ℕ) (hq : 0 < q)
    (h : (2:ℝ) ^ ((p:ℝ) / q) = ((2 * j + 1 : ℕ) : ℝ) / (1 : ℕ)) : j = 0 := by
  have h1 := rpow_rat_eq hq (by norm_num) h
  simp only [one_pow, mul_one] at h1
  -- 2^p = (2j+1)^q : odd = power of two, so both are 1
  by_contra hj
  have hodd : Odd ((2 * j + 1) ^ q) := (odd_two_mul_add_one j).pow
  rcases Nat.eq_zero_or_pos p with hp | hp
  · subst hp
    have h1' : (2 * j + 1) ^ q = 1 := by simpa using h1.symm
    have : 1 < (2 * j + 1) ^ q := Nat.one_lt_pow (by omega) (by omega)
    omega
  · have heven : Even (2 ^ p) := (Nat.even_pow.mpr ⟨even_two, by omega⟩)
    rw [h1] at heven
    exact (Nat.not_even_iff_odd.mpr hodd) heven

/-- The grid of one binade, scaled to [1, 2]: g j = 1 + j/8, j = 0..8. -/
noncomputable def g (j : ℕ) : ℝ := 1 + (j:ℝ) / 8

/-- Its midpoints: mid k = (g k + g (k+1)) / 2 = (17 + 2k)/16. -/
noncomputable def mid (k : ℕ) : ℝ := (17 + 2 * (k:ℝ)) / 16

/-- The method: the sorted midpoints decide the mantissa (a compare chain; on the GPU, the count of the eight compares
  `mid k < y`, the same number since the midpoints are increasing). No exp2 on the result side. -/
noncomputable def cnt (y : ℝ) : ℕ :=
  if y ≤ mid 0 then 0 else if y ≤ mid 1 then 1 else if y ≤ mid 2 then 2 else if y ≤ mid 3 then 3 else
  if y ≤ mid 4 then 4 else if y ≤ mid 5 then 5 else if y ≤ mid 6 then 6 else if y ≤ mid 7 then 7 else 8

/-- `cnt y` is the nearest grid point of the binade: at least as close as every g j, j = 0..8. -/
theorem count_nearest (y : ℝ) (_h1 : 1 ≤ y) (h2 : y < 2) (j : ℕ) (hj : j ≤ 8) :
    |y - g (cnt y)| ≤ |y - g j| := by
  unfold cnt
  split_ifs <;> simp only [g, mid] at * <;> interval_cases j <;> rw [← sq_le_sq] <;> push_cast <;>
    nlinarith

/-- Grid points outside the binade are farther than its end points g 0 = 1 and g 8 = 2, so `cnt` beats every E4M3 value
  of every binade (scale by 2^n: |2^n a - 2^n b| = 2^n |a - b|, a common positive factor). -/
theorem nearest_all (y v : ℝ) (h1 : 1 ≤ y) (h2 : y < 2) (hv : v ≤ 1 ∨ 2 ≤ v) :
    |y - g (cnt y)| ≤ |y - v| := by
  rcases hv with hv | hv
  · calc |y - g (cnt y)| ≤ |y - g 0| := count_nearest y h1 h2 0 (by norm_num)
      _ ≤ |y - v| := by
        simp only [g]; norm_num
        rw [abs_of_nonneg (by linarith), abs_of_nonneg (by linarith)]; linarith
  · calc |y - g (cnt y)| ≤ |y - g 8| := count_nearest y h1 h2 8 (by norm_num)
      _ ≤ |y - v| := by
        simp only [g]; norm_num
        rw [abs_of_nonpos (by linarith), abs_of_nonpos (by linarith)]; linarith

/-- An FP32 threshold decides the compare exactly. `S` = the FP32 values; T ∈ S with 2^T > m, and every element of S
  below T is at most P with 2^P < m (P = the FP32 predecessor of T). Then for f ∈ S: m < 2^f ↔ T ≤ f. -/
theorem threshold_exact (S : Set ℝ) (T P m : ℝ) (hT : m < (2:ℝ) ^ T) (hP : (2:ℝ) ^ P < m)
    (hgap : ∀ s ∈ S, s < T → s ≤ P) (f : ℝ) (hf : f ∈ S) : m < (2:ℝ) ^ f ↔ T ≤ f := by
  constructor
  · intro h
    by_contra hlt
    have := hgap f hf (lt_of_not_ge hlt)
    have : (2:ℝ) ^ f ≤ (2:ℝ) ^ P := Real.rpow_le_rpow_of_exponent_le (by norm_num) this
    linarith
  · intro h
    have : (2:ℝ) ^ T ≤ (2:ℝ) ^ f := Real.rpow_le_rpow_of_exponent_le (by norm_num) h
    linarith

#print axioms no_tie_normal
#print axioms no_tie_sub
#print axioms count_nearest
#print axioms nearest_all
#print axioms threshold_exact
