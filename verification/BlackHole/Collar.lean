module

public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Data.Matrix.Mul
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/- Smooth collars of verification/network.md (MN3). A pair's mouths are joined by
   ds² = -dt² + ds² + R(s)² dΩ², |s| ≤ L, with
   R(s) = a + L x² (3/4 - x²/8), x = s/L,
   continued past ±L by the flat exterior r = a + 5L/8 + |s| - L. A null ray with unit
   energy and impact b satisfies p² + b²/R² = 1 (p = ds/dλ) and p' = b² R'/R³.
   These are exact-real statements about the model, not floating-point enclosures. -/
@[expose] public section
noncomputable section

namespace BlackHole.Collar

open Matrix

/-- R(s), written for L ≠ 0 as a + 3s²/(4L) - s⁴/(8L³). -/
def radius (a L s : ℝ) : ℝ := a + 3 * s^2 / (4 * L) - s^4 / (8 * L^3)
def slope (L s : ℝ) : ℝ := 3 * s / (2 * L) - s^3 / (2 * L^3)
def curvature (L s : ℝ) : ℝ := 3 / (2 * L) - 3 * s^2 / (2 * L^3)

/-- The form `collar_radius` evaluates, L x² (3/4 - x²/8) with x = s/L. -/
theorem radius_eq (a L s : ℝ) (hL : L ≠ 0) :
    radius a L s = a + L * (s/L)^2 * (3/4 - (s/L)^2/8) := by
  unfold radius; field_simp; ring

theorem slope_eq (L s : ℝ) (hL : L ≠ 0) :
    slope L s = (s/L) * (3 - (s/L)^2) / 2 := by
  unfold slope; field_simp

theorem radius_deriv (a L s : ℝ) : HasDerivAt (radius a L) (slope L s) s := by
  unfold radius slope
  have h := HasDerivAt.sub
    (HasDerivAt.const_add a (HasDerivAt.div_const (HasDerivAt.const_mul 3 (hasDerivAt_pow 2 s))
      (4 * L)))
    (HasDerivAt.div_const (hasDerivAt_pow 4 s) (8 * L^3))
  convert h using 1
  field_simp; ring

theorem slope_deriv (L s : ℝ) : HasDerivAt (slope L) (curvature L s) s := by
  unfold slope curvature
  have h := HasDerivAt.sub
    (HasDerivAt.div_const (HasDerivAt.const_mul 3 (hasDerivAt_id' s)) (2 * L))
    (HasDerivAt.div_const (hasDerivAt_pow 3 s) (2 * L^3))
  convert h using 1
  field_simp; ring

/-- The join: R(±L) = a + 5L/8, R'(±L) = ±1, R''(±L) = 0, so the collar meets the flat
    exterior r = a + 5L/8 + |s| - L (r' = ±1, r'' = 0) to second order. -/
theorem join_values (a L : ℝ) (hL : L ≠ 0) :
    radius a L L = a + 5 * L / 8 ∧ radius a L (-L) = a + 5 * L / 8 ∧
    slope L L = 1 ∧ slope L (-L) = -1 ∧ curvature L L = 0 ∧ curvature L (-L) = 0 := by
  unfold radius slope curvature
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> field_simp <;> ring

/-- R - a = (s²/(8L³)) (6L² - s²) ≥ 0 on |s| ≤ L: the throat at s = 0 is the minimum. -/
theorem radius_sub (a L s : ℝ) (hL : L ≠ 0) :
    radius a L s - a = s^2 * (6 * L^2 - s^2) / (8 * L^3) := by
  unfold radius; field_simp; ring

theorem throat_minimum (a L s : ℝ) (hL : 0 < L) (hs : s^2 ≤ L^2) : a ≤ radius a L s := by
  have h := radius_sub a L s hL.ne'
  have : 0 ≤ s^2 * (6 * L^2 - s^2) / (8 * L^3) := by
    apply div_nonneg
    · exact mul_nonneg (sq_nonneg s) (by nlinarith [sq_nonneg L])
    · positivity
  linarith

theorem throat_strict (a L s : ℝ) (hL : 0 < L) (hs : s^2 ≤ L^2) (h0 : s ≠ 0) :
    a < radius a L s := by
  have h := radius_sub a L s hL.ne'
  have : 0 < s^2 * (6 * L^2 - s^2) / (8 * L^3) := by
    apply div_pos
    · exact mul_pos (by positivity) (by nlinarith [sq_nonneg L, pow_pos hL 2])
    · positivity
  linarith

theorem radius_pos (a L s : ℝ) (ha : 0 < a) (hL : 0 < L) (hs : s^2 ≤ L^2) :
    0 < radius a L s :=
  lt_of_lt_of_le ha (throat_minimum a L s hL hs)

/-- R'' = 3(L² - s²)/(2L³) > 0 inside the collar. -/
theorem curvature_pos (L s : ℝ) (hL : 0 < L) (hs : s^2 < L^2) : 0 < curvature L s := by
  have : curvature L s = 3 * (L^2 - s^2) / (2 * L^3) := by
    unfold curvature; field_simp
  rw [this]; apply div_pos <;> [linarith; positivity]

/-- For ds² = -dt² + ds² + R² dΩ² and a radial null vector k with unit energy, the
    Einstein tensor gives G(k, k) = -2R''/R (quoted here; `NetworkTransfer.collar_radial_ricci`
    derives it from the metric's curvature). Inside the collar it is negative: the null energy
    condition fails, and the collar needs exotic matter. -/
def radialNullEnergy (R R'' : ℝ) : ℝ := -2 * R'' / R

theorem null_energy_violated (a L s : ℝ) (ha : 0 < a) (hL : 0 < L) (hs : s^2 < L^2) :
    radialNullEnergy (radius a L s) (curvature L s) < 0 := by
  unfold radialNullEnergy
  have := curvature_pos L s hL hs
  have := radius_pos a L s ha hL hs.le
  apply div_neg_of_neg_of_pos <;> linarith

/-- The collar ray equations conserve p² + b²/R², for any differentiable R. -/
theorem null_conserved (R s p : ℝ → ℝ) (R' : ℝ) (b x : ℝ) (hR : HasDerivAt R R' (s x))
    (hR0 : R (s x) ≠ 0) (hs : HasDerivAt s (p x) x)
    (hp : HasDerivAt p (b^2 * R' / R (s x)^3) x) :
    HasDerivAt (fun y => p y^2 + b^2 / R (s y)^2) 0 x := by
  have r : HasDerivAt (fun y => R (s y)) (R' * p x) x := HasDerivAt.comp x hR hs
  have h := HasDerivAt.add (HasDerivAt.pow hp 2)
    (HasDerivAt.const_mul (b^2) (HasDerivAt.inv (HasDerivAt.pow r 2) (pow_ne_zero 2 hR0)))
  convert h using 1
  · funext y; simp [div_eq_mul_inv]
  · simp only [Pi.pow_apply]; norm_num; field_simp; ring

/-- A null ray in the collar with b² < a² never turns: p² = 1 - b²/R² > 0 since R ≥ a. -/
theorem crosses_below_throat (a L s p b : ℝ) (ha : 0 < a) (hL : 0 < L) (hs : s^2 ≤ L^2)
    (hb : b^2 < a^2) (hnull : p^2 + b^2 / radius a L s ^ 2 = 1) : p ≠ 0 := by
  intro hp
  have hR := throat_minimum a L s hL hs
  have hR0 : 0 < radius a L s := lt_of_lt_of_le ha hR
  rw [hp] at hnull
  have : b^2 = radius a L s ^ 2 := by
    field_simp at hnull; linarith
  nlinarith

/-- A radial ray (b = 0) has p' = 0, so p = ±1 stays and s(λ) = -L + λ crosses in 2L. -/
theorem radial_transit (L : ℝ) : (fun t : ℝ => -L + t) (2 * L) = L ∧
    ∀ x, HasDerivAt (fun t : ℝ => -L + t) 1 x := by
  refine ⟨by ring, fun x => ?_⟩
  simpa using HasDerivAt.const_add (-L) (hasDerivAt_id' x)

/-- Entering a collar from a sphere with unit outward normal n and unit direction v (the
    mapped direction of MN2): with p = -v·n and b = R |v - (v·n) n| at R = r_join, the
    collar's null condition p² + b²/R² = 1 holds. -/
theorem entry_null (n v : Fin 3 → ℝ) (R : ℝ) (hR : R ≠ 0) (hn : n ⬝ᵥ n = 1)
    (hv : v ⬝ᵥ v = 1) :
    (-(v ⬝ᵥ n))^2 + (R^2 * ((v - (v ⬝ᵥ n) • n) ⬝ᵥ (v - (v ⬝ᵥ n) • n))) / R^2 = 1 := by
  have ht : (v - (v ⬝ᵥ n) • n) ⬝ᵥ (v - (v ⬝ᵥ n) • n) = 1 - (v ⬝ᵥ n)^2 := by
    simp only [sub_dotProduct, dotProduct_sub, smul_dotProduct, dotProduct_smul, smul_eq_mul,
      hn, hv, dotProduct_comm n v]
    ring
  rw [ht]; field_simp; ring

/-! Rotating collars (M5). A pair with spin j and J = j a² drags frames inside its
    collar with ω(s) = 2 J W(s) / R(s)³, W = (1 - s²/L²)³, and ω = 0 for |s| ≥ L:
    ds² = -dt² + ds² + R² (dθ² + sin²θ (dφ - ω dt)²). A null ray with conserved K
    (total angular momentum squared) and L_z about the spin axis has the radial
    potential V(s) = √K/R - ω L_z = √K/R - c W/R³ with c = 2 J L_z, and turns where
    V = 1 (unit energy). -/

/-- The frame-dragging cutoff W(s) = (1 - s²/L²)³ and its first two derivatives. -/
def cutoff (L s : ℝ) : ℝ := (1 - s^2 / L^2)^3
def cutoffSlope (L s : ℝ) : ℝ := -6 * s / L^2 * (1 - s^2 / L^2)^2
def cutoffCurvature (L s : ℝ) : ℝ :=
  -6 / L^2 * (1 - s^2 / L^2)^2 + 24 * s^2 / L^4 * (1 - s^2 / L^2)

theorem cutoff_deriv (L s : ℝ) (hL : L ≠ 0) : HasDerivAt (cutoff L) (cutoffSlope L s) s := by
  unfold cutoff cutoffSlope
  have hg := HasDerivAt.const_sub 1 (HasDerivAt.div_const (hasDerivAt_pow 2 s) (L^2))
  have h := HasDerivAt.pow hg 3
  convert h using 1
  push_cast; field_simp; ring

theorem cutoffSlope_deriv (L s : ℝ) (hL : L ≠ 0) :
    HasDerivAt (cutoffSlope L) (cutoffCurvature L s) s := by
  unfold cutoffSlope cutoffCurvature
  have hg := HasDerivAt.const_sub 1 (HasDerivAt.div_const (hasDerivAt_pow 2 s) (L^2))
  have h := HasDerivAt.mul
    (HasDerivAt.div_const (HasDerivAt.const_mul (-6) (hasDerivAt_id' s)) (L^2))
    (HasDerivAt.pow hg 2)
  convert h using 1
  simp only [Pi.pow_apply]; push_cast; field_simp; ring

/-- W, W' and W'' vanish at both joins s = ±L. -/
theorem cutoff_joins (L : ℝ) (hL : L ≠ 0) :
    cutoff L L = 0 ∧ cutoff L (-L) = 0 ∧ cutoffSlope L L = 0 ∧ cutoffSlope L (-L) = 0 ∧
    cutoffCurvature L L = 0 ∧ cutoffCurvature L (-L) = 0 := by
  have h : L^2 / L^2 = 1 := div_self (pow_ne_zero 2 hL)
  have h' : (-L)^2 / L^2 = 1 := by rw [neg_sq]; exact h
  unfold cutoff cutoffSlope cutoffCurvature
  simp only [h, h', sub_self]
  norm_num

/-- A factor that vanishes to second order makes any product with a function
    differentiable there vanish to second order: (W f)(s) = 0, (W f)'(s) = 0, and the
    derivative W' f + W f' of W f has derivative 0 at s. With W the cutoff and
    f = 2J/R³ (differentiable near ±L, where R = a + 5L/8 > 0), ω, ω' and ω'' are 0 at
    the joins and meet the non-rotating exterior (ω ≡ 0) to second order. -/
theorem product_flat (W W' f f' : ℝ → ℝ) (W'' f'' s : ℝ)
    (hW : HasDerivAt W (W' s) s) (hW' : HasDerivAt W' W'' s)
    (hf : HasDerivAt f (f' s) s) (hf' : HasDerivAt f' f'' s)
    (h0 : W s = 0) (h1 : W' s = 0) (h2 : W'' = 0) :
    W s * f s = 0 ∧ HasDerivAt (fun x => W x * f x) 0 s ∧
      HasDerivAt (fun x => W' x * f x + W x * f' x) 0 s := by
  refine ⟨by rw [h0]; ring, ?_, ?_⟩
  · convert HasDerivAt.mul hW hf using 1
    rw [h0, h1]; ring
  · convert HasDerivAt.add (HasDerivAt.mul hW' hf) (HasDerivAt.mul hW hf') using 1
    rw [h0, h1, h2]; ring

/-- 0 ≤ W ≤ 1 inside the collar. -/
theorem cutoff_bounds (L s : ℝ) (hL : 0 < L) (hs : s^2 ≤ L^2) :
    0 ≤ cutoff L s ∧ cutoff L s ≤ 1 := by
  have hL2 : 0 < L^2 := by positivity
  have hx : s^2 / L^2 ≤ 1 := (div_le_one hL2).mpr hs
  have hx0 : 0 ≤ s^2 / L^2 := by positivity
  unfold cutoff
  exact ⟨pow_nonneg (by linarith) 3, pow_le_one₀ (by linarith) (by linarith)⟩

/-- W is antitone in s² inside the collar. -/
theorem cutoff_antitone (L s1 s2 : ℝ) (hL : 0 < L) (h12 : s1^2 ≤ s2^2) (h2 : s2^2 ≤ L^2) :
    cutoff L s2 ≤ cutoff L s1 := by
  have hL2 : 0 < L^2 := by positivity
  have hx : s2^2 / L^2 ≤ 1 := (div_le_one hL2).mpr h2
  have hd : s1^2 / L^2 ≤ s2^2 / L^2 := div_le_div_of_nonneg_right h12 hL2.le
  unfold cutoff
  exact pow_le_pow_left₀ (by linarith) (by linarith) 3

/-- No ergoregion: g_tt = -1 + ω²R² sin²θ < 0 because |ω| R < 1 everywhere in a collar
    with |j| < 1/2 (the code keeps |j| ≤ 0.45): |ω| R = 2|j| a² W / R² ≤ 2|j|. -/
theorem no_ergoregion (a L s j : ℝ) (ha : 0 < a) (hL : 0 < L) (hs : s^2 ≤ L^2)
    (hj : |j| < 1/2) :
    |2 * (j * a^2) * cutoff L s / radius a L s ^ 3| * radius a L s < 1 := by
  have hR := throat_minimum a L s hL hs
  have hR0 : 0 < radius a L s := lt_of_lt_of_le ha hR
  obtain ⟨hW0, hW1⟩ := cutoff_bounds L s hL hs
  have heq : |2 * (j * a^2) * cutoff L s / radius a L s ^ 3| * radius a L s =
      2 * |j| * cutoff L s * (a^2 / radius a L s ^ 2) := by
    rw [abs_div, abs_mul, abs_mul, abs_mul, abs_of_pos (by norm_num : (0:ℝ) < 2),
      abs_of_nonneg hW0, abs_of_pos (pow_pos ha 2), abs_of_pos (pow_pos hR0 3)]
    field_simp
  have hq : a^2 / radius a L s ^ 2 ≤ 1 :=
    (div_le_one (pow_pos hR0 2)).mpr (pow_le_pow_left₀ ha.le hR 2)
  have hq0 : 0 ≤ a^2 / radius a L s ^ 2 := by positivity
  rw [heq]
  have : cutoff L s * (a^2 / radius a L s ^ 2) ≤ 1 := by nlinarith
  nlinarith [abs_nonneg j, mul_nonneg hW0 hq0]

/-- R(s2) - R(s1) = (s2² - s1²)(6L² - s1² - s2²)/(8L³). -/
theorem radius_difference (a L s1 s2 : ℝ) (hL : L ≠ 0) :
    radius a L s2 - radius a L s1 = (s2^2 - s1^2) * (6 * L^2 - s1^2 - s2^2) / (8 * L^3) := by
  unfold radius; field_simp; ring

/-- R is monotone in s² inside the collar (so increasing on [0, L]). -/
theorem radius_monotone (a L s1 s2 : ℝ) (hL : 0 < L) (h12 : s1^2 ≤ s2^2)
    (h2 : s2^2 ≤ L^2) : radius a L s1 ≤ radius a L s2 := by
  have h := radius_difference a L s1 s2 hL.ne'
  have : 0 ≤ (s2^2 - s1^2) * (6 * L^2 - s1^2 - s2^2) / (8 * L^3) := by
    apply div_nonneg
    · exact mul_nonneg (by linarith) (by nlinarith [sq_nonneg s1, sq_nonneg L])
    · positivity
  linarith

/-- The radial potential V(s) = √K/R - c W/R³ (k = √K ≥ 0, c = 2 J L_z). -/
def potential (a L k c s : ℝ) : ℝ := k / radius a L s - c * cutoff L s / radius a L s ^ 3

/-- W/R³ is antitone in s² inside the collar. -/
theorem drag_antitone (a L s1 s2 : ℝ) (ha : 0 < a) (hL : 0 < L) (h12 : s1^2 ≤ s2^2)
    (h2 : s2^2 ≤ L^2) :
    cutoff L s2 / radius a L s2 ^ 3 ≤ cutoff L s1 / radius a L s1 ^ 3 := by
  have h1 : s1^2 ≤ L^2 := h12.trans h2
  have hR1 : 0 < radius a L s1 := radius_pos a L s1 ha hL h1
  have hR := radius_monotone a L s1 s2 hL h12 h2
  have hW := cutoff_antitone L s1 s2 hL h12 h2
  have hW0 := (cutoff_bounds L s2 hL h2).1
  calc cutoff L s2 / radius a L s2 ^ 3 ≤ cutoff L s2 / radius a L s1 ^ 3 :=
        div_le_div_of_nonneg_left hW0 (pow_pos hR1 3) (pow_le_pow_left₀ hR1.le hR 3)
    _ ≤ cutoff L s1 / radius a L s1 ^ 3 := div_le_div_of_nonneg_right hW (pow_pos hR1 3).le

/-- With c ≤ 0 (L_z against the spin) V is antitone in s² inside the collar: the
    maximum over |s| ∈ [from, L] is V(from), which `barrier` evaluates exactly. -/
theorem potential_antitone (a L k c s1 s2 : ℝ) (ha : 0 < a) (hL : 0 < L) (hk : 0 ≤ k)
    (hc : c ≤ 0) (h12 : s1^2 ≤ s2^2) (h2 : s2^2 ≤ L^2) :
    potential a L k c s2 ≤ potential a L k c s1 := by
  have h1 : s1^2 ≤ L^2 := h12.trans h2
  have hR1 : 0 < radius a L s1 := radius_pos a L s1 ha hL h1
  have hR := radius_monotone a L s1 s2 hL h12 h2
  have hd := drag_antitone a L s1 s2 ha hL h12 h2
  have hk' : k / radius a L s2 ≤ k / radius a L s1 :=
    div_le_div_of_nonneg_left hk hR1 hR
  unfold potential
  have : c * (cutoff L s1 / radius a L s1 ^ 3) ≤ c * (cutoff L s2 / radius a L s2 ^ 3) :=
    mul_le_mul_of_nonpos_left hd hc
  rw [mul_div_assoc, mul_div_assoc]
  linarith

/-- With c > 0, on lo ≤ |s| ≤ hi inside the collar V(s) ≤ √K/R(lo) - c W(hi)/R(hi)³: the
    bound `barrier` refines by halving is an upper bound, so a piece below 1 is open. -/
theorem barrier_bound (a L k c lo s hi : ℝ) (ha : 0 < a) (hL : 0 < L) (hk : 0 ≤ k)
    (hc : 0 ≤ c) (hlo : lo^2 ≤ s^2) (hhi : s^2 ≤ hi^2) (hiL : hi^2 ≤ L^2) :
    potential a L k c s ≤ k / radius a L lo - c * cutoff L hi / radius a L hi ^ 3 := by
  have hs : s^2 ≤ L^2 := hhi.trans hiL
  have hRlo : 0 < radius a L lo := radius_pos a L lo ha hL (hlo.trans hs)
  have hR := radius_monotone a L lo s hL hlo hs
  have hd := drag_antitone a L s hi ha hL hhi hiL
  have hk' : k / radius a L s ≤ k / radius a L lo := div_le_div_of_nonneg_left hk hRlo hR
  unfold potential
  have : c * (cutoff L hi / radius a L hi ^ 3) ≤ c * (cutoff L s / radius a L s ^ 3) :=
    mul_le_mul_of_nonneg_left hd hc
  rw [mul_div_assoc, mul_div_assoc]
  linarith

end BlackHole.Collar
