module

public import Mathlib.Analysis.SpecialFunctions.Sqrt
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Topology.Order.IntermediateValue
public import Mathlib.Topology.Algebra.Order.Field
public import BlackHole.Ellis
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Lean

/- The prescribed double-throat metric of verification/multi-throat.md:
   ds² = -dt² + dl² + Q(l) dΩ², Q(l) = l² + a² + C σ²/(σ² + l²).
   Photon energy normalized to 1, equatorial reduction by spherical symmetry.
   These are exact-real statements about the model, not floating-point enclosures. -/
@[expose] public section
noncomputable section

namespace BlackHole.MultiThroat

def denom (σ l : ℝ) : ℝ := σ^2 + l^2
def areal (a σ C l : ℝ) : ℝ := l^2 + a^2 + C * σ^2 / denom σ l
/-- Q'(l)/2. -/
def halfSlope (σ C l : ℝ) : ℝ := l * (1 - C * σ^2 / denom σ l ^ 2)
/-- Q''(l). -/
def curvature (σ C l : ℝ) : ℝ :=
  2 * (1 - C * σ^2 / denom σ l ^ 2) + 8 * C * σ^2 * l^2 / denom σ l ^ 3
def radialForce (a σ C l b : ℝ) : ℝ := b^2 * halfSlope σ C l / areal a σ C l ^ 2
def angularRate (a σ C l b : ℝ) : ℝ := b / areal a σ C l
def energy (a σ C l p b : ℝ) : ℝ := p^2 + b^2 / areal a σ C l
def hamiltonian (a σ C l p b : ℝ) : ℝ := (energy a σ C l p b - 1) / 2

/-- The throat value a² + 2σ√C - σ² of Q. -/
def throatValue (a σ C : ℝ) : ℝ := a^2 + 2 * σ * Real.sqrt C - σ^2

theorem denom_pos (σ l : ℝ) (hσ : 0 < σ) : 0 < denom σ l := by
  unfold denom; positivity

theorem areal_ge (a σ C l : ℝ) (hσ : 0 < σ) (hC : 0 ≤ C) : a^2 ≤ areal a σ C l := by
  have := denom_pos σ l hσ
  have : 0 ≤ C * σ^2 / denom σ l := by positivity
  unfold areal; nlinarith [sq_nonneg l]

theorem areal_pos (a σ C l : ℝ) (ha : 0 < a) (hσ : 0 < σ) (hC : 0 ≤ C) :
    0 < areal a σ C l :=
  lt_of_lt_of_le (by positivity) (areal_ge a σ C l hσ hC)

theorem areal_hasDerivAt (a σ C l : ℝ) (hσ : 0 < σ) :
    HasDerivAt (areal a σ C) (2 * halfSlope σ C l) l := by
  have hd : HasDerivAt (fun x => σ^2 + x^2) (2 * l) l := by
    simpa using ((hasDerivAt_id l).pow 2).const_add (σ^2)
  have hn := ne_of_gt (denom_pos σ l hσ)
  have h := (((hasDerivAt_id l).pow 2).add_const (a^2)).add
    ((hasDerivAt_const l (C * σ^2)).div hd hn)
  convert h using 1
  · funext x; simp [areal, denom]
  · simp only [halfSlope, denom, id]
    field_simp
    ring

theorem halfSlope_hasDerivAt (σ C l : ℝ) (hσ : 0 < σ) :
    HasDerivAt (halfSlope σ C) (curvature σ C l / 2) l := by
  have h1 : HasDerivAt (fun x => σ^2 + x^2) (2 * l) l := by
    simpa using ((hasDerivAt_id l).pow 2).const_add (σ^2)
  have hd : HasDerivAt (fun x => (σ^2 + x^2)^2) (2 * (σ^2 + l^2) * (2 * l)) l := by
    convert h1.pow 2 using 1; norm_num
  have hn : (σ^2 + l^2)^2 ≠ 0 := pow_ne_zero 2 (ne_of_gt (denom_pos σ l hσ))
  have h := (hasDerivAt_id l).mul ((hasDerivAt_const l 1).sub
    ((hasDerivAt_const l (C * σ^2)).div hd hn))
  convert h using 1
  · funext x; simp [halfSlope, denom]
  · have := ne_of_gt (denom_pos σ l hσ)
    simp only [curvature, denom, id, Pi.sub_apply, Pi.div_apply]
    field_simp
    ring

/-- C = 0 is exactly the Ellis metric and its ray equations. -/
theorem ellis_reduction (a σ l b : ℝ) :
    areal a σ 0 l = Ellis.radiusSquared a l ∧
    radialForce a σ 0 l b = Ellis.radialForce a l b ∧
    angularRate a σ 0 l b = Ellis.angularRate a l b := by
  simp [areal, radialForce, angularRate, halfSlope, Ellis.radiusSquared, Ellis.radialForce,
    Ellis.angularRate]

theorem reflection (a σ C l b : ℝ) :
    areal a σ C (-l) = areal a σ C l ∧ halfSlope σ C (-l) = -halfSlope σ C l ∧
    radialForce a σ C (-l) b = -radialForce a σ C l b := by
  refine ⟨by simp [areal, denom], by simp [halfSlope, denom], ?_⟩
  simp [radialForce, areal, halfSlope, denom, neg_div]

theorem stationary_iff (σ C l : ℝ) (hσ : 0 < σ) :
    halfSlope σ C l = 0 ↔ l = 0 ∨ denom σ l ^ 2 = C * σ^2 := by
  have hn : denom σ l ^ 2 ≠ 0 := pow_ne_zero 2 (ne_of_gt (denom_pos σ l hσ))
  unfold halfSlope
  rw [mul_eq_zero, sub_eq_zero, eq_comm (a := (1 : ℝ)), div_eq_one_iff_eq hn]
  exact or_congr Iff.rfl eq_comm

/-- A throat at D = σ² + l² = m with Cσ² = m²: Q' = 0, Q = a² + 2m - σ², Q'' = 8l²/m. -/
theorem throat_at (a σ C l m : ℝ) (hσ : 0 < σ) (hm : 0 < m) (hK : C * σ^2 = m^2)
    (hl : σ^2 + l^2 = m) :
    halfSlope σ C l = 0 ∧ areal a σ C l = a^2 + 2 * m - σ^2 ∧
    curvature σ C l = 8 * l^2 / m := by
  have hC : C = m^2 / σ^2 := by field_simp; linarith
  have hl' : l^2 = m - σ^2 := by linarith
  refine ⟨?_, ?_, ?_⟩
  · unfold halfSlope denom; rw [hl, hC]; field_simp; ring
  · unfold areal denom; rw [hl, hC, hl']; field_simp; ring
  · unfold curvature denom; rw [hl, hC]; field_simp; ring

/-- Q depends on l only through l², so every point with l² = σ√C - σ² is a throat. -/
theorem throat (a σ C l : ℝ) (hσ : 0 < σ) (hC : σ^2 < C)
    (hl : l^2 = σ * Real.sqrt C - σ^2) :
    halfSlope σ C l = 0 ∧ areal a σ C l = throatValue a σ C ∧
    curvature σ C l = 8 * l^2 / (σ^2 + l^2) ∧ 0 < curvature σ C l := by
  have hC0 : 0 ≤ C := le_trans (sq_nonneg σ) hC.le
  have hsq : 0 < Real.sqrt C := Real.sqrt_pos.mpr (lt_of_le_of_lt (sq_nonneg σ) hC)
  have hm : 0 < σ * Real.sqrt C := mul_pos hσ hsq
  have hK : C * σ^2 = (σ * Real.sqrt C)^2 := by rw [mul_pow, Real.sq_sqrt hC0]; ring
  have hgt : σ < Real.sqrt C := by
    rw [← Real.sqrt_sq hσ.le]; exact Real.sqrt_lt_sqrt (sq_nonneg σ) hC
  have hl2 : 0 < l^2 := by rw [hl]; nlinarith [mul_pos hσ (sub_pos.mpr hgt)]
  have hD : σ^2 + l^2 = σ * Real.sqrt C := by linarith
  obtain ⟨h1, h2, h3⟩ := throat_at a σ C l _ hσ hm hK hD
  refine ⟨h1, by rw [h2]; unfold throatValue; ring, by rw [h3, hD], ?_⟩
  rw [h3]; exact div_pos (by linarith) hm

/-- The central surface: Q(0) = a² + C, Q''(0) = 2(1 - C/σ²), an anti-throat when C > σ². -/
theorem equator (a σ C : ℝ) (hσ : 0 < σ) :
    halfSlope σ C 0 = 0 ∧ areal a σ C 0 = a^2 + C ∧ curvature σ C 0 = 2 * (1 - C / σ^2) ∧
    (σ^2 < C → curvature σ C 0 < 0) := by
  have hσ2 : 0 < σ^2 := by positivity
  refine ⟨by simp [halfSlope], ?_, ?_, ?_⟩
  · simp [areal, denom]; field_simp
  · simp [curvature, denom]; field_simp
  · intro h
    simp only [curvature, denom]
    have : C * σ^2 / (σ^2 + 0^2)^2 = C / σ^2 := by field_simp; ring
    rw [this]
    have : 1 < C / σ^2 := (one_lt_div hσ2).mpr h
    norm_num; linarith

/-- AM–GM: Q(l) - (a² + 2σ√C - σ²) = (D - σ√C)²/D ≥ 0, so the throats are global minima. -/
theorem areal_ge_throatValue (a σ C l : ℝ) (hσ : 0 < σ) (hC : 0 ≤ C) :
    throatValue a σ C ≤ areal a σ C l := by
  have hD := denom_pos σ l hσ
  have hK : C * σ^2 = (σ * Real.sqrt C)^2 := by rw [mul_pow, Real.sq_sqrt hC]; ring
  have key : areal a σ C l - throatValue a σ C =
      (denom σ l - σ * Real.sqrt C)^2 / denom σ l := by
    unfold areal throatValue
    rw [hK]
    have : l^2 = denom σ l - σ^2 := by unfold denom; ring
    rw [this]
    field_simp
    ring
  have : 0 ≤ (denom σ l - σ * Real.sqrt C)^2 / denom σ l := by positivity
  linarith

/-- For C ≤ σ² the single throat at l = 0 is the global minimum: Q - Q(0) = l²(D - C)/D. -/
theorem areal_ge_centre (a σ C l : ℝ) (hσ : 0 < σ) (hC : C ≤ σ^2) :
    a^2 + C ≤ areal a σ C l := by
  have hD := denom_pos σ l hσ
  have key : areal a σ C l - (a^2 + C) = l^2 * (denom σ l - C) / denom σ l := by
    unfold areal
    have : C = C * denom σ l / denom σ l := by field_simp
    unfold denom at *; field_simp; ring
  have : 0 ≤ denom σ l - C := by unfold denom; nlinarith [sq_nonneg l]
  have : 0 ≤ l^2 * (denom σ l - C) / denom σ l := by positivity
  linarith

/-- C = σ²: a quartic minimum, Q(l) - Q(0) = l⁴/(σ² + l²), with Q''(0) = 0. -/
theorem degenerate (a σ l : ℝ) (hσ : 0 < σ) :
    areal a σ (σ^2) l - areal a σ (σ^2) 0 = l^4 / (σ^2 + l^2) ∧ curvature σ (σ^2) 0 = 0 := by
  have hD := denom_pos σ l hσ
  have hσ2 : σ^2 ≠ 0 := by positivity
  constructor
  · unfold areal; unfold denom at *; field_simp; ring
  · simp [curvature, denom]; field_simp; ring

theorem hamiltonian_radial_derivative (a σ C l p b : ℝ) (ha : 0 < a) (hσ : 0 < σ)
    (hC : 0 ≤ C) :
    HasDerivAt (fun x => hamiltonian a σ C x p b) (-radialForce a σ C l b) l := by
  have hq := areal_hasDerivAt a σ C l hσ
  have hn := ne_of_gt (areal_pos a σ C l ha hσ hC)
  have h := ((((hasDerivAt_const l (b^2)).div hq hn).const_add (p^2)).sub_const 1).div_const 2
  convert h using 1
  · funext x; simp [hamiltonian, energy]
  · simp only [radialForce]; field_simp; ring

theorem hamiltonian_momentum_derivative (a σ C l p b : ℝ) :
    HasDerivAt (fun x => hamiltonian a σ C l x b) p p := by
  have h := ((((hasDerivAt_id p).pow 2).add_const (b^2 / areal a σ C l)).sub_const 1).div_const 2
  convert h using 1 <;> simp [hamiltonian, energy]

theorem hamiltonian_angular_derivative (a σ C l p b : ℝ) :
    HasDerivAt (fun x => hamiltonian a σ C l p x) (angularRate a σ C l b) b := by
  have h := (((((hasDerivAt_id b).pow 2).div_const (areal a σ C l)).add_const (p^2)).sub_const
    1).div_const 2
  convert h using 1
  · funext x; simp [hamiltonian, energy]; ring
  · simp [angularRate]; ring

/-- Hamilton's equations preserve the null constraint along a differentiable ray. -/
theorem energy_rate_zero (a σ C b : ℝ) (ha : 0 < a) (hσ : 0 < σ) (hC : 0 ≤ C)
    (l p : ℝ → ℝ) (t : ℝ) (hl : HasDerivAt l (p t) t)
    (hp : HasDerivAt p (radialForce a σ C (l t) b) t) :
    HasDerivAt (fun s => energy a σ C (l s) (p s) b) 0 t := by
  have hq := (areal_hasDerivAt a σ C (l t) hσ).comp t hl
  have hn := ne_of_gt (areal_pos a σ C (l t) ha hσ hC)
  have h := (hp.pow 2).add ((hasDerivAt_const t (b^2)).div hq hn)
  convert h using 1
  · rfl
  · simp only [radialForce, Function.comp]; field_simp; ring

/-- Unit local camera components, with b = √Q times the transverse part, give a null ray. -/
theorem camera_null (a σ C l p s : ℝ) (ha : 0 < a) (hσ : 0 < σ) (hC : 0 ≤ C)
    (hunit : p^2 + s^2 = 1) : energy a σ C l p (Real.sqrt (areal a σ C l) * s) = 1 := by
  have hq := areal_pos a σ C l ha hσ hC
  unfold energy
  rw [mul_pow, Real.sq_sqrt hq.le]
  field_simp
  linarith

/-- b = 0: l = l₀ - λ is a regular radial null geodesic through both throats. -/
theorem radial_crossing (a σ C l₀ t : ℝ) (ha : 0 < a) (hσ : 0 < σ) (hC : 0 ≤ C) :
    HasDerivAt (fun s : ℝ => l₀ - s) (-1) t ∧ 0 < areal a σ C (l₀ - t) ∧
    radialForce a σ C (l₀ - t) 0 = 0 ∧ energy a σ C (l₀ - t) (-1) 0 = 1 :=
  ⟨(hasDerivAt_id t).const_sub l₀, areal_pos a σ C _ ha hσ hC,
    by simp [radialForce], by simp [energy]⟩

/-- Turning points are Q(l) = b², i.e. (x + a² - b²)(x + σ²) + Cσ² = 0 with x = l². -/
theorem turning_point (a σ C l b : ℝ) (ha : 0 < a) (hσ : 0 < σ) (hC : 0 ≤ C) :
    (energy a σ C l 0 b = 1 ↔ areal a σ C l = b^2) ∧
    (areal a σ C l = b^2 ↔ (l^2 + a^2 - b^2) * (l^2 + σ^2) + C * σ^2 = 0) := by
  have hq := ne_of_gt (areal_pos a σ C l ha hσ hC)
  have hD := ne_of_gt (denom_pos σ l hσ)
  constructor
  · simp only [energy, zero_pow (by decide : 2 ≠ 0), zero_add]
    rw [div_eq_one_iff_eq hq, eq_comm]
  · unfold areal denom
    constructor
    · intro h; field_simp at h; linear_combination h
    · intro h; field_simp; linear_combination h

/-- With a lower bound Q ≥ Qmin > b², a null ray never turns and |p| stays bounded below. -/
theorem no_turning (a σ C l p b Qmin : ℝ) (ha : 0 < a) (hσ : 0 < σ) (hC : 0 ≤ C)
    (hmin : 0 < Qmin) (hbound : Qmin ≤ areal a σ C l) (hb : b^2 < Qmin)
    (hnull : energy a σ C l p b = 1) : 0 < 1 - b^2 / Qmin ∧ 1 - b^2 / Qmin ≤ p^2 := by
  have hq := areal_pos a σ C l ha hσ hC
  have hratio : b^2 / areal a σ C l ≤ b^2 / Qmin :=
    div_le_div_of_nonneg_left (sq_nonneg b) hmin hbound
  have hlt : b^2 / Qmin < 1 := (div_lt_one hmin).mpr hb
  unfold energy at hnull
  constructor <;> linarith

/-- Subcritical exterior rays cross both throats: b² < a² + 2σ√C - σ² for σ² ≤ C. -/
theorem subcritical_no_turning (a σ C l p b : ℝ) (ha : 0 < a) (hσ : 0 < σ) (hC : σ^2 ≤ C)
    (hb : b^2 < throatValue a σ C) (hnull : energy a σ C l p b = 1) : p ≠ 0 := by
  have hC0 : 0 ≤ C := le_trans (sq_nonneg σ) hC
  have hσC : σ ≤ Real.sqrt C := by rw [← Real.sqrt_sq hσ.le]; exact Real.sqrt_le_sqrt hC
  have hpos : 0 < throatValue a σ C := by unfold throatValue; nlinarith
  have := no_turning a σ C l p b _ ha hσ hC0 hpos (areal_ge_throatValue a σ C l hσ hC0) hb hnull
  intro hp; rw [hp] at this; norm_num at this; linarith

/-- Radial light-ring stability: at a stationary point, V = b²/Q has
    V'' = -b² Q''/Q², so a throat (Q'' > 0) is unstable and an anti-throat stable. -/
theorem potential_curvature (a σ C l b : ℝ) (ha : 0 < a) (hσ : 0 < σ) (hC : 0 ≤ C)
    (hstat : halfSlope σ C l = 0) :
    HasDerivAt (fun x => -b^2 * (2 * halfSlope σ C x) / areal a σ C x ^ 2)
      (-b^2 * curvature σ C l / areal a σ C l ^ 2) l := by
  have hq := areal_pos a σ C l ha hσ hC
  have hn : areal a σ C l ^ 2 ≠ 0 := by positivity
  have hnum := ((halfSlope_hasDerivAt σ C l hσ).const_mul 2).const_mul (-b^2)
  have hden := (areal_hasDerivAt a σ C l hσ).pow 2
  have h := hnum.div hden hn
  convert h using 1
  rw [hstat]; simp only [Pi.pow_apply]; field_simp; ring

theorem throat_unstable_equator_stable (a σ C b : ℝ) (ha : 0 < a) (hσ : 0 < σ) (hC : σ^2 < C)
    (hb : b ≠ 0) (l : ℝ) (hl : l^2 = σ * Real.sqrt C - σ^2) :
    -b^2 * curvature σ C l / areal a σ C l ^ 2 < 0 ∧
    0 < -b^2 * curvature σ C 0 / areal a σ C 0 ^ 2 := by
  have hC0 : 0 ≤ C := le_trans (sq_nonneg σ) hC.le
  have hb2 : 0 < b^2 := by positivity
  have ht := (throat a σ C l hσ hC hl).2.2.2
  have he := (equator a σ C hσ).2.2.2 hC
  have hq := areal_pos a σ C l ha hσ hC0
  have hq0 := areal_pos a σ C 0 ha hσ hC0
  constructor
  · apply div_neg_of_neg_of_pos _ (by positivity); nlinarith
  · apply div_pos _ (by positivity); nlinarith

/-- Global confinement in the cavity: a continuous null trajectory that starts between
    the throats with b² above the throat value can never reach |l| = l_t, since there
    p² = 1 - b²/Q_t would be negative. A statement about every trajectory obeying the
    null constraint, not about the floating-point integrator. -/
theorem cavity_confinement (a σ C b : ℝ) (ha : 0 < a) (hσ : 0 < σ) (hC : σ^2 < C)
    (hb : throatValue a σ C < b^2) (l p : ℝ → ℝ) (hl : Continuous l)
    (hnull : ∀ t, energy a σ C (l t) (p t) b = 1)
    (h0 : l 0 ^ 2 < σ * Real.sqrt C - σ^2) : ∀ t, l t ^ 2 < σ * Real.sqrt C - σ^2 := by
  intro t
  by_contra hcon
  have hcon := not_lt.mp hcon
  have hf : Continuous fun s => l s ^ 2 := hl.pow 2
  obtain ⟨s, -, hs⟩ := intermediate_value_uIcc (a := 0) (b := t) hf.continuousOn
    (Set.mem_uIcc.mpr (Or.inl ⟨h0.le, hcon⟩))
  have hthroat := (throat a σ C (l s) hσ hC hs).2.1
  have hC0 : 0 ≤ C := le_trans (sq_nonneg σ) hC.le
  have hpos := areal_pos a σ C (l s) ha hσ hC0
  have hn := hnull s
  unfold energy at hn
  rw [hthroat] at hn hpos
  have : 1 < b^2 / throatValue a σ C := (one_lt_div hpos).mpr hb
  nlinarith [sq_nonneg (p s)]

/-! ## Test dust on the fixed geometry

n(l,t) = A / [Q(l) (1 + ((l - v t - l₀)/w)²)²], so Q n = F(l - v t) is transported
at the constant radial speed v. -/

def pulse (A w l₀ x : ℝ) : ℝ := A / (1 + ((x - l₀) / w)^2)^2
def density (a σ C A w l₀ v l t : ℝ) : ℝ := pulse A w l₀ (l - v * t) / areal a σ C l

theorem pulse_pos_denominator (w l₀ x : ℝ) : 0 < (1 + ((x - l₀) / w)^2)^2 := by positivity

theorem pulse_differentiable (A w l₀ x : ℝ) : DifferentiableAt ℝ (pulse A w l₀) x := by
  unfold pulse
  exact (differentiableAt_const A).div (by fun_prop) (ne_of_gt (pulse_pos_denominator w l₀ x))

theorem weighted_density (a σ C A w l₀ v l t : ℝ) (ha : 0 < a) (hσ : 0 < σ) (hC : 0 ≤ C) :
    areal a σ C l * density a σ C A w l₀ v l t = pulse A w l₀ (l - v * t) := by
  have := ne_of_gt (areal_pos a σ C l ha hσ hC)
  unfold density; field_simp

/-- Particle conservation: ∂t(Q n) + v ∂l(Q n) = 0, from the transported profile. -/
theorem continuity (a σ C A w l₀ v l t : ℝ) (ha : 0 < a) (hσ : 0 < σ) (hC : 0 ≤ C) :
    ∃ dt dl, HasDerivAt (fun s => areal a σ C l * density a σ C A w l₀ v l s) dt t ∧
      HasDerivAt (fun x => areal a σ C x * density a σ C A w l₀ v x t) dl l ∧
      dt + v * dl = 0 := by
  have hF := (pulse_differentiable A w l₀ (l - v * t)).hasDerivAt
  set d := deriv (pulse A w l₀) (l - v * t)
  refine ⟨-v * d, d, ?_, ?_, by ring⟩
  · have hin : HasDerivAt (fun s : ℝ => l - v * s) (-v) t := by
      simpa using ((hasDerivAt_id t).const_mul v).const_sub l
    have := hF.comp t hin
    convert this using 1
    · funext s; exact weighted_density a σ C A w l₀ v l s ha hσ hC
    · ring
  · have hin : HasDerivAt (fun x : ℝ => x - v * t) 1 l := (hasDerivAt_id l).sub_const _
    have := hF.comp l hin
    convert this using 1
    · funext x; exact weighted_density a σ C A w l₀ v x t ha hσ hC
    · ring

theorem density_nonneg (a σ C A w l₀ v l t : ℝ) (ha : 0 < a) (hσ : 0 < σ) (hC : 0 ≤ C)
    (hA : 0 ≤ A) : 0 ≤ density a σ C A w l₀ v l t := by
  have := areal_pos a σ C l ha hσ hC
  unfold density pulse; positivity

/-- u = γ(1, v, 0, 0) is a unit timelike four-velocity and the emitted photon energy
    γ(1 + v p) is positive for every null tangent (|p| ≤ 1) and |v| < 1. -/
theorem dust_kinematics (v p : ℝ) (hv : |v| < 1) (hp : |p| ≤ 1) :
    (1 / Real.sqrt (1 - v^2))^2 * (-1 + v^2) = -1 ∧
    0 < 1 / Real.sqrt (1 - v^2) * (1 + v * p) := by
  have hv2 : v^2 < 1 := by nlinarith [abs_nonneg v, sq_abs v]
  have hpos : 0 < 1 - v^2 := by linarith
  have hvp : |v * p| < 1 := by
    rw [abs_mul]; nlinarith [abs_nonneg v, abs_nonneg p]
  constructor
  · rw [div_pow, Real.sq_sqrt hpos.le]; field_simp; ring
  · apply mul_pos (by positivity)
    linarith [neg_abs_le (v * p)]

/-! ## Rational fixtures, checked by the kernel and evaluated by the Rust and CUDA tests -/

def rhsCases : List (ℚ × ℚ × ℚ × ℚ × ℚ × ℚ) :=
  [(-4, -1, 0, 4, 4, 64), (4, 0, 8, 4, 4, 64), (0, 0, 4, 4, 4, 64), (12, -3/5, 8, 4, 4, 64),
   (-12, 1/2, 6, 4, 4, 64), (2, -4/5, 5, 4, 4, 0), (-3/2, 3/5, 2, 3/2, 5/2, 7),
   (7, -1, 0, 3, 2, 18), (1/3, 1/10, 9/2, 2, 3, 9), (-5, -2/3, 13/2, 4, 4, 16)]

def rationalAreal (l a σ C : ℚ) : ℚ := l*l + a*a + C*σ*σ/(σ*σ + l*l)
def rationalHalfSlope (l σ C : ℚ) : ℚ := l*(1 - C*σ*σ/((σ*σ + l*l)*(σ*σ + l*l)))

def rationalRhs (l p b a σ C : ℚ) : List ℚ :=
  [p, b*b*rationalHalfSlope l σ C/(rationalAreal l a σ C*rationalAreal l a σ C),
   b/rationalAreal l a σ C, rationalAreal l a σ C, rationalHalfSlope l σ C]

theorem rational_areal_correspondence (l a σ C : ℚ) :
    ((rationalAreal l a σ C : ℚ) : ℝ) = areal a σ C l := by
  simp [rationalAreal, areal, denom, pow_two, mul_assoc]

theorem rational_halfSlope_correspondence (l σ C : ℚ) :
    ((rationalHalfSlope l σ C : ℚ) : ℝ) = halfSlope σ C l := by
  simp [rationalHalfSlope, halfSlope, denom, pow_two, mul_assoc]

def dustCases : List (ℚ × ℚ × ℚ × ℚ × ℚ × ℚ × ℚ × ℚ × ℚ) :=
  [(8, 0, -1, 4, 4, 64, 16, 4, 8), (4, 8, -1, 4, 4, 64, 16, 4, 8),
   (0, 16, 1, 4, 4, 64, 16, 4, 8), (-4, 24, 1/2, 4, 4, 64, 16, 4, 8),
   (-10, 5, -3/5, 4, 4, 64, 16, 4, 8), (3, 2, 0, 4, 4, 0, 16, 4, 8),
   (-1/2, 7/2, 4/5, 3/2, 5/2, 7, 9/4, 3/2, 3), (6, -4, -1/2, 3, 2, 18, 5, 2, -1)]

/-- With v = -1/2: [n, Q n, γ²(1 + v p)²]. -/
def rationalDust (l t p a σ C A w l₀ : ℚ) : List ℚ :=
  let x := (l + t/2 - l₀)/w
  let n := A/(rationalAreal l a σ C*((1 + x*x)*(1 + x*x)))
  [n, rationalAreal l a σ C*n, (1 - p/2)*(1 - p/2)/(3/4)]

theorem rational_density_correspondence (l t a σ C A w l₀ : ℚ) :
    ((A/(rationalAreal l a σ C*((1 + ((l + t/2 - l₀)/w)*((l + t/2 - l₀)/w))*
      (1 + ((l + t/2 - l₀)/w)*((l + t/2 - l₀)/w)))) : ℚ) : ℝ) =
      density a σ C A w l₀ (-1/2) l t := by
  rw [density, pulse, ← rational_areal_correspondence]
  push_cast
  rw [div_div]
  congr 1
  ring

meta def parseRationalRows (contents : String) (columns : Nat) : Lean.MacroM Lean.Term := do
  let rows ← contents.trimAscii.toString.splitOn "\n" |>.toArray.mapM fun row => do
    let cells := row.splitOn ","
    unless cells.length == columns do Lean.Macro.throwError "wrong number of rational columns"
    let values ← cells.toArray.mapM fun number => do
      let [n,d] := number.splitOn "/" | Lean.Macro.throwError "expected numerator/denominator"
      let some n := n.toInt? | Lean.Macro.throwError "invalid numerator"
      let some d := d.toNat? | Lean.Macro.throwError "invalid denominator"
      if d == 0 then Lean.Macro.throwError "zero denominator"
      let magnitude := n.natAbs
      if n < 0 then `((-($(Lean.quote magnitude) : ℚ) / ($(Lean.quote d) : ℚ)))
      else `((($(Lean.quote magnitude) : ℚ) / ($(Lean.quote d) : ℚ)))
    `([$[$values],*])
  `([$[$rows],*])

private meta def rhsText : String := include_str "../fixtures/multi-throat-rhs.csv"
private meta def dustText : String := include_str "../fixtures/multi-throat-dust.csv"

macro "multi_throat_rhs_fixture" : term => parseRationalRows rhsText 11
macro "multi_throat_dust_fixture" : term => parseRationalRows dustText 12

def rhsFixture : List (List ℚ) := multi_throat_rhs_fixture
def dustFixture : List (List ℚ) := multi_throat_dust_fixture

set_option maxRecDepth 100000 in
set_option maxHeartbeats 4000000 in
theorem rhs_fixture_checked : rhsFixture = rhsCases.map (fun (l, p, b, a, σ, C) =>
    [l, p, b, a, σ, C] ++ rationalRhs l p b a σ C) := by
  decide +kernel

set_option maxRecDepth 100000 in
set_option maxHeartbeats 4000000 in
theorem dust_fixture_checked : dustFixture = dustCases.map (fun (l, t, p, a, σ, C, A, w, l₀) =>
    [l, t, p, a, σ, C, A, w, l₀] ++ rationalDust l t p a σ C A w l₀) := by
  decide +kernel

end BlackHole.MultiThroat
